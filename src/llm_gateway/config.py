import os
import re
from typing import Annotated, Literal
from urllib.parse import urlsplit

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict


def _local_upstream_only(url: HttpUrl) -> HttpUrl:
    if (
        url.scheme != "http"
        or url.host != "127.0.0.1"
        or any(part is not None for part in (url.username, url.password, url.query, url.fragment))
    ):
        raise ValueError("upstream must be a local HTTP mock URL on 127.0.0.1")
    return url


UpstreamModel = Annotated[
    str,
    Field(
        pattern=(
            r"^((groq|gemini|openai|anthropic|mistral)/[a-zA-Z0-9._-]+"
            # Groq accepts publisher/model IDs in the chat request body.
            r"|groq/[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*)$"
        )
    ),
]
LocalUpstreamURL = Annotated[HttpUrl, AfterValidator(_local_upstream_only)]
TimeoutSeconds = Annotated[float, Field(gt=0, le=120)]
AliasName = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")]
_PROVIDER_BASES = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "groq": "https://api.groq.com/openai/v1",
    "mistral": "https://api.mistral.ai/v1",
}


class Pricing(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_microusd_per_million: Annotated[int, Field(strict=True, ge=0, le=10**9)]
    output_microusd_per_million: Annotated[int, Field(strict=True, ge=0, le=10**9)]


class Deployment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")]
    model: UpstreamModel
    base_url: HttpUrl
    unbilled_statuses: frozenset[Literal[429, 503]] = frozenset()
    max_input_tokens: Annotated[int, Field(strict=True, gt=0, le=10_000_000)] | None = None
    max_output_tokens: Annotated[int, Field(strict=True, gt=0, le=4096)] = 4096
    api_key_env: Annotated[str, Field(pattern=r"^LLM_GATEWAY_PROVIDER_[A-Z0-9_]+$")] | None = None

    @property
    def provider(self) -> str:
        return self.model.split("/", 1)[0]

    @property
    def live(self) -> bool:
        return self.base_url.scheme == "https"

    @model_validator(mode="after")
    def validate_transport(self) -> "Deployment":
        if not self.live:
            _local_upstream_only(self.base_url)
            if self.api_key_env is not None:
                raise ValueError("loopback deployments use a synthetic key")
        else:
            base = str(self.base_url).removesuffix("/")
            if base != _PROVIDER_BASES.get(self.provider):
                raise ValueError("HTTPS upstream must be the provider's configured official API base")
            if self.api_key_env is None or self.max_input_tokens is None:
                raise ValueError("HTTPS upstream requires a credential environment variable and input-token ceiling")
            if self.unbilled_statuses:
                raise ValueError("usage-free rejection classification is available for mocks only")
        return self

    def api_key(self) -> SecretStr | None:
        if self.api_key_env is None:
            return SecretStr("loopback-only")
        key = os.getenv(self.api_key_env)
        return SecretStr(key) if key and key.isascii() and not any(c.isspace() for c in key) else None


class ModelAlias(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    deployments: Annotated[tuple[str, ...], Field(min_length=1)]
    client_ids: frozenset[Annotated[int, Field(strict=True, gt=0)]] | None = None

    def permits(self, client_id: int) -> bool:
        return self.client_ids is None or client_id in self.client_ids


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LLM_GATEWAY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
        validate_default=True,
    )

    app_name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = (
        "LLM Gateway"
    )
    model_alias: AliasName = "gateway-default"
    upstream_model: UpstreamModel = "groq/gateway-mock"
    upstream_base_url: LocalUpstreamURL = "http://127.0.0.1:9000/success/v1"
    upstream_timeout_seconds: TimeoutSeconds = 10.0
    deployments: Annotated[tuple[Deployment, ...], Field(min_length=1)] | None = None
    model_aliases: dict[AliasName, ModelAlias] | None = None
    max_attempts: Annotated[int, Field(ge=1)] = 2
    total_timeout_seconds: TimeoutSeconds = 20.0
    hosted_enabled: bool = False
    database_url: SecretStr | None = None
    redis_url: SecretStr = SecretStr("redis://127.0.0.1:6379/0")
    pricing: dict[UpstreamModel, Pricing] = Field(default_factory=dict)
    admin_token: SecretStr | None = None
    admin_allow_remote: bool = False
    admin_cookie_secure: bool = False
    grafana_url: str | None = None

    @field_validator("admin_token")
    @classmethod
    def validate_admin_token(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        raw = value.get_secret_value()
        if not raw:
            return None
        if (
            not 16 <= len(raw) <= 512
            or not raw.isascii()
            or any(c.isspace() or not c.isprintable() for c in raw)
        ):
            raise ValueError("Admin token must be 16 to 512 printable ASCII characters without whitespace")
        return value

    @field_validator("grafana_url")
    @classmethod
    def validate_grafana_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        try:
            parsed = urlsplit(cleaned)
            port = parsed.port
        except ValueError:
            raise ValueError("Use a valid http:// or https:// Grafana URL") from None
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or port == 0
            or parsed.username is not None
            or parsed.password is not None
            or any(c.isspace() or ord(c) < 0x20 or ord(c) == 0x7F for c in cleaned)
        ):
            raise ValueError("Use an http:// or https:// Grafana URL without embedded credentials")
        return cleaned

    @field_validator("redis_url")
    @classmethod
    def validate_redis_url(cls, url: SecretStr) -> SecretStr:
        raw = url.get_secret_value()
        try:
            parsed = urlsplit(raw)
            port = parsed.port
        except ValueError:
            raise ValueError("Use a valid Redis URL") from None
        if (
            parsed.scheme not in {"redis", "rediss"}
            or not parsed.hostname
            or port == 0
            or any(character.isspace() for character in raw)
            or "?" in raw
            or "#" in raw
            or not re.fullmatch(r"(?:/[0-9]*)?", parsed.path)
        ):
            raise ValueError("Use a redis:// or rediss:// URL with a host and optional database number")
        return url

    @field_validator("deployments")
    @classmethod
    def unique_deployment_names(
        cls, deployments: tuple[Deployment, ...] | None
    ) -> tuple[Deployment, ...] | None:
        if deployments is None:
            return None
        names = {deployment.name for deployment in deployments}
        if len(names) != len(deployments):
            raise ValueError("deployment names must be unique")
        return deployments

    @model_validator(mode="after")
    def validate_aliases(self) -> "Settings":
        pool = {deployment.name: deployment for deployment in self.deployment_pool}
        if any(deployment.live and deployment.model not in self.pricing for deployment in pool.values()):
            raise ValueError("HTTPS deployments require an explicit model price")
        if self.model_aliases is None:
            return self
        if not self.model_aliases:
            raise ValueError("model_aliases requires at least one alias")
        for alias in self.model_aliases.values():
            names = alias.deployments
            if len(set(names)) != len(names) or any(name not in pool for name in names):
                raise ValueError("aliases must reference unique, declared deployments")
        return self

    @property
    def aliases(self) -> dict[str, ModelAlias]:
        if self.model_aliases is not None:
            return self.model_aliases
        return {self.model_alias: ModelAlias(deployments=tuple(d.name for d in self.deployment_pool))}

    def resolve_alias(self, name: str, client_id: int) -> tuple[Deployment, ...]:
        alias = self.aliases.get(name)
        if alias is None or not alias.permits(client_id):
            return ()
        pool = {deployment.name: deployment for deployment in self.deployment_pool}
        return tuple(pool[item] for item in alias.deployments)

    @property
    def deployment_pool(self) -> tuple[Deployment, ...]:
        if self.deployments is not None:
            return self.deployments
        return (
            Deployment(name="primary", model=self.upstream_model, base_url=self.upstream_base_url),
        )
