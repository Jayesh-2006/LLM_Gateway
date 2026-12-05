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


UpstreamModel = Annotated[str, Field(pattern=r"^(groq|gemini)/[a-zA-Z0-9._-]+$")]
LocalUpstreamURL = Annotated[HttpUrl, AfterValidator(_local_upstream_only)]
TimeoutSeconds = Annotated[float, Field(gt=0, le=120)]


class Pricing(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_microusd_per_million: Annotated[int, Field(strict=True, ge=0, le=10**9)]
    output_microusd_per_million: Annotated[int, Field(strict=True, ge=0, le=10**9)]


class Deployment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")]
    model: UpstreamModel
    base_url: LocalUpstreamURL
    unbilled_statuses: frozenset[Literal[429, 503]] = frozenset()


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
    model_alias: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
    ] = "gateway-default"
    upstream_model: UpstreamModel = "groq/gateway-mock"
    upstream_base_url: LocalUpstreamURL = "http://127.0.0.1:9000/success/v1"
    upstream_timeout_seconds: TimeoutSeconds = 10.0
    deployments: Annotated[tuple[Deployment, ...], Field(min_length=1)] | None = None
    max_attempts: Annotated[int, Field(ge=1)] = 2
    total_timeout_seconds: TimeoutSeconds = 20.0
    database_url: SecretStr | None = None
    redis_url: SecretStr = SecretStr("redis://127.0.0.1:6379/0")
    pricing: dict[UpstreamModel, Pricing] = Field(default_factory=dict)
    trace_exporter: Literal["off", "console"] = "off"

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

    @property
    def deployment_pool(self) -> tuple[Deployment, ...]:
        if self.deployments is not None:
            return self.deployments
        return (
            Deployment(name="primary", model=self.upstream_model, base_url=self.upstream_base_url),
        )
