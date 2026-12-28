from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


MAX_BODY_BYTES = 1024 * 1024
TokenLimit = Annotated[int, Field(strict=True, ge=1, le=4096)]


def _check_message(message: dict) -> None:
    if message.keys() - {"role", "content", "name", "tool_calls", "tool_call_id", "refusal"}:
        raise ValueError("Unsupported message fields.")
    if message.get("role") not in ("system", "developer", "user", "assistant", "tool"):
        raise ValueError("Unsupported message role.")
    content = message.get("content")
    if isinstance(content, str):
        texts = [content]
    elif isinstance(content, list):
        texts = []
        for part in content:
            if (
                not isinstance(part, dict) or part.keys() - {"type", "text"}
                or part.get("type") != "text" or not isinstance(part.get("text"), str)
            ):
                raise ValueError("Only text content is supported.")
            texts.append(part["text"])
    elif content is None and message["role"] == "assistant":
        texts = []
    else:
        raise ValueError("Expected text content.")
    if sum(map(len, texts)) > 8192:
        raise ValueError("Message too long.")
    # LiteLLM can interpret an audio data URI even inside a text part.
    if any(text.startswith("data:audio") and ";base64," in text for text in texts):
        raise ValueError("Audio inputs are unsupported.")
    for field in ("name", "tool_call_id", "refusal"):
        if message.get(field) is not None and not isinstance(message[field], str):
            raise ValueError("Expected a string message field.")
    calls = message.get("tool_calls")
    if calls is None:
        return
    if not isinstance(calls, list) or len(calls) > 16:
        raise ValueError("Invalid tool calls.")
    for call in calls:
        if (
            not isinstance(call, dict) or call.get("type") != "function"
            or call.keys() - {"type", "id", "function"} or not isinstance(call.get("id"), str)
            or not isinstance(call.get("function"), dict)
            or call["function"].keys() - {"name", "arguments"}
            or not all(isinstance(call["function"].get(key), str) for key in ("name", "arguments"))
        ):
            raise ValueError("Only function calls are supported.")


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True, allow_inf_nan=False)

    model: Annotated[str, Field(strict=True, min_length=1, max_length=128)]
    messages: Annotated[list[dict[str, Any]], Field(min_length=1, max_length=64)]
    max_tokens: TokenLimit | None = None
    max_completion_tokens: TokenLimit | None = None
    temperature: Annotated[float, Field(strict=True, ge=0, le=2)] | None = None
    top_p: float | None = Field(None, ge=0, le=1)
    frequency_penalty: float | None = Field(None, ge=-2, le=2)
    presence_penalty: float | None = Field(None, ge=-2, le=2)
    stop: str | list[str] | None = None
    seed: int | None = None
    logit_bias: dict[str, int] | None = None
    logprobs: bool | None = None
    top_logprobs: int | None = Field(None, ge=0, le=20)
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh"] | None = None
    tools: list[dict[str, Any]] | None = Field(None, min_length=1, max_length=16)
    tool_choice: Literal["auto", "none", "required"] | dict[str, Any] | None = None
    parallel_tool_calls: bool | None = None
    response_format: dict[str, Any] | None = None
    n: int = Field(1, ge=1, le=1)
    stream: Literal[False] = False

    @classmethod
    def parse_body(cls, body: bytes) -> "ChatRequest":
        if len(body) > MAX_BODY_BYTES:
            raise ValueError("Request body too large.")
        return cls.model_validate_json(body)

    @property
    def output_limit(self) -> int:
        return self.max_completion_tokens or self.max_tokens or 256

    @field_validator("stream", mode="before")
    @classmethod
    def require_non_streaming(cls, stream: object) -> Literal[False]:
        if stream is not False:
            raise ValueError("streaming is outside the supported chat subset")
        return False

    @model_validator(mode="after")
    def validate_boundary(self) -> "ChatRequest":
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("Specify only one output token limit.")
        for message in self.messages:
            _check_message(message)
        choices = [self.tool_choice] if isinstance(self.tool_choice, dict) else []
        for tool in [*(self.tools or []), *choices]:
            if (
                tool.get("type") != "function" or tool.keys() - {"type", "function"}
                or not isinstance(tool.get("function"), dict)
                or tool["function"].keys() - {"name", "description", "parameters", "strict"}
                or not isinstance(tool["function"].get("name"), str)
            ):
                raise ValueError("Only function tools are supported.")
        if self.response_format is not None:
            fmt = self.response_format
            if fmt.get("type") not in ("text", "json_object", "json_schema") or fmt.keys() - {"type", "json_schema"}:
                raise ValueError("Unsupported response format.")
            if fmt["type"] == "json_schema":
                schema = fmt.get("json_schema")
                if not isinstance(schema, dict) or not isinstance(schema.get("schema"), dict):
                    raise ValueError("Expected a JSON schema object.")
            elif "json_schema" in fmt:
                raise ValueError("Unexpected JSON schema.")
        return self


class ApiError(BaseModel):
    message: str
    type: Literal["invalid_request_error", "rate_limit_error", "api_error"]
    code: str
    param: None = None


class ErrorResponse(BaseModel):
    error: ApiError
