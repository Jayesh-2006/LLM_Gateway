from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["system", "user", "assistant"]
    content: Annotated[str, Field(strict=True, min_length=1, max_length=8192)]


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: Annotated[str, Field(strict=True, min_length=1, max_length=128)]
    messages: Annotated[list[ChatMessage], Field(min_length=1, max_length=64)]
    max_tokens: Annotated[int, Field(strict=True, ge=1, le=4096)] = 256
    temperature: Annotated[float, Field(strict=True, ge=0, le=2)] | None = None
    stream: Literal[False] = False

    @field_validator("stream", mode="before")
    @classmethod
    def require_non_streaming(cls, stream: object) -> Literal[False]:
        if stream is not False:
            raise ValueError("streaming is outside the supported chat subset")
        return False


class AssistantMessage(BaseModel):
    role: Literal["assistant"]
    content: Annotated[str, Field(strict=True, min_length=1)]


class Choice(BaseModel):
    index: Literal[0]
    message: AssistantMessage
    finish_reason: Literal["stop", "length"]


class Usage(BaseModel):
    prompt_tokens: Annotated[int, Field(strict=True, ge=0)]
    completion_tokens: Annotated[int, Field(strict=True, ge=0)]
    total_tokens: Annotated[int, Field(strict=True, ge=0)]


class ChatResponse(BaseModel):
    id: Annotated[str, Field(strict=True, min_length=1)]
    object: Literal["chat.completion"]
    created: Annotated[int, Field(strict=True, ge=0)]
    model: Annotated[str, Field(strict=True, min_length=1)]
    choices: Annotated[list[Choice], Field(min_length=1, max_length=1)]
    usage: Usage | None


class ApiError(BaseModel):
    message: str
    type: Literal["invalid_request_error", "rate_limit_error", "api_error"]
    code: str
    param: None = None


class ErrorResponse(BaseModel):
    error: ApiError
