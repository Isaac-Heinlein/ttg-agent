"""模型适配层：通过 OpenAI 兼容的 Chat Completions 流式接口与模型交互。

本模块负责构造请求、解析流式响应（正文、推理、工具调用、usage 与
finish_reason），并把 SDK 异常映射为循环可识别的 ModelError。
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, cast

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AsyncStream,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
)
from openai.types.chat import (
    ChatCompletionChunk,
    ChatCompletionMessageParam,
)
from openai.types.chat.chat_completion_chunk import ChoiceDelta, ChoiceDeltaToolCall
from openai.types.completion_usage import CompletionUsage

from agent.config import THINKING_LEVELS, Config

__all__ = [
    "MODEL_MAX_RETRIES",
    "MODEL_TIMEOUT",
    "ModelAdapter",
    "ModelError",
    "StreamItem",
    "ToolCall",
]

# 单次模型请求的超时时间（秒）与 SDK 自动重试次数（超时、连接错误、429、5xx）。
MODEL_TIMEOUT: float = 60.0
MODEL_MAX_RETRIES = 2

_ERROR_CODES: tuple[str, ...] = ("model_error", "config_error")


class ModelError(Exception):
    """模型适配层的可预期错误；code 只能是 model_error 或 config_error。"""

    code: str
    message: str

    def __init__(self, code: str, message: str) -> None:
        """保存错误码与错误信息；非法错误码立即抛出 ValueError。"""
        if code not in _ERROR_CODES:
            raise ValueError(f"非法错误码：{code!r}（可选：model_error/config_error）")
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ToolCall:
    """一次工具调用：调用编号、工具名与模型给出的 JSON 参数字符串。"""

    id: str
    name: str
    arguments: str

    def as_message(self) -> dict[str, Any]:
        """转换为助手消息中的 tool_calls 项，用于回填历史。"""
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }

    def arguments_event(self) -> object:
        """把参数转为事件字段：JSON 对象返回 dict，否则返回原始字符串。"""
        try:
            parsed = json.loads(self.arguments)
        except (json.JSONDecodeError, TypeError):
            return self.arguments
        if isinstance(parsed, dict):
            return parsed
        return self.arguments


@dataclass
class StreamItem:
    """模型流中的一项：正文增量、推理增量或流末汇总。"""

    kind: str
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] | None = None
    finish_reason: str | None = None


@dataclass
class _ToolCallParts:
    """按 index 累积一个流式工具调用的 id、名称与参数片段。"""

    ids: list[str] = field(default_factory=list)
    names: list[str] = field(default_factory=list)
    arguments: list[str] = field(default_factory=list)

    def add(self, part: ChoiceDeltaToolCall) -> None:
        """累加一个工具调用增量片段。"""
        if part.id:
            self.ids.append(part.id)
        function = part.function
        if function is None:
            return
        if function.name:
            self.names.append(function.name)
        if function.arguments:
            self.arguments.append(function.arguments)

    def build(self) -> ToolCall:
        """合并全部片段，得到完整的工具调用。"""
        return ToolCall(
            id="".join(self.ids),
            name="".join(self.names),
            arguments="".join(self.arguments),
        )


def _extract_reasoning(delta: ChoiceDelta) -> str | None:
    """提取推理增量：优先 reasoning_content，再回退 model_extra 中的字段。"""
    direct = getattr(delta, "reasoning_content", None)
    if isinstance(direct, str) and direct:
        return direct
    extra = delta.model_extra
    if extra:
        for key in ("reasoning_content", "reasoning"):
            value = extra.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def _extract_usage(usage: CompletionUsage) -> dict[str, int]:
    """把 SDK 的 usage 对象转换为整数字典。"""
    return {
        "prompt_tokens": int(usage.prompt_tokens or 0),
        "completion_tokens": int(usage.completion_tokens or 0),
        "total_tokens": int(usage.total_tokens or 0),
    }


def _missing_settings(config: Config) -> list[str]:
    """返回缺失的必需配置项名称，顺序为 MODEL、BASE_URL、API_KEY。"""
    missing: list[str] = []
    if not config.model.strip():
        missing.append("MODEL")
    if not config.base_url.strip():
        missing.append("BASE_URL")
    if not config.api_key.strip():
        missing.append("API_KEY")
    return missing


def _validate_thinking(level: str) -> str:
    """校验思考档位；非法时抛出 ValueError，合法时返回原档位。"""
    if level not in THINKING_LEVELS:
        allowed = "/".join(THINKING_LEVELS)
        raise ValueError(f"THINKING 取值无效：{level!r}（可选：{allowed}）")
    return level


class ModelAdapter:
    """模型适配器：按配置发起流式/非流式请求，产出 StreamItem 或摘要文本。"""

    def __init__(self, config: Config, *, client: AsyncOpenAI | None = None) -> None:
        """保存配置与可选注入客户端；缺少必需配置或档位非法时立即报错。"""
        self._config = config
        self._client = client
        missing = _missing_settings(config)
        if missing:
            names = "、".join(missing)
            raise ModelError(
                "config_error",
                f"缺少必要配置：{names}；请检查 .env 或环境变量后重试。",
            )
        self._thinking = _validate_thinking(config.thinking)

    @property
    def thinking(self) -> str:
        """当前思考档位：low / high / max。"""
        return self._thinking

    def set_thinking(self, level: str) -> None:
        """切换后续模型请求的思考档位；非法档位抛出 ValueError。"""
        self._thinking = _validate_thinking(level)

    def _ensure_client(self) -> AsyncOpenAI:
        """惰性创建并缓存 AsyncOpenAI 客户端；已注入客户端时直接返回。"""
        if self._client is None:
            self._client = AsyncOpenAI(
                base_url=self._config.base_url,
                api_key=self._config.api_key,
                timeout=MODEL_TIMEOUT,
                max_retries=MODEL_MAX_RETRIES,
            )
        return self._client

    def _sanitize(self, text: str) -> str:
        """把错误文本中出现的 API Key 替换为 ***。"""
        raw_key = self._config.api_key
        sanitized = text
        for secret in (raw_key, raw_key.strip()):
            if secret:
                sanitized = sanitized.replace(secret, "***")
        return sanitized

    def _map_api_error(self, exc: APIError) -> ModelError:
        """把 SDK 的 API 异常映射为 ModelError，并对错误文本做密钥脱敏。"""
        detail = self._sanitize(str(exc).strip()) or "未知错误"
        if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
            return ModelError(
                "config_error",
                f"模型接口认证失败（HTTP {exc.status_code}），"
                f"请检查 API_KEY 与 BASE_URL：{detail}",
            )
        if isinstance(exc, APITimeoutError):
            return ModelError("model_error", f"模型请求超时：{detail}")
        if isinstance(exc, APIConnectionError):
            return ModelError("model_error", f"模型接口连接失败：{detail}")
        if isinstance(exc, BadRequestError):
            return ModelError(
                "model_error",
                f"模型请求被拒绝（HTTP 400），请检查模型名与消息格式：{detail}",
            )
        if isinstance(exc, APIStatusError):
            return ModelError(
                "model_error",
                f"模型接口返回错误（HTTP {exc.status_code}）：{detail}",
            )
        return ModelError("model_error", f"模型请求失败：{detail}")

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> AsyncIterator[StreamItem]:
        """流式请求模型，逐项产出正文/推理增量，并在流末产出唯一的 end 项。"""
        client = self._ensure_client()
        kwargs: dict[str, Any] = {
            "model": self._config.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        # 只有声明支持思考档位的模型（DeepSeek 主模型）才发送顶层
        # reasoning_effort；备用厂商的兼容接口会拒绝该参数，故不发送。
        if self._config.supports_reasoning_effort:
            kwargs["reasoning_effort"] = self._thinking
        if tool_schemas:
            kwargs["tools"] = tool_schemas

        tool_parts: dict[int, _ToolCallParts] = {}
        usage: dict[str, int] | None = None
        finish_reason: str | None = None

        try:
            stream = cast(
                AsyncStream[ChatCompletionChunk],
                await client.chat.completions.create(**kwargs),
            )
            try:
                async for chunk in stream:
                    for choice in chunk.choices:
                        delta = choice.delta
                        if choice.finish_reason:
                            finish_reason = choice.finish_reason
                        text = delta.content
                        if text:
                            yield StreamItem(kind="text", text=text)
                        reasoning = _extract_reasoning(delta)
                        if reasoning:
                            yield StreamItem(kind="reasoning", text=reasoning)
                        for part in delta.tool_calls or []:
                            parts = tool_parts.setdefault(part.index, _ToolCallParts())
                            parts.add(part)
                    if chunk.usage is not None:
                        usage = _extract_usage(chunk.usage)
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    await close()
        except APIError as exc:
            raise self._map_api_error(exc) from exc

        tool_calls = [tool_parts[index].build() for index in sorted(tool_parts)]
        yield StreamItem(
            kind="end",
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason,
        )

    async def complete(self, messages: list[dict[str, Any]]) -> str:
        """非流式请求模型并返回助手文本（P3，供 /compact 生成摘要）。

        只传 model 与 messages，不带 tools、stream、stream_options 与
        reasoning_effort；沿用客户端配置的超时与自动重试。SDK 的 API 异常
        按与 stream 相同的规则映射为 ModelError，并做密钥脱敏。
        """
        client = self._ensure_client()
        try:
            completion = await client.chat.completions.create(
                model=self._config.model,
                messages=cast(list[ChatCompletionMessageParam], messages),
            )
        except APIError as exc:
            raise self._map_api_error(exc) from exc
        if not completion.choices:
            return ""
        content = completion.choices[0].message.content
        return "" if content is None else content
