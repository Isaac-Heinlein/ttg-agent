"""模型适配层测试：注入假客户端与假异步流，不发起真实网络请求，也不读取真实 .env。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)
from openai.types.chat import ChatCompletionChunk

from agent import config as config_module
from agent import model as model_module
from agent.config import Config
from agent.model import ModelAdapter, ModelError, StreamItem, ToolCall

_DEFAULT_API_KEY = "sk-test-secret-key"


@pytest.fixture(autouse=True)
def _block_real_config_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    """禁止测试读取真实 .env：任何意外调用 load_config 都直接失败。"""

    def _forbidden(*args: Any, **kwargs: Any) -> NoReturn:
        """拦截 load_config 调用并让测试失败。"""
        raise AssertionError("模型适配层测试不应读取真实 .env")

    monkeypatch.setattr(config_module, "load_config", _forbidden)


def _make_config(
    *,
    model: str = "deepseek-flash",
    base_url: str = "https://api.example.test",
    api_key: str = _DEFAULT_API_KEY,
    thinking: str = "high",
) -> Config:
    """构造测试用显式配置，不读取 .env 或环境变量。"""
    return Config(
        model=model,
        base_url=base_url,
        api_key=api_key,
        thinking=thinking,
    )


def _chunk(
    *,
    content: str | None = None,
    reasoning: str | None = None,
    reasoning_content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
) -> ChatCompletionChunk:
    """用真实 SDK 类型构造一个流式 chunk，便于验证解析行为。"""
    delta: dict[str, Any] = {}
    if content is not None:
        delta["content"] = content
    if reasoning_content is not None:
        delta["reasoning_content"] = reasoning_content
    if reasoning is not None:
        delta["reasoning"] = reasoning
    if tool_calls is not None:
        delta["tool_calls"] = tool_calls
    payload: dict[str, Any] = {
        "id": "chatcmpl-test",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        "created": 1_700_000_000,
        "model": "deepseek-flash",
        "object": "chat.completion.chunk",
    }
    return ChatCompletionChunk.model_validate(payload)


def _usage_chunk(
    prompt_tokens: int = 20,
    completion_tokens: int = 8,
) -> ChatCompletionChunk:
    """构造只带 usage 的收尾 chunk（choices 为空）。"""
    payload: dict[str, Any] = {
        "id": "chatcmpl-test",
        "choices": [],
        "created": 1_700_000_000,
        "model": "deepseek-flash",
        "object": "chat.completion.chunk",
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
    return ChatCompletionChunk.model_validate(payload)


def _tool_delta(
    index: int,
    *,
    call_id: str | None = None,
    name: str | None = None,
    arguments: str | None = None,
) -> dict[str, Any]:
    """构造一个 tool_calls 增量项；只带非空字段以模拟分片到达。"""
    item: dict[str, Any] = {"index": index}
    if call_id is not None:
        item["id"] = call_id
        item["type"] = "function"
    function: dict[str, Any] = {}
    if name is not None:
        function["name"] = name
    if arguments is not None:
        function["arguments"] = arguments
    item["function"] = function
    return item


class _FakeStream:
    """假异步流：依次产出 chunk，并可在产出指定数量后抛出异常。"""

    def __init__(
        self,
        chunks: list[ChatCompletionChunk],
        *,
        error: Exception | None = None,
        error_after: int | None = None,
    ) -> None:
        """保存 chunk 列表与可选的流中途异常。"""
        self._chunks = chunks
        self._error = error
        self._error_after = len(chunks) if error_after is None else error_after

    def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        """返回一个新的异步迭代器，使同一条流可被重复消费。"""
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[ChatCompletionChunk]:
        """逐个产出 chunk，随后在需要时抛出预置异常。"""
        for index, chunk in enumerate(self._chunks):
            if index >= self._error_after:
                break
            yield chunk
        if self._error is not None:
            raise self._error


class _FakeCompletions:
    """假的 chat.completions 资源：记录请求参数，返回预置流或抛出异常。"""

    def __init__(
        self,
        stream: _FakeStream | None = None,
        *,
        create_error: Exception | None = None,
    ) -> None:
        """保存假流与创建阶段可选的异常。"""
        self.calls: list[dict[str, Any]] = []
        self._stream = stream
        self._create_error = create_error

    async def create(self, **kwargs: Any) -> _FakeStream:
        """记录请求参数并返回假流；配置了创建异常时抛出该异常。"""
        self.calls.append(kwargs)
        if self._create_error is not None:
            raise self._create_error
        if self._stream is None:
            raise AssertionError("假客户端未配置流")
        return self._stream


class _FakeClient:
    """假的 AsyncOpenAI 客户端：只暴露 chat.completions，不访问网络。"""

    def __init__(
        self,
        stream: _FakeStream | None = None,
        *,
        create_error: Exception | None = None,
    ) -> None:
        """组装假 chat 资源，供适配器像真实客户端一样调用。"""
        self.completions = _FakeCompletions(stream, create_error=create_error)
        self.chat = SimpleNamespace(completions=self.completions)


def _make_adapter(
    client: _FakeClient,
    *,
    api_key: str = _DEFAULT_API_KEY,
    thinking: str = "high",
) -> ModelAdapter:
    """注入假客户端构造适配器，不创建真实 OpenAI 客户端。"""
    config = _make_config(api_key=api_key, thinking=thinking)
    return ModelAdapter(config, client=cast(AsyncOpenAI, client))


def _make_status_error(
    error_cls: type[APIStatusError],
    status_code: int,
    message: str,
) -> APIStatusError:
    """构造真实的 SDK 状态异常；请求与响应用最小假对象代替，不访问网络。"""
    request = SimpleNamespace(headers={})
    response = SimpleNamespace(
        status_code=status_code,
        request=request,
        headers={},
        history=[],
        next_request=None,
    )
    return error_cls(message, response=cast("Any", response), body=None)


def _make_connection_error(message: str = "Connection error.") -> APIConnectionError:
    """构造真实的 SDK 连接异常，不访问网络。"""
    request = cast("Any", SimpleNamespace(headers={}))
    return APIConnectionError(message=message, request=request)


def _make_timeout_error() -> APITimeoutError:
    """构造真实的 SDK 超时异常，不访问网络。"""
    request = cast("Any", SimpleNamespace(headers={}))
    return APITimeoutError(request=request)


def _make_raw_api_error(message: str) -> APIError:
    """构造不带 HTTP 状态码的通用 APIError，不访问网络。"""
    request = cast("Any", SimpleNamespace(headers={}))
    return APIError(message, request, body=None)


async def _collect(adapter: ModelAdapter) -> list[StreamItem]:
    """消费完整流并返回全部 StreamItem。"""
    messages: list[dict[str, Any]] = [{"role": "user", "content": "你好"}]
    return [item async for item in adapter.stream(messages, [])]


async def _stream_error(adapter: ModelAdapter) -> ModelError:
    """消费流并返回抛出的 ModelError；若未抛出则测试失败。"""
    with pytest.raises(ModelError) as exc_info:
        messages: list[dict[str, Any]] = [{"role": "user", "content": "你好"}]
        async for _ in adapter.stream(messages, []):
            pass
    return exc_info.value


# ---------------------------------------------------------------- 请求参数


async def test_stream_request_parameters_with_tools() -> None:
    """带工具请求应传全部约定字段，并原样透传历史里的 reasoning_content。"""
    client = _FakeClient(
        _FakeStream([_chunk(content="好的", finish_reason="stop"), _usage_chunk(10, 5)])
    )
    adapter = _make_adapter(client)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "系统提示"},
        {"role": "user", "content": "上一问"},
        {
            "role": "assistant",
            "content": "上一答",
            "reasoning_content": "上一轮的推理内容",
            "tool_calls": [ToolCall("call_prev", "now", "{}").as_message()],
        },
        {"role": "tool", "tool_call_id": "call_prev", "content": "{}"},
        {"role": "user", "content": "现在几点"},
    ]
    original = deepcopy(messages)
    tool_schemas: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "now",
                "description": "获取当前时间",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    items = [item async for item in adapter.stream(messages, tool_schemas)]

    assert len(client.completions.calls) == 1
    kwargs = client.completions.calls[0]
    assert kwargs["model"] == "deepseek-flash"
    assert kwargs["messages"] is messages
    assert kwargs["messages"] == original
    assert kwargs["messages"][2]["reasoning_content"] == "上一轮的推理内容"
    assert kwargs["stream"] is True
    assert kwargs["stream_options"] == {"include_usage": True}
    assert kwargs["reasoning_effort"] == "high"
    assert kwargs["tools"] is tool_schemas
    assert messages == original
    assert [item.kind for item in items] == ["text", "end"]


async def test_stream_request_omits_tools_when_schemas_empty() -> None:
    """工具列表为空时不传 tools 字段，历史里的 reasoning_content 仍原样透传。"""
    client = _FakeClient(
        _FakeStream([_chunk(content="直接回答", finish_reason="stop")])
    )
    adapter = _make_adapter(client)
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "上一问"},
        {"role": "assistant", "content": "上一答", "reasoning_content": "上一轮推理"},
        {"role": "user", "content": "你好"},
    ]

    items = [item async for item in adapter.stream(messages, [])]

    kwargs = client.completions.calls[0]
    assert "tools" not in kwargs
    assert kwargs["messages"] is messages
    assert kwargs["messages"] == messages
    assert kwargs["messages"][1]["reasoning_content"] == "上一轮推理"
    assert kwargs["reasoning_effort"] == "high"
    assert [item.kind for item in items] == ["text", "end"]


# ---------------------------------------------------------------- 流式解析


async def test_stream_parses_text_reasoning_tool_calls_usage_and_finish() -> None:
    """解析正文、两种推理字段、工具调用分片、usage 与 finish_reason，流末唯一 end。"""
    chunks = [
        _chunk(reasoning_content="先想"),
        _chunk(reasoning_content="一想"),
        _chunk(reasoning="再检查"),
        _chunk(content="结果是"),
        _chunk(content=" 56088"),
        _chunk(tool_calls=[_tool_delta(1, call_id="call_b", name="now", arguments="")]),
        _chunk(
            tool_calls=[
                _tool_delta(
                    0,
                    call_id="call_a",
                    name="calculator",
                    arguments='{"expression":',
                )
            ]
        ),
        _chunk(tool_calls=[_tool_delta(0, arguments=' "123*456"}')]),
        _chunk(tool_calls=[_tool_delta(1, arguments="{}")]),
        _chunk(finish_reason="tool_calls"),
        _usage_chunk(20, 8),
    ]
    client = _FakeClient(_FakeStream(chunks))
    adapter = _make_adapter(client)

    items = [
        item
        async for item in adapter.stream([{"role": "user", "content": "算一下"}], [])
    ]

    assert items[:-1] == [
        StreamItem(kind="reasoning", text="先想"),
        StreamItem(kind="reasoning", text="一想"),
        StreamItem(kind="reasoning", text="再检查"),
        StreamItem(kind="text", text="结果是"),
        StreamItem(kind="text", text=" 56088"),
    ]
    assert [item.kind for item in items].count("end") == 1
    end = items[-1]
    assert end.kind == "end"
    assert end.text == ""
    assert end.tool_calls == [
        ToolCall(id="call_a", name="calculator", arguments='{"expression": "123*456"}'),
        ToolCall(id="call_b", name="now", arguments="{}"),
    ]
    assert end.usage == {
        "prompt_tokens": 20,
        "completion_tokens": 8,
        "total_tokens": 28,
    }
    assert end.finish_reason == "tool_calls"


async def test_stream_empty_response_yields_only_end() -> None:
    """空流仍产出唯一 end，tool_calls 为空且 usage 与 finish_reason 为 None。"""
    client = _FakeClient(_FakeStream([]))
    adapter = _make_adapter(client)

    items = await _collect(adapter)

    assert items == [
        StreamItem(kind="end", tool_calls=[], usage=None, finish_reason=None)
    ]


async def test_stream_keeps_last_non_empty_finish_reason() -> None:
    """finish_reason 记录最后一个非空值，只带 usage 的块不覆盖它。"""
    chunks = [
        _chunk(content="部分", finish_reason="stop"),
        _chunk(content="更多", finish_reason="length"),
        _usage_chunk(7, 3),
    ]
    client = _FakeClient(_FakeStream(chunks))
    adapter = _make_adapter(client)

    items = await _collect(adapter)

    assert [item.kind for item in items] == ["text", "text", "end"]
    end = items[-1]
    assert end.finish_reason == "length"
    assert end.usage == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}


# ---------------------------------------------------------------- ToolCall


def test_tool_call_as_message() -> None:
    """ToolCall.as_message 返回 Chat Completions 助手消息中的 tool_calls 项。"""
    call = ToolCall(id="call_1", name="calculator", arguments='{"expression": "1+1"}')

    assert call.as_message() == {
        "id": "call_1",
        "type": "function",
        "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'},
    }


def test_tool_call_arguments_event_returns_dict_for_json_object() -> None:
    """参数是 JSON 对象时，arguments_event 返回解析后的 dict。"""
    call = ToolCall(
        id="call_1",
        name="calculator",
        arguments='{"expression": "123*456", "note": "中文"}',
    )

    assert call.arguments_event() == {"expression": "123*456", "note": "中文"}


def test_tool_call_arguments_event_returns_raw_for_non_object_json() -> None:
    """参数是 JSON 数组、数字、字符串、null 或布尔值时，返回原始字符串。"""
    for raw in ("[1, 2]", "123", '"text"', "null", "true"):
        call = ToolCall(id="call_1", name="demo", arguments=raw)
        assert call.arguments_event() == raw


def test_tool_call_arguments_event_returns_raw_for_invalid_json() -> None:
    """参数不是合法 JSON 时，返回原始字符串。"""
    raw = '{"expression": '
    call = ToolCall(id="call_1", name="calculator", arguments=raw)

    assert call.arguments_event() == raw


def test_tool_call_arguments_event_returns_empty_string_for_empty_arguments() -> None:
    """空参数串按非法 JSON 处理，返回空字符串。"""
    call = ToolCall(id="call_1", name="now", arguments="")

    assert call.arguments_event() == ""


# ---------------------------------------------------------------- 错误映射


def test_model_error_attributes_and_code_validation() -> None:
    """ModelError 保存错误码与信息，并拒绝 model_error/config_error 之外的错误码。"""
    error = ModelError("config_error", "缺少配置")
    assert error.code == "config_error"
    assert error.message == "缺少配置"
    assert str(error) == "缺少配置"

    with pytest.raises(ValueError, match="非法错误码"):
        ModelError("internal_error", "循环兜底的错误码不应由模型层抛出")


async def test_authentication_error_maps_to_config_error_and_redacts_key() -> None:
    """401 认证失败映射为 config_error，错误文本里的 API Key 替换为 ***。"""
    api_key = _DEFAULT_API_KEY
    raw_message = f"Incorrect API key provided: {api_key}. Please check your key."
    error = _make_status_error(AuthenticationError, 401, raw_message)
    adapter = _make_adapter(_FakeClient(create_error=error), api_key=api_key)

    mapped = await _stream_error(adapter)

    assert mapped.code == "config_error"
    assert api_key not in mapped.message
    assert api_key not in str(mapped)
    assert "***" in mapped.message
    assert "认证失败" in mapped.message
    assert "401" in mapped.message


async def test_permission_denied_error_maps_to_config_error() -> None:
    """403 权限不足映射为 config_error。"""
    error = _make_status_error(
        PermissionDeniedError, 403, "Permission denied for this key"
    )
    adapter = _make_adapter(_FakeClient(create_error=error))

    mapped = await _stream_error(adapter)

    assert mapped.code == "config_error"
    assert "403" in mapped.message


async def test_bad_request_error_maps_to_model_error_and_redacts_key() -> None:
    """400 请求错误映射为 model_error，且不泄露消息中出现的 API Key。"""
    api_key = _DEFAULT_API_KEY
    error = _make_status_error(
        BadRequestError,
        400,
        f"reasoning_content missing (key={api_key})",
    )
    adapter = _make_adapter(_FakeClient(create_error=error), api_key=api_key)

    mapped = await _stream_error(adapter)

    assert mapped.code == "model_error"
    assert api_key not in mapped.message
    assert "***" in mapped.message
    assert "400" in mapped.message


async def test_connection_error_maps_to_model_error() -> None:
    """连接错误映射为 model_error。"""
    adapter = _make_adapter(_FakeClient(create_error=_make_connection_error()))

    mapped = await _stream_error(adapter)

    assert mapped.code == "model_error"
    assert "连接失败" in mapped.message


async def test_timeout_error_maps_to_model_error() -> None:
    """请求超时映射为 model_error。"""
    adapter = _make_adapter(_FakeClient(create_error=_make_timeout_error()))

    mapped = await _stream_error(adapter)

    assert mapped.code == "model_error"
    assert "超时" in mapped.message


async def test_other_api_errors_map_to_model_error() -> None:
    """429、500 与通用 APIError 都映射为 model_error。"""
    cases: list[tuple[APIError, str]] = [
        (_make_status_error(RateLimitError, 429, "rate limited"), "429"),
        (_make_status_error(InternalServerError, 500, "server error"), "500"),
        (_make_raw_api_error("transport failed"), "transport failed"),
    ]
    for error, expected_text in cases:
        adapter = _make_adapter(_FakeClient(create_error=error))
        mapped = await _stream_error(adapter)
        assert mapped.code == "model_error"
        assert expected_text in mapped.message


async def test_unknown_exception_propagates() -> None:
    """非 APIError 的未预期异常向上抛出，由循环兜底为 internal_error。"""
    create_failure = _FakeClient(create_error=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        await _collect(_make_adapter(create_failure))

    stream_failure = _FakeClient(
        _FakeStream([_chunk(content="半截")], error=ValueError("bad chunk"))
    )
    with pytest.raises(ValueError, match="bad chunk"):
        await _collect(_make_adapter(stream_failure))


async def test_stream_error_after_partial_output_maps_without_end() -> None:
    """流中途出错时保留已产出的增量，映射为 ModelError 且不再产出 end。"""
    error = _make_connection_error()
    stream = _FakeStream([_chunk(content="前半段")], error=error, error_after=1)
    adapter = _make_adapter(_FakeClient(stream))

    collected: list[StreamItem] = []
    with pytest.raises(ModelError) as exc_info:
        async for item in adapter.stream([{"role": "user", "content": "你好"}], []):
            collected.append(item)

    assert exc_info.value.code == "model_error"
    assert collected == [StreamItem(kind="text", text="前半段")]


# ---------------------------------------------------------------- 思考档位


async def test_thinking_property_and_set_thinking_updates_request() -> None:
    """Thinking 默认取配置值；set_thinking 后后续请求使用新档位。"""
    client = _FakeClient(_FakeStream([_chunk(content="好", finish_reason="stop")]))
    adapter = _make_adapter(client, thinking="high")
    assert adapter.thinking == "high"

    await _collect(adapter)
    assert client.completions.calls[0]["reasoning_effort"] == "high"

    for level in ("low", "max"):
        adapter.set_thinking(level)
        assert adapter.thinking == level
        await _collect(adapter)

    assert [call["reasoning_effort"] for call in client.completions.calls] == [
        "high",
        "low",
        "max",
    ]


def test_set_thinking_rejects_invalid_level() -> None:
    """非法思考档位抛出 ValueError，且不改变当前档位。"""
    adapter = _make_adapter(_FakeClient(_FakeStream([])))

    for invalid in ("medium", "HIGH", "", "very-high"):
        with pytest.raises(ValueError, match="THINKING"):
            adapter.set_thinking(invalid)

    assert adapter.thinking == "high"


def test_invalid_initial_thinking_raises_value_error() -> None:
    """配置里的非法思考档位在构造时被拒绝。"""
    client = _FakeClient(_FakeStream([]))
    config = _make_config(thinking="medium")

    with pytest.raises(ValueError, match="THINKING"):
        ModelAdapter(config, client=cast(AsyncOpenAI, client))


# ---------------------------------------------------------------- 配置与客户端


def test_missing_api_key_raises_config_error_without_creating_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """缺少 API_KEY 时构造即抛 config_error，不创建客户端、不发起网络。"""
    created: list[dict[str, Any]] = []

    def _fail_factory(**kwargs: Any) -> AsyncOpenAI:
        """若被调用则记录参数并让测试失败。"""
        created.append(kwargs)
        raise AssertionError("缺少 API_KEY 时不应创建 AsyncOpenAI 客户端")

    monkeypatch.setattr(model_module, "AsyncOpenAI", _fail_factory)
    config = _make_config(api_key="")

    with pytest.raises(ModelError) as exc_info:
        ModelAdapter(config)

    error = exc_info.value
    assert error.code == "config_error"
    assert "API_KEY" in error.message
    assert created == []


def test_missing_model_or_base_url_raises_config_error() -> None:
    """缺少 MODEL、BASE_URL 或 API_KEY 时构造即报 config_error，且不泄露密钥。"""
    api_key = _DEFAULT_API_KEY
    cases: list[tuple[Config, tuple[str, ...]]] = [
        (_make_config(model="", api_key=api_key), ("MODEL",)),
        (_make_config(base_url="", api_key=api_key), ("BASE_URL",)),
        (
            _make_config(model="", base_url="", api_key=""),
            ("MODEL", "BASE_URL", "API_KEY"),
        ),
    ]
    for config, expected_names in cases:
        with pytest.raises(ModelError) as exc_info:
            ModelAdapter(config)
        error = exc_info.value
        assert error.code == "config_error"
        assert api_key not in error.message
        for name in expected_names:
            assert name in error.message


async def test_lazy_client_creation_uses_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未注入客户端时，首次请求才创建 AsyncOpenAI，并传入超时与重试配置。"""
    created: list[dict[str, Any]] = []
    fake_client = _FakeClient(
        _FakeStream([_chunk(content="你好", finish_reason="stop")])
    )

    def _factory(**kwargs: Any) -> _FakeClient:
        """记录创建参数并返回假客户端。"""
        created.append(kwargs)
        return fake_client

    monkeypatch.setattr(model_module, "AsyncOpenAI", _factory)
    adapter = ModelAdapter(_make_config(thinking="low"))
    assert created == []

    items = await _collect(adapter)
    async for _ in adapter.stream([{"role": "user", "content": "再来一次"}], []):
        pass

    assert len(created) == 1
    assert created[0] == {
        "base_url": "https://api.example.test",
        "api_key": _DEFAULT_API_KEY,
        "timeout": 60.0,
        "max_retries": 2,
    }
    assert fake_client.completions.calls[0]["reasoning_effort"] == "low"
    assert fake_client.completions.calls[1]["reasoning_effort"] == "low"
    assert [item.kind for item in items] == ["text", "end"]
