"""P3 模型摘要接口测试：ModelAdapter.complete 的请求参数、返回值与错误映射。

全部注入假客户端，不发起真实网络请求，也不读取真实 .env。
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, AsyncIterator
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
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from agent import config as config_module
from agent import model as model_module
from agent.config import Config
from agent.model import ModelAdapter, ModelError, StreamItem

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


def _completion_with_choices(contents: list[str | None]) -> ChatCompletion:
    """用真实 SDK 类型构造非流式响应，choices 按传入内容顺序排列。"""
    payload: dict[str, Any] = {
        "id": "chatcmpl-test",
        "choices": [
            {
                "index": index,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": content},
            }
            for index, content in enumerate(contents)
        ],
        "created": 1_700_000_000,
        "model": "deepseek-flash",
        "object": "chat.completion",
    }
    return ChatCompletion.model_validate(payload)


def _completion(content: str | None) -> ChatCompletion:
    """构造只有一个 choice 的非流式响应。"""
    return _completion_with_choices([content])


class _FakeCompletions:
    """假的 chat.completions 资源：记录请求参数并返回预置响应或抛出异常。"""

    def __init__(
        self,
        completion: ChatCompletion | None = None,
        *,
        create_error: Exception | None = None,
    ) -> None:
        """保存假响应与创建阶段可选的异常。"""
        self.calls: list[dict[str, Any]] = []
        self._completion = completion
        self._create_error = create_error

    async def create(self, **kwargs: Any) -> ChatCompletion:
        """记录请求参数并返回假响应；配置了创建异常时抛出该异常。"""
        self.calls.append(kwargs)
        if self._create_error is not None:
            raise self._create_error
        if self._completion is None:
            raise AssertionError("假客户端未配置非流式响应")
        return self._completion


class _FakeClient:
    """假的 AsyncOpenAI 客户端：只暴露 chat.completions，不访问网络。"""

    def __init__(
        self,
        completion: ChatCompletion | None = None,
        *,
        create_error: Exception | None = None,
    ) -> None:
        """组装假 chat 资源，供适配器像真实客户端一样调用。"""
        self.completions = _FakeCompletions(completion, create_error=create_error)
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


async def _complete_error(adapter: ModelAdapter) -> ModelError:
    """调用 complete 并返回抛出的 ModelError；若未抛出则测试失败。"""
    with pytest.raises(ModelError) as exc_info:
        await adapter.complete([{"role": "user", "content": "总结一下"}])
    return exc_info.value


# ---------------------------------------------------------------- 请求与返回


async def test_complete_request_parameters_and_returns_text() -> None:
    """调用 complete 时只传 model 与 messages，原样透传历史并返回助手文本。"""
    client = _FakeClient(_completion("这是摘要"))
    adapter = _make_adapter(client, thinking="max")
    tool_calls = [
        {
            "id": "call_prev",
            "type": "function",
            "function": {"name": "calculator", "arguments": '{"expression": "1+1"}'},
        }
    ]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "第一问"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "旧推理",
            "tool_calls": tool_calls,
        },
        {"role": "tool", "tool_call_id": "call_prev", "content": "2"},
        {"role": "user", "content": "第二问"},
    ]
    original = deepcopy(messages)

    text = await adapter.complete(messages)

    assert text == "这是摘要"
    assert len(client.completions.calls) == 1
    kwargs = client.completions.calls[0]
    assert set(kwargs) == {"model", "messages"}
    for forbidden in ("tools", "stream", "stream_options", "reasoning_effort"):
        assert forbidden not in kwargs
    assert kwargs["model"] == "deepseek-flash"
    assert kwargs["messages"] is messages
    assert kwargs["messages"] == original
    assert messages == original
    assert adapter.thinking == "max"


async def test_complete_returns_first_choice_content() -> None:
    """多个 choice 时返回第一条的 message.content；第一条为 None 时返回空串。"""
    cases: list[tuple[list[str | None], str]] = [
        (["第一条内容", "第二条内容"], "第一条内容"),
        ([None, "第二条内容"], ""),
    ]
    for contents, expected in cases:
        client = _FakeClient(_completion_with_choices(contents))
        adapter = _make_adapter(client)

        assert await adapter.complete([{"role": "user", "content": "总结"}]) == expected


async def test_complete_returns_empty_string_when_content_is_none() -> None:
    """第一条 choice 的 content 为 None 时按空串返回。"""
    adapter = _make_adapter(_FakeClient(_completion(None)))

    assert await adapter.complete([{"role": "user", "content": "总结"}]) == ""


async def test_complete_returns_empty_string_when_choices_empty() -> None:
    """响应没有任何 choice 时返回空串，不抛 IndexError。"""
    adapter = _make_adapter(_FakeClient(_completion_with_choices([])))

    assert await adapter.complete([{"role": "user", "content": "总结"}]) == ""


# ---------------------------------------------------------------- 错误映射


async def test_complete_auth_error_maps_to_config_error_and_redacts_key() -> None:
    """401 认证失败映射为 config_error，错误文本里的 API Key 替换为 ***。"""
    api_key = _DEFAULT_API_KEY
    raw_message = f"Incorrect API key provided: {api_key}. Please check your key."
    error = _make_status_error(AuthenticationError, 401, raw_message)
    client = _FakeClient(create_error=error)
    adapter = _make_adapter(client, api_key=api_key)

    mapped = await _complete_error(adapter)

    assert mapped.code == "config_error"
    assert api_key not in mapped.message
    assert api_key not in str(mapped)
    assert "***" in mapped.message
    assert "认证失败" in mapped.message
    assert "401" in mapped.message
    assert len(client.completions.calls) == 1


async def test_complete_permission_denied_error_maps_to_config_error() -> None:
    """403 权限不足映射为 config_error。"""
    error = _make_status_error(
        PermissionDeniedError, 403, "Permission denied for this key"
    )
    adapter = _make_adapter(_FakeClient(create_error=error))

    mapped = await _complete_error(adapter)

    assert mapped.code == "config_error"
    assert "403" in mapped.message


async def test_complete_bad_request_maps_to_model_error_and_redacts_key() -> None:
    """400 请求错误映射为 model_error，且不泄露错误文本里出现的 API Key。"""
    api_key = _DEFAULT_API_KEY
    error = _make_status_error(
        BadRequestError,
        400,
        f"messages invalid (key={api_key})",
    )
    adapter = _make_adapter(_FakeClient(create_error=error), api_key=api_key)

    mapped = await _complete_error(adapter)

    assert mapped.code == "model_error"
    assert api_key not in mapped.message
    assert api_key not in str(mapped)
    assert "***" in mapped.message
    assert "400" in mapped.message


async def test_complete_connection_error_maps_to_model_error() -> None:
    """连接错误映射为 model_error。"""
    adapter = _make_adapter(_FakeClient(create_error=_make_connection_error()))

    mapped = await _complete_error(adapter)

    assert mapped.code == "model_error"
    assert "连接失败" in mapped.message


async def test_complete_timeout_error_maps_to_model_error() -> None:
    """请求超时映射为 model_error。"""
    adapter = _make_adapter(_FakeClient(create_error=_make_timeout_error()))

    mapped = await _complete_error(adapter)

    assert mapped.code == "model_error"
    assert "超时" in mapped.message


async def test_complete_other_api_errors_map_to_model_error() -> None:
    """429、500 与通用 APIError 都映射为 model_error。"""
    cases: list[tuple[APIError, str]] = [
        (_make_status_error(RateLimitError, 429, "rate limited"), "429"),
        (_make_status_error(InternalServerError, 500, "server error"), "500"),
        (_make_raw_api_error("transport failed"), "transport failed"),
    ]
    for error, expected_text in cases:
        adapter = _make_adapter(_FakeClient(create_error=error))

        mapped = await _complete_error(adapter)

        assert mapped.code == "model_error"
        assert expected_text in mapped.message


async def test_complete_unknown_exception_propagates() -> None:
    """非 APIError 的未预期异常向上抛出，不额外包装成 ModelError。"""
    adapter = _make_adapter(_FakeClient(create_error=RuntimeError("boom")))

    with pytest.raises(RuntimeError, match="boom"):
        await adapter.complete([{"role": "user", "content": "总结"}])


# ---------------------------------------------------------------- 客户端


async def test_complete_lazily_creates_and_reuses_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未注入客户端时首次 complete 才创建 AsyncOpenAI，之后复用同一客户端。"""
    created: list[dict[str, Any]] = []
    fake_client = _FakeClient(_completion("摘要文本"))

    def _factory(**kwargs: Any) -> _FakeClient:
        """记录创建参数并返回假客户端。"""
        created.append(kwargs)
        return fake_client

    monkeypatch.setattr(model_module, "AsyncOpenAI", _factory)
    adapter = ModelAdapter(_make_config(thinking="low"))
    assert created == []

    first = await adapter.complete([{"role": "user", "content": "第一段"}])
    second = await adapter.complete([{"role": "user", "content": "第二段"}])

    assert first == second == "摘要文本"
    assert len(created) == 1
    assert created[0] == {
        "base_url": "https://api.example.test",
        "api_key": _DEFAULT_API_KEY,
        "timeout": 60.0,
        "max_retries": 2,
    }
    assert len(fake_client.completions.calls) == 2
    for call in fake_client.completions.calls:
        assert set(call) == {"model", "messages"}
    assert fake_client.completions.calls[0]["messages"] == [
        {"role": "user", "content": "第一段"}
    ]
    assert fake_client.completions.calls[1]["messages"] == [
        {"role": "user", "content": "第二段"}
    ]


def _chunk(content: str) -> ChatCompletionChunk:
    """构造一条只带正文的流式 chunk，用于验证底层流会被显式关闭。"""
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-test",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": content},
                    "finish_reason": None,
                }
            ],
            "created": 1_700_000_000,
            "model": "deepseek-flash",
            "object": "chat.completion.chunk",
        }
    )


class _ClosingStream:
    """可记录是否被关闭的假流；迭代一次后由调用方提前 aclose 适配器生成器。"""

    def __init__(self, chunks: list[ChatCompletionChunk]) -> None:
        """保存 chunk 并初始化关闭标记。"""
        self._chunks = chunks
        self.closed = False

    def __aiter__(self) -> AsyncIterator[ChatCompletionChunk]:
        """返回逐个产出 chunk 的异步迭代器。"""
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[ChatCompletionChunk]:
        """依次产出预置 chunk。"""
        for chunk in self._chunks:
            yield chunk

    async def close(self) -> None:
        """记录底层流已关闭。"""
        self.closed = True


class _StreamingCompletions:
    """假的流式 completions 资源：返回预置的假流。"""

    def __init__(self, stream: _ClosingStream) -> None:
        """保存要返回的假流。"""
        self._stream = stream
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> _ClosingStream:
        """记录请求参数并返回假流。"""
        self.calls.append(kwargs)
        return self._stream


class _StreamingClient:
    """只暴露流式 chat.completions 的假客户端。"""

    def __init__(self, stream: _ClosingStream) -> None:
        """组装假 chat 资源。"""
        self.completions = _StreamingCompletions(stream)
        self.chat = SimpleNamespace(completions=self.completions)


async def test_stream_closes_sdk_stream_when_consumer_stops_early() -> None:
    """循环提前 aclose 模型流时，底层 SDK 流必须被显式关闭。"""
    fake_stream = _ClosingStream([_chunk("第一段"), _chunk("第二段")])
    client = _StreamingClient(fake_stream)
    adapter = ModelAdapter(
        _make_config(),
        client=cast(AsyncOpenAI, client),
    )

    stream = cast(
        AsyncGenerator[StreamItem],
        adapter.stream([{"role": "user", "content": "你好"}], []),
    )
    first = await anext(stream)
    assert first.kind == "text"
    assert first.text == "第一段"
    assert fake_stream.closed is False

    await stream.aclose()

    assert fake_stream.closed is True
