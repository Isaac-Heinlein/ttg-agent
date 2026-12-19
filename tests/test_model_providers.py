"""模型适配层的多厂商行为测试：不发送 reasoning_effort、沿用条目的地址与密钥。"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import pytest
from openai import AsyncOpenAI
from test_model import (
    _DEFAULT_API_KEY,
    _chunk,
    _FakeClient,
    _FakeStream,
    _make_config,
    _usage_chunk,
)

from agent import model as model_module
from agent.config import Config, ModelEntry
from agent.model import ModelAdapter, StreamItem


def _entry_config(supports: bool) -> Config:
    """构造使用备用厂商地址与密钥的配置，并按参数声明是否支持思考档位。"""
    return Config(
        model="qwen-plus",
        base_url="https://dashscope.example.test/v1",
        api_key="qwen-secret-key",
        thinking="max",
        supports_reasoning_effort=supports,
    )


async def test_unsupported_provider_omits_reasoning_effort() -> None:
    """supports_reasoning_effort=False 的模型不带 reasoning_effort，其余字段不变。"""
    client = _FakeClient(
        _FakeStream(
            [_chunk(content="你好"), _usage_chunk(3, 2), _chunk(finish_reason="stop")]
        )
    )
    adapter = ModelAdapter(_entry_config(False), client=cast(AsyncOpenAI, client))
    assert adapter.thinking == "max"

    items = [
        item async for item in adapter.stream([{"role": "user", "content": "你好"}], [])
    ]

    kwargs = client.completions.calls[0]
    assert "reasoning_effort" not in kwargs
    assert kwargs["model"] == "qwen-plus"
    assert kwargs["stream"] is True
    assert kwargs["stream_options"] == {"include_usage": True}
    assert [item.kind for item in items] == ["text", "end"]
    assert items[-1].usage == {
        "prompt_tokens": 3,
        "completion_tokens": 2,
        "total_tokens": 5,
    }


async def test_unsupported_provider_keeps_omitting_after_set_thinking() -> None:
    """切换思考档位后仍不发送 reasoning_effort（档位只在本地记录）。"""
    client = _FakeClient(
        _FakeStream([_chunk(content="好"), _chunk(finish_reason="stop")])
    )
    adapter = ModelAdapter(_entry_config(False), client=cast(AsyncOpenAI, client))
    adapter.set_thinking("low")
    async for _ in adapter.stream([{"role": "user", "content": "你好"}], []):
        pass
    assert "reasoning_effort" not in client.completions.calls[0]
    assert adapter.thinking == "low"


async def test_supported_provider_still_sends_reasoning_effort() -> None:
    """默认语义不变：supports_reasoning_effort=True 时照常发送 reasoning_effort。"""
    client = _FakeClient(
        _FakeStream([_chunk(content="好"), _chunk(finish_reason="stop")])
    )
    adapter = ModelAdapter(
        _make_config(thinking="low"), client=cast(AsyncOpenAI, client)
    )
    async for _ in adapter.stream([{"role": "user", "content": "你好"}], []):
        pass
    assert client.completions.calls[0]["reasoning_effort"] == "low"


async def test_unsupported_provider_still_parses_nullable_reasoning() -> None:
    """备用厂商返回的 reasoning_content 仍按可空处理：有则产出增量，无则忽略。"""
    chunks = [
        _chunk(reasoning_content="想一想"),
        _chunk(content="答案"),
        _chunk(finish_reason="stop"),
        _usage_chunk(5, 4),
    ]
    client = _FakeClient(_FakeStream(chunks))
    adapter = ModelAdapter(_entry_config(False), client=cast(AsyncOpenAI, client))
    items = [
        item async for item in adapter.stream([{"role": "user", "content": "你好"}], [])
    ]
    assert items[:-1] == [
        StreamItem(kind="reasoning", text="想一想"),
        StreamItem(kind="text", text="答案"),
    ]
    assert items[-1].kind == "end"


async def test_client_uses_entry_base_url_and_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """惰性创建客户端时使用条目的 base_url 与 api_key（无任何厂商特判分支）。"""
    created: list[dict[str, Any]] = []
    fake_client = _FakeClient(
        _FakeStream([_chunk(content="好"), _chunk(finish_reason="stop")])
    )

    def _factory(**kwargs: Any) -> _FakeClient:
        created.append(kwargs)
        return fake_client

    monkeypatch.setattr(model_module, "AsyncOpenAI", _factory)
    adapter = ModelAdapter(_entry_config(False))
    async for _ in adapter.stream([{"role": "user", "content": "你好"}], []):
        pass
    assert created == [
        {
            "base_url": "https://dashscope.example.test/v1",
            "api_key": "qwen-secret-key",
            "timeout": model_module.MODEL_TIMEOUT,
            "max_retries": model_module.MODEL_MAX_RETRIES,
        }
    ]


async def test_complete_never_sends_reasoning_effort() -> None:
    """非流式摘要请求对任何厂商都不带 reasoning_effort。"""
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="摘要"))]
    )
    completions = SimpleNamespace(calls=[])

    async def _create(**kwargs: Any) -> SimpleNamespace:
        completions.calls.append(kwargs)
        return completion

    completions.create = _create
    client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
    adapter = ModelAdapter(_entry_config(False), client=cast(AsyncOpenAI, client))
    text = await adapter.complete([{"role": "user", "content": "总结"}])
    assert text == "摘要"
    assert "reasoning_effort" not in completions.calls[0]
    assert completions.calls[0]["model"] == "qwen-plus"


def test_default_api_key_constant_is_not_used_by_provider_entries() -> None:
    """备用厂商条目的密钥与主模型测试常量不同，保证断言能区分两者。"""
    entry = ModelEntry(
        "kimi", "Kimi", "kimi-x", "https://api.moonshot.cn/v1", "kimi-key"
    )
    assert entry.api_key != _DEFAULT_API_KEY
    assert entry.provider == "default"
