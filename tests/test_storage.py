"""MemoryStore 与 Store 协议的单测（P1，不落盘、不联网）。"""

from __future__ import annotations

from typing import Any

from agent.executor import ExecutionResult
from agent.model import ToolCall
from agent.storage import MemoryStore, Store, ToolLogEntry


def test_ensure_conversation_is_idempotent() -> None:
    """ensure_conversation 重复调用不重置已有会话、消息与工具日志。"""
    store = MemoryStore()
    store.ensure_conversation("sess-1", "model-a")
    store.append_message("sess-1", {"role": "user", "content": "你好"})

    store.ensure_conversation("sess-1", "model-a")
    store.ensure_conversation("sess-1", "model-b")

    assert store.conversations == {"sess-1": "model-a"}
    assert store.messages["sess-1"] == [{"role": "user", "content": "你好"}]
    assert store.tool_logs["sess-1"] == []


def test_load_messages_empty_session() -> None:
    """未建会话或已建但无消息的会话，读取结果都是空列表且不污染存储。"""
    store = MemoryStore()
    assert store.load_messages("missing") == []
    assert "missing" not in store.messages

    store.ensure_conversation("empty", "model-a")
    loaded = store.load_messages("empty")
    assert loaded == []
    loaded.append({"role": "user", "content": "外部追加"})
    assert store.messages["empty"] == []
    assert store.load_messages("empty") == []


def test_append_and_load_messages_roundtrip() -> None:
    """消息按追加顺序往返，角色、推理文本与工具调用结构完整保留。"""
    store = MemoryStore()
    store.ensure_conversation("sess-1", "model-a")
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "算 1+1"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "先调用计算器",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression": "1+1"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "2"},
        {"role": "assistant", "content": "结果是 2。"},
    ]
    for message in messages:
        store.append_message("sess-1", message)

    loaded = store.load_messages("sess-1")
    assert loaded == messages
    assert [message["role"] for message in loaded] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert loaded[1]["reasoning_content"] == "先调用计算器"
    assert loaded[1]["tool_calls"] == messages[1]["tool_calls"]


def test_append_and_load_messages_are_deep_copied() -> None:
    """append_message 与 load_messages 都做深拷贝，外部修改不影响存储内容。"""
    store = MemoryStore()
    store.ensure_conversation("sess-1", "model-a")
    original: dict[str, Any] = {
        "role": "assistant",
        "content": "原始回答",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "calculator", "arguments": "{}"},
            }
        ],
    }
    store.append_message("sess-1", original)

    # 追加后调用方继续修改原字典与嵌套结构，存储不受影响。
    original["content"] = "被调用方改写"
    original["tool_calls"][0]["function"]["name"] = "tampered"
    stored = store.messages["sess-1"][0]
    assert stored["content"] == "原始回答"
    assert stored["tool_calls"][0]["function"]["name"] == "calculator"

    # 读取后修改返回值，同样不影响存储。
    loaded = store.load_messages("sess-1")
    loaded[0]["content"] = "被读取方改写"
    loaded[0]["tool_calls"][0]["function"]["name"] = "tampered"
    assert store.messages["sess-1"][0]["content"] == "原始回答"
    assert store.messages["sess-1"][0]["tool_calls"][0]["function"]["name"] == (
        "calculator"
    )
    assert store.load_messages("sess-1")[0]["content"] == "原始回答"


def test_sessions_are_isolated() -> None:
    """不同会话的模型、消息与工具日志互不影响。"""
    store = MemoryStore()
    store.ensure_conversation("sess-a", "model-a")
    store.ensure_conversation("sess-b", "model-b")
    store.append_message("sess-a", {"role": "user", "content": "A"})
    store.append_message("sess-b", {"role": "user", "content": "B"})
    store.append_tool_log(
        "sess-a",
        1,
        ToolCall(id="call-a", name="now", arguments="{}"),
        ExecutionResult(
            ok=True, status="ok", text="2026-12-15T10:00:00+08:00", elapsed_ms=3
        ),
    )

    assert store.conversations == {"sess-a": "model-a", "sess-b": "model-b"}
    assert store.load_messages("sess-a") == [{"role": "user", "content": "A"}]
    assert store.load_messages("sess-b") == [{"role": "user", "content": "B"}]
    assert [entry.call.id for entry in store.tool_logs["sess-a"]] == ["call-a"]
    assert store.tool_logs["sess-b"] == []

    # 修改一个会话的读取结果不影响另一个会话。
    loaded_a = store.load_messages("sess-a")
    loaded_a[0]["content"] = "changed"
    assert store.load_messages("sess-b") == [{"role": "user", "content": "B"}]


def test_append_tool_log_records_entries_in_order() -> None:
    """append_tool_log 按顺序记录会话、轮次、调用与结果，并隔离外部对象。"""
    store = MemoryStore()
    store.ensure_conversation("sess-1", "model-a")
    call = ToolCall(
        id="call_1", name="calculator", arguments='{"expression": "123*456"}'
    )
    result = ExecutionResult(ok=True, status="ok", text="56088", elapsed_ms=12)
    store.append_tool_log("sess-1", 1, call, result)

    failure_call = ToolCall(id="call_2", name="ghost", arguments="{}")
    failure_result = ExecutionResult(
        ok=False, status="error", text="工具不存在：ghost", elapsed_ms=1
    )
    store.append_tool_log("sess-1", 2, failure_call, failure_result)

    entries = store.tool_logs["sess-1"]
    assert [entry.turn for entry in entries] == [1, 2]

    first = entries[0]
    assert isinstance(first, ToolLogEntry)
    assert first.session_id == "sess-1"
    assert first.turn == 1
    assert first.call == call
    assert first.result == result
    # 存储的是调用与结果的副本，而不是外部对象本身。
    assert first.call is not call
    assert first.result is not result

    second = entries[1]
    assert second.session_id == "sess-1"
    assert second.turn == 2
    assert second.call == failure_call
    assert second.result == failure_result
    assert second.result.ok is False
    assert second.result.status == "error"
    assert second.result.text == "工具不存在：ghost"


def test_memory_store_conforms_to_store_protocol() -> None:
    """MemoryStore 满足 Store 协议，可以按 Store 类型使用。"""
    store: Store = MemoryStore()
    store.ensure_conversation("sess-1", "model-a")
    store.append_message("sess-1", {"role": "user", "content": "你好"})
    store.append_tool_log(
        "sess-1",
        1,
        ToolCall(id="call-1", name="now", arguments="{}"),
        ExecutionResult(ok=True, status="ok", text="now", elapsed_ms=1),
    )
    assert store.load_messages("sess-1") == [{"role": "user", "content": "你好"}]
