"""P3 存储扩展测试：MemoryStore 与 SQLiteStore 的 replace_messages。

全部使用内存实现与临时 SQLite，不触真实数据库、不联网、不读 .env。
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

import agent.storage as storage_module
from agent.executor import ExecutionResult
from agent.model import ToolCall
from agent.storage import ConversationRow, MemoryStore, SQLiteStore, Store

T1 = "2026-12-15T10:00:00+08:00"
T2 = "2026-12-15T10:00:01+08:00"
T3 = "2026-12-15T10:00:02+08:00"
T4 = "2026-12-15T10:00:03+08:00"
T5 = "2026-12-15T10:00:04+08:00"
T6 = "2026-12-15T10:00:05+08:00"
T7 = "2026-12-15T10:00:06+08:00"
T8 = "2026-12-15T10:00:07+08:00"
T9 = "2026-12-15T10:00:08+08:00"


def freeze_clock(monkeypatch: pytest.MonkeyPatch, *times: str) -> list[str]:
    """把存储层时钟替换成按顺序返回预设时间的假时钟，返回剩余时间列表。"""
    remaining = list(times)

    def fake_now() -> str:
        if not remaining:
            raise AssertionError("假时钟预设时间已用尽")
        return remaining.pop(0)

    monkeypatch.setattr(storage_module, "_now_iso", fake_now)
    return remaining


def _tool_calls() -> list[dict[str, Any]]:
    """构造带中文参数的助手 tool_calls，验证 JSON 序列化保留中文。"""
    return [
        {
            "id": "call_calc_1",
            "type": "function",
            "function": {
                "name": "file_write",
                "arguments": '{"path": "笔记.txt", "content": "你好"}',
            },
        }
    ]


def _append_tool_log(store: SQLiteStore, session_id: str = "sess-1") -> None:
    """向会话追加一条工具调用日志，供替换后的保留性检查。"""
    call = ToolCall(
        id="call_calc_1", name="calculator", arguments='{"expression": "123*456"}'
    )
    result = ExecutionResult(ok=True, status="ok", text="56088", elapsed_ms=12)
    store.append_tool_log(session_id, 1, call, result)


@pytest.fixture
def db_path(tmp_path: Path) -> Path:
    """临时数据库路径；父目录 data/ 尚不存在，顺带验证自动建目录。"""
    return tmp_path / "data" / "agent.db"


@pytest.fixture
def store(db_path: Path) -> Iterator[SQLiteStore]:
    """打开一个使用临时数据库的 SQLiteStore，测试结束自动关闭。"""
    sqlite_store = SQLiteStore(db_path)
    try:
        yield sqlite_store
    finally:
        sqlite_store.close()


# ---------------------------------------------------------------- SQLiteStore


def test_replace_messages_roundtrip_resequences_and_keeps_metadata(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """整体替换后消息完整往返、seq 从 1 重排，只改 updated_at 且保留工具日志。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4, T5, T6, T7, T8, T9)
    store.ensure_conversation("sess-round", "model-a")
    old_messages: list[dict[str, Any]] = [
        {"role": "user", "content": "旧的第一问"},
        {"role": "assistant", "content": "旧的第一答", "reasoning_content": "旧推理一"},
        {"role": "user", "content": "旧的第二问"},
        {"role": "assistant", "content": "旧的第二答"},
        {"role": "user", "content": "旧的第三问"},
        {"role": "assistant", "content": "旧的第三答"},
    ]
    for message in old_messages:
        store.append_message("sess-round", message)
    _append_tool_log(store, "sess-round")
    logs_before = store.get_tool_logs("sess-round")
    assert len(logs_before) == 1

    tool_calls = _tool_calls()
    new_messages: list[dict[str, Any]] = [
        {"role": "system", "content": "历史摘要：之前聊过更早的话题。"},
        {"role": "user", "content": "最近的问题"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "先写笔记",
            "tool_calls": tool_calls,
        },
        {"role": "tool", "tool_call_id": "call_calc_1", "content": "已写入"},
        {"role": "assistant", "content": "完成。", "reasoning_content": "收尾"},
    ]

    store.replace_messages("sess-round", new_messages)
    assert remaining == []

    loaded = store.load_messages("sess-round")
    assert loaded == new_messages
    assert set(loaded[0]) == {"role", "content"}
    assert set(loaded[2]) == {
        "role",
        "content",
        "reasoning_content",
        "tool_calls",
    }
    assert set(loaded[3]) == {"role", "content", "tool_call_id"}
    assert loaded[2]["tool_calls"] == tool_calls
    assert loaded[2]["reasoning_content"] == "先写笔记"
    assert loaded[3]["tool_call_id"] == "call_calc_1"

    rows = store.get_message_rows("sess-round")
    assert [row.seq for row in rows] == [1, 2, 3, 4, 5]
    assert [row.role for row in rows] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert [row.created_at for row in rows] == [T9] * 5
    assert [row.content for row in rows] == [m["content"] for m in new_messages]
    assert rows[0].reasoning_content is None
    assert rows[0].tool_calls is None
    assert rows[0].tool_call_id is None
    assert rows[2].reasoning_content == "先写笔记"
    assert rows[2].tool_calls == json.dumps(tool_calls, ensure_ascii=False)
    assert rows[2].tool_calls is not None
    assert "笔记.txt" in rows[2].tool_calls
    assert "\\u7b14" not in rows[2].tool_calls
    assert rows[3].tool_call_id == "call_calc_1"
    assert rows[4].reasoning_content == "收尾"

    conversation = store.get_conversation("sess-round")
    assert conversation == ConversationRow(
        id="sess-round",
        title="旧的第一问",
        model="model-a",
        created_at=T1,
        updated_at=T9,
    )
    assert store.get_tool_logs("sess-round") == logs_before
    assert [log.call_id for log in store.get_tool_logs("sess-round")] == ["call_calc_1"]
    assert store.get_tool_logs("sess-round")[0].created_at == T8


def test_replace_messages_twice_and_append_after_replace_continues_seq(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """连续两次替换都整表重写，随后 append_message 在新 seq 之后续接。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4, T5, T6, T7)
    store.ensure_conversation("sess-seq", "model-a")
    store.append_message("sess-seq", {"role": "user", "content": "原始问题"})
    store.append_message("sess-seq", {"role": "assistant", "content": "原始回答"})

    first_replacement: list[dict[str, Any]] = [
        {"role": "system", "content": "第一次摘要"},
        {"role": "user", "content": "第一版问题"},
        {"role": "assistant", "content": "第一版回答"},
    ]
    store.replace_messages("sess-seq", first_replacement)
    assert store.load_messages("sess-seq") == first_replacement
    assert [row.seq for row in store.get_message_rows("sess-seq")] == [1, 2, 3]
    first_conversation = store.get_conversation("sess-seq")
    assert first_conversation is not None
    assert first_conversation.updated_at == T4

    second_replacement: list[dict[str, Any]] = [
        {"role": "user", "content": "第二版问题"},
        {"role": "assistant", "content": "第二版回答"},
    ]
    store.replace_messages("sess-seq", second_replacement)
    assert store.load_messages("sess-seq") == second_replacement
    assert [row.seq for row in store.get_message_rows("sess-seq")] == [1, 2]

    store.append_message("sess-seq", {"role": "user", "content": "继续追问"})
    store.append_message("sess-seq", {"role": "assistant", "content": "继续回答"})
    assert remaining == []

    loaded = store.load_messages("sess-seq")
    assert loaded == [
        *second_replacement,
        {"role": "user", "content": "继续追问"},
        {"role": "assistant", "content": "继续回答"},
    ]
    rows = store.get_message_rows("sess-seq")
    assert [row.seq for row in rows] == [1, 2, 3, 4]
    assert [row.created_at for row in rows] == [T5, T5, T6, T7]
    assert [row.content for row in rows] == [
        "第二版问题",
        "第二版回答",
        "继续追问",
        "继续回答",
    ]
    assert store.get_conversation("sess-seq") == ConversationRow(
        id="sess-seq",
        title="原始问题",
        model="model-a",
        created_at=T1,
        updated_at=T7,
    )


def test_replace_messages_with_empty_list_clears_messages_and_keeps_conversation(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """传入空列表时清空消息并刷新 updated_at，会话本身与工具日志保留。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4, T5, T6)
    store.ensure_conversation("sess-empty", "model-a")
    store.append_message("sess-empty", {"role": "user", "content": "第一问"})
    store.append_message("sess-empty", {"role": "assistant", "content": "第一答"})
    _append_tool_log(store, "sess-empty")
    logs_before = store.get_tool_logs("sess-empty")

    store.replace_messages("sess-empty", [])

    assert store.load_messages("sess-empty") == []
    assert store.get_message_rows("sess-empty") == []
    assert store.get_conversation("sess-empty") == ConversationRow(
        id="sess-empty",
        title="第一问",
        model="model-a",
        created_at=T1,
        updated_at=T5,
    )
    assert [row.id for row in store.list_conversations()] == ["sess-empty"]
    assert store.get_tool_logs("sess-empty") == logs_before

    # 清空后重新追加：seq 从 1 开始，标题不被后续消息覆盖。
    store.append_message("sess-empty", {"role": "user", "content": "重新开始"})
    assert remaining == []
    rows = store.get_message_rows("sess-empty")
    assert [row.seq for row in rows] == [1]
    assert [row.content for row in rows] == ["重新开始"]
    assert rows[0].created_at == T6
    assert store.get_conversation("sess-empty") == ConversationRow(
        id="sess-empty",
        title="第一问",
        model="model-a",
        created_at=T1,
        updated_at=T6,
    )


def test_replace_messages_unknown_session_is_noop(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """未知会话替换不创建会话、不写消息、不消费时钟，也不影响其他会话。"""
    remaining = freeze_clock(monkeypatch, T1, T2)
    store.ensure_conversation("sess-real", "model-a")
    store.append_message("sess-real", {"role": "user", "content": "真实问题"})
    assert remaining == []

    store.replace_messages(
        "ghost",
        [
            {"role": "system", "content": "摘要"},
            {"role": "user", "content": "无会话的消息"},
        ],
    )
    store.replace_messages("ghost", [])

    assert store.get_conversation("ghost") is None
    assert store.load_messages("ghost") == []
    assert store.get_message_rows("ghost") == []
    assert store.get_tool_logs("ghost") == []
    assert [row.id for row in store.list_conversations()] == ["sess-real"]
    assert store.get_conversation("sess-real") == ConversationRow(
        id="sess-real",
        title="真实问题",
        model="model-a",
        created_at=T1,
        updated_at=T2,
    )
    assert store.load_messages("sess-real") == [{"role": "user", "content": "真实问题"}]


def test_replace_messages_rolls_back_on_error(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """替换中途出错时整个事务回滚：旧消息、会话时间与工具日志保持原样。"""
    freeze_clock(monkeypatch, T1, T2, T3, T4, T5)
    store.ensure_conversation("sess-rollback", "model-a")
    store.append_message("sess-rollback", {"role": "user", "content": "原始问题"})
    store.append_message("sess-rollback", {"role": "assistant", "content": "原始回答"})
    _append_tool_log(store, "sess-rollback")
    messages_before = store.load_messages("sess-rollback")
    conversation_before = store.get_conversation("sess-rollback")
    logs_before = store.get_tool_logs("sess-rollback")

    bad_messages: list[dict[str, Any]] = [
        {"role": "system", "content": "新摘要"},
        {
            "role": "assistant",
            "content": "新回答",
            "tool_calls": [{"id": "call_bad", "bad": object()}],
        },
    ]
    with pytest.raises(TypeError):
        store.replace_messages("sess-rollback", bad_messages)

    assert store.load_messages("sess-rollback") == messages_before
    rows = store.get_message_rows("sess-rollback")
    assert [row.seq for row in rows] == [1, 2]
    assert [row.content for row in rows] == ["原始问题", "原始回答"]
    assert store.get_conversation("sess-rollback") == conversation_before
    assert store.get_tool_logs("sess-rollback") == logs_before
    assert [row.id for row in store.list_conversations()] == ["sess-rollback"]


def test_replace_messages_persists_across_reopen(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """替换结果落盘：关闭重开后消息、seq 与时间戳保持，继续追加 seq 正确续接。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4, T5)
    replacement: list[dict[str, Any]] = [
        {"role": "system", "content": "历史摘要：旧话题。"},
        {"role": "user", "content": "保留的问题"},
        {"role": "assistant", "content": "保留的回答"},
    ]
    with SQLiteStore(db_path) as store:
        store.ensure_conversation("sess-persist", "model-a")
        store.append_message("sess-persist", {"role": "user", "content": "旧问题"})
        store.append_message("sess-persist", {"role": "assistant", "content": "旧回答"})
        store.replace_messages("sess-persist", replacement)

    with SQLiteStore(db_path) as reopened:
        assert reopened.load_messages("sess-persist") == replacement
        assert [row.seq for row in reopened.get_message_rows("sess-persist")] == [
            1,
            2,
            3,
        ]
        assert reopened.get_conversation("sess-persist") == ConversationRow(
            id="sess-persist",
            title="旧问题",
            model="model-a",
            created_at=T1,
            updated_at=T4,
        )
        reopened.append_message(
            "sess-persist", {"role": "user", "content": "重开后追问"}
        )
        assert remaining == []
        rows = reopened.get_message_rows("sess-persist")
        assert [row.seq for row in rows] == [1, 2, 3, 4]
        assert [row.content for row in rows] == [
            "历史摘要：旧话题。",
            "保留的问题",
            "保留的回答",
            "重开后追问",
        ]
        assert rows[3].created_at == T5
        conversation = reopened.get_conversation("sess-persist")
        assert conversation is not None
        assert conversation.title == "旧问题"
        assert conversation.model == "model-a"
        assert conversation.created_at == T1
        assert conversation.updated_at == T5


def test_sqlite_store_replace_messages_conforms_to_store_protocol(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SQLiteStore 可按 Store 协议调用 replace_messages。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3)
    protocol: Store = store
    protocol.ensure_conversation("sess-proto", "model-a")
    protocol.append_message("sess-proto", {"role": "user", "content": "旧问题"})

    protocol.replace_messages(
        "sess-proto",
        [{"role": "system", "content": "摘要"}, {"role": "user", "content": "新问题"}],
    )

    assert remaining == []
    assert protocol.load_messages("sess-proto") == [
        {"role": "system", "content": "摘要"},
        {"role": "user", "content": "新问题"},
    ]
    assert store.get_conversation("sess-proto") == ConversationRow(
        id="sess-proto",
        title="旧问题",
        model="model-a",
        created_at=T1,
        updated_at=T3,
    )


# ---------------------------------------------------------------- MemoryStore


def test_memory_replace_messages_roundtrip_and_deepcopy_isolation() -> None:
    """MemoryStore 整体替换并深拷贝隔离，不影响其他会话、会话信息与工具日志。"""
    store = MemoryStore()
    store.ensure_conversation("sess-a", "model-a")
    store.ensure_conversation("sess-b", "model-b")
    store.append_message("sess-a", {"role": "user", "content": "旧问题"})
    store.append_message("sess-b", {"role": "user", "content": "B 的问题"})
    store.append_tool_log(
        "sess-a",
        1,
        ToolCall(id="call-a", name="now", arguments="{}"),
        ExecutionResult(ok=True, status="ok", text="now", elapsed_ms=1),
    )
    logs_before = deepcopy(store.tool_logs["sess-a"])

    tool_calls = _tool_calls()
    replacement: list[dict[str, Any]] = [
        {"role": "system", "content": "历史摘要：旧话题。"},
        {"role": "user", "content": "最近的问题"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "先写笔记",
            "tool_calls": tool_calls,
        },
        {"role": "tool", "tool_call_id": "call_calc_1", "content": "已写入"},
        {"role": "assistant", "content": "完成。", "reasoning_content": "收尾"},
    ]
    expected = deepcopy(replacement)

    store.replace_messages("sess-a", replacement)

    assert store.load_messages("sess-a") == expected
    assert store.messages["sess-a"] == expected
    assert store.messages["sess-a"] is not replacement
    assert store.messages["sess-a"][0] is not replacement[0]
    assert store.messages["sess-a"][2]["tool_calls"] is not tool_calls
    assert (
        store.messages["sess-a"][2]["tool_calls"][0]["function"]
        is not (tool_calls[0]["function"])
    )
    assert store.conversations == {"sess-a": "model-a", "sess-b": "model-b"}
    assert store.load_messages("sess-b") == [{"role": "user", "content": "B 的问题"}]
    assert store.tool_logs["sess-a"] == logs_before
    assert [entry.call.id for entry in store.tool_logs["sess-a"]] == ["call-a"]

    # 替换后调用方继续修改原列表、原字典与嵌套结构，存储不受影响。
    replacement[0]["content"] = "被调用方改写"
    replacement[2]["tool_calls"][0]["function"]["name"] = "tampered"
    replacement.append({"role": "user", "content": "外部追加"})
    assert store.load_messages("sess-a") == expected
    assert store.messages["sess-a"] == expected

    # 读取后修改返回值，同样不影响存储。
    loaded = store.load_messages("sess-a")
    loaded[0]["content"] = "被读取方改写"
    loaded[2]["tool_calls"][0]["function"]["name"] = "tampered"
    assert store.load_messages("sess-a") == expected

    # 再次替换：旧内容全部消失，会话与工具日志依旧不变。
    second = [
        {"role": "system", "content": "新摘要"},
        {"role": "user", "content": "只剩这一组"},
    ]
    store.replace_messages("sess-a", second)
    assert store.load_messages("sess-a") == second
    assert store.messages["sess-a"] == second
    assert store.conversations == {"sess-a": "model-a", "sess-b": "model-b"}
    assert store.tool_logs["sess-a"] == logs_before


def test_memory_replace_messages_unknown_session_is_noop() -> None:
    """未知会话替换不新增任何 key，也不影响已有会话；空列表同样 no-op。"""
    store = MemoryStore()
    store.ensure_conversation("sess-real", "model-a")
    store.append_message("sess-real", {"role": "user", "content": "真实问题"})

    store.replace_messages("ghost", [{"role": "user", "content": "无会话的消息"}])
    store.replace_messages("ghost", [])

    assert "ghost" not in store.conversations
    assert "ghost" not in store.messages
    assert "ghost" not in store.tool_logs
    assert store.load_messages("ghost") == []
    assert store.conversations == {"sess-real": "model-a"}
    assert store.load_messages("sess-real") == [{"role": "user", "content": "真实问题"}]
    assert store.tool_logs == {"sess-real": []}


def test_memory_replace_messages_empty_list_clears_existing_session() -> None:
    """已建会话传入空列表后消息清空，但会话与工具日志保留，可继续追加。"""
    store = MemoryStore()
    store.ensure_conversation("sess-empty", "model-a")
    store.append_message("sess-empty", {"role": "user", "content": "第一问"})
    store.append_tool_log(
        "sess-empty",
        1,
        ToolCall(id="call-1", name="now", arguments="{}"),
        ExecutionResult(ok=True, status="ok", text="now", elapsed_ms=1),
    )

    store.replace_messages("sess-empty", [])

    assert store.messages["sess-empty"] == []
    assert store.load_messages("sess-empty") == []
    assert store.conversations == {"sess-empty": "model-a"}
    assert [entry.call.id for entry in store.tool_logs["sess-empty"]] == ["call-1"]

    store.append_message("sess-empty", {"role": "user", "content": "重新开始"})
    assert store.load_messages("sess-empty") == [
        {"role": "user", "content": "重新开始"}
    ]


def test_memory_store_replace_messages_conforms_to_store_protocol() -> None:
    """MemoryStore 可按 Store 协议调用 replace_messages。"""
    protocol: Store = MemoryStore()
    protocol.ensure_conversation("sess-proto", "model-a")
    protocol.append_message("sess-proto", {"role": "user", "content": "旧问题"})

    protocol.replace_messages(
        "sess-proto",
        [{"role": "system", "content": "摘要"}, {"role": "user", "content": "新问题"}],
    )

    assert protocol.load_messages("sess-proto") == [
        {"role": "system", "content": "摘要"},
        {"role": "user", "content": "新问题"},
    ]
