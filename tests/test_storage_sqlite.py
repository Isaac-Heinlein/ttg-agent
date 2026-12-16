"""SQLiteStore 的单测（P2a）：四表结构、会话/消息/工具日志、设置与持久化。"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeModel, make_usage

import agent.storage as storage_module
from agent.config import Config
from agent.executor import ExecutionResult, Executor
from agent.loop import SYSTEM_PROMPT, Agent
from agent.model import StreamItem, ToolCall
from agent.registry import discover_tools
from agent.storage import (
    DEFAULT_DB_PATH,
    ConversationRow,
    MessageRow,
    SQLiteStore,
    Store,
    ToolLogRow,
)

T1 = "2026-12-15T10:00:00+08:00"
T2 = "2026-12-15T10:00:01+08:00"
T3 = "2026-12-15T10:00:02+08:00"
T4 = "2026-12-15T10:00:03+08:00"
T5 = "2026-12-15T10:00:04+08:00"
T6 = "2026-12-15T10:00:05+08:00"

ISO_PATTERN = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}"


def freeze_clock(monkeypatch: pytest.MonkeyPatch, *times: str) -> list[str]:
    """把存储层时钟替换成按顺序返回预设时间的假时钟，返回剩余时间列表。"""
    remaining = list(times)

    def fake_now() -> str:
        if not remaining:
            raise AssertionError("假时钟预设时间已用尽")
        return remaining.pop(0)

    monkeypatch.setattr(storage_module, "_now_iso", fake_now)
    return remaining


def stream_round(
    *,
    reasoning: tuple[str, ...] = (),
    texts: tuple[str, ...] = (),
    tool_calls: tuple[ToolCall, ...] = (),
    usage: dict[str, int] | None = None,
    finish_reason: str | None = "stop",
) -> list[StreamItem]:
    """按“推理增量 → 正文增量 → end”的顺序构造一轮假模型响应。"""
    items: list[StreamItem] = [
        StreamItem(kind="reasoning", text=part) for part in reasoning
    ]
    items.extend(StreamItem(kind="text", text=part) for part in texts)
    items.append(
        StreamItem(
            kind="end",
            tool_calls=list(tool_calls),
            usage=usage,
            finish_reason=finish_reason,
        )
    )
    return items


def raw_connect(db_path: Path) -> sqlite3.Connection:
    """打开一个独立连接检查数据库文件（测试侧绕过 SQLiteStore 的封装）。"""
    return sqlite3.connect(db_path)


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


def test_default_db_path_is_relative_data_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """默认数据库路径为相对当前工作目录的 data/agent.db。"""
    expected_path = Path("data/agent.db")
    assert expected_path == DEFAULT_DB_PATH
    monkeypatch.chdir(tmp_path)
    with SQLiteStore() as default_store:
        assert default_store.db_path == Path("data/agent.db")
        assert (tmp_path / "data" / "agent.db").is_file()
        default_store.ensure_conversation("sess-default", "fake-model")
    with SQLiteStore() as reopened:
        assert reopened.get_conversation("sess-default") is not None


def test_init_creates_parent_directories_and_reopens_existing_db(
    tmp_path: Path,
) -> None:
    """构造时自动创建尚不存在的父目录；对已有数据库重复构造不清空数据。"""
    db_path = tmp_path / "deep" / "nested" / "agent.db"
    assert not db_path.parent.exists()
    with SQLiteStore(db_path) as store:
        store.ensure_conversation("sess-1", "fake-model")
        store.append_message("sess-1", {"role": "user", "content": "持久化"})
    assert db_path.is_file()
    with SQLiteStore(db_path) as reopened:
        assert reopened.load_messages("sess-1") == [
            {"role": "user", "content": "持久化"}
        ]
        assert reopened.get_conversation("sess-1") is not None


def test_in_memory_database_supports_basic_flow() -> None:
    """db_path 为 :memory: 时在内存中建表，基本读写可用。"""
    with SQLiteStore(":memory:") as store:
        store.ensure_conversation("sess-mem", "fake-model")
        store.append_message("sess-mem", {"role": "user", "content": "内存"})
        assert store.load_messages("sess-mem") == [{"role": "user", "content": "内存"}]
        assert store.get_setting("model") is None
        store.set_setting("model", "fake-model")
        assert store.get_setting("model") == "fake-model"


def test_schema_tables_columns_index_and_foreign_keys(db_path: Path) -> None:
    """初始化后四张表、列约束、唯一约束、索引与级联外键严格符合 8.2 节。"""
    with SQLiteStore(db_path):
        pass
    conn = raw_connect(db_path)
    try:
        tables = {
            str(row[0])
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert {
            "conversation",
            "message",
            "tool_call_log",
            "setting",
        } <= tables

        expected_columns: dict[str, list[tuple[str, str, int, str | None, int]]] = {
            "conversation": [
                ("id", "TEXT", 0, None, 1),
                ("title", "TEXT", 1, "''", 0),
                ("model", "TEXT", 1, None, 0),
                ("created_at", "TEXT", 1, None, 0),
                ("updated_at", "TEXT", 1, None, 0),
            ],
            "message": [
                ("id", "INTEGER", 0, None, 1),
                ("conversation_id", "TEXT", 1, None, 0),
                ("seq", "INTEGER", 1, None, 0),
                ("role", "TEXT", 1, None, 0),
                ("content", "TEXT", 1, "''", 0),
                ("reasoning_content", "TEXT", 0, None, 0),
                ("tool_calls", "TEXT", 0, None, 0),
                ("tool_call_id", "TEXT", 0, None, 0),
                ("created_at", "TEXT", 1, None, 0),
            ],
            "tool_call_log": [
                ("id", "INTEGER", 0, None, 1),
                ("conversation_id", "TEXT", 1, None, 0),
                ("turn", "INTEGER", 1, None, 0),
                ("call_id", "TEXT", 1, None, 0),
                ("tool_name", "TEXT", 1, None, 0),
                ("arguments", "TEXT", 1, None, 0),
                ("result", "TEXT", 1, None, 0),
                ("status", "TEXT", 1, None, 0),
                ("elapsed_ms", "INTEGER", 1, None, 0),
                ("created_at", "TEXT", 1, None, 0),
            ],
            "setting": [
                ("key", "TEXT", 0, None, 1),
                ("value", "TEXT", 1, None, 0),
                ("updated_at", "TEXT", 1, None, 0),
            ],
        }
        for table, columns in expected_columns.items():
            rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
            actual = [
                (str(row[1]), str(row[2]), int(row[3]), row[4], int(row[5]))
                for row in rows
            ]
            assert actual == columns, f"{table} 表结构不符合 8.2 节"

        # 工具日志索引：名称与列均为 idx_tool_call_log_conversation(conversation_id)。
        index_rows = conn.execute("PRAGMA index_list(tool_call_log)").fetchall()
        assert [
            str(row[1])
            for row in index_rows
            if row[1] == "idx_tool_call_log_conversation"
        ] == ["idx_tool_call_log_conversation"]
        index_info = conn.execute(
            "PRAGMA index_info(idx_tool_call_log_conversation)"
        ).fetchall()
        assert [str(row[2]) for row in index_info] == ["conversation_id"]

        # message 表上的 (conversation_id, seq) 唯一约束。
        unique_indexes = [
            str(row[1])
            for row in conn.execute("PRAGMA index_list(message)").fetchall()
            if int(row[2]) == 1
        ]
        assert len(unique_indexes) == 1
        unique_columns = conn.execute(
            f"PRAGMA index_info({unique_indexes[0]})"
        ).fetchall()
        assert [str(row[2]) for row in unique_columns] == ["conversation_id", "seq"]

        # 外键：message 与 tool_call_log 均引用 conversation(id) 且删除级联。
        for table in ("message", "tool_call_log"):
            fk_rows = conn.execute(f"PRAGMA foreign_key_list({table})").fetchall()
            assert len(fk_rows) == 1
            fk = fk_rows[0]
            assert fk[2] == "conversation"
            assert fk[3] == "conversation_id"
            assert fk[4] == "id"
            assert fk[5] == "NO ACTION"
            assert fk[6] == "CASCADE"
    finally:
        conn.close()


def test_unique_message_seq_constraint_is_enforced(db_path: Path) -> None:
    """同一会话内 (conversation_id, seq) 唯一，直接写重复 seq 被数据库拒绝。"""
    with SQLiteStore(db_path) as store:
        store.ensure_conversation("sess-u", "fake-model")
    conn = raw_connect(db_path)
    try:
        insert_sql = (
            "INSERT INTO message (conversation_id, seq, role, content, created_at) "
            "VALUES (?, ?, 'user', 'x', ?)"
        )
        conn.execute(insert_sql, ("sess-u", 1, T1))
        conn.commit()
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(insert_sql, ("sess-u", 1, T1))
    finally:
        conn.close()


def test_foreign_keys_enforced_on_append(store: SQLiteStore) -> None:
    """未建会话时写消息/工具日志被外键拒绝，事务回滚且不留下孤儿数据。"""
    with pytest.raises(sqlite3.IntegrityError):
        store.append_message("ghost", {"role": "user", "content": "无会话的消息"})
    with pytest.raises(sqlite3.IntegrityError):
        store.append_tool_log(
            "ghost",
            1,
            ToolCall(id="call-1", name="now", arguments="{}"),
            ExecutionResult(ok=True, status="ok", text="now", elapsed_ms=1),
        )
    assert store.get_conversation("ghost") is None
    assert store.get_message_rows("ghost") == []
    assert store.get_tool_logs("ghost") == []
    assert store.list_conversations() == []


def test_on_delete_cascade_removes_messages_and_tool_logs(
    store: SQLiteStore, db_path: Path
) -> None:
    """删除会话时，message 与 tool_call_log 通过 ON DELETE CASCADE 一并删除。"""
    store.ensure_conversation("sess-cascade", "fake-model")
    store.append_message("sess-cascade", {"role": "user", "content": "你好"})
    store.append_tool_log(
        "sess-cascade",
        1,
        ToolCall(id="call-1", name="now", arguments="{}"),
        ExecutionResult(ok=True, status="ok", text="now", elapsed_ms=1),
    )
    conn = raw_connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("DELETE FROM conversation WHERE id = ?", ("sess-cascade",))
        conn.commit()
        message_count = conn.execute("SELECT COUNT(*) FROM message").fetchone()[0]
        log_count = conn.execute("SELECT COUNT(*) FROM tool_call_log").fetchone()[0]
    finally:
        conn.close()
    assert message_count == 0
    assert log_count == 0
    assert store.get_conversation("sess-cascade") is None
    assert store.get_message_rows("sess-cascade") == []
    assert store.get_tool_logs("sess-cascade") == []


def test_ensure_conversation_is_idempotent(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ensure_conversation 重复调用不改模型、标题与时间戳，也不重置已有消息。"""
    remaining = freeze_clock(monkeypatch, T1, T2)
    store.ensure_conversation("sess-1", "model-a")
    store.append_message("sess-1", {"role": "user", "content": "第一问"})
    store.ensure_conversation("sess-1", "model-a")
    store.ensure_conversation("sess-1", "model-b")
    assert remaining == []

    row = store.get_conversation("sess-1")
    assert row == ConversationRow(
        id="sess-1",
        title="第一问",
        model="model-a",
        created_at=T1,
        updated_at=T2,
    )
    assert store.load_messages("sess-1") == [{"role": "user", "content": "第一问"}]
    assert len(store.list_conversations()) == 1


def test_real_clock_timestamps_are_local_iso(store: SQLiteStore) -> None:
    """真实时间戳为带本地时区偏移、精确到秒的 ISO 8601 文本。"""
    store.ensure_conversation("sess-time", "fake-model")
    row = store.get_conversation("sess-time")
    assert row is not None
    assert re.fullmatch(ISO_PATTERN, row.created_at)
    assert row.created_at == row.updated_at
    parsed = datetime.fromisoformat(row.created_at)
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() == datetime.now().astimezone().utcoffset()


def test_message_roundtrip_and_seq(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """用户/助手/工具/助手消息按序往返，seq 从 1 递增，读回不塞多余键。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4, T5, T6)
    store.ensure_conversation("sess-round", "fake-model")
    tool_calls = [
        {
            "id": "call_calc_1",
            "type": "function",
            "function": {
                "name": "calculator",
                "arguments": '{"expression": "123*456"}',
            },
        }
    ]
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "用 calculator 算 123*456"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "先算一下",
            "tool_calls": tool_calls,
        },
        {"role": "tool", "tool_call_id": "call_calc_1", "content": "56088"},
        {
            "role": "assistant",
            "content": "123 × 456 = 56088。",
            "reasoning_content": "结果是 56088",
        },
    ]
    for message in messages:
        store.append_message("sess-round", message)
    # 追加第二条用户消息：seq 继续递增，标题保持首条不变。
    store.append_message("sess-round", {"role": "user", "content": "再算一次"})
    assert remaining == []

    loaded = store.load_messages("sess-round")
    assert loaded == [*messages, {"role": "user", "content": "再算一次"}]
    # 读回的消息字典不塞多余键。
    assert set(loaded[0]) == {"role", "content"}
    assert set(loaded[1]) == {"role", "content", "reasoning_content", "tool_calls"}
    assert set(loaded[2]) == {"role", "content", "tool_call_id"}
    assert set(loaded[3]) == {"role", "content", "reasoning_content"}
    assert set(loaded[4]) == {"role", "content"}

    rows = store.get_message_rows("sess-round")
    assert all(isinstance(row, MessageRow) for row in rows)
    assert [row.seq for row in rows] == [1, 2, 3, 4, 5]
    assert [row.id for row in rows] == sorted(row.id for row in rows)
    assert [row.role for row in rows] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert [row.created_at for row in rows] == [T2, T3, T4, T5, T6]
    assert rows[0].reasoning_content is None
    assert rows[0].tool_calls is None
    assert rows[0].tool_call_id is None
    assert rows[1].content == ""
    assert rows[1].reasoning_content == "先算一下"
    assert rows[1].tool_calls == json.dumps(tool_calls, ensure_ascii=False)
    assert rows[1].tool_call_id is None
    assert rows[2].tool_call_id == "call_calc_1"
    assert rows[2].reasoning_content is None
    assert rows[2].tool_calls is None
    assert rows[3].reasoning_content == "结果是 56088"

    conversation = store.get_conversation("sess-round")
    assert conversation is not None
    assert conversation.title == "用 calculator 算 123*456"
    assert conversation.updated_at == T6


def test_system_summary_message_roundtrip(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """系统摘要消息可落盘并读回；它不设标题，也不产生多余键。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3)
    store.ensure_conversation("sess-sys", "fake-model")
    store.append_message(
        "sess-sys", {"role": "system", "content": "历史摘要：之前聊过更早的话题。"}
    )
    assert store.get_conversation("sess-sys") == ConversationRow(
        id="sess-sys", title="", model="fake-model", created_at=T1, updated_at=T2
    )
    store.append_message("sess-sys", {"role": "user", "content": "真正的问题"})
    assert remaining == []

    assert store.load_messages("sess-sys") == [
        {"role": "system", "content": "历史摘要：之前聊过更早的话题。"},
        {"role": "user", "content": "真正的问题"},
    ]
    rows = store.get_message_rows("sess-sys")
    assert [row.seq for row in rows] == [1, 2]
    assert [row.role for row in rows] == ["system", "user"]
    assert rows[0].tool_calls is None
    assert rows[0].reasoning_content is None
    conversation = store.get_conversation("sess-sys")
    assert conversation is not None
    assert conversation.title == "真正的问题"


def test_tool_calls_stored_as_json_with_unescaped_chinese(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """tool_calls 以 ensure_ascii=False 的 JSON 文本存储，MessageRow 保留原始文本。"""
    remaining = freeze_clock(monkeypatch, T1, T2)
    store.ensure_conversation("sess-json", "fake-model")
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "file_write",
                "arguments": '{"path": "笔记.txt", "content": "你好"}',
            },
        }
    ]
    store.append_message(
        "sess-json",
        {"role": "assistant", "content": "", "tool_calls": tool_calls},
    )
    assert remaining == []

    rows = store.get_message_rows("sess-json")
    assert rows[0].tool_calls == json.dumps(tool_calls, ensure_ascii=False)
    assert rows[0].tool_calls is not None
    assert "笔记.txt" in rows[0].tool_calls
    assert "\\u7b14" not in rows[0].tool_calls
    assert store.load_messages("sess-json") == [
        {"role": "assistant", "content": "", "tool_calls": tool_calls}
    ]


@pytest.mark.parametrize(
    ("content", "expected_title"),
    [
        ("你好", "你好"),
        ("甲" * 30, "甲" * 30),
        ("乙" * 31, "乙" * 30),
        ("一二三四五六七八九十" * 4, "一二三四五六七八九十" * 3),
    ],
    ids=["short", "exactly-30", "31-chars", "40-chars"],
)
def test_title_truncates_first_user_input_to_30_chars(
    store: SQLiteStore,
    monkeypatch: pytest.MonkeyPatch,
    content: str,
    expected_title: str,
) -> None:
    """标题取首条用户输入前 30 个字符：恰好 30 字不截断，超长截断。"""
    freeze_clock(monkeypatch, T1, T2)
    store.ensure_conversation("sess-title", "fake-model")
    initial = store.get_conversation("sess-title")
    assert initial is not None
    assert initial.title == ""
    store.append_message("sess-title", {"role": "user", "content": content})
    row = store.get_conversation("sess-title")
    assert row is not None
    assert row.title == expected_title
    assert len(row.title) <= 30


@pytest.mark.parametrize(
    ("content", "expected_title"),
    [
        ("第一行\n第二行", "第一行 第二行"),
        ("第一行\r第二行", "第一行 第二行"),
        ("第一行\r\n第二行", "第一行 第二行"),
        ("甲" * 29 + "\n" + "乙" * 5, "甲" * 29 + " "),
    ],
    ids=["lf", "cr", "crlf", "newline-before-truncate"],
)
def test_title_replaces_newlines_with_spaces(
    store: SQLiteStore,
    monkeypatch: pytest.MonkeyPatch,
    content: str,
    expected_title: str,
) -> None:
    """换行与回车在截断前替换为空格，因此 30 字上限按替换后的文本计算。"""
    freeze_clock(monkeypatch, T1, T2)
    store.ensure_conversation("sess-newline", "fake-model")
    store.append_message("sess-newline", {"role": "user", "content": content})
    row = store.get_conversation("sess-newline")
    assert row is not None
    assert row.title == expected_title


def test_title_not_overwritten_by_later_messages(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """首条用户消息设定标题后，后续用户与助手消息均不覆盖标题。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4, T5)
    store.ensure_conversation("sess-t", "fake-model")
    store.append_message("sess-t", {"role": "user", "content": "第一问"})
    store.append_message("sess-t", {"role": "assistant", "content": "第一答"})
    store.append_message("sess-t", {"role": "user", "content": "第二问"})
    store.append_message("sess-t", {"role": "assistant", "content": "第二答"})
    assert remaining == []
    conversation = store.get_conversation("sess-t")
    assert conversation is not None
    assert conversation.title == "第一问"
    assert conversation.updated_at == T5


def test_empty_user_content_leaves_title_empty_until_non_empty_user(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """空内容用户消息不产生标题；标题为空时由后续非空用户消息补设。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3)
    store.ensure_conversation("sess-empty", "fake-model")
    store.append_message("sess-empty", {"role": "user", "content": ""})
    empty_row = store.get_conversation("sess-empty")
    assert empty_row is not None
    assert empty_row.title == ""
    store.append_message("sess-empty", {"role": "user", "content": "真正的问题"})
    assert remaining == []
    filled_row = store.get_conversation("sess-empty")
    assert filled_row is not None
    assert filled_row.title == "真正的问题"


def test_append_message_updates_conversation_updated_at(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """append_message 刷新 updated_at；append_tool_log 只写日志、不刷新会话时间。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4)
    store.ensure_conversation("sess-upd", "fake-model")
    store.append_message("sess-upd", {"role": "user", "content": "第一问"})
    assert store.get_conversation("sess-upd") == ConversationRow(
        id="sess-upd", title="第一问", model="fake-model", created_at=T1, updated_at=T2
    )

    store.append_tool_log(
        "sess-upd",
        1,
        ToolCall(id="call-1", name="now", arguments="{}"),
        ExecutionResult(ok=True, status="ok", text="now", elapsed_ms=1),
    )
    assert store.get_conversation("sess-upd") == ConversationRow(
        id="sess-upd", title="第一问", model="fake-model", created_at=T1, updated_at=T2
    )
    logs = store.get_tool_logs("sess-upd")
    assert [log.created_at for log in logs] == [T3]

    store.append_message("sess-upd", {"role": "assistant", "content": "第一答"})
    assert remaining == []
    assert store.get_conversation("sess-upd") == ConversationRow(
        id="sess-upd", title="第一问", model="fake-model", created_at=T1, updated_at=T4
    )


def test_list_conversations_orders_by_updated_at_desc(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """list_conversations 按 updated_at 倒序返回完整会话行；追加消息会把它顶到最前。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4)
    store.ensure_conversation("sess-a", "model-a")
    store.ensure_conversation("sess-b", "model-b")
    store.ensure_conversation("sess-c", "model-c")
    rows = store.list_conversations()
    assert all(isinstance(row, ConversationRow) for row in rows)
    assert [row.id for row in rows] == ["sess-c", "sess-b", "sess-a"]
    assert rows[0] == ConversationRow(
        id="sess-c", title="", model="model-c", created_at=T3, updated_at=T3
    )

    store.append_message("sess-a", {"role": "user", "content": "更新 A"})
    assert remaining == []
    rows = store.list_conversations()
    assert [row.id for row in rows] == ["sess-a", "sess-c", "sess-b"]
    assert rows[0] == ConversationRow(
        id="sess-a", title="更新 A", model="model-a", created_at=T1, updated_at=T4
    )


def test_list_conversations_same_timestamp_orders_by_id_desc(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """updated_at 相同的会话按 id 倒序排列。"""
    remaining = freeze_clock(monkeypatch, T1, T1, T1)
    store.ensure_conversation("sess-a", "model-a")
    store.ensure_conversation("sess-c", "model-c")
    store.ensure_conversation("sess-b", "model-b")
    assert remaining == []
    assert [row.id for row in store.list_conversations()] == [
        "sess-c",
        "sess-b",
        "sess-a",
    ]


def test_tool_logs_record_all_fields_in_id_order(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """append_tool_log 写入全部字段；get_tool_logs 按 id 升序返回并保留原始参数。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4)
    store.ensure_conversation("sess-log", "fake-model")
    store.append_message("sess-log", {"role": "user", "content": "算 123*456"})
    first_call = ToolCall(
        id="call_1", name="calculator", arguments='{"expression": "123*456"}'
    )
    first_result = ExecutionResult(ok=True, status="ok", text="56088", elapsed_ms=12)
    store.append_tool_log("sess-log", 1, first_call, first_result)
    second_call = ToolCall(
        id="call_2", name="file_read", arguments='{"path": "笔记.txt"}'
    )
    second_result = ExecutionResult(
        ok=False, status="error", text="文件不存在：笔记.txt", elapsed_ms=4
    )
    store.append_tool_log("sess-log", 2, second_call, second_result)
    assert remaining == []

    logs = store.get_tool_logs("sess-log")
    assert all(isinstance(log, ToolLogRow) for log in logs)
    assert len(logs) == 2
    assert [log.id for log in logs] == sorted(log.id for log in logs)
    assert logs[0] == ToolLogRow(
        id=logs[0].id,
        conversation_id="sess-log",
        turn=1,
        call_id="call_1",
        tool_name="calculator",
        arguments='{"expression": "123*456"}',
        result="56088",
        status="ok",
        elapsed_ms=12,
        created_at=T3,
    )
    assert logs[1].conversation_id == "sess-log"
    assert logs[1].turn == 2
    assert logs[1].call_id == "call_2"
    assert logs[1].tool_name == "file_read"
    assert logs[1].arguments == '{"path": "笔记.txt"}'
    assert logs[1].result == "文件不存在：笔记.txt"
    assert logs[1].status == "error"
    assert logs[1].elapsed_ms == 4
    assert logs[1].created_at == T4
    assert store.get_tool_logs("missing") == []


def test_settings_upsert_and_get(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """set_setting 不存在则插入、存在则更新 value 与 updated_at；缺失返回 None。"""
    assert store.get_setting("model") is None
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4)
    store.set_setting("model", "deepseek-flash")
    assert store.get_setting("model") == "deepseek-flash"
    store.set_setting("thinking", "high")
    assert store.get_setting("thinking") == "high"
    store.set_setting("model", "other-model")
    assert store.get_setting("model") == "other-model"
    # 空字符串是有效值，不应与“不存在”混淆。
    store.set_setting("workspace", "")
    assert store.get_setting("workspace") == ""
    assert store.get_setting("missing") is None
    assert remaining == []

    conn = sqlite3.connect(store.db_path)
    try:
        rows = conn.execute(
            "SELECT key, value, updated_at FROM setting ORDER BY key"
        ).fetchall()
    finally:
        conn.close()
    assert rows == [
        ("model", "other-model", T3),
        ("thinking", "high", T2),
        ("workspace", "", T4),
    ]


def test_empty_and_unknown_sessions_return_empty_results(store: SQLiteStore) -> None:
    """未知会话的读取全部返回空结果；已建空会话同样为空，且不产生多余行。"""
    assert store.get_conversation("missing") is None
    assert store.load_messages("missing") == []
    assert store.get_message_rows("missing") == []
    assert store.get_tool_logs("missing") == []
    assert store.list_conversations() == []

    store.ensure_conversation("empty", "fake-model")
    conversation = store.get_conversation("empty")
    assert conversation is not None
    assert conversation.title == ""
    assert conversation.model == "fake-model"
    assert conversation.created_at == conversation.updated_at
    assert store.load_messages("empty") == []
    assert store.get_message_rows("empty") == []
    assert store.get_tool_logs("empty") == []
    assert [row.id for row in store.list_conversations()] == ["empty"]


def test_sessions_are_isolated(
    store: SQLiteStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """不同会话的标题、消息 seq 与工具日志互不串扰。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4, T5, T6)
    store.ensure_conversation("sess-a", "model-a")
    store.ensure_conversation("sess-b", "model-b")
    store.append_message("sess-a", {"role": "user", "content": "A 的问题"})
    store.append_message("sess-b", {"role": "user", "content": "B 的问题"})
    store.append_tool_log(
        "sess-a",
        1,
        ToolCall(id="call-a", name="now", arguments="{}"),
        ExecutionResult(ok=True, status="ok", text="A 的时间", elapsed_ms=1),
    )
    store.append_message("sess-a", {"role": "assistant", "content": "A 的回答"})
    assert remaining == []

    assert store.load_messages("sess-a") == [
        {"role": "user", "content": "A 的问题"},
        {"role": "assistant", "content": "A 的回答"},
    ]
    assert store.load_messages("sess-b") == [{"role": "user", "content": "B 的问题"}]
    assert [row.seq for row in store.get_message_rows("sess-a")] == [1, 2]
    assert [row.seq for row in store.get_message_rows("sess-b")] == [1]
    assert store.get_conversation("sess-a") == ConversationRow(
        id="sess-a", title="A 的问题", model="model-a", created_at=T1, updated_at=T6
    )
    assert store.get_conversation("sess-b") == ConversationRow(
        id="sess-b", title="B 的问题", model="model-b", created_at=T2, updated_at=T4
    )
    assert [log.call_id for log in store.get_tool_logs("sess-a")] == ["call-a"]
    assert store.get_tool_logs("sess-b") == []
    assert [row.id for row in store.list_conversations()] == ["sess-a", "sess-b"]


def test_close_and_reopen_persists_all_tables(
    db_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """关闭后重开同一数据库：会话、消息、日志与设置全部恢复，seq 接续且标题不变。"""
    remaining = freeze_clock(monkeypatch, T1, T2, T3, T4, T5, T6)
    store = SQLiteStore(db_path)
    store.ensure_conversation("sess-persist", "fake-model")
    store.append_message("sess-persist", {"role": "user", "content": "持久化问题"})
    store.append_message("sess-persist", {"role": "assistant", "content": "持久化回答"})
    store.append_tool_log(
        "sess-persist",
        1,
        ToolCall(id="call-p", name="calculator", arguments='{"expression": "1+1"}'),
        ExecutionResult(ok=True, status="ok", text="2", elapsed_ms=3),
    )
    store.set_setting("model", "fake-model")
    store.close()
    assert remaining == [T6]

    reopened = SQLiteStore(db_path)
    try:
        assert reopened.get_conversation("sess-persist") == ConversationRow(
            id="sess-persist",
            title="持久化问题",
            model="fake-model",
            created_at=T1,
            updated_at=T3,
        )
        assert reopened.load_messages("sess-persist") == [
            {"role": "user", "content": "持久化问题"},
            {"role": "assistant", "content": "持久化回答"},
        ]
        logs = reopened.get_tool_logs("sess-persist")
        assert len(logs) == 1
        assert logs[0].result == "2"
        assert logs[0].created_at == T4
        assert reopened.get_setting("model") == "fake-model"
        assert [row.seq for row in reopened.get_message_rows("sess-persist")] == [1, 2]

        reopened.append_message("sess-persist", {"role": "user", "content": "继续追问"})
        assert [row.seq for row in reopened.get_message_rows("sess-persist")] == [
            1,
            2,
            3,
        ]
        conversation = reopened.get_conversation("sess-persist")
        assert conversation is not None
        assert conversation.title == "持久化问题"
        assert conversation.updated_at == T6
    finally:
        reopened.close()
    assert remaining == []


def test_context_manager_closes_connection(db_path: Path) -> None:
    """退出 with 时关闭连接；关闭后再用该对象报 ProgrammingError，重开可继续读。"""
    with SQLiteStore(db_path) as store:
        store.ensure_conversation("sess-ctx", "fake-model")
        store.append_message("sess-ctx", {"role": "user", "content": "上下文"})
    with pytest.raises(sqlite3.ProgrammingError):
        store.list_conversations()
    with SQLiteStore(db_path) as reopened:
        assert reopened.load_messages("sess-ctx") == [
            {"role": "user", "content": "上下文"}
        ]


def test_sqlite_store_conforms_to_store_protocol(db_path: Path) -> None:
    """SQLiteStore 可直接当作 P1 的 Store 使用（结构兼容最小接口）。"""
    with SQLiteStore(db_path) as sqlite_store:
        store: Store = sqlite_store
        store.ensure_conversation("sess-proto", "fake-model")
        store.append_message("sess-proto", {"role": "user", "content": "你好"})
        store.append_tool_log(
            "sess-proto",
            1,
            ToolCall(id="call-p", name="now", arguments="{}"),
            ExecutionResult(ok=True, status="ok", text="now", elapsed_ms=1),
        )
        assert store.load_messages("sess-proto") == [
            {"role": "user", "content": "你好"}
        ]
        assert sqlite_store.get_tool_logs("sess-proto")[0].call_id == "call-p"


async def test_agent_loop_persists_and_resumes_with_sqlite_store(
    tmp_path: Path,
) -> None:
    """Agent 用 SQLiteStore 落盘：工具调用全流程入库，关闭重开后按会话恢复上下文。"""
    db_path = tmp_path / "data" / "agent.db"
    config = Config(
        model="fake-model",
        base_url="https://example.test",
        api_key="test-key",
    )
    registry = discover_tools()
    tool_calls = [
        {
            "id": "call_calc_1",
            "type": "function",
            "function": {
                "name": "calculator",
                "arguments": '{"expression": "123*456"}',
            },
        }
    ]
    first_model = FakeModel(
        [
            stream_round(
                reasoning=("先算", "一下"),
                tool_calls=(
                    ToolCall(
                        id="call_calc_1",
                        name="calculator",
                        arguments='{"expression": "123*456"}',
                    ),
                ),
                usage=make_usage(100, 20),
                finish_reason="tool_calls",
            ),
            stream_round(
                reasoning=("结果是 56088",),
                texts=("123 × 456 = 56088。",),
                usage=make_usage(150, 15),
            ),
        ]
    )
    with SQLiteStore(db_path) as store:
        agent = Agent(
            model=first_model,
            registry=registry,
            executor=Executor(registry),
            store=store,
            config=config,
        )
        first_events = [event async for event in agent.run("用 calculator 算 123*456")]

    assert first_events[-1].type == "done"
    assert first_events[-1].data["reason"] == "completed"
    assert first_events[-1].data["turns"] == 2
    session_id = first_events[0].session_id
    assert re.fullmatch(r"[0-9a-f]{12}", session_id)

    second_model = FakeModel(
        [
            stream_round(
                reasoning=("接着回答",),
                texts=("56088 是对的。",),
                usage=make_usage(30, 8),
            )
        ]
    )
    with SQLiteStore(db_path) as reopened:
        conversation = reopened.get_conversation(session_id)
        assert conversation is not None
        assert conversation.title == "用 calculator 算 123*456"
        assert conversation.model == "fake-model"
        assert datetime.fromisoformat(
            conversation.updated_at
        ) >= datetime.fromisoformat(conversation.created_at)

        rows = reopened.get_message_rows(session_id)
        assert [row.role for row in rows] == ["user", "assistant", "tool", "assistant"]
        assert [row.seq for row in rows] == [1, 2, 3, 4]
        assert rows[1].reasoning_content == "先算一下"
        assert rows[1].tool_calls is not None
        assert json.loads(rows[1].tool_calls) == tool_calls
        assert rows[2].tool_call_id == "call_calc_1"
        assert rows[2].content == "56088"
        assert rows[3].content == "123 × 456 = 56088。"
        assert rows[3].reasoning_content == "结果是 56088"

        logs = reopened.get_tool_logs(session_id)
        assert len(logs) == 1
        assert logs[0].turn == 1
        assert logs[0].tool_name == "calculator"
        assert logs[0].arguments == '{"expression": "123*456"}'
        assert logs[0].result == "56088"
        assert logs[0].status == "ok"
        assert logs[0].elapsed_ms >= 0

        agent2 = Agent(
            model=second_model,
            registry=registry,
            executor=Executor(registry),
            store=reopened,
            config=config,
        )
        second_events = [
            event async for event in agent2.run("确认一下结果", session_id=session_id)
        ]
        assert second_events[-1].type == "done"
        assert second_events[-1].data["reason"] == "completed"
        assert second_events[-1].data["turns"] == 1
        assert second_model.calls[0] == [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "用 calculator 算 123*456"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "先算一下",
                "tool_calls": tool_calls,
            },
            {"role": "tool", "tool_call_id": "call_calc_1", "content": "56088"},
            {
                "role": "assistant",
                "content": "123 × 456 = 56088。",
                "reasoning_content": "结果是 56088",
            },
            {"role": "user", "content": "确认一下结果"},
        ]

        final_conversation = reopened.get_conversation(session_id)
        assert final_conversation is not None
        assert final_conversation.title == "用 calculator 算 123*456"
        assert final_conversation.created_at == conversation.created_at
        final_rows = reopened.get_message_rows(session_id)
        assert [row.role for row in final_rows] == [
            "user",
            "assistant",
            "tool",
            "assistant",
            "user",
            "assistant",
        ]
        assert [row.seq for row in final_rows] == [1, 2, 3, 4, 5, 6]
        assert final_rows[5].content == "56088 是对的。"
        assert final_rows[5].reasoning_content == "接着回答"
        assert len(reopened.get_tool_logs(session_id)) == 1


def test_delete_conversation_removes_three_tables_and_keeps_others(
    tmp_path: Path,
) -> None:
    """delete_conversation 删会话/消息/工具日志；不存在返回 False；不影响其它会话。"""
    with SQLiteStore(tmp_path / "agent.db") as store:
        store.ensure_conversation("a", "m")
        store.append_message("a", {"role": "user", "content": "x"})
        store.ensure_conversation("b", "m")
        store.append_message("b", {"role": "user", "content": "y"})
        assert store.delete_conversation("a") is True
        assert store.get_conversation("a") is None
        assert store.load_messages("a") == []
        assert store.get_tool_logs("a") == []
        assert store.get_conversation("b") is not None
        assert len(store.load_messages("b")) == 1
        assert store.delete_conversation("a") is False
