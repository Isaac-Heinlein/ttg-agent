"""存储层：循环所需的 Store 协议、P1 的内存实现 MemoryStore 与 P2a 的 SQLiteStore。"""

from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from agent.executor import ExecutionResult
from agent.model import ToolCall

DEFAULT_DB_PATH = Path("data/agent.db")


@dataclass
class ToolLogEntry:
    """一条工具调用日志：记录所属会话、轮次、调用参数与执行结果。"""

    session_id: str
    turn: int
    call: ToolCall
    result: ExecutionResult


class Store(Protocol):
    """循环所需的最小存储接口；P1 由 MemoryStore 实现，P2a 换成 SQLiteStore。"""

    def ensure_conversation(self, session_id: str, model: str) -> None:
        """会话不存在时创建；已存在时保持原样（幂等）。"""
        ...

    def load_messages(self, session_id: str) -> list[dict[str, Any]]:
        """按写入顺序返回会话的全部消息；会话不存在或为空时返回空列表。"""
        ...

    def append_message(self, session_id: str, message: dict[str, Any]) -> None:
        """向会话追加一条 Chat Completions 消息；调用方事后修改该字典不得影响存储。"""
        ...

    def append_tool_log(
        self, session_id: str, turn: int, call: ToolCall, result: ExecutionResult
    ) -> None:
        """记录一次工具调用的轮次、调用参数与执行结果。"""
        ...

    def replace_messages(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """用给定消息整体替换会话的消息序列（P3，供 /compact 使用）。"""
        ...


class MemoryStore:
    """进程内内存存储，不落盘；用于 P1 跑通循环与单元测试。

    三个字典都按 session_id 隔离：``conversations`` 记录会话的模型名，
    ``messages`` 按写入顺序保存 API 消息，``tool_logs`` 保存工具调用日志。
    ``load_messages``、``append_message`` 与 ``replace_messages`` 都做深拷贝，
    避免外部修改污染存储。
    """

    def __init__(self) -> None:
        """初始化空的会话、消息与工具日志字典。"""
        self.conversations: dict[str, str] = {}
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.tool_logs: dict[str, list[ToolLogEntry]] = {}

    def ensure_conversation(self, session_id: str, model: str) -> None:
        """会话不存在时创建（记录模型并初始化空列表）；已存在时不覆盖任何数据。"""
        if session_id in self.conversations:
            return
        self.conversations[session_id] = model
        self.messages.setdefault(session_id, [])
        self.tool_logs.setdefault(session_id, [])

    def load_messages(self, session_id: str) -> list[dict[str, Any]]:
        """返回会话消息的深拷贝；未知会话返回空列表，外部修改返回值不影响存储。"""
        return deepcopy(self.messages.get(session_id, []))

    def append_message(self, session_id: str, message: dict[str, Any]) -> None:
        """深拷贝后追加一条消息，避免调用方事后修改同一个字典污染存储。"""
        self.messages.setdefault(session_id, []).append(deepcopy(message))

    def append_tool_log(
        self, session_id: str, turn: int, call: ToolCall, result: ExecutionResult
    ) -> None:
        """深拷贝调用与结果后追加一条工具日志，按会话隔离。"""
        entry = ToolLogEntry(
            session_id=session_id,
            turn=turn,
            call=deepcopy(call),
            result=deepcopy(result),
        )
        self.tool_logs.setdefault(session_id, []).append(entry)

    def replace_messages(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """深拷贝后整体替换会话消息；未知会话不创建、不写消息、直接返回。"""
        if session_id not in self.conversations:
            return
        self.messages[session_id] = deepcopy(messages)


@dataclass
class ConversationRow:
    """conversation 表的一行：会话编号、标题、模型与创建/更新时间。"""

    id: str
    title: str
    model: str
    created_at: str
    updated_at: str


@dataclass
class MessageRow:
    """message 表的一行；tool_calls 保留原始 JSON 文本，便于 --show 原样展示。"""

    id: int
    seq: int
    role: str
    content: str
    reasoning_content: str | None
    tool_calls: str | None
    tool_call_id: str | None
    created_at: str


@dataclass
class ToolLogRow:
    """tool_call_log 表的一行：轮次、调用编号、工具名、参数、结果、状态与耗时。"""

    id: int
    conversation_id: str
    turn: int
    call_id: str
    tool_name: str
    arguments: str
    result: str
    status: str
    elapsed_ms: int
    created_at: str


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS conversation (
  id TEXT PRIMARY KEY,
  title TEXT NOT NULL DEFAULT '',
  model TEXT NOT NULL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS message (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id TEXT NOT NULL REFERENCES conversation(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL,
  role TEXT NOT NULL,
  content TEXT NOT NULL DEFAULT '',
  reasoning_content TEXT,
  tool_calls TEXT,
  tool_call_id TEXT,
  created_at TEXT NOT NULL,
  UNIQUE (conversation_id, seq)
);

CREATE TABLE IF NOT EXISTS tool_call_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id TEXT NOT NULL REFERENCES conversation(id) ON DELETE CASCADE,
  turn INTEGER NOT NULL,
  call_id TEXT NOT NULL,
  tool_name TEXT NOT NULL,
  arguments TEXT NOT NULL,
  result TEXT NOT NULL,
  status TEXT NOT NULL,
  elapsed_ms INTEGER NOT NULL,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tool_call_log_conversation
  ON tool_call_log(conversation_id);

CREATE TABLE IF NOT EXISTS setting (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
"""


def _now_iso() -> str:
    """返回带本地时区偏移的当前时间（ISO 8601，精确到秒）。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _title_from_content(content: str) -> str:
    """取首条用户输入的前 30 个字符作为会话标题；换行与回车替换为空格。"""
    single_line = content.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return single_line[:30]


@dataclass(frozen=True)
class _MessageFields:
    """一条消息写入 message 表所需的列值（不含会话编号、seq 与时间戳）。"""

    role: str
    content: str
    reasoning_content: str | None
    tool_calls: str | None
    tool_call_id: str | None


def _message_fields(message: dict[str, Any]) -> _MessageFields:
    """按 append_message 的规则把消息字典转换为 message 表列值。"""
    role = str(message.get("role", ""))
    raw_content = message.get("content")
    content = "" if raw_content is None else str(raw_content)
    raw_reasoning = message.get("reasoning_content")
    reasoning_content = None if raw_reasoning is None else str(raw_reasoning)
    raw_tool_calls = message.get("tool_calls")
    tool_calls = (
        None
        if raw_tool_calls is None
        else json.dumps(raw_tool_calls, ensure_ascii=False)
    )
    raw_tool_call_id = message.get("tool_call_id")
    tool_call_id = None if raw_tool_call_id is None else str(raw_tool_call_id)
    return _MessageFields(
        role=role,
        content=content,
        reasoning_content=reasoning_content,
        tool_calls=tool_calls,
        tool_call_id=tool_call_id,
    )


def _conversation_from_row(row: sqlite3.Row) -> ConversationRow:
    """把 conversation 查询结果映射为 ConversationRow。"""
    return ConversationRow(
        id=str(row["id"]),
        title=str(row["title"]),
        model=str(row["model"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
    )


class SQLiteStore:
    """基于 SQLite 的持久化存储（P2a）：四张表，落盘到 data/agent.db。

    实现 Store 协议方法（P3 起含 replace_messages）并额外提供会话/消息/工具日志
    查询与 setting 读写。
    时间统一存为带本地时区偏移的 ISO 8601 文本；创建时开启外键并自动建表。
    """

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        """创建父目录、打开数据库连接、开启外键并确保四表与索引存在。"""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA_SQL)

    def close(self) -> None:
        """关闭数据库连接。"""
        self._conn.close()

    def __enter__(self) -> SQLiteStore:
        """进入 with 语句，返回存储对象本身。"""
        return self

    def __exit__(self, *args: object) -> None:
        """退出 with 语句时关闭数据库连接，不吞掉异常。"""
        self.close()

    def ensure_conversation(self, session_id: str, model: str) -> None:
        """会话不存在时创建；已存在时不改模型、标题与时间戳（幂等）。"""
        existing = self._conn.execute(
            "SELECT 1 FROM conversation WHERE id = ?", (session_id,)
        ).fetchone()
        if existing is not None:
            return
        timestamp = _now_iso()
        with self._conn:
            self._conn.execute(
                "INSERT OR IGNORE INTO conversation "
                "(id, title, model, created_at, updated_at) "
                "VALUES (?, '', ?, ?, ?)",
                (session_id, model, timestamp, timestamp),
            )

    def load_messages(self, session_id: str) -> list[dict[str, Any]]:
        """按 seq 升序返回 API 消息列表；空字段不塞多余键，未知会话返回空列表。"""
        messages: list[dict[str, Any]] = []
        for row in self.get_message_rows(session_id):
            message: dict[str, Any] = {"role": row.role, "content": row.content}
            if row.reasoning_content is not None:
                message["reasoning_content"] = row.reasoning_content
            if row.tool_calls is not None:
                message["tool_calls"] = json.loads(row.tool_calls)
            if row.tool_call_id is not None:
                message["tool_call_id"] = row.tool_call_id
            messages.append(message)
        return messages

    def append_message(self, session_id: str, message: dict[str, Any]) -> None:
        """追加一条消息：分配下一个 seq、按需设置标题并更新会话 updated_at。"""
        fields = _message_fields(message)
        timestamp = _now_iso()
        with self._conn:
            conversation = self._conn.execute(
                "SELECT title FROM conversation WHERE id = ?", (session_id,)
            ).fetchone()
            current_title = "" if conversation is None else str(conversation["title"])
            seq_row = self._conn.execute(
                "SELECT COALESCE(MAX(seq), 0) + 1 FROM message "
                "WHERE conversation_id = ?",
                (session_id,),
            ).fetchone()
            next_seq = 1 if seq_row is None else int(seq_row[0])
            self._conn.execute(
                "INSERT INTO message (conversation_id, seq, role, content, "
                "reasoning_content, tool_calls, tool_call_id, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    next_seq,
                    fields.role,
                    fields.content,
                    fields.reasoning_content,
                    fields.tool_calls,
                    fields.tool_call_id,
                    timestamp,
                ),
            )
            new_title = current_title
            if fields.role == "user" and not current_title:
                new_title = _title_from_content(fields.content)
            self._conn.execute(
                "UPDATE conversation SET title = ?, updated_at = ? WHERE id = ?",
                (new_title, timestamp, session_id),
            )

    def append_tool_log(
        self, session_id: str, turn: int, call: ToolCall, result: ExecutionResult
    ) -> None:
        """写入一条工具调用日志；会话不存在时由外键约束拒绝。"""
        timestamp = _now_iso()
        with self._conn:
            self._conn.execute(
                "INSERT INTO tool_call_log (conversation_id, turn, call_id, "
                "tool_name, arguments, result, status, elapsed_ms, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    turn,
                    call.id,
                    call.name,
                    call.arguments,
                    result.text,
                    result.status,
                    result.elapsed_ms,
                    timestamp,
                ),
            )

    def replace_messages(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """事务内整体替换会话消息：seq 从 1 重排并刷新 updated_at。

        会话不存在时不创建、不写消息、不消费时钟，直接返回。替换只改 message 表
        与 conversation.updated_at，不改标题、模型、创建时间，也不动 tool_call_log。
        """
        with self._conn:
            existing = self._conn.execute(
                "SELECT 1 FROM conversation WHERE id = ?", (session_id,)
            ).fetchone()
            if existing is None:
                return
            timestamp = _now_iso()
            self._conn.execute(
                "DELETE FROM message WHERE conversation_id = ?", (session_id,)
            )
            for seq, message in enumerate(messages, start=1):
                fields = _message_fields(message)
                self._conn.execute(
                    "INSERT INTO message (conversation_id, seq, role, content, "
                    "reasoning_content, tool_calls, tool_call_id, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        seq,
                        fields.role,
                        fields.content,
                        fields.reasoning_content,
                        fields.tool_calls,
                        fields.tool_call_id,
                        timestamp,
                    ),
                )
            self._conn.execute(
                "UPDATE conversation SET updated_at = ? WHERE id = ?",
                (timestamp, session_id),
            )

    def list_conversations(self) -> list[ConversationRow]:
        """返回全部会话行：按 updated_at 倒序，同一时间按 id 倒序。"""
        rows = self._conn.execute(
            "SELECT id, title, model, created_at, updated_at FROM conversation "
            "ORDER BY updated_at DESC, id DESC"
        ).fetchall()
        return [_conversation_from_row(row) for row in rows]

    def get_conversation(self, session_id: str) -> ConversationRow | None:
        """按会话编号查询会话；不存在返回 None。"""
        row = self._conn.execute(
            "SELECT id, title, model, created_at, updated_at "
            "FROM conversation WHERE id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return _conversation_from_row(row)

    def delete_conversation(self, session_id: str) -> bool:
        """事务内删除会话及其消息与工具日志；会话存在返回 True，否则 False。

        显式删除三表（不依赖外键级联开关），不影响其它会话与 setting。
        """
        with self._conn:
            existing = self._conn.execute(
                "SELECT 1 FROM conversation WHERE id = ?", (session_id,)
            ).fetchone()
            if existing is None:
                return False
            self._conn.execute(
                "DELETE FROM message WHERE conversation_id = ?", (session_id,)
            )
            self._conn.execute(
                "DELETE FROM tool_call_log WHERE conversation_id = ?", (session_id,)
            )
            self._conn.execute("DELETE FROM conversation WHERE id = ?", (session_id,))
            return True

    def get_message_rows(self, session_id: str) -> list[MessageRow]:
        """按 seq 升序返回消息行（给 --show 与后续 /compact 用）。"""
        rows = self._conn.execute(
            "SELECT id, seq, role, content, reasoning_content, tool_calls, "
            "tool_call_id, created_at FROM message WHERE conversation_id = ? "
            "ORDER BY seq ASC",
            (session_id,),
        ).fetchall()
        return [
            MessageRow(
                id=int(row["id"]),
                seq=int(row["seq"]),
                role=str(row["role"]),
                content=str(row["content"]),
                reasoning_content=(
                    None
                    if row["reasoning_content"] is None
                    else str(row["reasoning_content"])
                ),
                tool_calls=(
                    None if row["tool_calls"] is None else str(row["tool_calls"])
                ),
                tool_call_id=(
                    None if row["tool_call_id"] is None else str(row["tool_call_id"])
                ),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def get_tool_logs(self, session_id: str) -> list[ToolLogRow]:
        """按 id 升序返回会话的工具调用行（给 --show 用）。"""
        rows = self._conn.execute(
            "SELECT id, conversation_id, turn, call_id, tool_name, arguments, "
            "result, status, elapsed_ms, created_at FROM tool_call_log "
            "WHERE conversation_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        return [
            ToolLogRow(
                id=int(row["id"]),
                conversation_id=str(row["conversation_id"]),
                turn=int(row["turn"]),
                call_id=str(row["call_id"]),
                tool_name=str(row["tool_name"]),
                arguments=str(row["arguments"]),
                result=str(row["result"]),
                status=str(row["status"]),
                elapsed_ms=int(row["elapsed_ms"]),
                created_at=str(row["created_at"]),
            )
            for row in rows
        ]

    def set_setting(self, key: str, value: str) -> None:
        """写入或更新一项非敏感配置，并刷新 updated_at。"""
        timestamp = _now_iso()
        with self._conn:
            self._conn.execute(
                "INSERT INTO setting (key, value, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (key, value, timestamp),
            )

    def get_setting(self, key: str) -> str | None:
        """读取配置值；不存在返回 None。"""
        row = self._conn.execute(
            "SELECT value FROM setting WHERE key = ?", (key,)
        ).fetchone()
        return None if row is None else str(row["value"])
