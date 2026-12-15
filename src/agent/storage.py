"""存储层：循环所需的 Store 协议，以及 P1 的内存实现 MemoryStore。"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Protocol

from agent.executor import ExecutionResult
from agent.model import ToolCall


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


class MemoryStore:
    """进程内内存存储，不落盘；用于 P1 跑通循环与单元测试。

    三个字典都按 session_id 隔离：``conversations`` 记录会话的模型名，
    ``messages`` 按写入顺序保存 API 消息，``tool_logs`` 保存工具调用日志。
    ``load_messages`` 与 ``append_message`` 都做深拷贝，避免外部修改污染存储。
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
