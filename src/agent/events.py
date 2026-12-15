"""事件协议：内核向界面与命令行输出的统一事件结构。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Event:
    """一次 run 内按 seq 递增的事件；data 字段随事件类型变化。"""

    type: str
    session_id: str
    turn: int
    seq: int
    ts: float
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """转换为可 JSON 序列化的字典。"""
        return {
            "type": self.type,
            "session_id": self.session_id,
            "turn": self.turn,
            "seq": self.seq,
            "ts": self.ts,
            "data": self.data,
        }

    def to_json(self) -> str:
        """序列化为 JSON 字符串，保留中文。"""
        return json.dumps(self.to_dict(), ensure_ascii=False)
