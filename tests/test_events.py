"""事件协议的单测（P1）：字段、默认 data、JSON 序列化与中文/嵌套数据。"""

from __future__ import annotations

import json
import time
from typing import Any

from agent.events import Event


def test_event_stores_fields_and_to_dict() -> None:
    """Event 保存公共字段，to_dict 返回包含六个键的字典。"""
    ts = 1_700_000_000_000.0
    data: dict[str, Any] = {"call_id": "call_1", "name": "now", "arguments": {}}
    event = Event(
        type="tool_call",
        session_id="session-abc",
        turn=2,
        seq=4,
        ts=ts,
        data=data,
    )
    assert event.type == "tool_call"
    assert event.session_id == "session-abc"
    assert event.turn == 2
    assert event.seq == 4
    assert event.ts == ts
    assert event.data == data
    assert event.to_dict() == {
        "type": "tool_call",
        "session_id": "session-abc",
        "turn": 2,
        "seq": 4,
        "ts": ts,
        "data": data,
    }
    assert set(event.to_dict()) == {"type", "session_id", "turn", "seq", "ts", "data"}


def test_event_default_data_is_empty_and_not_shared() -> None:
    """未传 data 时默认为空字典，各事件实例的 data 互不共享。"""
    first = Event(type="done", session_id="s1", turn=1, seq=1, ts=1.0)
    second = Event(type="done", session_id="s1", turn=1, seq=2, ts=2.0)
    assert first.data == {}
    assert second.data == {}
    assert first.to_dict()["data"] == {}
    first.data["reason"] = "completed"
    assert second.data == {}
    assert json.loads(first.to_json())["data"] == {"reason": "completed"}


def test_to_dict_returns_new_mapping() -> None:
    """修改 to_dict 的返回值不会回写 Event 自身字段。"""
    event = Event(
        type="message",
        session_id="s1",
        turn=1,
        seq=1,
        ts=10.0,
        data={"delta": "hi"},
    )
    converted = event.to_dict()
    converted["type"] = "done"
    converted["data"] = {"delta": "changed"}
    assert event.type == "message"
    assert event.data == {"delta": "hi"}


def test_to_json_round_trips_chinese_and_nested_data() -> None:
    """to_json 输出可反序列化 JSON，中文不转义，嵌套数据保持结构。"""
    data: dict[str, Any] = {
        "message": "你好，世界",
        "nested": {
            "items": [1, 2.5, True, None],
            "text": "中文内容",
        },
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }
    event = Event(
        type="done",
        session_id="s1",
        turn=3,
        seq=9,
        ts=1_700_000_000_000.0,
        data=data,
    )
    raw = event.to_json()
    assert "你好，世界" in raw
    assert "\\u4f60" not in raw
    parsed = json.loads(raw)
    assert parsed == event.to_dict()
    assert parsed["data"]["nested"]["items"] == [1, 2.5, True, None]
    assert parsed["data"]["message"] == "你好，世界"


def test_ts_is_unix_milliseconds() -> None:
    """事件时间戳取 time.time()*1000，处于 Unix 毫秒量级。"""
    before = time.time() * 1000
    event = Event(
        type="thinking",
        session_id="s1",
        turn=1,
        seq=1,
        ts=before,
        data={"phase": "start"},
    )
    after = time.time() * 1000
    assert before <= event.ts <= after
    assert event.ts > 1_000_000_000_000
    assert json.loads(event.to_json())["ts"] == event.ts
