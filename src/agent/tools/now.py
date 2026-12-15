"""now 工具：返回当前本地时间（带时区偏移的 ISO 8601 字符串）。"""

from __future__ import annotations

from datetime import datetime

from agent.registry import tool


@tool(
    name="now",
    description=(
        "返回当前本地时间（ISO 8601，含时区偏移）。"
        "用户询问现在几点、今天几号、当前日期或时间时使用；"
        "计算数学表达式或查询其他信息时不要使用。"
    ),
    parameters={"type": "object", "properties": {}, "required": []},
    timeout=2,
    permission="read",
)
def now() -> str:
    """返回当前本地时间，格式为带时区偏移的 ISO 8601 字符串（精确到秒）。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")
