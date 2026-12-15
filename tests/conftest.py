"""共享测试脚手架：提供不调用真实 API 的假模型与用量构造工具。"""

from collections.abc import AsyncIterator
from copy import deepcopy
from typing import Any

from agent.model import StreamItem, ToolCall

__all__ = ["FakeModel", "StreamItem", "ToolCall", "make_usage"]


def make_usage(prompt_tokens: int = 10, completion_tokens: int = 5) -> dict[str, int]:
    """构造与模型适配层约定一致的 usage 字典。"""
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }


class FakeModel:
    """按预设脚本回放响应的假模型，实现与 ModelAdapter 相同的 stream 接口。"""

    def __init__(
        self,
        script: list[list[StreamItem]],
        *,
        complete_script: list[str] | None = None,
    ) -> None:
        """保存流式响应脚本与可选的 complete 摘要脚本，并初始化请求记录。"""
        self.script = script
        self.calls: list[list[dict[str, Any]]] = []
        self.tool_schemas: list[list[dict[str, Any]]] = []
        self.complete_script: list[str] = list(complete_script or [])
        self.complete_calls: list[list[dict[str, Any]]] = []
        self.thinking = "high"

    def set_thinking(self, level: str) -> None:
        """切换假模型的思考档位，供 /thinking 与 Agent.set_thinking 测试使用。"""
        self.thinking = level

    async def complete(self, messages: list[dict[str, Any]]) -> str:
        """非流式摘要接口：记录请求并依次返回另一个脚本里的摘要文本。"""
        self.complete_calls.append(deepcopy(messages))
        if not self.complete_script:
            raise AssertionError("FakeModel complete 脚本已耗尽，没有下一条摘要")
        return self.complete_script.pop(0)

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> AsyncIterator[StreamItem]:
        """记录本次请求，并逐项产出脚本中的下一条响应。"""
        self.calls.append(deepcopy(messages))
        self.tool_schemas.append(deepcopy(tool_schemas))
        if not self.script:
            raise AssertionError("FakeModel 脚本已耗尽，没有下一条响应")
        for item in self.script.pop(0):
            yield item
