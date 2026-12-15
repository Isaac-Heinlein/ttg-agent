"""Agent 核心循环（P1）：请求模型、串行执行工具、回填结果并输出事件流。"""

from __future__ import annotations

import asyncio
import secrets
import time
from collections.abc import AsyncIterator
from typing import Any, Protocol

from agent.config import THINKING_LEVELS, Config
from agent.events import Event
from agent.executor import Executor
from agent.model import ModelError, StreamItem, ToolCall
from agent.registry import ToolRegistry
from agent.storage import Store

SYSTEM_PROMPT = (
    "你是一个通用智能体平台中的助手。你可以直接回答，"
    "也可以在需要时调用已提供的工具来获取信息或完成计算。"
    "工具使用原则：能用专用工具完成的事优先使用专用工具；"
    "只有专用工具做不到时，才考虑使用通用工具。"
    "只根据实际获得的信息作答，不要编造工具没有返回的结果；"
    "工具失败时说明失败原因，或换一种方式再试。"
    "回答简洁、准确、自然。"
)

_USAGE_KEYS: tuple[str, ...] = ("prompt_tokens", "completion_tokens", "total_tokens")
_LENGTH_ERROR_MESSAGE = "模型响应因长度限制被截断，工具调用未执行"


def new_session_id() -> str:
    """生成 12 位小写十六进制的随机会话编号。"""
    return secrets.token_hex(6)


class ModelProtocol(Protocol):
    """模型适配层需要满足的最小流式接口，便于循环与假模型解耦。"""

    def stream(
        self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]
    ) -> AsyncIterator[StreamItem]:
        """请求一次模型，按流式顺序产出文本、推理与结束项。"""
        ...


class Agent:
    """P1 的 Agent 单循环：有工具调用就执行并回填，没有就是最终回答。

    依赖全部由构造方注入（模型流、工具注册表、执行器、存储与配置）。
    一次 ``run`` 内事件 ``seq`` 从 1 严格递增，``turn`` 每请求一次模型加 1；
    正常结束时最后一条事件是 ``done``，失败路径最后一条事件是 ``error``。
    """

    def __init__(
        self,
        model: ModelProtocol,
        registry: ToolRegistry,
        executor: Executor,
        store: Store,
        config: Config,
    ) -> None:
        """保存循环所需的依赖，并初始化事件序号。"""
        self.model = model
        self.registry = registry
        self.executor = executor
        self.store = store
        self.config = config
        self._seq = 0
        self._thinking_override: str | None = None

    @property
    def thinking(self) -> str:
        """当前思考档位：命令切换值优先，其次模型适配层，最后取配置值。"""
        if self._thinking_override is not None:
            return self._thinking_override
        model_level = getattr(self.model, "thinking", None)
        if isinstance(model_level, str):
            return model_level
        return self.config.thinking

    def set_thinking(self, level: str) -> None:
        """切换后续模型请求的思考档位；非法档位抛出 ValueError。

        真实模型适配层实现了 ``set_thinking`` 时直接切换；假模型没有该方法时，
        只记录 Agent 内的覆盖值，供界面显示与测试断言使用。
        """
        selected = level.strip()
        if selected not in THINKING_LEVELS:
            allowed = "/".join(THINKING_LEVELS)
            raise ValueError(f"思考档位无效：{level!r}（可选：{allowed}）")
        setter = getattr(self.model, "set_thinking", None)
        if callable(setter):
            setter(selected)
        self._thinking_override = selected

    def _missing_config(self) -> list[str]:
        """返回缺失的必需配置名（MODEL / BASE_URL / API_KEY），不包含任何配置值。"""
        missing: list[str] = []
        if not self.config.model.strip():
            missing.append("MODEL")
        if not self.config.base_url.strip():
            missing.append("BASE_URL")
        if not self.config.api_key.strip():
            missing.append("API_KEY")
        return missing

    def _redact(self, text: str) -> str:
        """把文本中可能出现的 API Key 替换为 ***，避免经错误事件泄露密钥。"""
        api_key = self.config.api_key
        if api_key:
            return text.replace(api_key, "***")
        return text

    def _event(self, event_type: str, session_id: str, turn: int, **data: Any) -> Event:
        """组装一条事件：公共字段集中填写，``seq`` 在本次 run 内从 1 严格递增。"""
        self._seq += 1
        return Event(
            type=event_type,
            session_id=session_id,
            turn=turn,
            seq=self._seq,
            ts=time.time() * 1000,
            data=data,
        )

    def _prepare(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """在消息最前面拼上固定系统提示，不改动传入列表。

        历史里可能已有 ``role=system`` 的摘要消息，它们原样保留在固定系统提示之后。
        """
        return [{"role": "system", "content": SYSTEM_PROMPT}, *messages]

    async def run(
        self,
        prompt: str,
        history: list[dict[str, Any]] | None = None,
        tools: list[str] | None = None,
        session_id: str | None = None,
    ) -> AsyncIterator[Event]:
        """运行一次任务并流式产出事件。

        ``history`` 为 ``None`` 时从存储加载会话历史；显式传入时使用传入值且
        不修改调用方列表（历史中可含 ``role=system`` 的摘要消息）。
        ``tools`` 为 ``None`` 时启用全部工具，``[]`` 时不提供工具，名单时只启用
        其中的工具。配置缺失、模型错误与未预期异常都不会向调用方抛出，而是以
        单条 ``error`` 事件结束；任何路径的最后一条事件只会是 ``done`` 或 ``error``。
        """
        self._seq = 0
        active_session_id = session_id or new_session_id()

        missing = self._missing_config()
        if missing:
            yield self._event(
                "error",
                active_session_id,
                0,
                code="config_error",
                message=(
                    f"缺少必要配置：{'、'.join(missing)}；"
                    "请检查 .env 或环境变量后重试。"
                ),
            )
            return

        turn = 0
        try:
            self.store.ensure_conversation(active_session_id, self.config.model)
            if history is None:
                history = self.store.load_messages(active_session_id)
            user_message: dict[str, Any] = {"role": "user", "content": prompt}
            messages: list[dict[str, Any]] = [*history, user_message]
            self.store.append_message(active_session_id, user_message)
            schemas = self.registry.schemas(tools)
            total: dict[str, int] = {key: 0 for key in _USAGE_KEYS}

            while True:
                turn += 1
                yield self._event("thinking", active_session_id, turn, phase="start")
                content = ""
                reasoning_parts: list[str] = []
                calls: list[ToolCall] = []
                usage: dict[str, int] | None = None
                finish_reason: str | None = None

                async for item in self.model.stream(self._prepare(messages), schemas):
                    if item.kind == "text":
                        content += item.text
                        yield self._event(
                            "message", active_session_id, turn, delta=item.text
                        )
                    elif item.kind == "reasoning":
                        reasoning_parts.append(item.text)
                        yield self._event(
                            "thinking",
                            active_session_id,
                            turn,
                            phase="delta",
                            delta=item.text,
                        )
                    elif item.kind == "end":
                        calls = list(item.tool_calls)
                        usage = item.usage
                        finish_reason = item.finish_reason

                assistant: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning_parts:
                    assistant["reasoning_content"] = "".join(reasoning_parts)
                if usage:
                    for key in _USAGE_KEYS:
                        total[key] += int(usage.get(key) or 0)
                yield self._event(
                    "thinking",
                    active_session_id,
                    turn,
                    phase="end",
                    usage=usage,
                )

                # 安全拦截：被长度截断的工具调用一个都不执行，也不写入历史。
                if finish_reason == "length" and calls:
                    yield self._event(
                        "error",
                        active_session_id,
                        turn,
                        code="model_error",
                        message=_LENGTH_ERROR_MESSAGE,
                    )
                    return

                if not calls:
                    messages.append(assistant)
                    self.store.append_message(active_session_id, assistant)
                    yield self._event(
                        "done",
                        active_session_id,
                        turn,
                        reason="completed",
                        turns=turn,
                        usage=dict(total),
                    )
                    return

                assistant["tool_calls"] = [call.as_message() for call in calls]
                messages.append(assistant)
                self.store.append_message(active_session_id, assistant)

                for call in calls:
                    yield self._event(
                        "tool_call",
                        active_session_id,
                        turn,
                        call_id=call.id,
                        name=call.name,
                        arguments=call.arguments_event(),
                    )
                    result = await self.executor.execute(call, self.config.mode)
                    tool_message: dict[str, Any] = {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": result.text,
                    }
                    messages.append(tool_message)
                    self.store.append_message(active_session_id, tool_message)
                    self.store.append_tool_log(active_session_id, turn, call, result)
                    yield self._event(
                        "tool_result",
                        active_session_id,
                        turn,
                        call_id=call.id,
                        name=call.name,
                        ok=result.ok,
                        status=result.status,
                        output=result.text,
                        elapsed_ms=result.elapsed_ms,
                    )
        except asyncio.CancelledError:
            # 取消属于 BaseException 语义：P1 不吞掉，交给调用方处理。
            raise
        except ModelError as exc:
            yield self._event(
                "error",
                active_session_id,
                turn,
                code=exc.code,
                message=self._redact(exc.message),
            )
        except Exception as exc:
            # 循环兜底：所有未预期异常都转为 error 事件，最后一条事件仍是 error。
            yield self._event(
                "error",
                active_session_id,
                turn,
                code="internal_error",
                message=self._redact(f"内部错误：{type(exc).__name__}: {exc}"),
            )
