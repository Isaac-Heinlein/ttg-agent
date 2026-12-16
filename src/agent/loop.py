"""Agent 核心循环（P3）：请求模型、串行执行工具、回填结果并输出事件流。

在 P1 的最小闭环之上，P3 补齐循环约束与上下文管理：``max_turns`` 工具轮次、
空响应重试、重复调用与无进展终止、任务总时长、``cancel()`` 取消、只作用于请求的
历史窗口裁剪，以及供 ``/compact`` 使用的摘要压缩。
"""

from __future__ import annotations

import asyncio
import json
import secrets
import time
from collections.abc import AsyncIterator
from typing import Any, Protocol

from agent.config import THINKING_LEVELS, Config
from agent.events import Event
from agent.executor import ExecutionResult, Executor
from agent.model import ModelError, StreamItem, ToolCall
from agent.registry import ToolRegistry
from agent.storage import Store

SYSTEM_PROMPT = (
    "你是 TTG Agent，一个通用智能体平台中的助手。你可以直接回答，"
    "也可以在需要时调用已提供的工具来获取信息或完成计算。"
    "工具使用原则：能用专用工具完成的事优先使用专用工具；"
    "只有专用工具做不到时，才考虑使用通用工具。"
    "只根据实际获得的信息作答，不要编造工具没有返回的结果；"
    "工具失败时说明失败原因，或换一种方式再试。"
    "回答简洁、准确、自然。"
)

# P3 循环约束常量：测试可通过 monkeypatch 缩小总时长与上下文阈值。
TASK_TIMEOUT = 120.0
CONTEXT_CHAR_LIMIT = 24000
REPEAT_REFUSE_AT = 3
REPEAT_TERMINATE_AT = 4
NO_PROGRESS_LIMIT = 3
EMPTY_RETRY = 1

_USAGE_KEYS: tuple[str, ...] = ("prompt_tokens", "completion_tokens", "total_tokens")
_LENGTH_ERROR_MESSAGE = "模型响应因长度限制被截断，工具调用未执行"
_EMPTY_RESPONSE_MESSAGE = "模型连续返回空响应（既无正文也无工具调用）"
_ABORTED_TOOL_TEXT = "任务已终止，此调用未执行"
_COMPACT_SYSTEM_PROMPT = (
    "请把下面的对话记录压缩成简洁的要点摘要，供后续对话继续使用。"
    "保留关键事实、结论、未完成事项、重要工具调用与结果；"
    "不要编造记录中没有的信息；只输出摘要正文，不要附加解释。"
)
_OMISSION_TEMPLATE = "[较早的 {count} 条消息因长度限制已省略]"


def new_session_id() -> str:
    """生成 12 位小写十六进制的随机会话编号。"""
    return secrets.token_hex(6)


def _normalize_arguments(arguments: str) -> str:
    """规范化工具参数，用于重复调用判定。

    能解析为 JSON 对象的参数按关键字排序、紧凑分隔符重新序列化，因此键序与空白
    不同的同一对象得到同一个字符串；无法解析或不是对象的参数保持原始字符串。
    """
    try:
        parsed = json.loads(arguments)
    except (json.JSONDecodeError, TypeError, RecursionError):
        return arguments
    if isinstance(parsed, dict):
        return json.dumps(
            parsed, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        )
    return arguments


def _estimate_message(message: dict[str, Any]) -> int:
    """估算单条消息的字符数：content、reasoning_content 与 tool_calls 的 JSON 文本。"""
    total = 0
    content = message.get("content")
    if isinstance(content, str):
        total += len(content)
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str):
        total += len(reasoning)
    tool_calls = message.get("tool_calls")
    if tool_calls is not None:
        total += len(json.dumps(tool_calls, ensure_ascii=False))
    return total


def _omission_note(dropped_count: int) -> str:
    """返回历史裁剪时插入的系统省略说明文本。"""
    return _OMISSION_TEMPLATE.format(count=dropped_count)


def _failure_result(text: str) -> ExecutionResult:
    """构造合成失败结果：``status=error``、``ok=False``、耗时为 0。"""
    return ExecutionResult(ok=False, status="error", text=text, elapsed_ms=0)


def _compact_transcript(messages: list[dict[str, Any]]) -> str:
    """把较早的历史消息转成摘要用的纯文本转录，不包含任何旧 reasoning_content。"""
    lines: list[str] = []
    for message in messages:
        role = str(message.get("role", ""))
        raw_content = message.get("content")
        content = raw_content if isinstance(raw_content, str) else ""
        if role == "system":
            lines.append(f"[系统摘要] {content}")
        elif role == "user":
            lines.append(f"[用户] {content}")
        elif role == "assistant":
            if content.strip():
                lines.append(f"[助手] {content}")
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for tool_call in tool_calls:
                    if not isinstance(tool_call, dict):
                        continue
                    function = tool_call.get("function")
                    if not isinstance(function, dict):
                        continue
                    name = str(function.get("name", ""))
                    arguments = str(function.get("arguments", ""))
                    lines.append(f"[工具调用] {name} {arguments}")
        elif role == "tool":
            lines.append(f"[工具结果] {content}")
        else:
            lines.append(f"[{role}] {content}")
    return "\n".join(lines)


class ModelProtocol(Protocol):
    """模型适配层需要满足的最小流式接口，便于循环与假模型解耦。"""

    def stream(
        self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]
    ) -> AsyncIterator[StreamItem]:
        """请求一次模型，按流式顺序产出文本、推理与结束项。"""
        ...


class Agent:
    """Agent 单循环：有工具调用就执行并回填，没有就是最终回答。

    依赖全部由构造方注入（模型流、工具注册表、执行器、存储与配置）。
    一次 ``run`` 内事件 ``seq`` 从 1 严格递增，``turn`` 每请求一次模型加 1；
    正常结束或按限制结束时最后一条事件是 ``done``，失败路径最后一条事件是
    ``error``。P3 起循环还受工具轮次、总时长、重复调用、无进展与取消约束。
    """

    def __init__(
        self,
        model: ModelProtocol,
        registry: ToolRegistry,
        executor: Executor,
        store: Store,
        config: Config,
    ) -> None:
        """保存循环所需的依赖，并初始化事件序号、取消标志与思考档位覆盖。"""
        self.model = model
        self.registry = registry
        self.executor = executor
        self.store = store
        self.config = config
        self._seq = 0
        self._cancel = False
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

    def cancel(self) -> None:
        """请求取消当前任务：只置标志、不抛异常。

        ``run`` 在下一个等待点（模型请求前、流式每项之间、每次工具调用前与每个
        工具结果后）检测到标志后按收尾规则配对并发出 ``done(cancelled)``；每次
        新的 ``run`` 开始时取消标志复位。
        """
        self._cancel = True

    async def compact(self, session_id: str) -> tuple[str, int]:
        """把较早的消息压缩为摘要，返回 ``(摘要文本, 被替换的消息条数)``。

        从存储读取会话全部消息并按用户消息分组：最后一条用户消息及其后的消息为
        保留组，之前的全部消息（含旧的 system 摘要）交给模型生成摘要。摘要作为
        一条 ``role=system`` 消息放在历史最前，最近一组原样保留，再整体替换存储
        中的消息；没有更早消息时返回 ``("", 0)`` 且不调用模型。模型不支持
        ``complete``、调用失败或摘要为空时抛出 ``ModelError`` 且不修改存储。
        """
        messages = self.store.load_messages(session_id)
        last_user_index = -1
        for index, message in enumerate(messages):
            if message.get("role") == "user":
                last_user_index = index
        if last_user_index <= 0:
            return ("", 0)
        earlier = messages[:last_user_index]
        kept = messages[last_user_index:]

        complete = getattr(self.model, "complete", None)
        if not callable(complete):
            raise ModelError(
                "model_error", "当前模型适配器不支持摘要（缺少 complete 方法）"
            )
        request = [
            {"role": "system", "content": _COMPACT_SYSTEM_PROMPT},
            {"role": "user", "content": _compact_transcript(earlier)},
        ]
        try:
            raw_summary = await complete(request)
        except ModelError:
            raise
        except Exception as exc:
            detail = self._redact(f"{type(exc).__name__}: {exc}")
            raise ModelError("model_error", f"生成摘要失败：{detail}") from exc
        if not isinstance(raw_summary, str) or not raw_summary.strip():
            raise ModelError("model_error", "模型返回了空摘要，无法压缩上下文")
        summary = raw_summary.strip()
        self.store.replace_messages(
            session_id, [{"role": "system", "content": summary}, *kept]
        )
        return (summary, len(earlier))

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

    def _done_event(
        self, session_id: str, turn: int, reason: str, total: dict[str, int]
    ) -> Event:
        """构造终止事件：``turns`` 为本次模型请求次数，``usage`` 为累计值。"""
        return self._event(
            "done",
            session_id,
            turn,
            reason=reason,
            turns=turn,
            usage=dict(total),
        )

    def _tool_result_event(
        self, session_id: str, turn: int, call: ToolCall, result: ExecutionResult
    ) -> Event:
        """构造 tool_result 事件，字段与 P1 保持一致。"""
        return self._event(
            "tool_result",
            session_id,
            turn,
            call_id=call.id,
            name=call.name,
            ok=result.ok,
            status=result.status,
            output=result.text,
            elapsed_ms=result.elapsed_ms,
        )

    def _prepare(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """组装发给模型的消息：固定系统提示 + 可选省略说明 + 历史摘要 + 窗口内历史。

        裁剪只作用于返回的请求副本，不修改传入列表与存储：超过
        :data:`CONTEXT_CHAR_LIMIT` 时按用户消息分组从最早整组丢弃，最近一组永不
        丢；有丢弃时在固定系统提示后插入 ``[较早的 N 条消息因长度限制已省略]``，
        并让历史中已有的 ``role=system`` 摘要保留在省略说明之后。未超限时不改变
        原有顺序，也不插入说明。
        """
        fixed: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        system_messages: list[dict[str, Any]] = []
        groups: list[list[dict[str, Any]]] = []
        for message in messages:
            if message.get("role") == "system":
                system_messages.append(message)
                continue
            if message.get("role") == "user" or not groups:
                groups.append([message])
            else:
                groups[-1].append(message)

        limit = CONTEXT_CHAR_LIMIT
        fixed_chars = len(SYSTEM_PROMPT) + sum(
            _estimate_message(message) for message in system_messages
        )
        group_chars = [
            sum(_estimate_message(message) for message in group) for group in groups
        ]
        if fixed_chars + sum(group_chars) <= limit:
            return [*fixed, *messages]

        dropped_count = 0
        remaining = list(groups)
        remaining_chars = list(group_chars)
        while len(remaining) > 1:
            omitted_chars = len(_omission_note(dropped_count)) if dropped_count else 0
            if fixed_chars + omitted_chars + sum(remaining_chars) <= limit:
                break
            dropped_count += len(remaining[0])
            remaining.pop(0)
            remaining_chars.pop(0)

        if dropped_count == 0:
            return [*fixed, *messages]

        note = {"role": "system", "content": _omission_note(dropped_count)}
        kept_messages = [message for group in remaining for message in group]
        return [*fixed, note, *system_messages, *kept_messages]

    def _record_tool_result(
        self,
        messages: list[dict[str, Any]],
        session_id: str,
        turn: int,
        call: ToolCall,
        result: ExecutionResult,
    ) -> None:
        """回填一条工具结果：追加内存消息、写存储与 tool_call_log（不发事件）。"""
        tool_message: dict[str, Any] = {
            "role": "tool",
            "tool_call_id": call.id,
            "content": result.text,
        }
        messages.append(tool_message)
        self.store.append_message(session_id, tool_message)
        self.store.append_tool_log(session_id, turn, call, result)

    def _pair_unstarted_calls(
        self,
        messages: list[dict[str, Any]],
        session_id: str,
        turn: int,
        calls: list[ToolCall],
    ) -> None:
        """为已发出 tool_calls 但尚未开始的调用补写占位消息与日志（不发事件）。"""
        for call in calls:
            self._record_tool_result(
                messages, session_id, turn, call, _failure_result(_ABORTED_TOOL_TEXT)
            )

    def _unavailable_reason(
        self, call: ToolCall, offered_names: set[str] | None
    ) -> str | None:
        """返回工具不可执行的原因文本；可执行时返回 None。

        注册表里没有该工具时返回“工具不存在”；工具存在但调用方未向模型提供
        （``tools=[]`` 或名单未包含）时返回“工具不可用”。两种情况都不执行。
        """
        if self.registry.get(call.name) is None:
            return f"工具不存在：{call.name}"
        if offered_names is not None and call.name not in offered_names:
            return f"工具不可用：当前未向模型提供该工具：{call.name}"
        return None

    def _finish_before_current_call(
        self,
        messages: list[dict[str, Any]],
        session_id: str,
        turn: int,
        calls: list[ToolCall],
        index: int,
        reason: str,
        total: dict[str, int],
    ) -> Event:
        """当前调用尚未开始时终止：配对当前及后继调用并发 done，不发工具事件。"""
        self._pair_unstarted_calls(messages, session_id, turn, calls[index:])
        return self._done_event(session_id, turn, reason, total)

    def _finish_after_current_call(
        self,
        messages: list[dict[str, Any]],
        session_id: str,
        turn: int,
        calls: list[ToolCall],
        index: int,
        reason: str,
        total: dict[str, int],
    ) -> list[Event]:
        """当前调用已发 tool_call 事件后终止：补占位结果并配对后继调用。

        返回要依次发出的事件：当前调用的占位 ``tool_result`` 与终止 ``done``；
        后继调用只补写配对消息与 tool_call_log，不再发事件。
        """
        call = calls[index]
        result = _failure_result(_ABORTED_TOOL_TEXT)
        self._record_tool_result(messages, session_id, turn, call, result)
        self._pair_unstarted_calls(messages, session_id, turn, calls[index + 1 :])
        return [
            self._tool_result_event(session_id, turn, call, result),
            self._done_event(session_id, turn, reason, total),
        ]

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
        P3 起 ``max_turns`` 用尽后关闭工具再请求一次最终回答；模型仍要工具或返回
        空响应则 ``done(max_turns)``。每次 run 开始都会复位事件序号、取消标志与
        重复/无进展计数。
        """
        self._seq = 0
        self._cancel = False
        deadline = time.monotonic() + TASK_TIMEOUT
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
            offered_names: set[str] | None = (
                None
                if tools is None
                else {str(schema["function"]["name"]) for schema in schemas}
            )
            total: dict[str, int] = {key: 0 for key in _USAGE_KEYS}
            rounds = 0
            empty_retries = 0
            call_counts: dict[tuple[str, str], int] = {}
            consecutive_failures = 0

            while True:
                # 取消优先于开始下一轮；总时长在每次模型请求前检查。
                if self._cancel:
                    yield self._done_event(active_session_id, turn, "cancelled", total)
                    return
                if time.monotonic() >= deadline:
                    yield self._done_event(active_session_id, turn, "timeout", total)
                    return

                turn += 1
                tools_exhausted = rounds >= self.config.max_turns
                allowed = [] if tools_exhausted else schemas
                yield self._event("thinking", active_session_id, turn, phase="start")
                content = ""
                reasoning_parts: list[str] = []
                calls: list[ToolCall] = []
                usage: dict[str, int] | None = None
                finish_reason: str | None = None

                stream = self.model.stream(self._prepare(messages), allowed)
                try:
                    while True:
                        if self._cancel:
                            yield self._done_event(
                                active_session_id, turn, "cancelled", total
                            )
                            return
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            yield self._done_event(
                                active_session_id, turn, "timeout", total
                            )
                            return
                        try:
                            async with asyncio.timeout(remaining):
                                item = await anext(stream)
                        except StopAsyncIteration:
                            break
                        except TimeoutError:
                            yield self._done_event(
                                active_session_id, turn, "timeout", total
                            )
                            return
                        if self._cancel:
                            yield self._done_event(
                                active_session_id, turn, "cancelled", total
                            )
                            return
                        if item.kind == "text":
                            content += item.text
                            yield self._event(
                                "message",
                                active_session_id,
                                turn,
                                delta=item.text,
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
                finally:
                    aclose = getattr(stream, "aclose", None)
                    if callable(aclose):
                        await aclose()

                if self._cancel:
                    yield self._done_event(active_session_id, turn, "cancelled", total)
                    return

                assistant: dict[str, Any] = {"role": "assistant", "content": content}
                if reasoning_parts:
                    assistant["reasoning_content"] = "".join(reasoning_parts)
                if usage:
                    for key in _USAGE_KEYS:
                        total[key] += int(usage.get(key) or 0)
                yield self._event(
                    "thinking", active_session_id, turn, phase="end", usage=usage
                )

                if self._cancel:
                    yield self._done_event(active_session_id, turn, "cancelled", total)
                    return

                # 工具轮次用尽：本次为无工具最终请求；仍要工具或空响应都算 max_turns。
                if tools_exhausted:
                    if calls or not content.strip():
                        yield self._done_event(
                            active_session_id, turn, "max_turns", total
                        )
                        return
                    messages.append(assistant)
                    self.store.append_message(active_session_id, assistant)
                    yield self._done_event(active_session_id, turn, "completed", total)
                    return

                # 保守拦截：被长度截断的工具调用一个都不执行，也不写不完整的助手消息。
                # 轮次用尽的无工具请求已在上面按 max_turns 处理。
                if finish_reason == "length" and calls:
                    yield self._event(
                        "error",
                        active_session_id,
                        turn,
                        code="model_error",
                        message=_LENGTH_ERROR_MESSAGE,
                    )
                    return

                # 空响应：重试一次；仍为空则 error(empty_response)。
                if not calls and not content.strip():
                    if empty_retries >= EMPTY_RETRY:
                        yield self._event(
                            "error",
                            active_session_id,
                            turn,
                            code="empty_response",
                            message=_EMPTY_RESPONSE_MESSAGE,
                        )
                        return
                    empty_retries += 1
                    continue
                empty_retries = 0

                if not calls:
                    messages.append(assistant)
                    self.store.append_message(active_session_id, assistant)
                    yield self._done_event(active_session_id, turn, "completed", total)
                    return

                assistant["tool_calls"] = [call.as_message() for call in calls]
                messages.append(assistant)
                self.store.append_message(active_session_id, assistant)

                for index, call in enumerate(calls):
                    # 检查点：每次工具调用前检查取消与总时长；未开始时调用不发事件。
                    if self._cancel:
                        yield self._finish_before_current_call(
                            messages,
                            active_session_id,
                            turn,
                            calls,
                            index,
                            "cancelled",
                            total,
                        )
                        return
                    if time.monotonic() >= deadline:
                        yield self._finish_before_current_call(
                            messages,
                            active_session_id,
                            turn,
                            calls,
                            index,
                            "timeout",
                            total,
                        )
                        return

                    yield self._event(
                        "tool_call",
                        active_session_id,
                        turn,
                        call_id=call.id,
                        name=call.name,
                        arguments=call.arguments_event(),
                    )

                    # 事件发出后、执行前再检查：已发 tool_call 的调用占位结果要发事件。
                    if self._cancel:
                        for event in self._finish_after_current_call(
                            messages,
                            active_session_id,
                            turn,
                            calls,
                            index,
                            "cancelled",
                            total,
                        ):
                            yield event
                        return
                    if time.monotonic() >= deadline:
                        for event in self._finish_after_current_call(
                            messages,
                            active_session_id,
                            turn,
                            calls,
                            index,
                            "timeout",
                            total,
                        ):
                            yield event
                        return

                    call_key = (call.name, _normalize_arguments(call.arguments))
                    count = call_counts.get(call_key, 0) + 1
                    call_counts[call_key] = count
                    if count >= REPEAT_TERMINATE_AT:
                        # 第 4 次重复：已发 tool_call，补占位 tool_result 后终止。
                        for event in self._finish_after_current_call(
                            messages,
                            active_session_id,
                            turn,
                            calls,
                            index,
                            "loop_detected",
                            total,
                        ):
                            yield event
                        return

                    if count == REPEAT_REFUSE_AT:
                        result = _failure_result(
                            f"重复调用：{call.name} 的相同参数调用第 "
                            f"{REPEAT_REFUSE_AT} 次出现，已拒绝执行"
                        )
                    else:
                        unavailable = self._unavailable_reason(call, offered_names)
                        if unavailable is not None:
                            result = _failure_result(unavailable)
                        else:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                for event in self._finish_after_current_call(
                                    messages,
                                    active_session_id,
                                    turn,
                                    calls,
                                    index,
                                    "timeout",
                                    total,
                                ):
                                    yield event
                                return
                            try:
                                result = await asyncio.wait_for(
                                    self.executor.execute(call, self.config.mode),
                                    timeout=remaining,
                                )
                            except TimeoutError:
                                for event in self._finish_after_current_call(
                                    messages,
                                    active_session_id,
                                    turn,
                                    calls,
                                    index,
                                    "timeout",
                                    total,
                                ):
                                    yield event
                                return

                    self._record_tool_result(
                        messages, active_session_id, turn, call, result
                    )
                    yield self._tool_result_event(active_session_id, turn, call, result)

                    # 检查点：每个工具结果后检查取消；再统计连续失败/空结果。
                    if self._cancel:
                        self._pair_unstarted_calls(
                            messages, active_session_id, turn, calls[index + 1 :]
                        )
                        yield self._done_event(
                            active_session_id, turn, "cancelled", total
                        )
                        return

                    if result.status != "ok" or not result.text.strip():
                        consecutive_failures += 1
                    else:
                        consecutive_failures = 0
                    if consecutive_failures >= NO_PROGRESS_LIMIT:
                        self._pair_unstarted_calls(
                            messages, active_session_id, turn, calls[index + 1 :]
                        )
                        yield self._done_event(
                            active_session_id, turn, "no_progress", total
                        )
                        return

                rounds += 1
        except asyncio.CancelledError:
            # 外部取消属于 BaseException 语义：不吞掉、不转事件，交给调用方处理。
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
