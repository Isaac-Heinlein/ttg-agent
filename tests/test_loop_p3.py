"""Agent 核心循环的 P3 单测：轮次、空响应、重复/无进展、超时、取消、裁剪与 /compact。

全部使用假模型与内存或临时 SQLite 存储，不调用真实 API、不读取 .env。
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import threading
import time
from collections.abc import AsyncIterator
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeModel, make_usage

from agent import loop as loop_module
from agent.config import Config
from agent.events import Event
from agent.executor import ExecutionResult, Executor, ToolError, ToolTimeout
from agent.loop import (
    CONTEXT_CHAR_LIMIT,
    SYSTEM_PROMPT,
    TASK_TIMEOUT,
    Agent,
    ModelProtocol,
)
from agent.model import ModelError, StreamItem, ToolCall
from agent.registry import ToolRegistry, ToolSpec, discover_tools
from agent.storage import MemoryStore, SQLiteStore, Store, ToolLogEntry

# ---------------------------------------------------------------------------
# 通用脚手架
# ---------------------------------------------------------------------------


def make_config(
    *,
    max_turns: int = 8,
    mode: str = "workspace",
    thinking: str = "high",
    api_key: str = "test-key",
) -> Config:
    """构造测试配置，可按需覆盖 max_turns、权限模式、思考档位与 API Key。"""
    return Config(
        model="fake-model",
        base_url="https://example.test",
        api_key=api_key,
        thinking=thinking,
        mode=mode,
        max_turns=max_turns,
    )


TEST_CONFIG = make_config()


def stream_items(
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


class ActionModel:
    """按动作脚本回放的假模型：StreamItem 直接产出，可调用对象先执行。

    动作里可以放 ``lambda: agent.cancel()`` 在流中触发取消，或放
    ``lambda: asyncio.sleep(...)`` 模拟慢速模型流；同时记录 stream/complete 请求。
    """

    def __init__(
        self,
        script: list[list[Any]],
        *,
        complete_script: list[str] | None = None,
    ) -> None:
        """保存动作脚本与可选摘要脚本，并初始化请求记录。"""
        self.script = script
        self.calls: list[list[dict[str, Any]]] = []
        self.tool_schemas: list[list[dict[str, Any]]] = []
        self.complete_script: list[str] = list(complete_script or [])
        self.complete_calls: list[list[dict[str, Any]]] = []
        self.thinking = "high"

    def set_thinking(self, level: str) -> None:
        """切换假模型的思考档位。"""
        self.thinking = level

    async def complete(self, messages: list[dict[str, Any]]) -> str:
        """非流式摘要接口：记录请求并返回下一条摘要脚本。"""
        self.complete_calls.append(deepcopy(messages))
        if not self.complete_script:
            raise AssertionError("ActionModel complete 脚本已耗尽，没有下一条摘要")
        return self.complete_script.pop(0)

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> AsyncIterator[StreamItem]:
        """记录请求，依次执行动作并产出 StreamItem。"""
        self.calls.append(deepcopy(messages))
        self.tool_schemas.append(deepcopy(tool_schemas))
        if not self.script:
            raise AssertionError("ActionModel 脚本已耗尽，没有下一条响应")
        actions = self.script.pop(0)
        for action in actions:
            if isinstance(action, StreamItem):
                yield action
            elif callable(action):
                outcome = action()
                if inspect.isawaitable(outcome):
                    await outcome


class RaisingStreamModel:
    """stream 首次调用即抛出预设异常的假模型（不带 complete）。"""

    def __init__(self, error: BaseException) -> None:
        """保存要抛出的异常并初始化请求记录。"""
        self.error = error
        self.calls: list[list[dict[str, Any]]] = []
        self.tool_schemas: list[list[dict[str, Any]]] = []

    async def stream(
        self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]
    ) -> AsyncIterator[StreamItem]:
        """记录请求后立即抛出预设异常，保持异步生成器形态。"""
        self.calls.append(deepcopy(messages))
        self.tool_schemas.append(deepcopy(tool_schemas))
        raise self.error
        yield StreamItem(kind="end")


class NoCompleteModel:
    """只有 stream、没有 complete 方法的假模型，用于验证 compact 的错误处理。"""

    def __init__(self) -> None:
        """初始化请求记录。"""
        self.calls: list[list[dict[str, Any]]] = []

    async def stream(
        self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]
    ) -> AsyncIterator[StreamItem]:
        """记录请求并直接返回空响应。"""
        self.calls.append(deepcopy(messages))
        yield StreamItem(kind="end")


class FailingCompleteModel(FakeModel):
    """complete 抛出预设异常的假模型。"""

    def __init__(self, error: BaseException) -> None:
        """保存异常并初始化空的流式脚本。"""
        super().__init__([])
        self.error = error

    async def complete(self, messages: list[dict[str, Any]]) -> str:
        """记录请求后抛出预设异常。"""
        self.complete_calls.append(deepcopy(messages))
        raise self.error


def make_agent(
    model: ModelProtocol,
    *,
    store: Store | None = None,
    config: Config | None = None,
    registry: ToolRegistry | None = None,
    executor: Executor | None = None,
) -> Agent:
    """用测试配置与真实执行器组装 Agent；存储缺省为 MemoryStore。"""
    resolved_registry = discover_tools() if registry is None else registry
    resolved_store = MemoryStore() if store is None else store
    resolved_config = TEST_CONFIG if config is None else config
    resolved_executor = Executor(resolved_registry) if executor is None else executor
    return Agent(
        model=model,
        registry=resolved_registry,
        executor=resolved_executor,
        store=resolved_store,
        config=resolved_config,
    )


async def collect_events(
    agent: Agent,
    prompt: str,
    *,
    history: list[dict[str, Any]] | None = None,
    tools: list[str] | None = None,
    session_id: str | None = None,
) -> list[Event]:
    """消费 Agent.run，把事件收集成列表便于断言。"""
    return [
        event
        async for event in agent.run(
            prompt, history=history, tools=tools, session_id=session_id
        )
    ]


async def test_length_truncated_tool_calls_with_tools_empty_still_error() -> None:
    """tools=[] 且轮次未用尽时，length 截断的工具调用也不得落库和回填结果。"""
    call = ToolCall(id="call_len", name="calculator", arguments='{"expression": "1+1"}')
    model = FakeModel(
        [
            stream_items(
                texts=("半截回答",),
                tool_calls=(call,),
                usage=make_usage(20, 5),
                finish_reason="length",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(
        agent, "算一下", tools=[], session_id="sess-len-empty"
    )

    assert events[-1].type == "error"
    assert events[-1].data["code"] == "model_error"
    assert events[-1].data["message"] == "模型响应因长度限制被截断，工具调用未执行"
    assert all(event.type != "tool_call" for event in events)
    assert model.tool_schemas == [[]]
    assert store.messages["sess-len-empty"] == [{"role": "user", "content": "算一下"}]
    assert store.tool_logs["sess-len-empty"] == []


async def collect_timely(
    agent: Agent,
    prompt: str,
    *,
    timeout: float = 2.0,
    session_id: str | None = None,
) -> tuple[list[Event], float]:
    """在限定时间内收集事件并返回耗时，用于验证超时终止及时返回。"""
    started = time.monotonic()
    events = await asyncio.wait_for(
        collect_events(agent, prompt, session_id=session_id), timeout=timeout
    )
    return events, time.monotonic() - started


async def wait_for_event(events: list[Event], event_type: str) -> None:
    """轮询等待事件被收集到，用于外部取消测试的确定性时序。"""
    for _ in range(200):
        if any(event.type == event_type for event in events):
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"等待事件超时：{event_type}")


def assert_stream_invariants(events: list[Event], *, terminal: str) -> None:
    """校验事件流公共不变量：seq 连续、session 一致、终态唯一且置尾、可 JSON 序列化。"""
    assert events, "事件流不应为空"
    assert [event.seq for event in events] == list(range(1, len(events) + 1))
    session_id = events[0].session_id
    assert all(event.session_id == session_id for event in events)
    assert all(event.ts > 1_000_000_000_000 for event in events), "ts 应为毫秒时间戳"
    for event in events:
        restored = json.loads(event.to_json())
        assert restored["type"] == event.type
        assert restored["seq"] == event.seq

    terminals = [event for event in events if event.type in ("done", "error")]
    assert len(terminals) == 1, "done 与 error 必须且只能出现一次"
    assert events[-1] is terminals[0], "最后一条事件必须是 done 或 error"
    assert terminals[0].type == terminal

    for index, event in enumerate(events):
        if event.type == "tool_call":
            assert index + 1 < len(events), "tool_call 后必须紧跟 tool_result"
            result = events[index + 1]
            assert result.type == "tool_result"
            assert result.data["call_id"] == event.data["call_id"]
            assert result.data["name"] == event.data["name"]
            assert result.turn == event.turn


def tool_result_for(events: list[Event], call_id: str) -> Event:
    """按 call_id 找到唯一的 tool_result 事件。"""
    matches = [
        event
        for event in events
        if event.type == "tool_result" and event.data["call_id"] == call_id
    ]
    assert len(matches) == 1, f"call_id={call_id} 的 tool_result 应恰好出现一次"
    return matches[0]


def event_call_ids(events: list[Event], event_type: str) -> list[str]:
    """按出现顺序返回某类工具事件（tool_call/tool_result）的 call_id 列表。"""
    return [str(event.data["call_id"]) for event in events if event.type == event_type]


def assert_tool_messages_paired(messages: list[dict[str, Any]]) -> None:
    """校验消息列表里每个助手 tool_calls 都有按序配对的 tool 消息，且不拆组。"""
    pending: list[str] = []
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            assert not pending, "上一个助手消息的 tool_calls 尚未配对完"
            raw_calls = message.get("tool_calls")
            pending = (
                [str(call["id"]) for call in raw_calls]
                if isinstance(raw_calls, list)
                else []
            )
        elif role == "tool":
            assert pending, "出现没有对应 tool_calls 的 tool 消息"
            assert message.get("tool_call_id") == pending.pop(0)
        else:
            assert not pending, "tool_calls 与 tool 消息之间夹了其他消息"
    assert not pending, "存在未配对的 tool_calls"


def assert_termination_pairing(
    events: list[Event],
    messages: list[dict[str, Any]],
    tool_logs: list[ToolLogEntry],
    *,
    terminal_reason: str,
) -> None:
    """终止后配对不变量：事件配对、消息配对、每个 tool 消息都有对应日志。

    未执行的调用只补消息与日志、不发事件，因此事件 call_id 是消息 call_id 的子集。
    """
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == terminal_reason
    assert_tool_messages_paired(messages)
    call_ids = event_call_ids(events, "tool_call")
    result_ids = event_call_ids(events, "tool_result")
    assert call_ids == result_ids, "每个 tool_call 事件必须有同 call_id 的 tool_result"
    message_ids = [
        str(message["tool_call_id"])
        for message in messages
        if message.get("role") == "tool"
    ]
    log_ids = [entry.call.id for entry in tool_logs]
    assert message_ids == log_ids, "tool 消息与 tool_call_log 必须一一对应"
    assert set(call_ids) <= set(message_ids)


def message_chars(message: dict[str, Any]) -> int:
    """按规格估算单条消息字符数：content + reasoning_content + tool_calls JSON。"""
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


# ---------------------------------------------------------------------------
# 测试工具工厂
# ---------------------------------------------------------------------------


def make_registry(*specs: ToolSpec) -> ToolRegistry:
    """构造只含指定工具的独立注册表，不污染全局 default_registry。"""
    registry = ToolRegistry()
    for spec in specs:
        registry.register(spec)
    return registry


def echo_tool(calls: list[tuple[int, int]]) -> ToolSpec:
    """构造记录调用次数的 echo 工具：返回 a+b。"""

    def handler(a: int = 0, b: int = 0) -> str:
        calls.append((a, b))
        return str(a + b)

    return ToolSpec(
        name="echo",
        description="回显两个整数之和，测试用。",
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": [],
        },
        handler=handler,
    )


def result_tool(name: str, text: str) -> ToolSpec:
    """构造始终返回固定文本的测试工具。"""

    def handler() -> str:
        return text

    return ToolSpec(
        name=name,
        description="返回固定文本的测试工具。",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=handler,
    )


def probe_tool(kind: str, *, name: str = "probe") -> ToolSpec:
    """构造按预设方式返回结果的测试工具。

    ``kind``：``error`` 抛 ToolError；``timeout`` 抛 ToolTimeout；``denied`` 为写
    工具（默认无确认回调 → denied）；``empty`` 返回空文本；``ok`` 返回非空文本。
    """

    def handler(value: int) -> str:
        if kind == "error":
            raise ToolError(f"故意失败：{value}")
        if kind == "timeout":
            raise ToolTimeout(f"故意超时：{value}")
        if kind == "empty":
            return ""
        return f"结果：{value}"

    return ToolSpec(
        name=name,
        description="按预设方式返回失败、空文本或成功结果的测试工具。",
        parameters={
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
        },
        permission="write" if kind == "denied" else "read",
        handler=handler,
    )


def blocking_tool(release: threading.Event, *, name: str = "slow") -> ToolSpec:
    """构造阻塞到 release 被设置的测试工具，用于工具执行总超时场景。"""

    def handler() -> str:
        release.wait(timeout=5.0)
        return f"{name} 完成"

    return ToolSpec(
        name=name,
        description="阻塞等待释放的测试工具。",
        parameters={"type": "object", "properties": {}, "required": []},
        timeout=10.0,
        handler=handler,
    )


def cancelling_tool(holder: list[Agent], *, name: str = "canceller") -> ToolSpec:
    """构造执行时调用 ``agent.cancel()`` 的测试工具，用于取消与配对场景。"""

    def handler() -> str:
        holder[0].cancel()
        return "已执行并请求取消"

    return ToolSpec(
        name=name,
        description="执行时请求取消当前任务的测试工具。",
        parameters={"type": "object", "properties": {}, "required": []},
        handler=handler,
    )


def tool_call_list(calls: list[ToolCall]) -> list[dict[str, Any]]:
    """把工具调用列表转成助手消息里的 tool_calls 结构。"""
    return [call.as_message() for call in calls]


# ---------------------------------------------------------------------------
# 常量与 max_turns
# ---------------------------------------------------------------------------


def test_p3_module_constants_match_spec() -> None:
    """模块常量与规格一致：任务总时长 120 秒、上下文阈值 24000 字符。"""
    assert TASK_TIMEOUT == 120.0
    assert CONTEXT_CHAR_LIMIT == 24000
    assert loop_module.TASK_TIMEOUT == 120.0
    assert loop_module.CONTEXT_CHAR_LIMIT == 24000
    assert TEST_CONFIG.max_turns == 8


async def test_max_turns_zero_sends_no_tools_and_completes_with_text() -> None:
    """max_turns=0：首轮不带 tools；模型直接给正文 → done(completed)。"""
    usage = make_usage(10, 4)
    model = FakeModel([stream_items(texts=("直接回答",), usage=usage)])
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(max_turns=0))

    events = await collect_events(agent, "不用工具", session_id="sess-mt0-text")
    assert_stream_invariants(events, terminal="done")
    assert model.tool_schemas == [[]]
    assert events[-1].data == {"reason": "completed", "turns": 1, "usage": usage}
    assert store.messages["sess-mt0-text"] == [
        {"role": "user", "content": "不用工具"},
        {"role": "assistant", "content": "直接回答"},
    ]


async def test_max_turns_zero_tool_calls_end_as_max_turns_without_side_effects() -> (
    None
):
    """max_turns=0 首轮仍返回 tool_calls：不执行、不写消息/日志、不发工具事件。"""
    usage = make_usage(12, 6)
    call = ToolCall(id="call_mt0", name="calculator", arguments='{"expression": "1+1"}')
    model = FakeModel(
        [
            stream_items(
                texts=("想调用工具",),
                tool_calls=(call,),
                usage=usage,
                finish_reason="tool_calls",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(max_turns=0))

    events = await collect_events(agent, "算一下", session_id="sess-mt0-calls")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == [
        "thinking",
        "message",
        "thinking",
        "done",
    ]
    assert events[-1].data == {"reason": "max_turns", "turns": 1, "usage": usage}
    assert model.tool_schemas == [[]]
    assert len(model.calls) == 1
    assert event_call_ids(events, "tool_call") == []
    assert event_call_ids(events, "tool_result") == []
    assert store.messages["sess-mt0-calls"] == [{"role": "user", "content": "算一下"}]
    assert store.tool_logs["sess-mt0-calls"] == []


async def test_max_turns_zero_empty_response_ends_max_turns_without_retry() -> None:
    """max_turns=0 首轮空响应：直接 done(max_turns)，不重试、不存空助手消息。"""
    usage = make_usage(8, 0)
    model = FakeModel([stream_items(usage=usage)])
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(max_turns=0))

    events = await collect_events(agent, "空响应", session_id="sess-mt0-empty")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == ["thinking", "thinking", "done"]
    assert events[-1].data == {"reason": "max_turns", "turns": 1, "usage": usage}
    assert len(model.calls) == 1, "轮次用尽后的空响应不得重试"
    assert model.tool_schemas == [[]]
    assert store.messages["sess-mt0-empty"] == [{"role": "user", "content": "空响应"}]


async def test_max_turns_one_executes_one_batch_then_answers_without_tools() -> None:
    """max_turns=1：一轮工具后下一请求 tools 为空；模型基于结果作答 → completed。"""
    first_usage = make_usage(30, 8)
    second_usage = make_usage(40, 6)
    call = ToolCall(
        id="call_calc", name="calculator", arguments='{"expression": "6*7"}'
    )
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call,),
                usage=first_usage,
                finish_reason="tool_calls",
            ),
            stream_items(texts=("答案是 42。",), usage=second_usage),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(max_turns=1))
    all_schemas = discover_tools().schemas(None)

    events = await collect_events(agent, "算 6*7", session_id="sess-mt1-ok")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "thinking",
        "message",
        "thinking",
        "done",
    ]
    assert [event.turn for event in events] == [1, 1, 1, 1, 2, 2, 2, 2]
    assert events[-1].data == {
        "reason": "completed",
        "turns": 2,
        "usage": {
            "prompt_tokens": 70,
            "completion_tokens": 14,
            "total_tokens": 84,
        },
    }
    assert model.tool_schemas == [all_schemas, []], "轮次用尽后的请求不得带 tools"
    assert model.calls[1][-1] == {
        "role": "tool",
        "tool_call_id": "call_calc",
        "content": "42",
    }
    assert [message["role"] for message in store.messages["sess-mt1-ok"]] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert_tool_messages_paired(store.messages["sess-mt1-ok"])


async def test_max_turns_one_second_round_tool_calls_end_as_max_turns() -> None:
    """max_turns=1：无工具请求仍返回 tool_calls → done(max_turns)，不执行不落库。"""
    first_usage = make_usage(30, 8)
    second_usage = make_usage(35, 9)
    call = ToolCall(
        id="call_calc", name="calculator", arguments='{"expression": "2+2"}'
    )
    stray = ToolCall(id="call_stray", name="now", arguments="{}")
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call,), usage=first_usage, finish_reason="tool_calls"
            ),
            stream_items(
                tool_calls=(stray,),
                usage=second_usage,
                finish_reason="tool_calls",
            ),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(max_turns=1))

    events = await collect_events(agent, "算 2+2", session_id="sess-mt1-calls")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "thinking",
        "thinking",
        "done",
    ]
    assert events[-1].data == {
        "reason": "max_turns",
        "turns": 2,
        "usage": {
            "prompt_tokens": 65,
            "completion_tokens": 17,
            "total_tokens": 82,
        },
    }
    assert event_call_ids(events, "tool_call") == ["call_calc"]
    assert len(model.calls) == 2
    assert model.tool_schemas[1] == []
    stored = store.messages["sess-mt1-calls"]
    assert [message["role"] for message in stored] == ["user", "assistant", "tool"]
    assert stored[1]["tool_calls"] == tool_call_list([call])
    assert [entry.call.id for entry in store.tool_logs["sess-mt1-calls"]] == [
        "call_calc"
    ]
    assert all("call_stray" not in str(message) for message in stored)


async def test_max_turns_one_second_round_empty_ends_as_max_turns() -> None:
    """max_turns=1：无工具请求返回空响应 → done(max_turns)，不重试不报错。"""
    first_usage = make_usage(20, 5)
    second_usage = make_usage(25, 0)
    call = ToolCall(
        id="call_calc", name="calculator", arguments='{"expression": "3+3"}'
    )
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call,), usage=first_usage, finish_reason="tool_calls"
            ),
            stream_items(usage=second_usage),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(max_turns=1))

    events = await collect_events(agent, "算 3+3", session_id="sess-mt1-empty")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "thinking",
        "thinking",
        "done",
    ]
    assert events[-1].data == {
        "reason": "max_turns",
        "turns": 2,
        "usage": {
            "prompt_tokens": 45,
            "completion_tokens": 5,
            "total_tokens": 50,
        },
    }
    assert len(model.calls) == 2, "无工具请求的空响应不得重试"
    assert [message["role"] for message in store.messages["sess-mt1-empty"]] == [
        "user",
        "assistant",
        "tool",
    ]


async def test_max_turns_two_allows_two_batches_then_final_request() -> None:
    """max_turns=2：前两轮带工具、第三轮 tools 为空，最终回答正常完成。"""
    now_call = ToolCall(id="call_now", name="now", arguments="{}")
    calc_call = ToolCall(
        id="call_calc", name="calculator", arguments='{"expression": "5*5"}'
    )
    model = FakeModel(
        [
            stream_items(
                tool_calls=(now_call,),
                usage=make_usage(10, 2),
                finish_reason="tool_calls",
            ),
            stream_items(
                tool_calls=(calc_call,),
                usage=make_usage(11, 2),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("完成了。",), usage=make_usage(12, 3)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(max_turns=2))

    events = await collect_events(agent, "先看时间再算 5*5", session_id="sess-mt2")
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    assert events[-1].data["turns"] == 3
    assert [len(schemas) > 0 for schemas in model.tool_schemas] == [
        True,
        True,
        False,
    ]
    assert model.tool_schemas[2] == []
    assert event_call_ids(events, "tool_call") == ["call_now", "call_calc"]
    stored = store.messages["sess-mt2"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert_tool_messages_paired(stored)


async def test_default_max_turns_eight_allows_multiple_tool_rounds() -> None:
    """默认 max_turns=8：多轮（3 轮）工具调用正常完成，请求始终带工具。"""
    calls = [
        ToolCall(id="call_1", name="now", arguments="{}"),
        ToolCall(id="call_2", name="calculator", arguments='{"expression": "1+1"}'),
        ToolCall(id="call_3", name="calculator", arguments='{"expression": "2+2"}'),
    ]
    model = FakeModel(
        [
            stream_items(
                tool_calls=(calls[0],),
                usage=make_usage(10, 1),
                finish_reason="tool_calls",
            ),
            stream_items(
                tool_calls=(calls[1],),
                usage=make_usage(11, 1),
                finish_reason="tool_calls",
            ),
            stream_items(
                tool_calls=(calls[2],),
                usage=make_usage(12, 1),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("三轮结束。",), usage=make_usage(13, 2)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)
    assert agent.config.max_turns == 8

    events = await collect_events(agent, "三轮工具任务", session_id="sess-mt8")
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    assert events[-1].data["turns"] == 4
    assert all(schemas for schemas in model.tool_schemas), "未用尽轮次时请求应带工具"
    assert event_call_ids(events, "tool_call") == ["call_1", "call_2", "call_3"]
    assert_tool_messages_paired(store.messages["sess-mt8"])


# ---------------------------------------------------------------------------
# 空响应
# ---------------------------------------------------------------------------


async def test_empty_response_retries_once_then_completes() -> None:
    """空响应重试一次后成功：turn 递增、无空助手消息落库、用量累计。"""
    first_usage = make_usage(10, 0)
    second_usage = make_usage(12, 5)
    model = FakeModel(
        [
            stream_items(usage=first_usage),
            stream_items(texts=("重试后的回答",), usage=second_usage),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "空响应重试", session_id="sess-empty-retry")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "thinking",
        "message",
        "thinking",
        "done",
    ]
    assert [event.turn for event in events] == [1, 1, 2, 2, 2, 2]
    assert events[1].data == {"phase": "end", "usage": first_usage}
    assert events[4].data == {"phase": "end", "usage": second_usage}
    assert events[-1].data == {
        "reason": "completed",
        "turns": 2,
        "usage": {
            "prompt_tokens": 22,
            "completion_tokens": 5,
            "total_tokens": 27,
        },
    }
    assert len(model.calls) == 2
    assert model.calls[0] == model.calls[1], "重试请求应与首次请求完全一致"
    assert store.messages["sess-empty-retry"] == [
        {"role": "user", "content": "空响应重试"},
        {"role": "assistant", "content": "重试后的回答"},
    ]


async def test_reasoning_only_response_counts_as_empty_and_retries() -> None:
    """只有 reasoning_content、无正文也无 tool_calls：按空响应重试，不保存助手消息。"""
    model = FakeModel(
        [
            stream_items(reasoning=("只想不说",), usage=make_usage(9, 3)),
            stream_items(texts=("补上的回答",), usage=make_usage(10, 4)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "只想不说", session_id="sess-empty-reason")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "thinking",
        "thinking",
        "message",
        "thinking",
        "done",
    ]
    assert events[-1].data["turns"] == 2
    assert store.messages["sess-empty-reason"] == [
        {"role": "user", "content": "只想不说"},
        {"role": "assistant", "content": "补上的回答"},
    ]


async def test_two_consecutive_empty_responses_end_with_empty_response_error() -> None:
    """连续两次空响应 → error(empty_response)，不存空助手消息、不再请求。"""
    first_usage = make_usage(10, 0)
    second_usage = make_usage(11, 0)
    model = FakeModel(
        [
            stream_items(usage=first_usage),
            stream_items(usage=second_usage),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "两次都空", session_id="sess-empty-error")
    assert_stream_invariants(events, terminal="error")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "thinking",
        "thinking",
        "error",
    ]
    assert [event.turn for event in events] == [1, 1, 2, 2, 2]
    error = events[-1].data
    assert error["code"] == "empty_response"
    assert "空响应" in error["message"]
    assert len(model.calls) == 2
    assert store.messages["sess-empty-error"] == [
        {"role": "user", "content": "两次都空"}
    ]
    assert store.tool_logs["sess-empty-error"] == []


async def test_tools_disabled_by_caller_empty_response_retries_then_errors() -> None:
    """tools=[] 且轮次未用尽：空响应仍重试一次，再空才 error(empty_response)。"""
    model = FakeModel(
        [
            stream_items(usage=make_usage(10, 0)),
            stream_items(usage=make_usage(11, 0)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(
        agent, "调用方禁用工具", tools=[], session_id="sess-tools-empty"
    )
    assert_stream_invariants(events, terminal="error")
    assert events[-1].data["code"] == "empty_response"
    assert len(model.calls) == 2
    assert model.tool_schemas == [[], []]
    assert store.messages["sess-tools-empty"] == [
        {"role": "user", "content": "调用方禁用工具"}
    ]


async def test_tools_disabled_by_caller_tool_calls_fed_back_as_unavailable() -> None:
    """tools=[] 且轮次未用尽：模型仍返回 tool_calls 时不执行，合成“工具不可用”回填。"""
    calls = [
        ToolCall(
            id="call_disabled", name="calculator", arguments='{"expression": "1+1"}'
        )
    ]
    model = FakeModel(
        [
            stream_items(
                tool_calls=(calls[0],),
                usage=make_usage(15, 4),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("工具不可用，直接回答。",), usage=make_usage(16, 5)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(max_turns=8))

    events = await collect_events(
        agent, "禁用工具却调用", tools=[], session_id="sess-tools-calls"
    )
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    assert events[-1].data["turns"] == 2
    result = tool_result_for(events, "call_disabled")
    assert result.data["ok"] is False
    assert result.data["status"] == "error"
    output = result.data["output"]
    assert "工具不可用" in output
    assert "当前未向模型提供该工具" in output
    assert "calculator" in output
    assert model.tool_schemas == [[], []]
    stored = store.messages["sess-tools-calls"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert stored[2]["content"] == output
    logs = store.tool_logs["sess-tools-calls"]
    assert len(logs) == 1
    assert logs[0].result.status == "error"
    assert logs[0].result.elapsed_ms == 0
    assert_tool_messages_paired(stored)


async def test_tools_list_restricts_available_tools_and_rejects_unoffered() -> None:
    """工具名单只向模型提供指定工具；名单外工具被调用时回填“工具不可用”。"""
    offered = ToolCall(
        id="call_offered", name="calculator", arguments='{"expression": "2+3"}'
    )
    unoffered = ToolCall(id="call_unoffered", name="now", arguments="{}")
    model = FakeModel(
        [
            stream_items(
                tool_calls=(offered, unoffered),
                usage=make_usage(20, 5),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("只用计算器算完了。",), usage=make_usage(21, 5)),
        ]
    )
    registry = discover_tools()
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events = await collect_events(
        agent, "只给计算器", tools=["calculator"], session_id="sess-tools-list"
    )
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    assert model.tool_schemas[0] == registry.schemas(["calculator"])
    assert [schema["function"]["name"] for schema in model.tool_schemas[0]] == [
        "calculator"
    ]
    offered_result = tool_result_for(events, "call_offered")
    assert offered_result.data["ok"] is True
    assert offered_result.data["output"] == "5"
    unoffered_result = tool_result_for(events, "call_unoffered")
    assert unoffered_result.data["ok"] is False
    assert unoffered_result.data["status"] == "error"
    assert "工具不可用" in unoffered_result.data["output"]
    assert "now" in unoffered_result.data["output"]
    assert_tool_messages_paired(store.messages["sess-tools-list"])


async def test_empty_response_gets_fresh_retry_after_tool_round() -> None:
    """空响应重试标记在收到非空响应后复位：工具轮之后再次空响应仍可重试一次。"""
    call = ToolCall(
        id="call_calc", name="calculator", arguments='{"expression": "4+4"}'
    )
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call,),
                usage=make_usage(10, 2),
                finish_reason="tool_calls",
            ),
            stream_items(usage=make_usage(11, 0)),
            stream_items(texts=("重试成功。",), usage=make_usage(12, 3)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "工具后空响应", session_id="sess-empty-fresh")
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    assert events[-1].data["turns"] == 3
    assert events[-1].data["usage"] == {
        "prompt_tokens": 33,
        "completion_tokens": 5,
        "total_tokens": 38,
    }
    assert len(model.calls) == 3
    stored = store.messages["sess-empty-fresh"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert stored[-1] == {"role": "assistant", "content": "重试成功。"}
    assert_tool_messages_paired(stored)


async def test_empty_retry_does_not_consume_tool_rounds() -> None:
    """空响应重试不增加 rounds：max_turns=1 时重试后仍能执行一轮工具并最终作答。"""
    call = ToolCall(
        id="call_calc", name="calculator", arguments='{"expression": "7+7"}'
    )
    model = FakeModel(
        [
            stream_items(usage=make_usage(10, 0)),
            stream_items(
                tool_calls=(call,),
                usage=make_usage(11, 2),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("7+7=14。",), usage=make_usage(12, 3)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(max_turns=1))

    events = await collect_events(agent, "重试后工具", session_id="sess-empty-rounds")
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    assert events[-1].data["turns"] == 3
    assert [len(schemas) > 0 for schemas in model.tool_schemas] == [
        True,
        True,
        False,
    ]
    assert event_call_ids(events, "tool_call") == ["call_calc"]
    assert tool_result_for(events, "call_calc").data["output"] == "14"


# ---------------------------------------------------------------------------
# 重复调用
# ---------------------------------------------------------------------------


async def test_repeated_call_normalizes_and_refuses_third() -> None:
    """同一调用（忽略键序与空白）第 3 次拒绝执行：handler 只跑 2 次、日志 3 条。"""
    calls_log: list[tuple[int, int]] = []
    registry = make_registry(echo_tool(calls_log))
    call_1 = ToolCall(id="call_1", name="echo", arguments='{"a": 1, "b": 2}')
    call_2 = ToolCall(id="call_2", name="echo", arguments='{"b":2,"a":1}')
    call_3 = ToolCall(id="call_3", name="echo", arguments='{"a":1,  "b": 2}')
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call_1,),
                usage=make_usage(10, 2),
                finish_reason="tool_calls",
            ),
            stream_items(
                tool_calls=(call_2,),
                usage=make_usage(11, 2),
                finish_reason="tool_calls",
            ),
            stream_items(
                tool_calls=(call_3,),
                usage=make_usage(12, 2),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("换个做法完成了。",), usage=make_usage(13, 3)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events = await collect_events(agent, "重复调用", session_id="sess-repeat-refuse")
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    assert events[-1].data["turns"] == 4
    assert calls_log == [(1, 2), (1, 2)], "第 3 次重复调用不得执行 handler"

    first = tool_result_for(events, "call_1")
    second = tool_result_for(events, "call_2")
    third = tool_result_for(events, "call_3")
    assert first.data["ok"] is True
    assert first.data["output"] == "3"
    assert second.data["ok"] is True
    assert second.data["output"] == "3"
    assert third.data["ok"] is False
    assert third.data["status"] == "error"
    third_output = third.data["output"]
    assert "重复调用" in third_output
    assert "第 3 次出现" in third_output
    assert "已拒绝执行" in third_output

    stored = store.messages["sess-repeat-refuse"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert_tool_messages_paired(stored)
    assert stored[6]["content"] == third_output
    logs = store.tool_logs["sess-repeat-refuse"]
    assert [entry.call.id for entry in logs] == ["call_1", "call_2", "call_3"]
    assert [entry.result.status for entry in logs] == ["ok", "ok", "error"]
    assert logs[2].result.elapsed_ms == 0
    assert logs[2].result.text == third_output
    # 三次重复调用发生在三轮，均未用尽 max_turns=8，工具始终可用。
    assert all(schemas for schemas in model.tool_schemas)


async def test_repeated_call_fourth_occurrence_in_batch_ends_loop_detected() -> None:
    """同一批内第 4 次重复：已发 tool_call → 占位 tool_result → done(loop_detected)。"""
    calls_log: list[tuple[int, int]] = []
    registry = make_registry(echo_tool(calls_log))
    calls = [
        ToolCall(id=f"call_{index}", name="echo", arguments='{"a": 1, "b": 2}')
        for index in range(1, 6)
    ]
    usage = make_usage(30, 9)
    model = FakeModel(
        [
            stream_items(
                tool_calls=tuple(calls),
                usage=usage,
                finish_reason="tool_calls",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events = await collect_events(agent, "五次相同调用", session_id="sess-loop-batch")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "done",
    ]
    assert events[-1].data == {
        "reason": "loop_detected",
        "turns": 1,
        "usage": usage,
    }
    assert calls_log == [(1, 2), (1, 2)], "第 3、4 次重复调用都不得执行 handler"
    assert event_call_ids(events, "tool_call") == [
        "call_1",
        "call_2",
        "call_3",
        "call_4",
    ], "第 5 个未开始调用不得发 tool_call 事件"
    assert event_call_ids(events, "tool_result") == [
        "call_1",
        "call_2",
        "call_3",
        "call_4",
    ]
    fourth = tool_result_for(events, "call_4")
    assert fourth.data["ok"] is False
    assert fourth.data["status"] == "error"
    assert fourth.data["output"] == "任务已终止，此调用未执行"
    assert fourth.data["elapsed_ms"] == 0
    assert len(model.calls) == 1, "loop_detected 后不得再请求模型"

    stored = store.messages["sess-loop-batch"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
        "tool",
        "tool",
    ]
    assert [message["tool_call_id"] for message in stored[2:]] == [
        "call_1",
        "call_2",
        "call_3",
        "call_4",
        "call_5",
    ]
    assert stored[4]["content"] == tool_result_for(events, "call_3").data["output"]
    assert stored[5]["content"] == "任务已终止，此调用未执行"
    assert stored[6]["content"] == "任务已终止，此调用未执行"
    assert_tool_messages_paired(stored)
    logs = store.tool_logs["sess-loop-batch"]
    assert [entry.call.id for entry in logs] == [
        "call_1",
        "call_2",
        "call_3",
        "call_4",
        "call_5",
    ]
    assert [entry.result.status for entry in logs] == [
        "ok",
        "ok",
        "error",
        "error",
        "error",
    ]
    assert [entry.result.elapsed_ms for entry in logs[3:]] == [0, 0]


async def test_repeated_call_fourth_occurrence_across_rounds_ends_loop_detected() -> (
    None
):
    """跨轮第 4 次重复：前三轮正常/拒绝，第 4 轮循环检测终止。"""
    calls_log: list[tuple[int, int]] = []
    registry = make_registry(echo_tool(calls_log))
    usages = [make_usage(10 + index, 2) for index in range(4)]
    script = [
        [
            StreamItem(
                kind="end",
                tool_calls=[
                    ToolCall(
                        id=f"call_{index}", name="echo", arguments='{"a": 2, "b": 3}'
                    )
                ],
                usage=usages[index - 1],
                finish_reason="tool_calls",
            )
        ]
        for index in range(1, 5)
    ]
    model = FakeModel(script)
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events = await collect_events(agent, "跨轮重复", session_id="sess-loop-rounds")
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data == {
        "reason": "loop_detected",
        "turns": 4,
        "usage": {
            "prompt_tokens": 46,
            "completion_tokens": 8,
            "total_tokens": 54,
        },
    }
    assert calls_log == [(2, 3), (2, 3)]
    assert len(model.calls) == 4
    assert event_call_ids(events, "tool_call") == [
        "call_1",
        "call_2",
        "call_3",
        "call_4",
    ]
    assert (
        tool_result_for(events, "call_4").data["output"] == "任务已终止，此调用未执行"
    )
    stored = store.messages["sess-loop-rounds"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
        "tool",
    ]
    assert_tool_messages_paired(stored)
    assert len(store.tool_logs["sess-loop-rounds"]) == 4


async def test_repeat_refusal_counts_toward_no_progress() -> None:
    """第 3 次重复的合成失败计入连续失败：3 连败时 no_progress 优先于第 4 次。"""
    registry = make_registry(probe_tool("error"))
    calls = [
        ToolCall(id=f"call_bad_{index}", name="probe", arguments='{"value": 1}')
        for index in range(1, 5)
    ]
    model = FakeModel(
        [
            stream_items(
                tool_calls=tuple(calls),
                usage=make_usage(20, 5),
                finish_reason="tool_calls",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events = await collect_events(agent, "重复失败", session_id="sess-repeat-np")
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data == {
        "reason": "no_progress",
        "turns": 1,
        "usage": make_usage(20, 5),
    }
    assert event_call_ids(events, "tool_call") == [
        "call_bad_1",
        "call_bad_2",
        "call_bad_3",
    ]
    assert event_call_ids(events, "tool_result") == [
        "call_bad_1",
        "call_bad_2",
        "call_bad_3",
    ]
    third = tool_result_for(events, "call_bad_3")
    assert "重复调用" in third.data["output"]
    stored = store.messages["sess-repeat-np"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
        "tool",
    ]
    assert [message["tool_call_id"] for message in stored[2:]] == [
        "call_bad_1",
        "call_bad_2",
        "call_bad_3",
        "call_bad_4",
    ]
    assert stored[4]["content"] == third.data["output"]
    assert stored[5]["content"] == "任务已终止，此调用未执行"
    assert_tool_messages_paired(stored)
    logs = store.tool_logs["sess-repeat-np"]
    assert len(logs) == 4
    assert all(entry.result.status == "error" for entry in logs)


# ---------------------------------------------------------------------------
# 无进展
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "expected_status", "expected_output"),
    [
        ("error", "error", None),
        ("timeout", "timeout", None),
        ("denied", "denied", None),
        ("empty", "ok", ""),
    ],
    ids=["error", "timeout", "denied", "empty-text"],
)
async def test_three_consecutive_failures_end_no_progress(
    kind: str, expected_status: str, expected_output: str | None
) -> None:
    """连续 3 次失败/空结果（error/timeout/denied/空文本）→ done(no_progress)。"""
    registry = make_registry(probe_tool(kind))
    calls = [
        ToolCall(
            id=f"call_{index}", name="probe", arguments=json.dumps({"value": index})
        )
        for index in range(1, 5)
    ]
    usage = make_usage(25, 6)
    model = FakeModel(
        [
            stream_items(
                tool_calls=tuple(calls),
                usage=usage,
                finish_reason="tool_calls",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events = await collect_events(
        agent, f"连续失败-{kind}", session_id=f"sess-np-{kind}"
    )
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data == {
        "reason": "no_progress",
        "turns": 1,
        "usage": usage,
    }
    assert event_call_ids(events, "tool_call") == ["call_1", "call_2", "call_3"]
    assert event_call_ids(events, "tool_result") == ["call_1", "call_2", "call_3"]
    for index in range(1, 4):
        result = tool_result_for(events, f"call_{index}").data
        assert result["status"] == expected_status
        if expected_output is not None:
            assert result["output"] == expected_output
    assert len(model.calls) == 1, "no_progress 后不得再请求模型"

    stored = store.messages[f"sess-np-{kind}"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "tool",
        "tool",
    ]
    assert stored[5]["content"] == "任务已终止，此调用未执行"
    assert_tool_messages_paired(stored)
    logs = store.tool_logs[f"sess-np-{kind}"]
    assert [entry.call.id for entry in logs] == [
        "call_1",
        "call_2",
        "call_3",
        "call_4",
    ]
    assert logs[3].result.status == "error"
    assert logs[3].result.elapsed_ms == 0
    assert logs[3].result.text == "任务已终止，此调用未执行"


async def test_success_with_nonempty_text_resets_failure_counter() -> None:
    """成功且文本非空会清零连续失败计数：失败、失败、成功后不触发 no_progress。"""
    registry = make_registry(
        probe_tool("error", name="bad"), probe_tool("ok", name="good")
    )
    script = [
        stream_items(
            tool_calls=(
                ToolCall(id="call_bad_1", name="bad", arguments='{"value": 1}'),
            ),
            usage=make_usage(10, 1),
            finish_reason="tool_calls",
        ),
        stream_items(
            tool_calls=(
                ToolCall(id="call_bad_2", name="bad", arguments='{"value": 2}'),
            ),
            usage=make_usage(11, 1),
            finish_reason="tool_calls",
        ),
        stream_items(
            tool_calls=(
                ToolCall(id="call_good_1", name="good", arguments='{"value": 3}'),
            ),
            usage=make_usage(12, 1),
            finish_reason="tool_calls",
        ),
        stream_items(
            tool_calls=(
                ToolCall(id="call_bad_3", name="bad", arguments='{"value": 4}'),
            ),
            usage=make_usage(13, 1),
            finish_reason="tool_calls",
        ),
        stream_items(
            tool_calls=(
                ToolCall(id="call_good_2", name="good", arguments='{"value": 5}'),
            ),
            usage=make_usage(14, 1),
            finish_reason="tool_calls",
        ),
        stream_items(texts=("最终完成。",), usage=make_usage(15, 2)),
    ]
    model = FakeModel(script)
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events = await collect_events(agent, "失败后成功", session_id="sess-np-reset")
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    assert events[-1].data["turns"] == 6
    assert tool_result_for(events, "call_good_1").data["ok"] is True
    assert tool_result_for(events, "call_good_1").data["output"] == "结果：3"
    assert tool_result_for(events, "call_good_2").data["ok"] is True
    assert len(store.tool_logs["sess-np-reset"]) == 5
    assert_tool_messages_paired(store.messages["sess-np-reset"])


async def test_failures_counted_across_calls_in_same_batch() -> None:
    """批内多个调用连续计数：先 2 次失败再由批内第 3 次失败触发 no_progress。"""
    registry = make_registry(probe_tool("error"))
    calls = [
        ToolCall(id="call_a", name="probe", arguments='{"value": 1}'),
        ToolCall(id="call_b", name="probe", arguments='{"value": 2}'),
        ToolCall(id="call_c", name="probe", arguments='{"value": 3}'),
        ToolCall(id="call_d", name="probe", arguments='{"value": 4}'),
    ]
    model = FakeModel(
        [
            stream_items(
                tool_calls=tuple(calls),
                usage=make_usage(30, 4),
                finish_reason="tool_calls",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events = await collect_events(agent, "批内连续失败", session_id="sess-np-batch")
    assert_termination_pairing(
        events,
        store.messages["sess-np-batch"],
        store.tool_logs["sess-np-batch"],
        terminal_reason="no_progress",
    )
    assert event_call_ids(events, "tool_call") == ["call_a", "call_b", "call_c"]
    assert events[-1].data["turns"] == 1


# ---------------------------------------------------------------------------
# 总超时
# ---------------------------------------------------------------------------


async def test_model_stream_timeout_after_partial_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模型流 sleep 超过总时长：及时 done(timeout)，不保存未完成助手消息。"""
    monkeypatch.setattr(loop_module, "TASK_TIMEOUT", 0.05)
    usage = make_usage(12, 4)
    model = ActionModel(
        [
            [
                StreamItem(kind="text", text="说到一半"),
                lambda: asyncio.sleep(5.0),
                StreamItem(kind="end", usage=usage, finish_reason="stop"),
            ]
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events, elapsed = await collect_timely(
        agent, "慢模型", session_id="sess-stream-timeout", timeout=2.0
    )
    assert elapsed < 1.0, "总超时应在 TASK_TIMEOUT 附近结束并及时返回"
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == ["thinking", "message", "done"]
    assert events[1].data == {"delta": "说到一半"}
    assert events[-1].data == {
        "reason": "timeout",
        "turns": 1,
        "usage": make_usage(0, 0),
    }
    assert len(model.calls) == 1
    assert store.messages["sess-stream-timeout"] == [
        {"role": "user", "content": "慢模型"}
    ]
    assert store.tool_logs["sess-stream-timeout"] == []


async def test_model_stream_timeout_before_first_item(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模型流在首项之前就超过总时长：done(timeout)，无 message 事件、无助手消息。"""
    monkeypatch.setattr(loop_module, "TASK_TIMEOUT", 0.05)
    usage = make_usage(12, 4)
    model = ActionModel(
        [
            [
                lambda: asyncio.sleep(5.0),
                StreamItem(kind="text", text="迟到"),
                StreamItem(kind="end", usage=usage, finish_reason="stop"),
            ]
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events, elapsed = await collect_timely(
        agent, "慢模型首项", session_id="sess-stream-timeout-first", timeout=2.0
    )
    assert elapsed < 1.0
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == ["thinking", "done"]
    assert events[-1].data == {
        "reason": "timeout",
        "turns": 1,
        "usage": make_usage(0, 0),
    }
    assert store.messages["sess-stream-timeout-first"] == [
        {"role": "user", "content": "慢模型首项"}
    ]


async def test_task_timeout_before_first_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TASK_TIMEOUT 为 0 时首轮请求前即超时：done(timeout, turns=0)，不请求模型。"""
    monkeypatch.setattr(loop_module, "TASK_TIMEOUT", 0.0)
    model = FakeModel([stream_items(texts=("不应请求",))])
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "立即超时", session_id="sess-timeout-pre")
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data == {
        "reason": "timeout",
        "turns": 0,
        "usage": make_usage(0, 0),
    }
    assert model.calls == []
    assert store.messages["sess-timeout-pre"] == [
        {"role": "user", "content": "立即超时"}
    ]


async def test_tool_execution_timeout_emits_placeholder_and_pairs_remaining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """工具执行超过剩余总时长：当前占位 tool_result + 后继配对占位 + done(timeout)。"""
    monkeypatch.setattr(loop_module, "TASK_TIMEOUT", 0.05)
    release = threading.Event()
    registry = make_registry(
        blocking_tool(release, name="slow"),
        result_tool("second", "第二结果"),
    )
    usage = make_usage(30, 5)
    call_slow = ToolCall(id="call_slow", name="slow", arguments="{}")
    call_second = ToolCall(id="call_second", name="second", arguments="{}")
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call_slow, call_second),
                usage=usage,
                finish_reason="tool_calls",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    try:
        events, elapsed = await collect_timely(
            agent, "调用慢工具", session_id="sess-tool-timeout", timeout=2.0
        )
    finally:
        release.set()
    assert elapsed < 1.5, "工具总超时应及时结束，而不是等 handler 返回"
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "done",
    ]
    assert events[-1].data == {
        "reason": "timeout",
        "turns": 1,
        "usage": usage,
    }
    assert event_call_ids(events, "tool_call") == ["call_slow"]
    slow_result = tool_result_for(events, "call_slow").data
    assert slow_result["ok"] is False
    assert slow_result["status"] == "error"
    assert slow_result["output"] == "任务已终止，此调用未执行"
    assert slow_result["elapsed_ms"] == 0
    assert len(model.calls) == 1

    stored = store.messages["sess-tool-timeout"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert stored[1]["tool_calls"] == tool_call_list([call_slow, call_second])
    assert [message["tool_call_id"] for message in stored[2:]] == [
        "call_slow",
        "call_second",
    ]
    assert stored[2]["content"] == "任务已终止，此调用未执行"
    assert stored[3]["content"] == "任务已终止，此调用未执行"
    assert_tool_messages_paired(stored)
    logs = store.tool_logs["sess-tool-timeout"]
    assert [entry.call.id for entry in logs] == ["call_slow", "call_second"]
    assert [entry.result.status for entry in logs] == ["error", "error"]
    assert [entry.result.elapsed_ms for entry in logs] == [0, 0]
    assert all(entry.result.text == "任务已终止，此调用未执行" for entry in logs)


async def test_single_tool_timeout_status_is_not_task_timeout() -> None:
    """工具自身超时（status=timeout）是普通失败结果，不触发 done(timeout)。"""
    release = threading.Event()

    def handler() -> str:
        release.wait(timeout=2.0)
        return "迟到结果"

    spec = ToolSpec(
        name="slow",
        description="自身超时很短的测试工具。",
        parameters={"type": "object", "properties": {}, "required": []},
        timeout=0.02,
        handler=handler,
    )
    registry = make_registry(spec)
    call = ToolCall(id="call_tool_timeout", name="slow", arguments="{}")
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call,),
                usage=make_usage(14, 3),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("工具超时了，直接回答。",), usage=make_usage(15, 4)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    try:
        events = await collect_events(agent, "工具自身超时", session_id="sess-tool-to")
    finally:
        release.set()
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    assert events[-1].data["turns"] == 2
    result = tool_result_for(events, "call_tool_timeout")
    assert result.data["ok"] is False
    assert result.data["status"] == "timeout"
    stored = store.messages["sess-tool-to"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert_tool_messages_paired(stored)


# ---------------------------------------------------------------------------
# 取消
# ---------------------------------------------------------------------------


async def test_cancel_in_model_stream_ends_cancelled_without_assistant() -> None:
    """模型流中 cancel：done(cancelled)，不保存未完成助手消息，用户消息仍落库。"""
    holder: list[Agent] = []
    usage = make_usage(21, 7)
    model = ActionModel(
        [
            [
                StreamItem(kind="text", text="半截回答"),
                lambda: holder[0].cancel(),
                StreamItem(kind="end", usage=usage, finish_reason="stop"),
            ]
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)
    holder.append(agent)

    events = await collect_events(agent, "流中取消", session_id="sess-cancel-stream")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == ["thinking", "message", "done"]
    assert events[-1].data == {
        "reason": "cancelled",
        "turns": 1,
        "usage": make_usage(0, 0),
    }
    assert len(model.calls) == 1
    assert store.messages["sess-cancel-stream"] == [
        {"role": "user", "content": "流中取消"}
    ]
    assert store.tool_logs["sess-cancel-stream"] == []


async def test_cancel_before_first_stream_item_ends_cancelled() -> None:
    """模型流尚未产出任何项就 cancel：done(cancelled)，无 message、无助手消息。"""
    holder: list[Agent] = []
    usage = make_usage(9, 3)
    model = ActionModel(
        [
            [
                lambda: holder[0].cancel(),
                StreamItem(kind="text", text="不应显示"),
                StreamItem(kind="end", usage=usage, finish_reason="stop"),
            ]
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)
    holder.append(agent)

    events = await collect_events(agent, "首项前取消", session_id="sess-cancel-first")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == ["thinking", "done"]
    assert events[-1].data == {
        "reason": "cancelled",
        "turns": 1,
        "usage": make_usage(0, 0),
    }
    assert len(model.calls) == 1
    assert store.messages["sess-cancel-first"] == [
        {"role": "user", "content": "首项前取消"}
    ]


async def test_external_cancellation_during_model_stream_is_reraised() -> None:
    """外部 task.cancel() 的 CancelledError 原样传播：不转成 done/error 事件。"""
    model = ActionModel(
        [[lambda: asyncio.sleep(5.0), StreamItem(kind="end", finish_reason="stop")]]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)
    collected: list[Event] = []

    async def consume() -> None:
        async for event in agent.run("外部取消流", session_id="sess-ext-stream"):
            collected.append(event)

    task = asyncio.create_task(consume())
    try:
        await wait_for_event(collected, "thinking")
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    assert [event.type for event in collected] == ["thinking"]
    assert store.messages["sess-ext-stream"] == [
        {"role": "user", "content": "外部取消流"}
    ]
    assert store.tool_logs["sess-ext-stream"] == []


async def test_external_cancellation_during_tool_execution_is_reraised() -> None:
    """工具执行中外部 task.cancel()：CancelledError 原样传播，不转成事件。"""
    release = threading.Event()
    registry = make_registry(blocking_tool(release, name="slow"))
    call = ToolCall(id="call_slow", name="slow", arguments="{}")
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call,),
                usage=make_usage(10, 2),
                finish_reason="tool_calls",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)
    collected: list[Event] = []

    async def consume() -> None:
        async for event in agent.run("外部取消工具", session_id="sess-ext-tool"):
            collected.append(event)

    task = asyncio.create_task(consume())
    try:
        await wait_for_event(collected, "tool_call")
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
    assert [event.type for event in collected] == [
        "thinking",
        "thinking",
        "tool_call",
    ]
    assert store.messages["sess-ext-tool"][0] == {
        "role": "user",
        "content": "外部取消工具",
    }


async def test_cancel_during_tool_execution_pairs_remaining_calls() -> None:
    """工具执行中 cancel：当前结果照常回填，后继调用补占位配对后 done(cancelled)。"""
    holder: list[Agent] = []
    registry = make_registry(
        cancelling_tool(holder, name="canceller"),
        result_tool("second", "第二调用结果"),
    )
    usage = make_usage(40, 10)
    call_cancel = ToolCall(id="call_cancel", name="canceller", arguments="{}")
    call_second = ToolCall(id="call_second", name="second", arguments="{}")
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call_cancel, call_second),
                usage=usage,
                finish_reason="tool_calls",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)
    holder.append(agent)

    events = await collect_events(agent, "执行中取消", session_id="sess-cancel-tool")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "done",
    ]
    assert events[-1].data == {
        "reason": "cancelled",
        "turns": 1,
        "usage": usage,
    }
    assert event_call_ids(events, "tool_call") == ["call_cancel"]
    first_result = tool_result_for(events, "call_cancel").data
    assert first_result["ok"] is True
    assert first_result["output"] == "已执行并请求取消"
    assert len(model.calls) == 1, "取消后不得再请求模型"

    stored = store.messages["sess-cancel-tool"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert [message["tool_call_id"] for message in stored[2:]] == [
        "call_cancel",
        "call_second",
    ]
    assert stored[2]["content"] == "已执行并请求取消"
    assert stored[3]["content"] == "任务已终止，此调用未执行"
    assert_tool_messages_paired(stored)
    logs = store.tool_logs["sess-cancel-tool"]
    assert [entry.call.id for entry in logs] == ["call_cancel", "call_second"]
    assert [entry.result.status for entry in logs] == ["ok", "error"]
    assert logs[1].result.elapsed_ms == 0


async def test_cancel_after_tool_result_stops_before_next_request() -> None:
    """每个工具结果后检查取消：消费到 tool_result 时 cancel，不再发起下一轮请求。"""
    registry = make_registry(result_tool("first", "结果一"))
    call = ToolCall(id="call_first", name="first", arguments="{}")
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call,),
                usage=make_usage(18, 4),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("不应到达的下一轮",), usage=make_usage(19, 4)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events: list[Event] = []
    async for event in agent.run("结果后取消", session_id="sess-cancel-after"):
        events.append(event)
        if event.type == "tool_result" and event.data["call_id"] == "call_first":
            agent.cancel()

    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "done",
    ]
    assert events[-1].data == {
        "reason": "cancelled",
        "turns": 1,
        "usage": make_usage(18, 4),
    }
    assert len(model.calls) == 1, "取消后不得继续下一轮"
    stored = store.messages["sess-cancel-after"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
    ]
    assert_tool_messages_paired(stored)
    assert len(store.tool_logs["sess-cancel-after"]) == 1


async def test_cancel_between_calls_pairs_unstarted_without_events() -> None:
    """消费到首个 tool_result 时 cancel：后继未开始调用只补消息与日志、不发事件。"""
    registry = make_registry(
        result_tool("first", "结果一"), result_tool("second", "结果二")
    )
    call_first = ToolCall(id="call_first", name="first", arguments="{}")
    call_second = ToolCall(id="call_second", name="second", arguments="{}")
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call_first, call_second),
                usage=make_usage(22, 6),
                finish_reason="tool_calls",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events: list[Event] = []
    async for event in agent.run("调用间取消", session_id="sess-cancel-between"):
        events.append(event)
        if event.type == "tool_result" and event.data["call_id"] == "call_first":
            agent.cancel()

    assert_stream_invariants(events, terminal="done")
    assert event_call_ids(events, "tool_call") == ["call_first"]
    assert event_call_ids(events, "tool_result") == ["call_first"]
    assert events[-1].data["reason"] == "cancelled"
    assert len(model.calls) == 1
    stored = store.messages["sess-cancel-between"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert stored[3]["content"] == "任务已终止，此调用未执行"
    assert_tool_messages_paired(stored)
    logs = store.tool_logs["sess-cancel-between"]
    assert [entry.result.status for entry in logs] == ["ok", "error"]
    assert logs[1].result.elapsed_ms == 0


async def test_cancel_after_thinking_end_skips_tool_batch() -> None:
    """思考结束后、工具调用前取消：不写助手 tool_calls、不发事件，done(cancelled)。"""
    registry = make_registry(
        result_tool("first", "结果一"), result_tool("second", "结果二")
    )
    call_first = ToolCall(id="call_first", name="first", arguments="{}")
    call_second = ToolCall(id="call_second", name="second", arguments="{}")
    usage = make_usage(24, 8)
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call_first, call_second),
                usage=usage,
                finish_reason="tool_calls",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events: list[Event] = []
    async for event in agent.run("思考后取消", session_id="sess-cancel-before-tools"):
        events.append(event)
        if event.type == "thinking" and event.data["phase"] == "end":
            agent.cancel()

    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == ["thinking", "thinking", "done"]
    assert events[-1].data == {
        "reason": "cancelled",
        "turns": 1,
        "usage": usage,
    }
    assert event_call_ids(events, "tool_call") == []
    assert len(model.calls) == 1
    assert store.messages["sess-cancel-before-tools"] == [
        {"role": "user", "content": "思考后取消"}
    ]
    assert store.tool_logs["sess-cancel-before-tools"] == []


async def test_cancel_flag_resets_for_next_run() -> None:
    """取消后新一次 run 复位取消标志：同一 Agent 可正常完成任务。"""
    holder: list[Agent] = []
    model = ActionModel(
        [
            [
                StreamItem(kind="text", text="半截"),
                lambda: holder[0].cancel(),
                StreamItem(kind="end", usage=make_usage(5, 1), finish_reason="stop"),
            ],
            [
                StreamItem(kind="text", text="第二次回答"),
                StreamItem(kind="end", usage=make_usage(6, 2), finish_reason="stop"),
            ],
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)
    holder.append(agent)

    first_events = await collect_events(agent, "第一问", session_id="sess-cancel-reset")
    second_events = await collect_events(
        agent, "第二问", session_id="sess-cancel-reset"
    )
    assert first_events[-1].data["reason"] == "cancelled"
    assert_stream_invariants(second_events, terminal="done")
    assert second_events[-1].data == {
        "reason": "completed",
        "turns": 1,
        "usage": make_usage(6, 2),
    }
    assert [event.seq for event in first_events] == list(
        range(1, len(first_events) + 1)
    )
    assert [event.seq for event in second_events] == list(
        range(1, len(second_events) + 1)
    )
    assert [message["role"] for message in store.messages["sess-cancel-reset"]] == [
        "user",
        "user",
        "assistant",
    ]
    assert store.messages["sess-cancel-reset"][-1] == {
        "role": "assistant",
        "content": "第二次回答",
    }
    assert len(model.calls) == 2
    assert [message["role"] for message in model.calls[1]] == [
        "system",
        "user",
        "user",
    ]


# ---------------------------------------------------------------------------
# finish_reason=length 与错误码
# ---------------------------------------------------------------------------


async def test_length_truncated_tool_calls_error_when_tools_available() -> None:
    """finish_reason=length 且含工具调用（工具可用）：error(model_error)，不落库。"""
    call = ToolCall(id="call_cut", name="calculator", arguments='{"expression": "1+1"}')
    usage = make_usage(20, 30)
    model = FakeModel(
        [
            stream_items(
                reasoning=("打算调用",),
                tool_calls=(call,),
                usage=usage,
                finish_reason="length",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "算 1+1", session_id="sess-length")
    assert_stream_invariants(events, terminal="error")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "thinking",
        "error",
    ]
    assert events[-1].data == {
        "code": "model_error",
        "message": "模型响应因长度限制被截断，工具调用未执行",
    }
    assert event_call_ids(events, "tool_call") == []
    assert len(model.calls) == 1
    assert store.messages["sess-length"] == [{"role": "user", "content": "算 1+1"}]
    assert store.tool_logs["sess-length"] == []


async def test_length_tool_calls_at_tools_exhausted_ends_max_turns() -> None:
    """先判 max_turns 再判 length：轮次用尽后即使 length+calls 也 done(max_turns)。"""
    first_call = ToolCall(
        id="call_first", name="calculator", arguments='{"expression": "1+1"}'
    )
    cut_call = ToolCall(
        id="call_cut", name="calculator", arguments='{"expression": "2+2"}'
    )
    first_usage = make_usage(20, 5)
    second_usage = make_usage(25, 30)
    model = FakeModel(
        [
            stream_items(
                tool_calls=(first_call,),
                usage=first_usage,
                finish_reason="tool_calls",
            ),
            stream_items(
                texts=("截断前正文",),
                tool_calls=(cut_call,),
                usage=second_usage,
                finish_reason="length",
            ),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(max_turns=1))

    events = await collect_events(agent, "先算再做", session_id="sess-length-mt")
    assert_stream_invariants(events, terminal="done")
    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "thinking",
        "message",
        "thinking",
        "done",
    ]
    assert events[-1].data == {
        "reason": "max_turns",
        "turns": 2,
        "usage": {
            "prompt_tokens": 45,
            "completion_tokens": 35,
            "total_tokens": 80,
        },
    }
    assert event_call_ids(events, "tool_call") == ["call_first"]
    assert [message["role"] for message in store.messages["sess-length-mt"]] == [
        "user",
        "assistant",
        "tool",
    ]
    assert store.tool_logs["sess-length-mt"][0].call.id == "call_first"


async def test_missing_api_key_reports_config_error_without_model_call() -> None:
    """缺少 API_KEY：单条 error(config_error)，不写存储、不请求模型。"""
    model = FakeModel([])
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(api_key=""))

    events = await collect_events(agent, "你好", session_id="sess-config-p3")
    assert_stream_invariants(events, terminal="error")
    assert len(events) == 1
    assert events[0].turn == 0
    assert events[0].data["code"] == "config_error"
    assert "API_KEY" in events[0].data["message"]
    assert model.calls == []
    assert store.conversations == {}


async def test_unexpected_exception_reports_internal_error_and_redacts_key() -> None:
    """未预期异常转为 internal_error，末尾事件为 error，并脱敏 API Key。"""
    secret_key = "sk-p3-super-secret"
    config = make_config(api_key=secret_key)
    model = RaisingStreamModel(RuntimeError(f"意外崩溃，泄漏 {secret_key}"))
    store = MemoryStore()
    agent = make_agent(model, store=store, config=config)

    events = await collect_events(agent, "你好", session_id="sess-internal-p3")
    assert_stream_invariants(events, terminal="error")
    assert [event.type for event in events] == ["thinking", "error"]
    error = events[-1].data
    assert error["code"] == "internal_error"
    assert "RuntimeError" in error["message"]
    assert secret_key not in error["message"]
    assert "***" in error["message"]
    assert store.messages["sess-internal-p3"] == [{"role": "user", "content": "你好"}]


async def test_model_error_from_stream_propagates_code_and_redacts() -> None:
    """模型流抛 ModelError：保留错误码与消息并脱敏；工具与助手消息不落库。"""
    secret_key = "sk-p3-model-secret"
    config = make_config(api_key=secret_key)
    model = RaisingStreamModel(ModelError("model_error", f"模型请求失败：{secret_key}"))
    store = MemoryStore()
    agent = make_agent(model, store=store, config=config)

    events = await collect_events(agent, "模型失败", session_id="sess-model-p3")
    assert_stream_invariants(events, terminal="error")
    assert [event.type for event in events] == ["thinking", "error"]
    error = events[-1].data
    assert error["code"] == "model_error"
    assert "模型请求失败" in error["message"]
    assert secret_key not in error["message"]
    assert "***" in error["message"]
    assert store.messages["sess-model-p3"] == [{"role": "user", "content": "模型失败"}]


# ---------------------------------------------------------------------------
# 历史窗口裁剪
# ---------------------------------------------------------------------------


def test_prepare_trims_oldest_group_and_keeps_summary_and_omission_note(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """多组历史：整组丢弃最早一组、保留最近一组与旧摘要，插入准确 N 的省略说明。"""
    summary: dict[str, Any] = {"role": "system", "content": "旧摘要"}
    group_1: list[dict[str, Any]] = [
        {"role": "user", "content": "第一问内容"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "第一轮思考",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression": "1+1"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "2"},
        {"role": "assistant", "content": "第一答"},
    ]
    group_2: list[dict[str, Any]] = [
        {"role": "user", "content": "第二问内容"},
        {"role": "assistant", "content": "第二答"},
    ]
    messages: list[dict[str, Any]] = [summary, *group_1, *group_2]
    snapshot = deepcopy(messages)
    note = "[较早的 4 条消息因长度限制已省略]"
    kept_chars = (
        len(SYSTEM_PROMPT)
        + len(note)
        + message_chars(summary)
        + sum(message_chars(message) for message in group_2)
    )
    monkeypatch.setattr(loop_module, "CONTEXT_CHAR_LIMIT", kept_chars)
    agent = make_agent(FakeModel([]))

    prepared = agent._prepare(messages)

    assert prepared == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": note},
        summary,
        *group_2,
    ]
    assert messages == snapshot, "裁剪不得修改传入的消息列表"
    assert all(message not in prepared for message in group_1)
    assert all("第一" not in str(message) for message in prepared)


def test_prepare_never_splits_assistant_and_tool_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """助手消息与其 tool 结果属于同一组，整组保留或整组丢弃，不拆开。"""
    group_1: list[dict[str, Any]] = [
        {"role": "user", "content": "旧问题"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_old",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_old", "content": "旧结果"},
    ]
    group_2: list[dict[str, Any]] = [
        {"role": "user", "content": "新问题"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_new",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_new", "content": "新结果"},
    ]
    messages: list[dict[str, Any]] = [*group_1, *group_2]
    note = "[较早的 3 条消息因长度限制已省略]"
    kept_chars = (
        len(SYSTEM_PROMPT)
        + len(note)
        + sum(message_chars(message) for message in group_2)
    )
    monkeypatch.setattr(loop_module, "CONTEXT_CHAR_LIMIT", kept_chars)
    agent = make_agent(FakeModel([]))

    prepared = agent._prepare(messages)

    assert prepared == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": note},
        *group_2,
    ]
    kept_tool_ids = [
        message["tool_call_id"] for message in prepared if message.get("role") == "tool"
    ]
    assert kept_tool_ids == ["call_new"]
    kept_assistant_calls = [
        message
        for message in prepared
        if message.get("role") == "assistant" and "tool_calls" in message
    ]
    assert len(kept_assistant_calls) == 1
    assert kept_assistant_calls[0]["tool_calls"][0]["id"] == "call_new"


def test_prepare_drops_multiple_old_groups_until_within_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """超限时连续丢弃多组：第一组与第二组都丢，最近一组永不丢，N 为累计丢弃条数。"""
    group_1 = [
        {"role": "user", "content": "一" * 40},
        {"role": "assistant", "content": "答" * 40},
    ]
    group_2 = [
        {"role": "user", "content": "二" * 30},
        {"role": "assistant", "content": "复" * 30},
    ]
    group_3 = [
        {"role": "user", "content": "现在"},
        {"role": "assistant", "content": "好"},
    ]
    messages: list[dict[str, Any]] = [*group_1, *group_2, *group_3]
    note = "[较早的 4 条消息因长度限制已省略]"
    kept_chars = (
        len(SYSTEM_PROMPT)
        + len(note)
        + sum(message_chars(message) for message in group_3)
    )
    monkeypatch.setattr(loop_module, "CONTEXT_CHAR_LIMIT", kept_chars)
    agent = make_agent(FakeModel([]))

    prepared = agent._prepare(messages)

    assert prepared == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": note},
        *group_3,
    ]


def test_prepare_keeps_last_group_when_even_it_exceeds_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """只剩最近一组仍超限时停止丢弃：不拆最近一组，也不插说明（无丢弃）。"""
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "长" * 200},
        {"role": "assistant", "content": "答" * 200},
    ]
    monkeypatch.setattr(loop_module, "CONTEXT_CHAR_LIMIT", 10)
    agent = make_agent(FakeModel([]))

    prepared = agent._prepare(messages)

    assert prepared == [
        {"role": "system", "content": SYSTEM_PROMPT},
        *messages,
    ]
    assert all("已省略" not in str(message.get("content", "")) for message in prepared)


def test_prepare_drops_old_groups_then_stops_with_oversized_last_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """丢弃旧组后最近一组仍超限：保留最近一组并插入省略说明（N 为已丢弃条数）。"""
    group_1 = [
        {"role": "user", "content": "旧问"},
        {"role": "assistant", "content": "旧答"},
    ]
    group_2 = [
        {"role": "user", "content": "最近问" + "长" * 100},
        {"role": "assistant", "content": "最近答" + "长" * 100},
    ]
    messages: list[dict[str, Any]] = [*group_1, *group_2]
    monkeypatch.setattr(loop_module, "CONTEXT_CHAR_LIMIT", 60)
    agent = make_agent(FakeModel([]))

    prepared = agent._prepare(messages)

    assert prepared == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": "[较早的 2 条消息因长度限制已省略]"},
        *group_2,
    ]


def test_prepare_counts_reasoning_content_in_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """字符估算包含 reasoning_content：仅靠正文估算不超限时，思考文本也会触发丢弃。"""
    group_1: list[dict[str, Any]] = [
        {"role": "user", "content": "问" * 10},
        {"role": "assistant", "content": "答", "reasoning_content": "想" * 100},
    ]
    group_2 = [{"role": "user", "content": "现在"}]
    messages: list[dict[str, Any]] = [*group_1, *group_2]
    note = "[较早的 2 条消息因长度限制已省略]"
    # 只按正文估算时不超限；上限取“含省略说明与最近组”，远小于含思考文本的总量。
    limit = len(SYSTEM_PROMPT) + len(note) + len("现在") + 5
    monkeypatch.setattr(loop_module, "CONTEXT_CHAR_LIMIT", limit)
    agent = make_agent(FakeModel([]))

    prepared = agent._prepare(messages)

    assert prepared == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": note},
        *group_2,
    ]


def test_prepare_counts_tool_calls_json_in_estimate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """字符估算包含 tool_calls 的 JSON 文本：参数很大时整组被丢弃。"""
    big_arguments = json.dumps({"expression": "1+" * 100})
    group_1: list[dict[str, Any]] = [
        {"role": "user", "content": "算"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_big",
                    "type": "function",
                    "function": {"name": "calculator", "arguments": big_arguments},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_big", "content": "1"},
    ]
    group_2 = [{"role": "user", "content": "好"}]
    messages: list[dict[str, Any]] = [*group_1, *group_2]
    note = "[较早的 3 条消息因长度限制已省略]"
    # 若不计 tool_calls JSON，第一组只有 2 个字符，不会超限；计入后必定触发丢弃。
    limit = len(SYSTEM_PROMPT) + len(note) + len("好") + 10
    monkeypatch.setattr(loop_module, "CONTEXT_CHAR_LIMIT", limit)
    agent = make_agent(FakeModel([]))

    prepared = agent._prepare(messages)

    assert prepared == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": note},
        *group_2,
    ]


def test_prepare_no_omission_note_when_within_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """未超限时不插省略说明，保持“固定系统提示 + 原历史顺序”。"""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "旧摘要"},
        {"role": "user", "content": "问题一"},
        {"role": "assistant", "content": "回答一"},
        {"role": "user", "content": "问题二"},
    ]
    monkeypatch.setattr(loop_module, "CONTEXT_CHAR_LIMIT", 100_000)
    agent = make_agent(FakeModel([]))

    prepared = agent._prepare(messages)

    assert prepared == [
        {"role": "system", "content": SYSTEM_PROMPT},
        *messages,
    ]
    assert all("已省略" not in str(message.get("content", "")) for message in prepared)


async def test_run_request_is_trimmed_but_store_keeps_full_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """裁剪只影响请求：模型看不到被丢弃内容，存储仍保留全部旧消息并追加新消息。"""
    session_id = "sess-trim-run"
    store = MemoryStore()
    store.ensure_conversation(session_id, "fake-model")
    old_group: list[dict[str, Any]] = [
        {"role": "user", "content": "旧问题内容" * 20},
        {"role": "assistant", "content": "旧回答内容" * 20},
    ]
    kept_group: list[dict[str, Any]] = [
        {"role": "user", "content": "较新问题"},
        {"role": "assistant", "content": "较新回答"},
    ]
    for message in [*old_group, *kept_group]:
        store.append_message(session_id, message)
    new_user: dict[str, Any] = {"role": "user", "content": "新问题"}
    note = "[较早的 2 条消息因长度限制已省略]"
    limit = (
        len(SYSTEM_PROMPT)
        + len(note)
        + sum(message_chars(message) for message in kept_group)
        + message_chars(new_user)
    )
    monkeypatch.setattr(loop_module, "CONTEXT_CHAR_LIMIT", limit)
    model = FakeModel([stream_items(texts=("新回答",), usage=make_usage())])
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "新问题", session_id=session_id)
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    request = model.calls[0]
    assert request == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": note},
        *kept_group,
        new_user,
    ]
    request_text = json.dumps(request, ensure_ascii=False)
    assert "旧问题内容" not in request_text
    assert "旧回答内容" not in request_text
    assert store.messages[session_id] == [
        *old_group,
        *kept_group,
        new_user,
        {"role": "assistant", "content": "新回答"},
    ], "存储必须保留完整历史，仅追加本次消息"


# ---------------------------------------------------------------------------
# /compact 与 Agent.compact
# ---------------------------------------------------------------------------


def compact_history() -> list[dict[str, Any]]:
    """构造“旧摘要 + 较早组（含工具调用与思考）+ 最近组”的会话历史。"""
    return [
        {"role": "system", "content": "旧摘要"},
        {"role": "user", "content": "较早问题"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "绝密思考",
            "tool_calls": [
                {
                    "id": "call_c1",
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": '{"expression": "2+2"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_c1", "content": "4"},
        {"role": "assistant", "content": "较早回答", "reasoning_content": "旧推理"},
        {"role": "user", "content": "最近问题"},
        {"role": "assistant", "content": "最近回答", "reasoning_content": "最近推理"},
    ]


def seed_history(store: MemoryStore, session_id: str) -> None:
    """把 compact_history 写入 MemoryStore，并补一条工具日志。"""
    store.ensure_conversation(session_id, "fake-model")
    for message in compact_history():
        store.append_message(session_id, message)
    call = ToolCall(id="call_c1", name="calculator", arguments='{"expression": "2+2"}')
    store.append_tool_log(
        session_id,
        1,
        call,
        ExecutionResult(ok=True, status="ok", text="4", elapsed_ms=1),
    )


async def test_compact_summarizes_earlier_and_keeps_last_group() -> None:
    """compact：较早消息生成摘要并替换，最近组保留，摘要请求不含旧 reasoning。"""
    session_id = "sess-compact"
    store = MemoryStore()
    seed_history(store, session_id)
    before = deepcopy(store.messages[session_id])
    model = FakeModel(
        [stream_items(texts=("继续完成任务。",), usage=make_usage())],
        complete_script=["摘要正文"],
    )
    agent = make_agent(model, store=store)

    summary, replaced = await agent.compact(session_id)

    assert summary == "摘要正文"
    assert replaced == 5
    assert len(model.complete_calls) == 1
    request = model.complete_calls[0]
    assert [message["role"] for message in request] == ["system", "user"]
    transcript = request[1]["content"]
    for expected in ("旧摘要", "较早问题", "calculator", "2+2", "4", "较早回答"):
        assert expected in transcript
    assert "绝密思考" not in transcript, "摘要输入不得包含旧 reasoning_content"
    assert "旧推理" not in transcript, "摘要输入不得包含旧 reasoning_content"
    assert "最近问题" not in transcript, "最近一组不参与摘要"
    assert "最近回答" not in transcript
    assert "最近推理" not in transcript

    assert store.messages[session_id] == [
        {"role": "system", "content": "摘要正文"},
        {"role": "user", "content": "最近问题"},
        {
            "role": "assistant",
            "content": "最近回答",
            "reasoning_content": "最近推理",
        },
    ]
    assert len(store.tool_logs[session_id]) == 1, "tool_call_log 保留不动"
    assert store.conversations[session_id] == "fake-model"
    assert before != store.messages[session_id]

    # 压缩后的会话继续 run：摘要作为 system 消息排在固定系统提示之后。
    events = await collect_events(agent, "继续问", session_id=session_id)
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    assert [message["role"] for message in model.calls[0]] == [
        "system",
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert model.calls[0][1] == {"role": "system", "content": "摘要正文"}
    assert model.calls[0][2] == {"role": "user", "content": "最近问题"}


async def test_compact_returns_empty_when_no_earlier_messages() -> None:
    """无更早消息（空会话、未知会话、仅最近一组）：返回 ("", 0) 且不调模型。"""
    model = FakeModel([], complete_script=["不应被调用"])
    store = MemoryStore()
    agent = make_agent(model, store=store)

    assert await agent.compact("sess-unknown") == ("", 0)

    store.ensure_conversation("sess-empty", "fake-model")
    assert await agent.compact("sess-empty") == ("", 0)

    store.ensure_conversation("sess-single", "fake-model")
    store.append_message("sess-single", {"role": "user", "content": "唯一问题"})
    store.append_message("sess-single", {"role": "assistant", "content": "唯一回答"})
    assert await agent.compact("sess-single") == ("", 0)

    assert model.complete_calls == []
    assert store.messages["sess-single"] == [
        {"role": "user", "content": "唯一问题"},
        {"role": "assistant", "content": "唯一回答"},
    ]


@pytest.mark.parametrize(
    "empty_summary", ["", "   ", "\n\t "], ids=["empty", "spaces", "whitespace"]
)
async def test_compact_empty_summary_raises_model_error_and_keeps_store(
    empty_summary: str,
) -> None:
    """摘要为空或纯空白：抛 ModelError 且不修改存储、不重写消息。"""
    session_id = "sess-compact-empty-summary"
    store = MemoryStore()
    seed_history(store, session_id)
    before = deepcopy(store.messages[session_id])
    model = FakeModel([], complete_script=[empty_summary])
    agent = make_agent(model, store=store)

    with pytest.raises(ModelError) as exc_info:
        await agent.compact(session_id)

    assert exc_info.value.code == "model_error"
    assert "空" in exc_info.value.message
    assert len(model.complete_calls) == 1
    assert store.messages[session_id] == before


async def test_compact_without_complete_method_raises_model_error() -> None:
    """模型适配器缺少 complete：抛 ModelError 且存储不变。"""
    session_id = "sess-compact-no-complete"
    store = MemoryStore()
    seed_history(store, session_id)
    before = deepcopy(store.messages[session_id])
    agent = make_agent(NoCompleteModel(), store=store)

    with pytest.raises(ModelError) as exc_info:
        await agent.compact(session_id)

    assert exc_info.value.code == "model_error"
    assert "complete" in exc_info.value.message or "不支持" in exc_info.value.message
    assert store.messages[session_id] == before


@pytest.mark.parametrize(
    "error",
    [
        ModelError("model_error", "摘要请求失败"),
        ModelError("config_error", "摘要认证失败"),
    ],
    ids=["model-error", "config-error"],
)
async def test_compact_reraises_model_error_unchanged(error: ModelError) -> None:
    """模型 complete 抛 ModelError：原样传播（同一实例与错误码），存储不变。"""
    session_id = "sess-compact-model-error"
    store = MemoryStore()
    seed_history(store, session_id)
    before = deepcopy(store.messages[session_id])
    agent = make_agent(FailingCompleteModel(error), store=store)

    with pytest.raises(ModelError) as exc_info:
        await agent.compact(session_id)

    assert exc_info.value is error
    assert store.messages[session_id] == before


async def test_compact_wraps_unexpected_error_and_redacts_key() -> None:
    """模型 complete 抛其他异常：包装为 ModelError(model_error) 并脱敏，存储不变。"""
    secret_key = "sk-compact-secret"
    session_id = "sess-compact-runtime-error"
    store = MemoryStore()
    seed_history(store, session_id)
    before = deepcopy(store.messages[session_id])
    model = FailingCompleteModel(RuntimeError(f"摘要崩溃，泄漏 {secret_key}"))
    agent = make_agent(model, store=store, config=make_config(api_key=secret_key))

    with pytest.raises(ModelError) as exc_info:
        await agent.compact(session_id)

    error = exc_info.value
    assert error.code == "model_error"
    assert "RuntimeError" in error.message
    assert "摘要崩溃" in error.message
    assert secret_key not in error.message
    assert "***" in error.message
    assert store.messages[session_id] == before


async def test_compact_with_sqlite_store_reorders_seq_and_keeps_logs(
    tmp_path: Path,
) -> None:
    """SQLite 存储下 compact：旧消息被替换、seq 从 1 重排、标题/模型/日志保留。"""
    session_id = "sess-compact-sqlite"
    with SQLiteStore(tmp_path / "agent.db") as store:
        store.ensure_conversation(session_id, "fake-model")
        for message in compact_history()[1:]:
            store.append_message(session_id, message)
        call = ToolCall(
            id="call_c1", name="calculator", arguments='{"expression": "2+2"}'
        )
        store.append_tool_log(
            session_id,
            1,
            call,
            ExecutionResult(ok=True, status="ok", text="4", elapsed_ms=1),
        )
        before_conv = store.get_conversation(session_id)
        assert before_conv is not None
        assert before_conv.title == "较早问题"
        model = FakeModel([], complete_script=["SQLite 摘要"])
        agent = make_agent(model, store=store)

        summary, replaced = await agent.compact(session_id)

        assert summary == "SQLite 摘要"
        assert replaced == 4
        rows = store.get_message_rows(session_id)
        assert [row.seq for row in rows] == [1, 2, 3]
        assert [row.role for row in rows] == ["system", "user", "assistant"]
        assert [row.content for row in rows] == [
            "SQLite 摘要",
            "最近问题",
            "最近回答",
        ]
        assert store.load_messages(session_id) == [
            {"role": "system", "content": "SQLite 摘要"},
            {"role": "user", "content": "最近问题"},
            {
                "role": "assistant",
                "content": "最近回答",
                "reasoning_content": "最近推理",
            },
        ]
        after_conv = store.get_conversation(session_id)
        assert after_conv is not None
        assert after_conv.title == "较早问题", "compact 不改会话标题"
        assert after_conv.model == "fake-model", "compact 不改会话模型"
        logs = store.get_tool_logs(session_id)
        assert len(logs) == 1
        assert logs[0].call_id == "call_c1"
        assert logs[0].result == "4"


# ---------------------------------------------------------------------------
# set_thinking / thinking（P2b 回归）
# ---------------------------------------------------------------------------


async def test_thinking_property_and_set_thinking_roundtrip() -> None:
    """思考档位 thinking 与 set_thinking 保持 P2b 语义：模型属性优先、跨 run 保持。"""
    model = FakeModel(
        [stream_items(texts=("好的",), usage=make_usage()), stream_items(texts=("好",))]
    )
    agent = make_agent(model, config=make_config(thinking="max"))

    assert agent.thinking == "high", "模型适配层的 thinking 属性优先于配置"
    agent.set_thinking(" low ")
    assert agent.thinking == "low"
    assert model.thinking == "low"

    with pytest.raises(ValueError):
        agent.set_thinking("ultra")
    assert agent.thinking == "low"
    assert model.thinking == "low"

    events = await collect_events(agent, "切档后运行", session_id="sess-thinking")
    assert_stream_invariants(events, terminal="done")
    assert agent.thinking == "low", "run 不重置思考档位"
    assert model.thinking == "low"


def test_thinking_falls_back_to_config_without_model_attribute() -> None:
    """模型适配层没有 thinking 属性时回退到配置值；set_thinking 仍可覆盖。"""
    model = NoCompleteModel()
    agent = make_agent(model, config=make_config(thinking="max"))

    assert agent.thinking == "max"
    agent.set_thinking("high")
    assert agent.thinking == "high"


# ---------------------------------------------------------------------------
# 多次 run 之间复位计数
# ---------------------------------------------------------------------------


async def test_new_run_resets_duplicate_counter() -> None:
    """重复调用计数按 run 隔离：上一轮出现过 2 次相同调用，新 run 第 1 次照常执行。"""
    calls_log: list[tuple[int, int]] = []
    registry = make_registry(echo_tool(calls_log))
    call = ToolCall(id="call_a", name="echo", arguments='{"a": 1, "b": 2}')
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call,),
                usage=make_usage(10, 2),
                finish_reason="tool_calls",
            ),
            stream_items(
                tool_calls=(call,),
                usage=make_usage(11, 2),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("第一轮结束",), usage=make_usage(12, 2)),
            stream_items(
                tool_calls=(call,),
                usage=make_usage(13, 2),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("第二轮结束",), usage=make_usage(14, 2)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    first_events = await collect_events(agent, "第一问", session_id="sess-reset-dup")
    second_events = await collect_events(agent, "第二问", session_id="sess-reset-dup")
    assert first_events[-1].data["reason"] == "completed"
    assert second_events[-1].data["reason"] == "completed"
    assert calls_log == [(1, 2), (1, 2), (1, 2)], "新 run 的重复计数必须从 1 重新开始"
    second_result = tool_result_for(second_events, "call_a")
    assert second_result.data["ok"] is True
    assert second_result.data["output"] == "3"


async def test_new_run_resets_failure_counter() -> None:
    """连续失败计数按 run 隔离：两次失败分别出现在两次 run 中，不累计成 3 连败。"""
    registry = make_registry(probe_tool("error"))
    script: list[list[StreamItem]] = []
    for value in (1, 2):
        script.append(
            stream_items(
                tool_calls=(
                    ToolCall(
                        id=f"call_bad_{value}",
                        name="probe",
                        arguments=json.dumps({"value": value}),
                    ),
                ),
                usage=make_usage(10 + value, 1),
                finish_reason="tool_calls",
            )
        )
    script.append(stream_items(texts=("第一轮结束",), usage=make_usage(14, 2)))
    for value in (3, 4):
        script.append(
            stream_items(
                tool_calls=(
                    ToolCall(
                        id=f"call_bad_{value}",
                        name="probe",
                        arguments=json.dumps({"value": value}),
                    ),
                ),
                usage=make_usage(10 + value, 1),
                finish_reason="tool_calls",
            )
        )
    script.append(stream_items(texts=("第二轮结束",), usage=make_usage(16, 2)))
    model = FakeModel(script)
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    first_events = await collect_events(agent, "第一问", session_id="sess-reset-fail")
    second_events = await collect_events(agent, "第二问", session_id="sess-reset-fail")
    assert first_events[-1].data["reason"] == "completed"
    assert second_events[-1].data["reason"] == "completed"
    assert len(store.tool_logs["sess-reset-fail"]) == 4
    assert_tool_messages_paired(store.messages["sess-reset-fail"])


async def test_new_run_resets_empty_retry_counter() -> None:
    """空响应重试次数按 run 隔离：上一轮以 empty_response 结束，新 run 仍可重试。"""
    model = FakeModel(
        [
            stream_items(usage=make_usage(10, 0)),
            stream_items(usage=make_usage(11, 0)),
            stream_items(usage=make_usage(12, 0)),
            stream_items(texts=("第二次重试成功",), usage=make_usage(13, 4)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    first_events = await collect_events(agent, "第一问", session_id="sess-reset-empty")
    assert_stream_invariants(first_events, terminal="error")
    assert first_events[-1].data["code"] == "empty_response"
    second_events = await collect_events(agent, "第二问", session_id="sess-reset-empty")
    assert_stream_invariants(second_events, terminal="done")
    assert second_events[-1].data["reason"] == "completed"
    assert second_events[-1].data["turns"] == 2
    assert len(model.calls) == 4
    assert [event.seq for event in second_events] == list(
        range(1, len(second_events) + 1)
    )


async def test_new_run_resets_tool_rounds() -> None:
    """工具轮次按 run 隔离：max_turns=1 时第二次 run 仍从头获得一轮工具额度。"""
    calls = [
        ToolCall(id="call_r1", name="calculator", arguments='{"expression": "1+1"}'),
        ToolCall(id="call_r2", name="calculator", arguments='{"expression": "2+2"}'),
    ]
    model = FakeModel(
        [
            stream_items(
                tool_calls=(calls[0],),
                usage=make_usage(10, 1),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("第一轮 2",), usage=make_usage(11, 2)),
            stream_items(
                tool_calls=(calls[1],),
                usage=make_usage(12, 1),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("第二轮 4",), usage=make_usage(13, 2)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store, config=make_config(max_turns=1))

    first_events = await collect_events(agent, "第一问", session_id="sess-reset-rounds")
    second_events = await collect_events(
        agent, "第二问", session_id="sess-reset-rounds"
    )
    assert first_events[-1].data["reason"] == "completed"
    assert second_events[-1].data["reason"] == "completed"
    assert [len(schemas) > 0 for schemas in model.tool_schemas] == [
        True,
        False,
        True,
        False,
    ]
    assert event_call_ids(second_events, "tool_call") == ["call_r2"]
    assert tool_result_for(second_events, "call_r2").data["output"] == "4"
