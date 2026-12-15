"""Agent 核心循环的单测（P1）：全部使用假模型，不调用真实 API、不读取 .env。"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import AsyncIterator
from copy import deepcopy
from datetime import datetime
from typing import Any

import pytest
from conftest import FakeModel, make_usage

from agent.config import Config
from agent.events import Event
from agent.executor import Executor
from agent.loop import SYSTEM_PROMPT, Agent, ModelProtocol, new_session_id
from agent.model import ModelError, StreamItem, ToolCall
from agent.registry import ToolRegistry, discover_tools
from agent.storage import MemoryStore

TEST_CONFIG = Config(
    model="fake-model",
    base_url="https://example.test",
    api_key="test-key",
)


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


class RaisingModel:
    """首轮请求即抛出预设异常的假模型，用于验证循环的异常兜底。"""

    def __init__(self, error: BaseException) -> None:
        """保存要抛出的异常并初始化请求记录。"""
        self.error = error
        self.calls: list[list[dict[str, Any]]] = []

    async def stream(
        self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]
    ) -> AsyncIterator[StreamItem]:
        """记录请求后立即抛出预设异常，保持异步生成器形态。"""
        self.calls.append(deepcopy(messages))
        raise self.error
        yield StreamItem(kind="end")


def make_agent(
    model: ModelProtocol,
    *,
    store: MemoryStore | None = None,
    config: Config | None = None,
    registry: ToolRegistry | None = None,
) -> Agent:
    """用真实的工具注册表/执行器与测试配置组装一个 Agent。"""
    resolved_registry = discover_tools() if registry is None else registry
    resolved_store = MemoryStore() if store is None else store
    resolved_config = TEST_CONFIG if config is None else config
    return Agent(
        model=model,
        registry=resolved_registry,
        executor=Executor(resolved_registry),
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


def tool_call_events(events: list[Event]) -> list[Event]:
    """按出现顺序返回全部 tool_call 事件。"""
    return [event for event in events if event.type == "tool_call"]


def test_new_session_id_is_twelve_hex_chars() -> None:
    """new_session_id 返回 12 位小写十六进制，且多次生成互不相同。"""
    ids = [new_session_id() for _ in range(10)]
    assert all(re.fullmatch(r"[0-9a-f]{12}", session_id) for session_id in ids)
    assert len(set(ids)) == len(ids)


def test_system_prompt_has_principles_without_tool_or_vendor_names() -> None:
    """固定系统提示说明身份与工具原则，不列具体工具名，也不出现厂商名。"""
    for keyword in ("助手", "专用工具", "通用工具", "编造", "失败", "简洁"):
        assert keyword in SYSTEM_PROMPT
    for forbidden in ("calculator", "now", "DeepSeek", "deepseek", "OpenAI", "openai"):
        assert forbidden not in SYSTEM_PROMPT


async def test_direct_answer_emits_events_and_persists_assistant() -> None:
    """直接回答：事件顺序、思考起止、正文增量、done 累计与助手入库均符合契约。"""
    usage = make_usage(10, 5)
    model = FakeModel(
        [
            stream_items(
                reasoning=("先想", "一想"),
                texts=("你好", "，世界！"),
                usage=usage,
            )
        ]
    )
    registry = discover_tools()
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events = await collect_events(agent, "打个招呼")
    assert_stream_invariants(events, terminal="done")

    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "thinking",
        "message",
        "message",
        "thinking",
        "done",
    ]
    assert [event.turn for event in events] == [1] * len(events)
    assert events[0].data == {"phase": "start"}
    assert events[1].data == {"phase": "delta", "delta": "先想"}
    assert events[2].data == {"phase": "delta", "delta": "一想"}
    assert events[3].data == {"delta": "你好"}
    assert events[4].data == {"delta": "，世界！"}
    assert events[5].data == {"phase": "end", "usage": usage}
    assert events[6].data == {"reason": "completed", "turns": 1, "usage": usage}

    session_id = events[0].session_id
    assert re.fullmatch(r"[0-9a-f]{12}", session_id)
    assert model.calls == [
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "打个招呼"},
        ]
    ]
    assert model.tool_schemas == [registry.schemas(None)]
    assert model.tool_schemas[0], "默认应把全部工具 Schema 传给模型"

    assert store.conversations == {session_id: "fake-model"}
    assert store.messages[session_id] == [
        {"role": "user", "content": "打个招呼"},
        {
            "role": "assistant",
            "content": "你好，世界！",
            "reasoning_content": "先想一想",
        },
    ]
    assert store.tool_logs[session_id] == []


async def test_single_tool_call_roundtrip() -> None:
    """一次工具调用：calculator 算出 123*456，结果回填后进入第二轮并给出最终回答。"""
    first_usage = make_usage(100, 20)
    second_usage = make_usage(150, 15)
    call = ToolCall(
        id="call_calc_1", name="calculator", arguments='{"expression": "123*456"}'
    )
    model = FakeModel(
        [
            stream_items(
                reasoning=("先算", "一下"),
                tool_calls=(call,),
                usage=first_usage,
                finish_reason="tool_calls",
            ),
            stream_items(
                reasoning=("结果是 56088",),
                texts=("123 × 456 = 56088。",),
                usage=second_usage,
            ),
        ]
    )
    registry = discover_tools()
    store = MemoryStore()
    agent = make_agent(model, store=store, registry=registry)

    events = await collect_events(
        agent, "用 calculator 算 123*456", session_id="sess-tool"
    )
    assert_stream_invariants(events, terminal="done")

    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "thinking",
        "thinking",
        "message",
        "thinking",
        "done",
    ]
    assert [event.turn for event in events] == [1] * 6 + [2] * 5
    assert [event.seq for event in events] == list(range(1, 12))

    tool_call_event = events[4]
    assert tool_call_event.data == {
        "call_id": "call_calc_1",
        "name": "calculator",
        "arguments": {"expression": "123*456"},
    }
    result_data = events[5].data
    assert set(result_data) == {
        "call_id",
        "name",
        "ok",
        "status",
        "output",
        "elapsed_ms",
    }
    assert result_data["call_id"] == "call_calc_1"
    assert result_data["name"] == "calculator"
    assert result_data["ok"] is True
    assert result_data["status"] == "ok"
    assert result_data["output"] == "56088"
    assert isinstance(result_data["elapsed_ms"], int)
    assert result_data["elapsed_ms"] >= 0

    assert events[3].data == {"phase": "end", "usage": first_usage}
    assert events[9].data == {"phase": "end", "usage": second_usage}
    assert events[10].data == {
        "reason": "completed",
        "turns": 2,
        "usage": {
            "prompt_tokens": 250,
            "completion_tokens": 35,
            "total_tokens": 285,
        },
    }

    expected_tool_calls = [
        {
            "id": "call_calc_1",
            "type": "function",
            "function": {
                "name": "calculator",
                "arguments": '{"expression": "123*456"}',
            },
        }
    ]
    all_schemas = registry.schemas(None)
    assert model.tool_schemas == [all_schemas, all_schemas]
    assert all_schemas, "带工具的请求必须传入非空工具 Schema"
    assert model.calls[0] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "用 calculator 算 123*456"},
    ]
    assert model.calls[1] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "用 calculator 算 123*456"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "先算一下",
            "tool_calls": expected_tool_calls,
        },
        {"role": "tool", "tool_call_id": "call_calc_1", "content": "56088"},
    ]

    stored = store.messages["sess-tool"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert stored == [
        {"role": "user", "content": "用 calculator 算 123*456"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "先算一下",
            "tool_calls": expected_tool_calls,
        },
        {"role": "tool", "tool_call_id": "call_calc_1", "content": "56088"},
        {
            "role": "assistant",
            "content": "123 × 456 = 56088。",
            "reasoning_content": "结果是 56088",
        },
    ]
    assert store.conversations == {"sess-tool": "fake-model"}

    logs = store.tool_logs["sess-tool"]
    assert len(logs) == 1
    entry = logs[0]
    assert entry.session_id == "sess-tool"
    assert entry.turn == 1
    assert entry.call == call
    assert entry.result.ok is True
    assert entry.result.status == "ok"
    assert entry.result.text == "56088"
    assert entry.result.elapsed_ms >= 0


async def test_multi_round_tool_calls() -> None:
    """多轮工具：先 now 再 calculator，最后回答；工具轮次、配对与累计 usage 正确。"""
    usages = (make_usage(50, 10), make_usage(80, 12), make_usage(120, 20))
    call_now = ToolCall(id="call_now_1", name="now", arguments="{}")
    call_calc = ToolCall(
        id="call_calc_2", name="calculator", arguments='{"expression": "2+3*4"}'
    )
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call_now,), usage=usages[0], finish_reason="tool_calls"
            ),
            stream_items(
                tool_calls=(call_calc,), usage=usages[1], finish_reason="tool_calls"
            ),
            stream_items(texts=("计算结果是 14。",), usage=usages[2]),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(
        agent, "先看现在时间，再算 2+3*4", session_id="sess-multi"
    )
    assert_stream_invariants(events, terminal="done")

    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "thinking",
        "message",
        "thinking",
        "done",
    ]
    assert [event.turn for event in events] == [1] * 4 + [2] * 4 + [3] * 4

    pairs = [
        (event.data["call_id"], event.data["name"])
        for event in events
        if event.type in ("tool_call", "tool_result")
    ]
    assert pairs == [
        ("call_now_1", "now"),
        ("call_now_1", "now"),
        ("call_calc_2", "calculator"),
        ("call_calc_2", "calculator"),
    ]
    assert events[1].data == {"phase": "end", "usage": usages[0]}
    assert events[5].data == {"phase": "end", "usage": usages[1]}
    assert events[10].data == {"phase": "end", "usage": usages[2]}
    assert events[11].data == {
        "reason": "completed",
        "turns": 3,
        "usage": {
            "prompt_tokens": 250,
            "completion_tokens": 42,
            "total_tokens": 292,
        },
    }

    now_result = tool_result_for(events, "call_now_1")
    assert now_result.turn == 1
    assert now_result.data["ok"] is True
    now_output = now_result.data["output"]
    assert isinstance(now_output, str)
    parsed_now = datetime.fromisoformat(now_output)
    assert parsed_now.tzinfo is not None

    calc_result = tool_result_for(events, "call_calc_2")
    assert calc_result.turn == 2
    assert calc_result.data["ok"] is True
    assert calc_result.data["status"] == "ok"
    assert calc_result.data["output"] == "14"

    stored = store.messages["sess-multi"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    tool_messages = [message for message in stored if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in tool_messages] == [
        "call_now_1",
        "call_calc_2",
    ]
    assert tool_messages[0]["content"] == now_output
    assert tool_messages[1]["content"] == "14"
    assert stored[5] == {"role": "assistant", "content": "计算结果是 14。"}

    logs = store.tool_logs["sess-multi"]
    assert [(entry.turn, entry.call.name) for entry in logs] == [
        (1, "now"),
        (2, "calculator"),
    ]
    assert logs[0].result.text == now_output
    assert logs[1].result.text == "14"


async def test_multiple_tool_calls_in_one_round_execute_in_order() -> None:
    """同一轮返回多个工具调用：按顺序逐个执行并配对，全部回填后再进入下一轮。"""
    call_now = ToolCall(id="call_multi_now", name="now", arguments="{}")
    call_calc = ToolCall(
        id="call_multi_calc", name="calculator", arguments='{"expression": "7*8"}'
    )
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call_now, call_calc),
                usage=make_usage(60, 14),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("时间和 56 都拿到了。",), usage=make_usage(90, 10)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "看时间并算 7*8", session_id="sess-batch")
    assert_stream_invariants(events, terminal="done")

    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "tool_call",
        "tool_result",
        "tool_call",
        "tool_result",
        "thinking",
        "message",
        "thinking",
        "done",
    ]
    assert [event.turn for event in events] == [1] * 6 + [2] * 4
    assert [event.data["call_id"] for event in tool_call_events(events)] == [
        "call_multi_now",
        "call_multi_calc",
    ]
    assert tool_result_for(events, "call_multi_now").data["ok"] is True
    assert tool_result_for(events, "call_multi_calc").data["output"] == "56"

    stored = store.messages["sess-batch"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
    ]
    assert stored[1]["tool_calls"][0]["id"] == "call_multi_now"
    assert stored[1]["tool_calls"][1]["id"] == "call_multi_calc"
    assert [message["tool_call_id"] for message in stored[2:4]] == [
        "call_multi_now",
        "call_multi_calc",
    ]
    assert [message["role"] for message in model.calls[1]] == [
        "system",
        "user",
        "assistant",
        "tool",
        "tool",
    ]
    assert [
        (entry.turn, entry.call.name) for entry in store.tool_logs["sess-batch"]
    ] == [
        (1, "now"),
        (1, "calculator"),
    ]


async def test_unknown_tool_is_fed_back_and_loop_continues() -> None:
    """模型调用不存在的工具：执行器返回 error 结果，回填后循环继续并正常完成。"""
    bad_call = ToolCall(id="call_missing", name="no_such_tool", arguments='{"x": 1}')
    model = FakeModel(
        [
            stream_items(
                tool_calls=(bad_call,),
                usage=make_usage(30, 9),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("工具不可用，我直接回答。",), usage=make_usage(40, 8)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "调用不存在的工具", session_id="sess-unknown")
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
    assert events[2].data == {
        "call_id": "call_missing",
        "name": "no_such_tool",
        "arguments": {"x": 1},
    }
    result_data = events[3].data
    assert result_data["call_id"] == "call_missing"
    assert result_data["name"] == "no_such_tool"
    assert result_data["ok"] is False
    assert result_data["status"] == "error"
    assert "工具不存在" in result_data["output"]
    assert "no_such_tool" in result_data["output"]

    assert events[-1].data == {
        "reason": "completed",
        "turns": 2,
        "usage": make_usage(70, 17),
    }
    stored = store.messages["sess-unknown"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert stored[2]["content"] == result_data["output"]
    assert model.calls[1][-1] == {
        "role": "tool",
        "tool_call_id": "call_missing",
        "content": result_data["output"],
    }
    logs = store.tool_logs["sess-unknown"]
    assert len(logs) == 1
    assert logs[0].turn == 1
    assert logs[0].result.ok is False
    assert logs[0].result.status == "error"
    assert logs[0].result.text == result_data["output"]


@pytest.mark.parametrize(
    ("arguments", "expected_arguments"),
    [
        ('{"expression": 123}', {"expression": 123}),
        ('{"expression": ', '{"expression": '),
        ("{}", {}),
    ],
    ids=["type-error", "invalid-json", "missing-required"],
)
async def test_invalid_tool_arguments_are_fed_back(
    arguments: str, expected_arguments: object
) -> None:
    """计算器参数非法：执行器返回 error 结果，事件保留原始参数，循环继续并完成。"""
    bad_call = ToolCall(id="call_bad_args", name="calculator", arguments=arguments)
    model = FakeModel(
        [
            stream_items(
                tool_calls=(bad_call,),
                usage=make_usage(20, 6),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("参数有误，已说明情况。",), usage=make_usage(30, 7)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(
        agent, "用错误参数调用 calculator", session_id="sess-args"
    )
    assert_stream_invariants(events, terminal="done")

    assert events[2].data["call_id"] == "call_bad_args"
    assert events[2].data["arguments"] == expected_arguments
    result_data = events[3].data
    assert result_data["ok"] is False
    assert result_data["status"] == "error"
    output = result_data["output"]
    assert isinstance(output, str)
    assert output

    assert events[-1].data == {
        "reason": "completed",
        "turns": 2,
        "usage": make_usage(50, 13),
    }
    stored = store.messages["sess-args"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert stored[2]["content"] == output
    logs = store.tool_logs["sess-args"]
    assert len(logs) == 1
    assert logs[0].turn == 1
    assert logs[0].result.status == "error"


async def test_calculator_failure_is_fed_back_and_loop_continues() -> None:
    """工具执行失败（计算器除零）：结果以 status=error 回填，循环继续并正常完成。"""
    bad_call = ToolCall(
        id="call_div_zero", name="calculator", arguments='{"expression": "1/0"}'
    )
    model = FakeModel(
        [
            stream_items(
                tool_calls=(bad_call,),
                usage=make_usage(21, 8),
                finish_reason="tool_calls",
            ),
            stream_items(texts=("计算失败，无法除以零。",), usage=make_usage(31, 9)),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "计算 1/0", session_id="sess-div-zero")
    assert_stream_invariants(events, terminal="done")

    result_data = events[3].data
    assert result_data["ok"] is False
    assert result_data["status"] == "error"
    assert isinstance(result_data["output"], str)
    assert result_data["output"]
    assert events[-1].data["reason"] == "completed"
    assert events[-1].data["turns"] == 2
    stored = store.messages["sess-div-zero"]
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert stored[2]["content"] == result_data["output"]
    assert store.tool_logs["sess-div-zero"][0].result.ok is False


async def test_length_truncated_tool_calls_are_not_executed() -> None:
    """finish_reason=length 且含工具调用：不执行工具、不存助手消息，只以 error 结束。"""
    call = ToolCall(id="call_cut", name="calculator", arguments='{"expression": "1+1"}')
    usage = make_usage(20, 30)
    model = FakeModel(
        [
            stream_items(
                reasoning=("打算调用", "计算器"),
                tool_calls=(call,),
                usage=usage,
                finish_reason="length",
            )
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "算一下 1+1", session_id="sess-length")
    assert_stream_invariants(events, terminal="error")

    assert [event.type for event in events] == [
        "thinking",
        "thinking",
        "thinking",
        "thinking",
        "error",
    ]
    assert [event.turn for event in events] == [1, 1, 1, 1, 1]
    assert events[1].data == {"phase": "delta", "delta": "打算调用"}
    assert events[2].data == {"phase": "delta", "delta": "计算器"}
    assert events[3].data == {"phase": "end", "usage": usage}
    assert events[4].data == {
        "code": "model_error",
        "message": "模型响应因长度限制被截断，工具调用未执行",
    }
    # 没有工具调用、工具结果与 done；模型只被请求一次，助手消息不落库。
    assert [
        event.type
        for event in events
        if event.type in ("tool_call", "tool_result", "done")
    ] == []
    assert len(model.calls) == 1
    assert store.messages["sess-length"] == [{"role": "user", "content": "算一下 1+1"}]
    assert store.tool_logs["sess-length"] == []


async def test_length_with_text_only_is_treated_as_final_answer() -> None:
    """finish_reason=length 但只有正文：按普通最终回答处理，落库并 done(completed)。"""
    usage = make_usage(7, 3)
    model = FakeModel(
        [stream_items(texts=("被截断的", "正文"), usage=usage, finish_reason="length")]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "写一段长文", session_id="sess-length-text")
    assert_stream_invariants(events, terminal="done")

    assert [event.type for event in events] == [
        "thinking",
        "message",
        "message",
        "thinking",
        "done",
    ]
    assert events[-1].data == {"reason": "completed", "turns": 1, "usage": usage}
    assert store.messages["sess-length-text"] == [
        {"role": "user", "content": "写一段长文"},
        {"role": "assistant", "content": "被截断的正文"},
    ]
    assert len(model.calls) == 1


async def test_reasoning_content_is_passed_back_with_tool_calls() -> None:
    """第 2 轮请求带回第 1 轮助手消息的 reasoning_content 与 tool_calls。

    带工具的请求中 schemas 非空；存储里的助手消息也保留 reasoning_content。
    """
    call = ToolCall(id="call_r", name="calculator", arguments='{"expression": "6*7"}')
    model = FakeModel(
        [
            stream_items(
                reasoning=("第一步：", "先算 6*7"),
                tool_calls=(call,),
                usage=make_usage(11, 13),
                finish_reason="tool_calls",
            ),
            stream_items(
                reasoning=("收到结果",), texts=("42",), usage=make_usage(17, 5)
            ),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "算 6*7", session_id="sess-reasoning")
    assert_stream_invariants(events, terminal="done")
    assert events[-1].data["reason"] == "completed"
    assert len(model.calls) == 2

    second_request = model.calls[1]
    assert [message["role"] for message in second_request] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]
    assistant_message = second_request[2]
    assert assistant_message["reasoning_content"] == "第一步：先算 6*7"
    assert assistant_message["content"] == ""
    assert assistant_message["tool_calls"] == [
        {
            "id": "call_r",
            "type": "function",
            "function": {"name": "calculator", "arguments": '{"expression": "6*7"}'},
        }
    ]
    assert second_request[3] == {
        "role": "tool",
        "tool_call_id": "call_r",
        "content": "42",
    }
    assert model.tool_schemas[0], "带工具请求的 schemas 不能为空"
    assert model.tool_schemas[1] == model.tool_schemas[0]

    stored_assistant = store.messages["sess-reasoning"][1]
    assert stored_assistant["reasoning_content"] == "第一步：先算 6*7"
    assert stored_assistant["tool_calls"] == assistant_message["tool_calls"]


async def test_tools_parameter_controls_schemas() -> None:
    """工具过滤：空列表不传工具；名单只传 calculator；None 传全部工具。"""
    registry = discover_tools()
    all_names = {schema["function"]["name"] for schema in registry.schemas(None)}
    assert all_names == {
        "calculator",
        "fetch_url",
        "file_read",
        "file_write",
        "now",
        "shell",
        "sql_query",
    }

    model_empty = FakeModel([stream_items(texts=("直接回答",), usage=make_usage())])
    agent_empty = make_agent(model_empty, registry=registry)
    events_empty = await collect_events(agent_empty, "不用工具", tools=[])
    assert events_empty[-1].type == "done"
    assert model_empty.tool_schemas == [[]]

    model_one = FakeModel([stream_items(texts=("只给计算器",), usage=make_usage())])
    agent_one = make_agent(model_one, registry=registry)
    events_one = await collect_events(agent_one, "只给计算器", tools=["calculator"])
    assert events_one[-1].type == "done"
    assert model_one.tool_schemas == [registry.schemas(["calculator"])]
    assert [schema["function"]["name"] for schema in model_one.tool_schemas[0]] == [
        "calculator"
    ]

    model_all = FakeModel([stream_items(texts=("全部工具",), usage=make_usage())])
    agent_all = make_agent(model_all, registry=registry)
    events_all = await collect_events(agent_all, "全部工具", tools=None)
    assert events_all[-1].type == "done"
    assert model_all.tool_schemas == [registry.schemas(None)]
    assert {
        schema["function"]["name"] for schema in model_all.tool_schemas[0]
    } == all_names


async def test_missing_api_key_yields_single_config_error() -> None:
    """缺少 API_KEY：只产出一条 error(config_error)，不写存储、不请求模型。"""
    model = FakeModel([])
    store = MemoryStore()
    config = Config(model="fake-model", base_url="https://example.test", api_key="")
    agent = make_agent(model, store=store, config=config)

    events = await collect_events(agent, "你好", session_id="sess-config")
    assert len(events) == 1
    event = events[0]
    assert event.type == "error"
    assert event.session_id == "sess-config"
    assert event.turn == 0
    assert event.seq == 1
    assert event.data["code"] == "config_error"
    message = event.data["message"]
    assert "API_KEY" in message
    assert "MODEL" not in message
    assert "BASE_URL" not in message

    assert model.calls == []
    assert model.tool_schemas == []
    assert store.conversations == {}
    assert store.messages == {}
    assert store.tool_logs == {}


async def test_missing_config_lists_all_missing_names() -> None:
    """MODEL、BASE_URL、API_KEY 全缺时，error 消息列出全部缺失项且不写存储。"""
    model = FakeModel([])
    store = MemoryStore()
    config = Config(model="", base_url="", api_key="")
    agent = make_agent(model, store=store, config=config)

    events = await collect_events(agent, "你好")
    assert len(events) == 1
    event = events[0]
    assert event.type == "error"
    assert event.turn == 0
    assert event.seq == 1
    assert re.fullmatch(r"[0-9a-f]{12}", event.session_id)
    assert event.data["code"] == "config_error"
    message = event.data["message"]
    for name in ("MODEL", "BASE_URL", "API_KEY"):
        assert name in message

    assert model.calls == []
    assert store.conversations == {}
    assert store.messages == {}
    assert store.tool_logs == {}


async def test_config_error_never_leaks_config_values_or_secret() -> None:
    """只缺 BASE_URL 时，error 消息只报缺失项名称，绝不出现模型名或 API Key。"""
    model = FakeModel([])
    store = MemoryStore()
    config = Config(
        model="secret-model-name",
        base_url="",
        api_key="sk-test-super-secret",
    )
    agent = make_agent(model, store=store, config=config)

    events = await collect_events(agent, "你好", session_id="sess-leak")
    assert len(events) == 1
    message = events[0].data["message"]
    assert "BASE_URL" in message
    assert "MODEL" not in message
    assert "API_KEY" not in message
    assert "secret-model-name" not in message
    assert "sk-test-super-secret" not in message

    assert model.calls == []
    assert store.conversations == {}
    assert store.messages == {}
    assert store.tool_logs == {}


@pytest.mark.parametrize("code", ["model_error", "config_error"])
async def test_model_error_is_propagated_as_error_event(code: str) -> None:
    """模型层抛 ModelError：保留其错误码与消息，以唯一 error 事件结束且不存助手消息。"""
    model = RaisingModel(ModelError(code, "模拟模型调用失败"))
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "你好", session_id="sess-err")
    assert_stream_invariants(events, terminal="error")

    assert [event.type for event in events] == ["thinking", "error"]
    assert events[0].data == {"phase": "start"}
    assert [event.turn for event in events] == [1, 1]
    assert events[1].data == {"code": code, "message": "模拟模型调用失败"}
    assert len(model.calls) == 1
    assert store.messages["sess-err"] == [{"role": "user", "content": "你好"}]
    assert store.tool_logs["sess-err"] == []


async def test_unexpected_exception_becomes_internal_error() -> None:
    """未预期异常转为 internal_error，末尾事件为 error，且脱敏 API Key。"""
    secret_key = "sk-test-super-secret"
    config = Config(
        model="fake-model",
        base_url="https://example.test",
        api_key=secret_key,
    )
    model = RaisingModel(RuntimeError(f"意外崩溃，泄漏 {secret_key}"))
    store = MemoryStore()
    agent = make_agent(model, store=store, config=config)

    events = await collect_events(agent, "你好", session_id="sess-internal")
    assert_stream_invariants(events, terminal="error")

    assert [event.type for event in events] == ["thinking", "error"]
    error_data = events[-1].data
    assert error_data["code"] == "internal_error"
    message = error_data["message"]
    assert "RuntimeError" in message
    assert "意外崩溃" in message
    assert secret_key not in message
    assert "***" in message
    assert len(model.calls) == 1
    assert store.messages["sess-internal"] == [{"role": "user", "content": "你好"}]
    assert store.tool_logs["sess-internal"] == []


async def test_cancelled_error_is_not_swallowed() -> None:
    """asyncio.CancelledError 属于取消语义，不转成 error 事件，而是向调用方传播。"""
    model = RaisingModel(asyncio.CancelledError())
    store = MemoryStore()
    agent = make_agent(model, store=store)
    collected: list[Event] = []

    with pytest.raises(asyncio.CancelledError):
        async for event in agent.run("你好", session_id="sess-cancel"):
            collected.append(event)

    assert [event.type for event in collected] == ["thinking"]
    assert store.messages["sess-cancel"] == [{"role": "user", "content": "你好"}]
    assert store.tool_logs["sess-cancel"] == []


async def test_explicit_history_and_system_summary_ordering() -> None:
    """显式传入 history：不改调用方列表、不加载旧消息，摘要保留在固定系统提示后。"""
    model = FakeModel([stream_items(texts=("好的",), usage=make_usage())])
    store = MemoryStore()
    store.ensure_conversation("sess-hist", "fake-model")
    store.append_message("sess-hist", {"role": "user", "content": "更早的问题"})
    store.append_message("sess-hist", {"role": "assistant", "content": "更早的回答"})
    agent = make_agent(model, store=store)
    history: list[dict[str, Any]] = [
        {"role": "system", "content": "历史摘要：之前聊过更早的话题。"},
        {"role": "user", "content": "之前的问题"},
        {"role": "assistant", "content": "之前的回答"},
    ]
    history_snapshot = deepcopy(history)

    events = await collect_events(
        agent, "现在的问题", history=history, session_id="sess-hist"
    )
    assert_stream_invariants(events, terminal="done")
    assert history == history_snapshot, "不得修改调用方传入的 history 列表与消息"
    assert model.calls[0] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": "历史摘要：之前聊过更早的话题。"},
        {"role": "user", "content": "之前的问题"},
        {"role": "assistant", "content": "之前的回答"},
        {"role": "user", "content": "现在的问题"},
    ]
    # 显式传入 history 时不加载 store 里的旧消息；新消息仍追加到会话记录末尾。
    assert store.messages["sess-hist"] == [
        {"role": "user", "content": "更早的问题"},
        {"role": "assistant", "content": "更早的回答"},
        {"role": "user", "content": "现在的问题"},
        {"role": "assistant", "content": "好的"},
    ]


def test_prepare_puts_fixed_system_prompt_first_and_keeps_summary() -> None:
    """_prepare 在消息最前拼固定系统提示，历史中的摘要紧随其后，且不修改传入列表。"""
    agent = make_agent(FakeModel([]))
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "历史摘要"},
        {"role": "user", "content": "你好"},
    ]
    snapshot = deepcopy(messages)

    prepared = agent._prepare(messages)

    assert prepared == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": "历史摘要"},
        {"role": "user", "content": "你好"},
    ]
    assert messages == snapshot
    assert prepared is not messages
    assert prepared[0] is not messages[0]


async def test_second_run_loads_history_and_resets_seq_turn_and_usage() -> None:
    """同一会话第二次 run：载入上次历史，seq/turn/usage 重新开始，消息继续追加。"""
    model = FakeModel(
        [
            stream_items(
                reasoning=("第一轮思考",),
                texts=("第一轮回答",),
                usage=make_usage(10, 5),
            ),
            stream_items(
                reasoning=("第二轮思考",),
                texts=("第二轮回答",),
                usage=make_usage(20, 6),
            ),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    first_events = await collect_events(agent, "第一问", session_id="sess-repeat")
    second_events = await collect_events(agent, "第二问", session_id="sess-repeat")

    assert [event.seq for event in first_events] == list(
        range(1, len(first_events) + 1)
    )
    assert [event.seq for event in second_events] == list(
        range(1, len(second_events) + 1)
    )
    assert first_events[-1].type == "done"
    assert second_events[-1].type == "done"
    assert first_events[-1].data["usage"] == make_usage(10, 5)
    assert all(event.turn == 1 for event in second_events)
    assert second_events[-1].data == {
        "reason": "completed",
        "turns": 1,
        "usage": make_usage(20, 6),
    }

    assert model.calls[0] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "第一问"},
    ]
    assert model.calls[1] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "第一问"},
        {
            "role": "assistant",
            "content": "第一轮回答",
            "reasoning_content": "第一轮思考",
        },
        {"role": "user", "content": "第二问"},
    ]
    assert [message["role"] for message in store.messages["sess-repeat"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert store.conversations == {"sess-repeat": "fake-model"}


async def test_sessions_keep_separate_histories() -> None:
    """不同 session 的消息历史互不串扰。"""
    model = FakeModel(
        [
            stream_items(texts=("A 的回答",), usage=make_usage()),
            stream_items(texts=("B 的回答",), usage=make_usage()),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    await collect_events(agent, "A 的问题", session_id="sess-a")
    await collect_events(agent, "B 的问题", session_id="sess-b")

    assert [message["content"] for message in model.calls[1]] == [
        SYSTEM_PROMPT,
        "B 的问题",
    ]
    assert store.messages["sess-a"] == [
        {"role": "user", "content": "A 的问题"},
        {"role": "assistant", "content": "A 的回答"},
    ]
    assert store.messages["sess-b"] == [
        {"role": "user", "content": "B 的问题"},
        {"role": "assistant", "content": "B 的回答"},
    ]


async def test_usage_accumulates_with_missing_fields() -> None:
    """用量缺字段时按 0 累计；thinking.end 保留本轮原始值，done.usage 为累计值。"""
    call = ToolCall(id="call_u", name="calculator", arguments='{"expression": "1+2"}')
    first_usage = {"prompt_tokens": 5}
    second_usage = {"completion_tokens": 3, "total_tokens": 9}
    model = FakeModel(
        [
            stream_items(
                tool_calls=(call,), usage=first_usage, finish_reason="tool_calls"
            ),
            stream_items(texts=("3",), usage=second_usage),
        ]
    )
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "算 1+2", session_id="sess-usage")
    assert_stream_invariants(events, terminal="done")

    assert events[1].data == {"phase": "end", "usage": first_usage}
    assert events[-2].data == {"phase": "end", "usage": second_usage}
    assert events[-1].data == {
        "reason": "completed",
        "turns": 2,
        "usage": {
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 9,
        },
    }


async def test_missing_usage_defaults_to_zero() -> None:
    """模型未返回 usage：thinking.end 仍带 usage=None，done.usage 三个字段均为 0。"""
    model = FakeModel([stream_items(texts=("没有用量",), usage=None)])
    store = MemoryStore()
    agent = make_agent(model, store=store)

    events = await collect_events(agent, "你好", session_id="sess-no-usage")
    assert_stream_invariants(events, terminal="done")

    assert events[-2].data == {"phase": "end", "usage": None}
    assert events[-1].data == {
        "reason": "completed",
        "turns": 1,
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }
