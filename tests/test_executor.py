"""工具执行器 Executor 的单元测试。

覆盖参数解析、Schema 校验、权限矩阵、写前确认、超时与超时覆盖、异常值化、
返回值字符串化、8000 字符截断与 ctx 注入；P1 既有用例保持有效。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from agent.executor import (
    TOOL_RESULT_LIMIT,
    ConfirmCallback,
    ExecutionResult,
    Executor,
    ToolContext,
    ToolError,
    ToolTimeout,
)
from agent.model import ToolCall
from agent.registry import ToolRegistry, ToolSpec

_TYPE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "count": {"type": "integer"},
        "ratio": {"type": "number"},
        "flag": {"type": "boolean"},
        "label": {"type": "string"},
        "tags": {"type": "array"},
    },
    "required": [],
}

_ENUM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"mode": {"type": "string", "enum": ["read", "write"]}},
    "required": ["mode"],
}

_RANGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"n": {"type": "integer", "minimum": 1, "maximum": 10}},
    "required": ["n"],
}

_NESTED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "options": {
            "type": "object",
            "properties": {"count": {"type": "integer", "minimum": 1}},
            "required": ["count"],
        },
        "ids": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["options"],
}


# ---------------------------------------------------------------------------
# 测试用 handler
# ---------------------------------------------------------------------------


def _noop() -> str:
    """无参数测试工具：返回固定文本。"""
    return "ok"


def _add(a: int, b: int) -> int:
    """返回两数之和。"""
    return a + b


def _echo_text(text: str) -> str:
    """原样返回文本参数。"""
    return text


def _accept_anything(**kwargs: Any) -> str:
    """接受任意关键字参数并按 JSON 返回，用于 Schema 校验测试。"""
    return json.dumps(kwargs, ensure_ascii=False, sort_keys=True)


def _with_ctx(a: int, ctx: ToolContext) -> str:
    """把收到的上下文拼成文本，用于验证 ctx 注入。"""
    return f"a={a};workspace={ctx.workspace};mode={ctx.mode};timeout={ctx.timeout}"


def _with_demo_db(a: int, ctx: ToolContext) -> str:
    """把 ctx.demo_db 拼进结果，用于验证演示库路径注入。"""
    return f"a={a};demo_db={ctx.demo_db}"


def _write_handler(text: str) -> str:
    """写工具的测试 handler：返回带前缀的文本。"""
    return f"written:{text}"


def _echo_any(text: str) -> str:
    """原样返回 text 参数，用于构造超长结果测试截断。"""
    return text


def _raise_long_tool_error() -> str:
    """抛出超过 8000 字符的 ToolError，用于验证错误文本也会截断。"""
    raise ToolError("错" * 9000)


def _raise_long_tool_timeout() -> str:
    """抛出超过 8000 字符的 ToolTimeout，用于验证超时文本也会截断。"""
    raise ToolTimeout("超" * 9000)


def _return_long_dict() -> dict[str, Any]:
    """返回序列化后超过 8000 字符的字典，用于验证先字符串化再截断。"""
    return {"data": "字" * 9000}


def _raise_tool_error() -> str:
    """抛出带中文消息的 ToolError。"""
    raise ToolError("自定义工具失败")


def _raise_tool_error_empty() -> str:
    """抛出没有消息的 ToolError。"""
    raise ToolError()


def _raise_runtime_error() -> str:
    """抛出普通运行时异常。"""
    raise RuntimeError("boom")


def _raise_builtin_timeout() -> str:
    """抛出内置 TimeoutError。"""
    raise TimeoutError("底层操作超时")


def _raise_tool_timeout() -> str:
    """抛出 ToolTimeout。"""
    raise ToolTimeout("底层工具超时")


def _raise_empty_tool_timeout() -> str:
    """抛出没有消息的 ToolTimeout。"""
    raise ToolTimeout()


def _slow_handler() -> str:
    """睡眠 0.5 秒，用于触发执行器超时。"""
    time.sleep(0.5)
    return "done"


def _delayed_handler() -> str:
    """睡眠 0.05 秒后返回，用于验证耗时统计。"""
    time.sleep(0.05)
    return "delayed"


def _return_list() -> list[Any]:
    """返回列表，验证 JSON 字符串化。"""
    return [1, "中文", {"ok": True}, None]


def _return_dict() -> dict[str, Any]:
    """返回字典，验证 JSON 字符串化与中文不转义。"""
    return {"答案": 42, "items": ["甲", "乙"], "ok": True}


def _return_int() -> int:
    """返回整数，验证 str() 字符串化。"""
    return 42


def _return_none() -> None:
    """返回 None，验证 str() 字符串化。"""
    return None


def _return_bool() -> bool:
    """返回布尔值，验证 str() 字符串化。"""
    return True


def _return_unserializable() -> dict[str, Any]:
    """返回含不可 JSON 序列化值的字典，验证执行器把失败值化。"""
    return {"bad": object()}


# ---------------------------------------------------------------------------
# 测试脚手架
# ---------------------------------------------------------------------------


def make_registry(*specs: ToolSpec) -> ToolRegistry:
    """用给定 ToolSpec 构造独立注册表（不触碰全局 default_registry）。"""
    registry = ToolRegistry()
    for spec in specs:
        registry.register(spec)
    return registry


def make_spec(
    name: str,
    handler: Callable[..., Any] | None,
    *,
    parameters: dict[str, Any] | None = None,
    timeout: float = 10.0,
    permission: str = "read",
) -> ToolSpec:
    """构造测试用 ToolSpec；未给 parameters 时使用空对象 Schema。"""
    if parameters is None:
        parameters = {"type": "object", "properties": {}, "required": []}
    return ToolSpec(
        name=name,
        description=f"测试工具 {name}。",
        parameters=parameters,
        timeout=timeout,
        permission=permission,
        handler=handler,
    )


def make_write_spec(
    name: str = "writer",
    handler: Callable[..., Any] | None = _write_handler,
    *,
    timeout: float = 10.0,
) -> ToolSpec:
    """构造带必填 text 参数的写工具（permission=write），用于权限与确认测试。"""
    return make_spec(
        name,
        handler,
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        timeout=timeout,
        permission="write",
    )


def make_confirm(
    allow: bool,
    calls: list[tuple[ToolSpec, dict[str, Any]]] | None = None,
) -> ConfirmCallback:
    """构造记录入参并返回固定结果的同步确认回调。"""
    recorded = calls if calls is not None else []

    def confirm(spec: ToolSpec, args: dict[str, Any]) -> bool:
        recorded.append((spec, args))
        return allow

    return confirm


def make_async_confirm(
    allow: bool,
    calls: list[tuple[ToolSpec, dict[str, Any]]],
) -> ConfirmCallback:
    """构造记录入参并返回 awaitable 的异步确认回调。"""

    async def confirm(spec: ToolSpec, args: dict[str, Any]) -> bool:
        await asyncio.sleep(0)
        calls.append((spec, args))
        return allow

    return confirm


def make_forbidden_confirm() -> ConfirmCallback:
    """被调用即断言失败的确认回调，用于验证读工具与错误路径不会触发确认。"""

    def confirm(spec: ToolSpec, args: dict[str, Any]) -> bool:
        raise AssertionError(f"不应触发确认：{spec.name} {args}")

    return confirm


def _raising_confirm(spec: ToolSpec, args: dict[str, Any]) -> bool:
    """确认回调内部抛异常，用于验证执行器按拒绝处理且不向外抛出。"""
    raise RuntimeError("输入设备不可用")


def make_call(
    name: str,
    arguments: str | dict[str, Any] = "",
    *,
    call_id: str = "call-1",
) -> ToolCall:
    """构造测试用 ToolCall；arguments 为 dict 时自动转成 JSON 字符串。"""
    raw = (
        arguments
        if isinstance(arguments, str)
        else json.dumps(arguments, ensure_ascii=False)
    )
    return ToolCall(id=call_id, name=name, arguments=raw)


async def execute_one(
    spec: ToolSpec,
    arguments: str | dict[str, Any] = "",
    *,
    mode: str = "workspace",
    workspace: Path | None = None,
    confirm: ConfirmCallback | None = None,
    demo_db: Path | None = None,
    timeout_overrides: Mapping[str, float] | None = None,
) -> ExecutionResult:
    """用独立注册表构造 Executor 并执行一个 ToolCall，返回执行结果。"""
    executor = Executor(
        make_registry(spec),
        workspace=workspace,
        confirm=confirm,
        demo_db=demo_db,
        timeout_overrides=timeout_overrides,
    )
    return await executor.execute(make_call(spec.name, arguments), mode)


# ---------------------------------------------------------------------------
# 正常执行、参数解析与查表
# ---------------------------------------------------------------------------


async def test_execute_success() -> None:
    """正常执行返回 ok/ok、返回值的字符串化结果与非负整数耗时。"""
    spec = make_spec(
        "add",
        _add,
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    )
    result = await execute_one(spec, {"a": 2, "b": 3})
    assert result.ok is True
    assert result.status == "ok"
    assert result.text == "5"
    assert isinstance(result.elapsed_ms, int)
    assert result.elapsed_ms >= 0


async def test_empty_arguments_treated_as_empty_object() -> None:
    """空字符串与纯空白参数视为空对象，无参工具可以正常执行。"""
    spec = make_spec("ping", _noop)
    for raw in ("", "   "):
        result = await execute_one(spec, raw)
        assert result.ok is True
        assert result.status == "ok"
        assert result.text == "ok"


@pytest.mark.parametrize(
    "raw",
    ["{not json", '{"a": }', "not json at all", "[1, 2", '{"a": 1,}'],
)
async def test_invalid_json_returns_error(raw: str) -> None:
    """非法 JSON 参数返回 error，文本说明 JSON 解析失败。"""
    spec = make_spec("ping", _noop)
    result = await execute_one(spec, raw)
    assert result.ok is False
    assert result.status == "error"
    assert "JSON" in result.text


@pytest.mark.parametrize("raw", ["[1, 2]", "123", '"text"', "true", "null", "1.5"])
async def test_non_object_json_returns_error(raw: str) -> None:
    """JSON 解析结果不是对象（数组、数字、字符串、布尔、null）时返回 error。"""
    spec = make_spec("ping", _noop)
    result = await execute_one(spec, raw)
    assert result.ok is False
    assert result.status == "error"
    assert "JSON 对象" in result.text


async def test_invalid_json_reported_before_unknown_tool() -> None:
    """按规格顺序先解析参数再查表：非法 JSON 与未知工具同时出现时先报 JSON 错误。"""
    executor = Executor(ToolRegistry())
    result = await executor.execute(make_call("missing_tool", "{bad"))
    assert result.status == "error"
    assert "JSON" in result.text
    assert "工具不存在" not in result.text


async def test_malformed_tool_call_returns_error_instead_of_raising() -> None:
    """ToolCall 的 arguments/name 不是字符串时也只返回 error，不向循环抛异常。"""
    executor = Executor(make_registry(make_spec("ping", _noop)))
    for bad_arguments in (None, 123, {"a": 1}):
        bad_args_call = ToolCall(
            id="call-bad-args",
            name="ping",
            arguments=bad_arguments,  # type: ignore[arg-type]
        )
        result = await executor.execute(bad_args_call)
        assert result.ok is False
        assert result.status == "error"
        assert "JSON 字符串" in result.text

    bad_name_call = ToolCall(
        id="call-bad-name",
        name=None,  # type: ignore[arg-type]
        arguments="{}",
    )
    bad_name_result = await executor.execute(bad_name_call)
    assert bad_name_result.ok is False
    assert bad_name_result.status == "error"
    assert "工具名称必须是字符串" in bad_name_result.text


async def test_unknown_tool_returns_spec_text() -> None:
    """未知工具返回 error，文本严格为“工具不存在：名称”。"""
    executor = Executor(make_registry(make_spec("ping", _noop)))
    result = await executor.execute(make_call("no_such_tool", "{}"))
    assert result.ok is False
    assert result.status == "error"
    assert result.text == "工具不存在：no_such_tool"
    assert result.elapsed_ms >= 0


async def test_missing_handler_returns_error() -> None:
    """注册了没有 handler 的工具时返回 error，不抛 AttributeError。"""
    result = await execute_one(make_spec("no_handler", None), "{}")
    assert result.ok is False
    assert result.status == "error"
    assert "未实现" in result.text


async def test_missing_handler_write_follows_permission_and_confirm() -> None:
    """未实现 handler 的写工具先走权限与确认：只读/未确认 denied，确认后 error。"""
    spec = make_write_spec("no_handler_write", None)
    readonly = await execute_one(spec, {"text": "x"}, mode="read-only")
    assert readonly.status == "denied"
    assert "read-only" in readonly.text

    default_denied = await execute_one(spec, {"text": "x"})
    assert default_denied.status == "denied"
    assert "默认拒绝" in default_denied.text

    confirmed = await execute_one(spec, {"text": "x"}, confirm=make_confirm(True))
    assert confirmed.ok is False
    assert confirmed.status == "error"
    assert "未实现" in confirmed.text


# ---------------------------------------------------------------------------
# Schema 子集校验
# ---------------------------------------------------------------------------


async def test_missing_required_parameter() -> None:
    """缺少必填参数时返回 error，文本指出缺少的参数名。"""
    spec = make_spec(
        "greet",
        _echo_text,
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )
    result = await execute_one(spec, {})
    assert result.ok is False
    assert result.status == "error"
    assert "缺少必填参数" in result.text
    assert "text" in result.text

    add_spec = make_spec(
        "add",
        _add,
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    )
    partial = await execute_one(add_spec, {"a": 1})
    assert partial.status == "error"
    assert "缺少必填参数：b" in partial.text


async def test_schema_type_accepts_valid_values() -> None:
    """类型符合 Schema 的参数通过校验并原样传给 handler。"""
    spec = make_spec("typed", _accept_anything, parameters=_TYPE_SCHEMA)
    arguments: dict[str, Any] = {
        "count": 2,
        "ratio": 1.5,
        "flag": False,
        "label": "好",
        "tags": [1, 2],
    }
    result = await execute_one(spec, arguments)
    assert result.ok is True
    assert result.status == "ok"
    assert json.loads(result.text) == arguments


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ({"count": True}, "参数 count 必须为整数，实际为布尔值"),
        ({"count": 1.5}, "参数 count 必须为整数，实际为数字"),
        ({"count": "3"}, "参数 count 必须为整数，实际为字符串"),
        ({"ratio": True}, "参数 ratio 必须为数字，实际为布尔值"),
        ({"ratio": "1.5"}, "参数 ratio 必须为数字，实际为字符串"),
        ({"flag": 1}, "参数 flag 必须为布尔值，实际为整数"),
        ({"flag": "true"}, "参数 flag 必须为布尔值，实际为字符串"),
        ({"label": 123}, "参数 label 必须为字符串，实际为整数"),
        ({"tags": "a,b"}, "参数 tags 必须为数组，实际为字符串"),
        ({"tags": {"a": 1}}, "参数 tags 必须为数组，实际为对象"),
    ],
)
async def test_schema_type_validation(arguments: dict[str, Any], expected: str) -> None:
    """类型不匹配返回 error，文本指出参数、期望类型与实际类型；bool 不算数字。"""
    spec = make_spec("typed", _accept_anything, parameters=_TYPE_SCHEMA)
    result = await execute_one(spec, arguments)
    assert result.ok is False
    assert result.status == "error"
    assert result.text == expected


async def test_schema_enum_validation() -> None:
    """校验 enum 取值不在允许范围时返回 error；允许值正常执行。"""
    spec = make_spec("modes", _accept_anything, parameters=_ENUM_SCHEMA)
    bad = await execute_one(spec, {"mode": "delete"})
    assert bad.ok is False
    assert bad.status == "error"
    assert "参数 mode" in bad.text
    assert "取值不在允许范围" in bad.text
    assert "read" in bad.text
    assert "write" in bad.text

    good = await execute_one(spec, {"mode": "write"})
    assert good.ok is True
    assert json.loads(good.text) == {"mode": "write"}


async def test_schema_enum_bool_does_not_match_number() -> None:
    """校验 enum 比较中 True 不会误命中数字 1。"""
    schema: dict[str, Any] = {
        "type": "object",
        "properties": {"level": {"enum": [1, 2]}},
        "required": ["level"],
    }
    spec = make_spec("levels", _accept_anything, parameters=schema)
    bad = await execute_one(spec, {"level": True})
    assert bad.ok is False
    assert bad.status == "error"
    assert "取值不在允许范围" in bad.text

    good = await execute_one(spec, {"level": 1})
    assert good.ok is True


async def test_schema_minimum_and_maximum() -> None:
    """minimum/maximum 边界：越界报错并说明当前值与上下限，边界值本身允许。"""
    spec = make_spec("range", _accept_anything, parameters=_RANGE_SCHEMA)
    too_small = await execute_one(spec, {"n": 0})
    assert too_small.ok is False
    assert too_small.status == "error"
    assert "参数 n" in too_small.text
    assert "不能小于 1" in too_small.text
    assert "0" in too_small.text

    too_large = await execute_one(spec, {"n": 11})
    assert too_large.ok is False
    assert too_large.status == "error"
    assert "参数 n" in too_large.text
    assert "不能大于 10" in too_large.text
    assert "11" in too_large.text

    for value in (1, 10):
        ok_result = await execute_one(spec, {"n": value})
        assert ok_result.ok is True
        assert json.loads(ok_result.text) == {"n": value}


async def test_unknown_argument_rejected() -> None:
    """Schema 未声明的参数被拒绝并指出参数名，避免静默忽略或底层 TypeError。"""
    empty_schema = await execute_one(make_spec("ping", _noop), {"extra": 1})
    assert empty_schema.ok is False
    assert empty_schema.status == "error"
    assert empty_schema.text == "不支持的参数：extra"

    add_spec = make_spec(
        "add",
        _add,
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"],
        },
    )
    extra = await execute_one(add_spec, {"a": 1, "b": 2, "c": 3})
    assert extra.status == "error"
    assert extra.text == "不支持的参数：c"


async def test_nested_object_and_array_validation() -> None:
    """嵌套对象与数组元素也按 Schema 校验，错误文本带上完整参数路径。"""
    spec = make_spec("nested", _accept_anything, parameters=_NESTED_SCHEMA)

    missing = await execute_one(spec, {"options": {}})
    assert missing.status == "error"
    assert "缺少必填参数：options.count" in missing.text

    too_small = await execute_one(spec, {"options": {"count": 0}})
    assert too_small.status == "error"
    assert "参数 options.count 不能小于 1" in too_small.text

    bad_item = await execute_one(spec, {"options": {"count": 2}, "ids": [1, "x"]})
    assert bad_item.status == "error"
    assert "参数 ids[1] 必须为整数，实际为字符串" in bad_item.text

    good = await execute_one(spec, {"options": {"count": 2}, "ids": [1, 2]})
    assert good.ok is True
    assert json.loads(good.text) == {"ids": [1, 2], "options": {"count": 2}}


# ---------------------------------------------------------------------------
# ctx 注入与工作区
# ---------------------------------------------------------------------------


async def test_context_injected_when_handler_accepts_ctx(tmp_path: Path) -> None:
    """验证 handler 签名含 ctx 时注入 ToolContext，且模型看不到 ctx 参数。"""
    spec = make_spec(
        "with_ctx",
        _with_ctx,
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
        },
        timeout=2.5,
    )
    workspace = tmp_path / "ws"
    result = await execute_one(spec, {"a": 7}, mode="read-only", workspace=workspace)
    assert result.ok is True
    assert result.status == "ok"
    assert result.text == f"a=7;workspace={workspace};mode=read-only;timeout=2.5"


async def test_default_workspace_is_cwd_workspace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 Executor 默认工作区为当前目录的 workspace，且 mode 默认为 workspace。"""
    monkeypatch.chdir(tmp_path)
    expected_workspace = Path.cwd() / "workspace"
    spec = make_spec(
        "with_ctx",
        _with_ctx,
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
        },
    )
    result = await execute_one(spec, {"a": 1})
    assert result.ok is True
    assert result.text == (
        f"a=1;workspace={expected_workspace};mode=workspace;timeout=10.0"
    )


# ---------------------------------------------------------------------------
# 异常值化
# ---------------------------------------------------------------------------


async def test_handler_tool_error_becomes_error_result() -> None:
    """验证 handler 抛 ToolError 时返回 error，文本为异常消息；空消息有兜底文本。"""
    result = await execute_one(make_spec("tool_err", _raise_tool_error))
    assert result.ok is False
    assert result.status == "error"
    assert result.text == "自定义工具失败"
    assert result.elapsed_ms >= 0

    empty = await execute_one(make_spec("tool_err_empty", _raise_tool_error_empty))
    assert empty.ok is False
    assert empty.status == "error"
    assert empty.text == "工具执行失败"


async def test_handler_generic_exception_becomes_error_result() -> None:
    """验证 handler 抛普通异常时返回 error，文本含异常类型与消息且不向外抛出。"""
    result = await execute_one(make_spec("runtime_err", _raise_runtime_error))
    assert result.ok is False
    assert result.status == "error"
    assert "RuntimeError" in result.text
    assert "boom" in result.text
    assert result.elapsed_ms >= 0


async def test_slow_handler_times_out() -> None:
    """验证 handler 睡眠超过 timeout 时返回 timeout，耗时接近超时上限而非完整睡眠。"""
    spec = make_spec("slow", _slow_handler, timeout=0.05)
    result = await execute_one(spec)
    assert result.ok is False
    assert result.status == "timeout"
    assert "超时" in result.text
    assert "0.05" in result.text
    assert result.elapsed_ms >= 40
    assert result.elapsed_ms < 300


async def test_handler_tool_timeout_becomes_timeout_result() -> None:
    """验证 handler 主动抛 ToolTimeout 时返回 timeout；空消息使用默认超时说明。"""
    result = await execute_one(make_spec("tool_timeout", _raise_tool_timeout))
    assert result.ok is False
    assert result.status == "timeout"
    assert result.text == "底层工具超时"

    empty = await execute_one(
        make_spec("tool_timeout_empty", _raise_empty_tool_timeout, timeout=2)
    )
    assert empty.ok is False
    assert empty.status == "timeout"
    assert "超时" in empty.text
    assert "2" in empty.text


async def test_handler_builtin_timeout_error_becomes_timeout_result() -> None:
    """验证 handler 抛内置 TimeoutError 时也按超时处理，并保留异常消息。"""
    result = await execute_one(make_spec("builtin_timeout", _raise_builtin_timeout))
    assert result.ok is False
    assert result.status == "timeout"
    assert result.text == "底层操作超时"


# ---------------------------------------------------------------------------
# 返回值字符串化
# ---------------------------------------------------------------------------


async def test_string_result_returned_verbatim() -> None:
    """返回字符串时原样作为结果文本，不额外加引号、不转义换行与引号。"""
    spec = make_spec(
        "echo",
        _echo_text,
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )
    text = '第一行\n第二行 "引号"'
    result = await execute_one(spec, {"text": text})
    assert result.ok is True
    assert result.text == text


@pytest.mark.parametrize(
    ("handler", "expected"),
    [
        (_return_list, '[1, "中文", {"ok": true}, null]'),
        (_return_dict, '{"答案": 42, "items": ["甲", "乙"], "ok": true}'),
        (_return_int, "42"),
        (_return_none, "None"),
        (_return_bool, "True"),
    ],
)
async def test_handler_return_values_are_stringified(
    handler: Callable[..., Any], expected: str
) -> None:
    """list/dict 转 JSON 且保留中文；其他类型用 str() 字符串化。"""
    result = await execute_one(make_spec("stringify", handler))
    assert result.ok is True
    assert result.status == "ok"
    assert result.text == expected


async def test_unserializable_return_value_becomes_error() -> None:
    """返回值无法 JSON 序列化时返回 error，不把异常抛给循环。"""
    result = await execute_one(make_spec("bad_return", _return_unserializable))
    assert result.ok is False
    assert result.status == "error"
    assert "无法转换为文本" in result.text


# ---------------------------------------------------------------------------
# 耗时与不变量
# ---------------------------------------------------------------------------


async def test_elapsed_ms_measures_handler_duration() -> None:
    """耗时统计为非负整数毫秒；睡眠型 handler 的耗时明显大于 0。"""
    result = await execute_one(make_spec("delayed", _delayed_handler, timeout=2))
    assert result.ok is True
    assert isinstance(result.elapsed_ms, int)
    assert result.elapsed_ms >= 20
    assert result.elapsed_ms < 2000


async def test_failures_never_raise_and_ok_matches_status() -> None:
    """各类失败路径都只返回 ExecutionResult、不抛异常；ok 恒等于 status == "ok"。"""
    registry = make_registry(
        make_spec("ping", _noop),
        make_spec(
            "add",
            _add,
            parameters={
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        ),
        make_spec("err", _raise_tool_error),
        make_spec("slow", _slow_handler, timeout=0.05),
        make_write_spec("writer"),
    )
    executor = Executor(registry)
    calls = [
        make_call("ping", "{}"),
        make_call("unknown", "{}"),
        make_call("ping", "{bad"),
        make_call("ping", "[1]"),
        make_call("add", '{"a": 1}'),
        make_call("add", '{"a": 1, "b": "x"}'),
        make_call("add", '{"a": 1, "b": 2, "c": 3}'),
        make_call("err", "{}"),
        make_call("slow", "{}"),
        make_call("writer", '{"text": "x"}'),
    ]
    for call in calls:
        result = await executor.execute(call)
        assert isinstance(result, ExecutionResult)
        assert result.ok == (result.status == "ok")
        assert result.status in {"ok", "error", "timeout", "denied"}
        assert isinstance(result.elapsed_ms, int)
        assert result.elapsed_ms >= 0
        assert isinstance(result.text, str)


def test_result_and_context_dataclasses() -> None:
    """ExecutionResult 与 ToolContext 的字段符合规格；ToolError/ToolTimeout 是异常。"""
    result = ExecutionResult(ok=True, status="ok", text="5", elapsed_ms=7)
    assert (result.ok, result.status, result.text, result.elapsed_ms) == (
        True,
        "ok",
        "5",
        7,
    )
    ctx = ToolContext(workspace=Path("workspace"), mode="read-only", timeout=2.0)
    assert ctx.workspace == Path("workspace")
    assert ctx.mode == "read-only"
    assert ctx.timeout == 2.0
    assert ctx.demo_db is None

    ctx_with_db = ToolContext(
        workspace=Path("workspace"),
        mode="workspace",
        timeout=10.0,
        demo_db=Path("data/demo.db"),
    )
    assert ctx_with_db.demo_db == Path("data/demo.db")
    assert issubclass(ToolError, Exception)
    assert issubclass(ToolTimeout, Exception)


# ---------------------------------------------------------------------------
# 权限矩阵（P2a）
# ---------------------------------------------------------------------------


async def test_read_only_mode_denies_write_tools_without_confirm() -> None:
    """read-only 下写工具直接 denied（不调用 confirm、不执行 handler），读工具照常。"""
    calls: list[tuple[ToolSpec, dict[str, Any]]] = []
    write_spec = make_write_spec("writer")
    result = await execute_one(
        write_spec,
        {"text": "hi"},
        mode="read-only",
        confirm=make_confirm(True, calls),
    )
    assert result.ok is False
    assert result.status == "denied"
    assert "read-only" in result.text
    assert "writer" in result.text
    assert calls == []
    assert result.elapsed_ms >= 0

    read_result = await execute_one(
        make_spec(
            "reader",
            _echo_any,
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        ),
        {"text": "ok"},
        mode="read-only",
        confirm=make_forbidden_confirm(),
    )
    assert read_result.ok is True
    assert read_result.status == "ok"
    assert read_result.text == "ok"


@pytest.mark.parametrize("mode", ["workspace", "full"])
async def test_write_tools_allowed_in_workspace_and_full_with_confirm(
    mode: str,
) -> None:
    """验证 workspace 与 full 模式下，写工具经确认允许后正常执行；读工具无需确认。"""
    calls: list[tuple[ToolSpec, dict[str, Any]]] = []
    spec = make_write_spec("writer")
    result = await execute_one(
        spec, {"text": "hi"}, mode=mode, confirm=make_confirm(True, calls)
    )
    assert result.ok is True
    assert result.status == "ok"
    assert result.text == "written:hi"
    assert len(calls) == 1
    assert calls[0][0] is spec
    assert calls[0][1] == {"text": "hi"}

    read_result = await execute_one(
        make_spec("ping", _noop), "{}", mode=mode, confirm=make_forbidden_confirm()
    )
    assert read_result.ok is True
    assert read_result.text == "ok"


async def test_denied_result_is_never_ok_and_measures_elapsed() -> None:
    """校验 denied 结果 ok=False、status=denied、elapsed_ms 为非负整数。"""
    result = await execute_one(
        make_write_spec("writer"), {"text": "x"}, mode="read-only"
    )
    assert result.ok is False
    assert result.status == "denied"
    assert isinstance(result.elapsed_ms, int)
    assert result.elapsed_ms >= 0


# ---------------------------------------------------------------------------
# 写前确认（P2a）
# ---------------------------------------------------------------------------


async def test_missing_confirm_callback_denies_write_by_default() -> None:
    """验证无确认回调时写工具默认拒绝，文本说明默认拒绝，handler 不被调用。"""
    calls: list[str] = []

    def handler(text: str) -> str:
        """记录被调用并返回文本；若被调用则说明默认拒绝失效。"""
        calls.append(text)
        return text

    result = await execute_one(make_write_spec("writer", handler), {"text": "hi"})
    assert result.ok is False
    assert result.status == "denied"
    assert "确认" in result.text
    assert "默认拒绝" in result.text
    assert "writer" in result.text
    assert calls == []


async def test_confirm_rejection_returns_denied_without_running_handler() -> None:
    """确认回调返回 False 时返回 denied，文本说明用户拒绝，handler 不被调用。"""
    calls: list[str] = []

    def handler(text: str) -> str:
        """记录被调用并返回文本；若被调用则说明拒绝失效。"""
        calls.append(text)
        return text

    seen: list[tuple[ToolSpec, dict[str, Any]]] = []
    result = await execute_one(
        make_write_spec("writer", handler),
        {"text": "hi"},
        confirm=make_confirm(False, seen),
    )
    assert result.ok is False
    assert result.status == "denied"
    assert "拒绝" in result.text
    assert "用户拒绝" in result.text
    assert "writer" in result.text
    assert calls == []
    assert len(seen) == 1
    assert seen[0][1] == {"text": "hi"}


async def test_confirm_receives_spec_and_parsed_arguments() -> None:
    """确认回调入参为 (ToolSpec, 解析后的参数 dict)，且 spec 是注册表中的对象。"""
    seen: list[tuple[ToolSpec, dict[str, Any]]] = []
    spec = make_write_spec("writer")
    result = await execute_one(
        spec,
        {"text": "你好"},
        confirm=make_confirm(True, seen),
    )
    assert result.ok is True
    assert len(seen) == 1
    confirm_spec, confirm_args = seen[0]
    assert confirm_spec is spec
    assert confirm_args == {"text": "你好"}
    assert isinstance(confirm_args, dict)


async def test_async_confirm_callback_is_awaited() -> None:
    """确认回调返回 awaitable 时会被 await；返回 True 放行、返回 False 拒绝。"""
    seen_ok: list[tuple[ToolSpec, dict[str, Any]]] = []
    allowed = await execute_one(
        make_write_spec("writer"),
        {"text": "ok"},
        confirm=make_async_confirm(True, seen_ok),
    )
    assert allowed.ok is True
    assert allowed.text == "written:ok"
    assert len(seen_ok) == 1

    seen_no: list[tuple[ToolSpec, dict[str, Any]]] = []
    denied = await execute_one(
        make_write_spec("writer"),
        {"text": "no"},
        confirm=make_async_confirm(False, seen_no),
    )
    assert denied.ok is False
    assert denied.status == "denied"
    assert "用户拒绝" in denied.text
    assert len(seen_no) == 1


async def test_confirm_exception_is_treated_as_denial() -> None:
    """确认回调内部抛异常时按拒绝处理（fail-closed），异常不向循环抛出。"""
    result = await execute_one(
        make_write_spec("writer"), {"text": "hi"}, confirm=_raising_confirm
    )
    assert result.ok is False
    assert result.status == "denied"
    assert "确认" in result.text
    assert "拒绝" in result.text
    assert "输入设备不可用" in result.text


async def test_confirm_not_called_for_errors_and_read_tools() -> None:
    """工具不存在、参数错误、只读拒绝都先于确认；读工具不触发确认。"""
    forbidden = make_forbidden_confirm()
    writer = make_write_spec("writer")
    registry = make_registry(writer, make_spec("ping", _noop))
    executor = Executor(registry, confirm=forbidden)

    # 工具不存在
    unknown = await executor.execute(make_call("nope", "{}"))
    assert unknown.status == "error"
    assert unknown.text == "工具不存在：nope"

    # 非法 JSON
    bad_json = await executor.execute(make_call("writer", "{bad"))
    assert bad_json.status == "error"

    # 缺必填参数
    missing = await executor.execute(make_call("writer", "{}"))
    assert missing.status == "error"
    assert "缺少必填参数" in missing.text

    # 类型错误
    wrong_type = await executor.execute(make_call("writer", '{"text": 1}'))
    assert wrong_type.status == "error"

    # 多余参数
    extra = await executor.execute(make_call("writer", '{"text": "x", "other": 1}'))
    assert extra.status == "error"
    assert "不支持的参数" in extra.text

    # read-only 拒绝写工具（在确认之前）
    read_only = await executor.execute(
        make_call("writer", '{"text": "x"}'), "read-only"
    )
    assert read_only.status == "denied"
    assert "read-only" in read_only.text

    # 读工具不确认
    read_result = await executor.execute(make_call("ping", "{}"), "workspace")
    assert read_result.ok is True
    assert read_result.text == "ok"


# ---------------------------------------------------------------------------
# 结果截断（P2a）
# ---------------------------------------------------------------------------


def _expected_truncation(text: str) -> str:
    """按规格公式计算期望的截断结果：前 6000 + 标记 + 后 1500。"""
    omitted = len(text) - 7500
    return f"{text[:6000]}...[已截断 {omitted} 字符]...{text[-1500:]}"


async def test_result_at_limit_is_not_truncated() -> None:
    """恰好 8000 字符的结果不截断，原样返回。"""
    assert TOOL_RESULT_LIMIT == 8000
    text = "a" * 8000
    spec = make_spec(
        "echo",
        _echo_any,
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )
    result = await execute_one(spec, {"text": text})
    assert result.ok is True
    assert result.text == text
    assert "已截断" not in result.text


async def test_result_over_limit_is_truncated_with_marker() -> None:
    """8001 字符的结果截断为前 6000 + 后 1500 并插入标记，N = 原长 - 7500。"""
    text = "".join(chr(ord("a") + i % 26) for i in range(8001))
    spec = make_spec(
        "echo",
        _echo_any,
        parameters={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
    )
    result = await execute_one(spec, {"text": text})
    assert result.ok is True
    assert result.status == "ok"
    assert "[已截断 501 字符]" in result.text
    assert result.text == _expected_truncation(text)
    assert result.text.startswith(text[:6000])
    assert result.text.endswith(text[-1500:])
    assert len(result.text) == 6000 + len("...[已截断 501 字符]...") + 1500


async def test_long_error_and_timeout_texts_are_truncated_but_status_kept() -> None:
    """错误与超时文本同样截断，ok/status 保持不变。"""
    error_result = await execute_one(make_spec("long_err", _raise_long_tool_error))
    assert error_result.ok is False
    assert error_result.status == "error"
    assert "[已截断 1500 字符]" in error_result.text
    assert error_result.text == _expected_truncation("错" * 9000)

    timeout_result = await execute_one(make_spec("long_to", _raise_long_tool_timeout))
    assert timeout_result.ok is False
    assert timeout_result.status == "timeout"
    assert "[已截断 1500 字符]" in timeout_result.text
    assert timeout_result.text == _expected_truncation("超" * 9000)


async def test_stringified_containers_are_truncated_after_json_dump() -> None:
    """list/dict 先字符串化为 JSON 再截断，保留首尾与截断标记。"""
    result = await execute_one(make_spec("long_dict", _return_long_dict))
    assert result.ok is True
    assert result.status == "ok"
    dumped = json.dumps(_return_long_dict(), ensure_ascii=False)
    assert len(dumped) > TOOL_RESULT_LIMIT
    assert result.text == _expected_truncation(dumped)


# ---------------------------------------------------------------------------
# timeout_overrides 与 ctx.demo_db（P2a）
# ---------------------------------------------------------------------------


async def test_timeout_override_controls_wait_for_and_message() -> None:
    """timeout_overrides 覆盖 spec.timeout：用于 wait_for 与超时文本。"""
    spec = make_spec("slow", _slow_handler, timeout=10.0)
    result = await execute_one(spec, timeout_overrides={"slow": 0.05})
    assert result.ok is False
    assert result.status == "timeout"
    assert "超时" in result.text
    assert "0.05" in result.text
    assert result.elapsed_ms >= 40
    assert result.elapsed_ms < 300


async def test_timeout_override_for_shell_named_tool() -> None:
    """CLI 传入的 ``{"shell": x}`` 覆盖生效：写工具确认后仍按覆盖值限时。"""
    spec = make_spec("shell", _slow_handler, timeout=10.0, permission="write")
    result = await execute_one(
        spec,
        "{}",
        confirm=make_confirm(True),
        timeout_overrides={"shell": 0.05},
    )
    assert result.ok is False
    assert result.status == "timeout"
    assert "0.05" in result.text
    assert result.elapsed_ms >= 40
    assert result.elapsed_ms < 300


async def test_timeout_override_is_passed_to_context() -> None:
    """有效超时会写入 ctx.timeout；未覆盖的工具仍用 spec.timeout。"""
    spec = make_spec(
        "with_ctx",
        _with_ctx,
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
        },
        timeout=10.0,
    )
    overridden = await execute_one(spec, {"a": 1}, timeout_overrides={"with_ctx": 3.5})
    assert overridden.ok is True
    assert overridden.text == (
        f"a=1;workspace={Path.cwd() / 'workspace'};mode=workspace;timeout=3.5"
    )

    defaulted = await execute_one(
        spec, {"a": 1}, timeout_overrides={"other_tool": 0.01}
    )
    assert defaulted.ok is True
    assert "timeout=10.0" in defaulted.text


async def test_context_contains_demo_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 ctx 注入包含 demo_db；Executor 未传 demo_db 时默认 cwd/data/demo.db。"""
    spec = make_spec(
        "with_db",
        _with_demo_db,
        parameters={
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
        },
    )
    custom = tmp_path / "custom.db"
    result = await execute_one(spec, {"a": 2}, demo_db=custom)
    assert result.ok is True
    assert result.text == f"a=2;demo_db={custom}"

    cwd_dir = tmp_path / "cwd"
    cwd_dir.mkdir()
    monkeypatch.chdir(cwd_dir)
    defaulted = await execute_one(spec, {"a": 3})
    assert defaulted.ok is True
    assert defaulted.text == f"a=3;demo_db={cwd_dir / 'data' / 'demo.db'}"
