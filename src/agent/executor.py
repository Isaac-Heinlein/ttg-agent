"""工具执行器：参数解析、Schema 子集校验、超时控制与异常值化。

P1 只负责安全地执行单个工具调用并把成功、失败、超时都变成 ``ExecutionResult``，
不把异常抛给循环；权限判断、写前确认与结果截断属于 P2a，不在这里实现。
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.model import ToolCall
from agent.registry import ToolRegistry

__all__ = [
    "ExecutionResult",
    "Executor",
    "ToolContext",
    "ToolError",
    "ToolTimeout",
]

_TYPE_LABELS: dict[str, str] = {
    "string": "字符串",
    "integer": "整数",
    "number": "数字",
    "boolean": "布尔值",
    "array": "数组",
    "object": "对象",
    "null": "null",
}


class ToolError(Exception):
    """工具执行失败（可预期的业务错误），异常文本会作为失败结果回填给模型。"""


class ToolTimeout(Exception):
    """工具执行超时；可由 handler 主动抛出，也可由执行器外层超时产生。"""


@dataclass
class ExecutionResult:
    """一次工具调用的执行结果；``ok`` 等价于 ``status == "ok"``。"""

    ok: bool
    status: str
    text: str
    elapsed_ms: int


@dataclass
class ToolContext:
    """执行时注入给工具的上下文：工作区、权限模式与本次超时秒数。"""

    workspace: Path
    mode: str
    timeout: float


def _describe_type(value: Any) -> str:
    """返回参数值的中文类型名，用于校验错误提示。"""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "布尔值"
    if isinstance(value, int):
        return "整数"
    if isinstance(value, float):
        return "数字"
    if isinstance(value, str):
        return "字符串"
    if isinstance(value, list):
        return "数组"
    if isinstance(value, dict):
        return "对象"
    return type(value).__name__


def _type_matches(value: Any, expected: str) -> bool:
    """判断值是否符合 JSON Schema 的 type 约束；bool 不算 integer 或 number。"""
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def _enum_matches(value: Any, allowed: Any) -> bool:
    """按值比较 enum；布尔值只与布尔值匹配，避免 True 误命中数字 1。"""
    if isinstance(value, bool) or isinstance(allowed, bool):
        return (
            isinstance(value, bool) and isinstance(allowed, bool) and value == allowed
        )
    return bool(value == allowed)


def _join_path(path: str, key: str) -> str:
    """拼接对象属性的参数路径，例如 ``options.count``。"""
    return f"{path}.{key}" if path else key


def _validate_value(value: Any, schema: dict[str, Any], path: str) -> str | None:
    """按 JSON Schema 子集校验单个值；通过返回 None，否则返回中文错误文本。

    支持 ``type``、``required``、``enum``、``minimum``、``maximum``，并递归校验
    对象属性与数组元素；对象里出现 Schema 未声明的参数时也拒绝，避免静默忽略。
    """
    label = f"参数 {path}" if path else "参数"
    expected = schema.get("type")
    if isinstance(expected, str) and not _type_matches(value, expected):
        expected_label = _TYPE_LABELS.get(expected, expected)
        return f"{label} 必须为{expected_label}，实际为{_describe_type(value)}"

    enum_values = schema.get("enum")
    if isinstance(enum_values, list) and not any(
        _enum_matches(value, allowed) for allowed in enum_values
    ):
        allowed_text = "、".join(str(item) for item in enum_values)
        return f"{label} 取值不在允许范围：{value!r}（允许：{allowed_text}）"

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        if (
            isinstance(minimum, (int, float))
            and not isinstance(minimum, bool)
            and value < minimum
        ):
            return f"{label} 不能小于 {minimum}（当前 {value}）"
        maximum = schema.get("maximum")
        if (
            isinstance(maximum, (int, float))
            and not isinstance(maximum, bool)
            and value > maximum
        ):
            return f"{label} 不能大于 {maximum}（当前 {value}）"

    if isinstance(value, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for key in required:
                if isinstance(key, str) and key not in value:
                    return f"缺少必填参数：{_join_path(path, key)}"
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for key, item in value.items():
                child_path = _join_path(path, str(key))
                child_schema = properties.get(key)
                if child_schema is None:
                    return f"不支持的参数：{child_path}"
                if isinstance(child_schema, dict):
                    error = _validate_value(item, child_schema, child_path)
                    if error is not None:
                        return error

    if isinstance(value, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                child_path = f"{path}[{index}]" if path else f"[{index}]"
                error = _validate_value(item, item_schema, child_path)
                if error is not None:
                    return error

    return None


def _parse_arguments(raw: object) -> tuple[dict[str, Any] | None, str | None]:
    """解析模型给出的 JSON 参数。

    空串（或纯空白）视为空对象；成功返回 ``(参数字典, None)``，失败返回
    ``(None, 中文错误文本)``。解析结果不是 JSON 对象或参数本身不是字符串时
    同样视为失败。
    """
    if not isinstance(raw, str):
        return None, f"参数必须是 JSON 字符串，实际为{_describe_type(raw)}"
    if not raw.strip():
        return {}, None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"参数不是合法的 JSON：{exc.msg}"
    except RecursionError:
        return None, "参数 JSON 嵌套过深，无法解析"
    if not isinstance(parsed, dict):
        return None, f"参数必须是 JSON 对象，实际为{_describe_type(parsed)}"
    return parsed, None


def _accepts_context(handler: Callable[..., Any]) -> bool:
    """判断处理函数是否声明了名为 ``ctx`` 的参数；模型看不到这个参数。"""
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        return False
    return "ctx" in signature.parameters


def _stringify_result(value: Any) -> str:
    """把 handler 返回值转成文本：字符串原样，list/dict 转 JSON，其余用 str()。"""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _make_result(status: str, text: str, started: float) -> ExecutionResult:
    """按状态、文本与起始时间构造结果；耗时四舍五入到整数毫秒。"""
    elapsed_ms = round((time.perf_counter() - started) * 1000)
    return ExecutionResult(
        ok=status == "ok",
        status=status,
        text=text,
        elapsed_ms=elapsed_ms,
    )


class Executor:
    """工具执行器：查表、校验、限时执行 handler，并把失败与超时值化为结果。"""

    def __init__(
        self, registry: ToolRegistry, *, workspace: Path | None = None
    ) -> None:
        """保存注册表与工作区路径；工作区缺省为当前工作目录下的 ``workspace``。"""
        self.registry = registry
        self.workspace = (
            Path(workspace) if workspace is not None else Path.cwd() / "workspace"
        )

    async def execute(self, call: ToolCall, mode: str = "workspace") -> ExecutionResult:
        """执行一次工具调用，任何失败都转换成 ExecutionResult 返回，不抛出。

        流程：解析 JSON 参数 → 查注册表 → Schema 子集校验 → 在（可选）注入
        ToolContext 后通过 ``asyncio.to_thread`` 限时执行 handler → 返回值字符串化。
        """
        started = time.perf_counter()

        args, parse_error = _parse_arguments(call.arguments)
        if parse_error is not None or args is None:
            return _make_result("error", parse_error or "参数解析失败", started)

        if not isinstance(call.name, str):
            return _make_result(
                "error",
                f"工具名称必须是字符串，实际为{_describe_type(call.name)}",
                started,
            )
        spec = self.registry.get(call.name)
        if spec is None:
            return _make_result("error", f"工具不存在：{call.name}", started)

        validation_error = _validate_value(args, spec.parameters, "")
        if validation_error is not None:
            return _make_result("error", validation_error, started)

        handler = spec.handler
        if handler is None:
            return _make_result("error", f"工具未实现：{spec.name}", started)

        ctx = ToolContext(workspace=self.workspace, mode=mode, timeout=spec.timeout)
        kwargs: dict[str, Any] = dict(args)
        if _accepts_context(handler):
            kwargs["ctx"] = ctx

        try:
            value = await asyncio.wait_for(
                asyncio.to_thread(handler, **kwargs), timeout=spec.timeout
            )
        except (ToolTimeout, TimeoutError) as exc:
            detail = str(exc).strip()
            message = detail or f"工具执行超时（超过 {spec.timeout:g} 秒）"
            return _make_result("timeout", message, started)
        except ToolError as exc:
            detail = str(exc).strip()
            return _make_result("error", detail or "工具执行失败", started)
        except Exception as exc:
            detail = str(exc).strip()
            name = type(exc).__name__
            message = (
                f"工具执行异常（{name}）：{detail}"
                if detail
                else f"工具执行异常（{name}）"
            )
            return _make_result("error", message, started)

        try:
            text = _stringify_result(value)
        except (TypeError, ValueError) as exc:
            return _make_result("error", f"工具返回值无法转换为文本：{exc}", started)
        return _make_result("ok", text, started)
