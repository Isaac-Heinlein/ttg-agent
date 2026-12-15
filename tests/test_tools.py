"""工具注册表与内置工具 now / calculator 的单元测试。"""

from __future__ import annotations

import importlib
import json
import re
import sys
from datetime import datetime, timedelta
from types import ModuleType

import pytest

import agent.registry as registry_module
from agent.executor import ToolError
from agent.registry import (
    ToolRegistry,
    ToolSpec,
    default_registry,
    discover_tools,
    tool,
)
from agent.tools.calculator import (
    CALC_EXPR_MAX_LEN,
    CALC_POW_MAX_EXP,
    calculate,
)
from agent.tools.now import now

_ISO_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}$")

# P2a 全部工具模块（按模块名排序，与 discover_tools 的导入顺序一致）。
_TOOL_MODULE_NAMES: tuple[str, ...] = (
    "calculator",
    "fetch_url",
    "file_read",
    "file_write",
    "now",
    "shell",
    "sql_query",
)
_EXPECTED_PERMISSIONS: dict[str, str] = {
    "calculator": "read",
    "fetch_url": "read",
    "file_read": "read",
    "file_write": "write",
    "now": "read",
    "shell": "write",
    "sql_query": "read",
}
_EXPECTED_REQUIRED: dict[str, list[str]] = {
    "calculator": ["expression"],
    "fetch_url": ["url"],
    "file_read": ["path"],
    "file_write": ["path", "content"],
    "now": [],
    "shell": ["command"],
    "sql_query": ["sql"],
}


def _noop() -> None:
    """什么都不做的示例处理函数。"""
    return None


def _sample_handler() -> str:
    """返回固定文本的示例处理函数。"""
    return "ok"


# ---------------------------------------------------------------------------
# now
# ---------------------------------------------------------------------------


def test_now_returns_parseable_iso_time() -> None:
    """验证 now 返回带时区偏移、可被 datetime.fromisoformat 解析的当前本地时间。"""
    before = datetime.now().astimezone()
    text = now()
    after = datetime.now().astimezone()

    assert isinstance(text, str)
    assert _ISO_PATTERN.fullmatch(text) is not None
    parsed = datetime.fromisoformat(text)
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() == before.utcoffset()
    assert before - timedelta(seconds=2) <= parsed <= after + timedelta(seconds=2)


# ---------------------------------------------------------------------------
# calculator：合法表达式
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("123*456", "56088"),
        ("1+2*3", "7"),
        ("(1+2)*3", "9"),
        ("((((1))))", "1"),
        ("7//2", "3"),
        ("7%3", "1"),
        ("7/2", "3.5"),
        ("2**10", "1024"),
        ("2**-2", "0.25"),
        ("(-2)**3", "-8"),
        ("-3+5", "2"),
        ("+3", "3"),
        ("-(2+3)", "-5"),
        ("1.5+2.25", "3.75"),
        (" 1 + 2 ", "3"),
        ("2**100", str(2**100)),
    ],
)
def test_calculator_valid_expressions(expression: str, expected: str) -> None:
    """合法算术表达式返回数值字符串，结果符合 Python 整数与小数语义。"""
    result = calculate(expression)
    assert isinstance(result, str)
    assert result == expected


def test_calculator_power_limits() -> None:
    """乘方指数绝对值上限为 100：9**9**9、2**101 被拒，边界 2**100 允许。"""
    assert CALC_POW_MAX_EXP == 100
    assert calculate("2**100") == str(2**100)
    assert calculate("(-2)**100") == str(2**100)
    assert calculate("2**-100") == str(2**-100)
    # 乘方右结合：2**10**2 等价于 2**(10**2)=2**100，指数恰好等于上限，允许。
    assert calculate("2**10**2") == str(2**100)

    for expression in ("9**9**9", "2**101", "2**-101", "10**101", "2**10**3"):
        with pytest.raises(ToolError) as excinfo:
            calculate(expression)
        assert "指数" in str(excinfo.value)


def test_calculator_rejects_oversized_power_result() -> None:
    """每一步指数不超限但连续乘方导致结果过大时拒绝计算，避免构造超大整数。"""
    assert calculate("10**100") == "1" + "0" * 100
    assert calculate("(10**100)**2") == "1" + "0" * 200
    with pytest.raises(ToolError, match="过大"):
        calculate("(10**100)**100")


def test_calculator_length_limit() -> None:
    """表达式超过 200 字符报错并说明上限；恰好 200 字符仍可计算。"""
    assert CALC_EXPR_MAX_LEN == 200
    allowed = "1" * 200
    assert calculate(allowed) == allowed
    too_long = "1" * 201
    with pytest.raises(ToolError) as excinfo:
        calculate(too_long)
    message = str(excinfo.value)
    assert "过长" in message
    assert "200" in message
    assert "201" in message


@pytest.mark.parametrize("expression", ["1/0", "1//0", "1%0", "1.0/0.0", "0**-1"])
def test_calculator_rejects_zero_division(expression: str) -> None:
    """除零、整除或取模零、0 的负指数都抛 ToolError，说明与 0 有关。"""
    with pytest.raises(ToolError) as excinfo:
        calculate(expression)
    assert "0" in str(excinfo.value)


@pytest.mark.parametrize(
    ("expression", "keyword"),
    [
        ("__import__('os').system('echo hi')", "函数调用"),
        ("abs(-1)", "函数调用"),
        ("open('a.txt')", "函数调用"),
        ("(1).real", "属性访问"),
        ("(1, 2)[0]", "下标访问"),
        ("[1, 2][0]", "下标访问"),
        ("x + 1", "变量"),
        ("[i for i in [1, 2]]", "推导式"),
        ("{i: i for i in [1]}", "推导式"),
        ("'abc'", "字符串"),
        ("f'{1+1}'", "字符串"),
        ("True + 1", "布尔"),
        ("False", "布尔"),
        ("None", "空值"),
        ("[1, 2]", "列表"),
        ("(1, 2)", "元组"),
        ("{1: 2}", "字典"),
        ("1 if 1 else 2", "条件表达式"),
        ("1 < 2", "比较"),
        ("1 and 2", "逻辑"),
        ("1 & 2", "二元运算符"),
        ("1 | 2", "二元运算符"),
        ("1 << 2", "二元运算符"),
        ("~1", "一元运算符"),
        ("1j", "复数"),
        ("1e309", "有限"),
        ("1e308 * 10", "有限"),
        ("(-8) ** 0.5", "复数"),
        ("1 +", "语法"),
        ("1 2", "语法"),
        ("", "不能为空"),
        ("   ", "不能为空"),
    ],
)
def test_calculator_rejects_unsafe_or_invalid(expression: str, keyword: str) -> None:
    """函数调用、属性、下标、名称、推导式、字符串、布尔值等不安全输入均被拒绝。"""
    with pytest.raises(ToolError) as excinfo:
        calculate(expression)
    message = str(excinfo.value)
    assert keyword in message
    assert any("\u4e00" <= char <= "\u9fff" for char in message)


def test_calculator_requires_string_expression() -> None:
    """直接传入非字符串表达式时抛 ToolError（Schema 校验之外的兜底）。"""
    with pytest.raises(ToolError, match="字符串"):
        calculate(123)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 注册表：注册、过滤、Schema 与重名/非法输入
# ---------------------------------------------------------------------------


def test_tool_spec_defaults() -> None:
    """ToolSpec 默认 timeout=10.0、permission=read、concurrency=False、handler=None。"""
    spec = ToolSpec(
        name="demo", description="示例工具。", parameters={"type": "object"}
    )
    assert spec.timeout == 10.0
    assert spec.permission == "read"
    assert spec.concurrency is False
    assert spec.handler is None


def test_registry_register_get_and_names() -> None:
    """注册表按注册顺序列出工具，get 找不到时返回 None。"""
    registry = ToolRegistry()
    alpha = ToolSpec(
        name="alpha",
        description="甲工具。",
        parameters={"type": "object"},
        handler=_sample_handler,
    )
    beta = ToolSpec(
        name="beta",
        description="乙工具。",
        parameters={"type": "object"},
        handler=_sample_handler,
    )
    registry.register(alpha)
    registry.register(beta)

    assert registry.names() == ["alpha", "beta"]
    assert registry.get("alpha") is alpha
    assert registry.get("beta") is beta
    assert registry.get("missing") is None
    assert registry.specs() == [alpha, beta]
    assert registry.specs([]) == []
    assert registry.specs(["beta"]) == [beta]


def test_registry_schemas_order_filter_and_shape() -> None:
    """验证 schemas 支持 None、空列表与名单过滤，保持注册顺序且不泄漏 handler。"""
    registry = ToolRegistry()
    for name in ("zebra", "apple", "mango"):
        registry.register(
            ToolSpec(
                name=name,
                description=f"{name} 工具。",
                parameters={"type": "object", "properties": {}, "required": []},
                handler=_sample_handler,
            )
        )

    assert [item["function"]["name"] for item in registry.schemas()] == [
        "zebra",
        "apple",
        "mango",
    ]
    assert registry.schemas([]) == []
    assert [
        item["function"]["name"] for item in registry.schemas(["mango", "zebra"])
    ] == [
        "zebra",
        "mango",
    ]
    assert registry.schemas(["unknown"]) == []

    selected = registry.schemas(["apple"])
    assert selected == [
        {
            "type": "function",
            "function": {
                "name": "apple",
                "description": "apple 工具。",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }
    ]
    assert set(selected[0]) == {"type", "function"}
    assert set(selected[0]["function"]) == {"name", "description", "parameters"}
    json.dumps(registry.schemas(), ensure_ascii=False)

    # parameters 为深拷贝：调用方改动导出结果不影响注册表里的定义。
    selected[0]["function"]["parameters"]["properties"]["x"] = {"type": "string"}
    apple_spec = registry.get("apple")
    assert apple_spec is not None
    assert apple_spec.parameters == {"type": "object", "properties": {}, "required": []}


def test_registry_rejects_duplicate_name() -> None:
    """同名工具重复登记时抛 ValueError，文本为“工具重名：名称”。"""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="dup_tool",
            description="重名示例。",
            parameters={"type": "object"},
            handler=_sample_handler,
        )
    )
    with pytest.raises(ValueError, match="工具重名：dup_tool"):
        registry.register(
            ToolSpec(
                name="dup_tool",
                description="重名示例二。",
                parameters={"type": "object"},
                handler=_sample_handler,
            )
        )
    assert registry.names() == ["dup_tool"]


@pytest.mark.parametrize(
    "bad_name",
    ["", "Now", "bad-name", "bad name", "1tool", "_tool", "工具", "a.b", "x" * 65],
)
def test_registry_rejects_invalid_names(bad_name: str) -> None:
    """空名、大写、连字符、空格、数字或下划线开头、中文与过长名称都抛 ValueError。"""
    registry = ToolRegistry()
    spec = ToolSpec(
        name=bad_name,
        description="非法名称示例。",
        parameters={"type": "object"},
        handler=_sample_handler,
    )
    with pytest.raises(ValueError, match="工具名称"):
        registry.register(spec)
    assert registry.names() == []


@pytest.mark.parametrize(
    ("spec", "keyword"),
    [
        (
            ToolSpec(name="t1", description="", parameters={"type": "object"}),
            "工具描述",
        ),
        (
            ToolSpec(name="t2", description="  ", parameters={"type": "object"}),
            "工具描述",
        ),
        (
            ToolSpec(
                name="t3", description="d", parameters={"type": "object"}, timeout=0
            ),
            "超时",
        ),
        (
            ToolSpec(
                name="t4", description="d", parameters={"type": "object"}, timeout=-1
            ),
            "超时",
        ),
        (
            ToolSpec(
                name="t5",
                description="d",
                parameters={"type": "object"},
                permission="admin",
            ),
            "权限",
        ),
    ],
)
def test_registry_rejects_invalid_spec_fields(spec: ToolSpec, keyword: str) -> None:
    """描述为空、超时非正数或权限不是 read/write 时登记抛 ValueError。"""
    registry = ToolRegistry()
    with pytest.raises(ValueError) as excinfo:
        registry.register(spec)
    assert keyword in str(excinfo.value)


def test_tool_decorator_registers_and_rejects_duplicate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """@tool 登记到 default_registry 并返回原函数；重名在登记时立即抛 ValueError。"""
    fresh = ToolRegistry()
    monkeypatch.setattr(registry_module, "default_registry", fresh)

    def first() -> str:
        """返回第一个结果。"""
        return "first"

    decorated = tool(
        name="sample_tool",
        description="测试用工具：示例登记。",
        parameters={"type": "object", "properties": {}, "required": []},
        timeout=3,
    )(first)
    assert decorated is first

    spec = fresh.get("sample_tool")
    assert spec is not None
    assert spec.handler is first
    assert spec.timeout == 3
    assert spec.permission == "read"
    assert spec.concurrency is False

    def second() -> str:
        """返回第二个结果。"""
        return "second"

    with pytest.raises(ValueError, match="工具重名：sample_tool"):
        tool(
            name="sample_tool",
            description="测试用工具：重名登记。",
            parameters={"type": "object", "properties": {}, "required": []},
        )(second)
    assert fresh.names() == ["sample_tool"]


def test_default_registry_contains_builtin_tools() -> None:
    """真实 default_registry 已登记全部 7 个工具，权限、描述与参数 Schema 正确。"""
    assert isinstance(default_registry, ToolRegistry)
    assert set(default_registry.names()) == set(_TOOL_MODULE_NAMES)
    for name, permission in _EXPECTED_PERMISSIONS.items():
        spec = default_registry.get(name)
        assert spec is not None, f"缺少工具：{name}"
        assert spec.permission == permission
        assert spec.timeout == (2 if name == "now" else 10.0)
        assert spec.handler is not None
        assert "使用" in spec.description
        assert "不要使用" in spec.description
        assert spec.parameters["type"] == "object"
        assert spec.parameters["required"] == _EXPECTED_REQUIRED[name]
        for param in _EXPECTED_REQUIRED[name]:
            assert spec.parameters["properties"][param]["type"] == "string"

    now_spec = default_registry.get("now")
    assert now_spec is not None
    assert now_spec.timeout == 2
    assert now_spec.permission == "read"
    assert now_spec.concurrency is False
    assert now_spec.parameters == {"type": "object", "properties": {}, "required": []}
    assert "使用" in now_spec.description
    assert "不要使用" in now_spec.description
    now_handler = now_spec.handler
    assert now_handler is not None
    assert isinstance(now_handler(), str)

    calc_spec = default_registry.get("calculator")
    assert calc_spec is not None
    assert calc_spec.timeout == 10.0
    assert calc_spec.permission == "read"
    assert "使用" in calc_spec.description
    assert "不要使用" in calc_spec.description
    calc_params = calc_spec.parameters
    assert calc_params["type"] == "object"
    assert calc_params["required"] == ["expression"]
    expression_schema = calc_params["properties"]["expression"]
    assert expression_schema["type"] == "string"
    calc_handler = calc_spec.handler
    assert calc_handler is not None
    assert calc_handler(expression="1+1") == "2"


def test_discover_tools_discovers_all_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """发现 7 个工具（按模块名排序），返回 default_registry 且重复调用幂等。"""
    original = discover_tools()
    assert set(original.names()) == set(_TOOL_MODULE_NAMES)

    fresh = ToolRegistry()
    monkeypatch.setattr(registry_module, "default_registry", fresh)
    tools_package: ModuleType = importlib.import_module("agent.tools")
    for short_name in _TOOL_MODULE_NAMES:
        module_name = f"agent.tools.{short_name}"
        old_module = sys.modules.get(module_name)
        if old_module is not None:
            monkeypatch.setitem(sys.modules, module_name, old_module)
            monkeypatch.setattr(tools_package, short_name, old_module)
            monkeypatch.delitem(sys.modules, module_name)

    found = discover_tools()
    assert found is fresh
    assert found.names() == list(_TOOL_MODULE_NAMES)

    schemas = found.schemas()
    assert [item["function"]["name"] for item in schemas] == list(_TOOL_MODULE_NAMES)
    for item in schemas:
        assert item["type"] == "function"
        assert set(item["function"]) == {"name", "description", "parameters"}
        assert item["function"]["parameters"]["type"] == "object"
    serialized = json.dumps(schemas, ensure_ascii=False)
    assert json.loads(serialized) == schemas

    # 幂等：再次调用不重复注册、不报错，返回同一个注册表；原注册表不受影响。
    again = discover_tools()
    assert again is fresh
    assert again.names() == found.names()
    assert set(original.names()) == set(_TOOL_MODULE_NAMES)
