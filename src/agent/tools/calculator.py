"""calculator 工具：基于标准库 ``ast`` 的安全算术求值。

只放行数字常量（非 bool）、加/减/乘/除/整除/取模/乘方、一元正负号与括号；
函数调用、属性、下标、名称、推导式、字符串等一律拒绝。另设三层边界：

- 表达式长度不超过 ``CALC_EXPR_MAX_LEN``；
- 乘方指数绝对值不超过 ``CALC_POW_MAX_EXP``（拦截 ``9**9**9`` 这类指数爆炸）；
- 整数结果（含中间结果）不超过 ``_MAX_RESULT_BITS`` 位，避免通过连续乘方或
  连乘构造超大整数拖垮进程，同时保证结果能安全转换成十进制文本。
"""

from __future__ import annotations

import ast
import math

from agent.executor import ToolError
from agent.registry import tool

__all__ = ["CALC_EXPR_MAX_LEN", "CALC_POW_MAX_EXP", "calculate"]

CALC_EXPR_MAX_LEN = 200
CALC_POW_MAX_EXP = 100

# 整数结果规模上限（二进制位数）：约 4200 位十进制数字，低于 Python 默认的
# 4300 位整数转字符串上限，用于拦截 (10**100)**100 之类的连续乘方膨胀。
_MAX_RESULT_BITS = 14_000

_UNSUPPORTED_HINTS: dict[type[ast.AST], str] = {
    ast.Call: "不支持函数调用",
    ast.Attribute: "不支持属性访问",
    ast.Subscript: "不支持下标访问",
    ast.Name: "不支持变量或函数名",
    ast.List: "不支持列表",
    ast.Tuple: "不支持元组",
    ast.Dict: "不支持字典",
    ast.Set: "不支持集合",
    ast.ListComp: "不支持推导式",
    ast.SetComp: "不支持推导式",
    ast.DictComp: "不支持推导式",
    ast.GeneratorExp: "不支持生成器表达式",
    ast.Lambda: "不支持 lambda 表达式",
    ast.Compare: "不支持比较运算",
    ast.BoolOp: "不支持逻辑运算",
    ast.IfExp: "不支持条件表达式",
    ast.JoinedStr: "不支持字符串",
    ast.FormattedValue: "不支持字符串",
    ast.NamedExpr: "不支持赋值表达式",
    ast.Await: "不支持异步表达式",
    ast.Starred: "不支持解包",
    ast.Slice: "不支持切片",
}


def _normalize(value: object) -> int | float:
    """校验运算结果的类型与范围，返回 int 或 float；复数、非有限数与过大整数报错。"""
    if isinstance(value, complex):
        raise ToolError("计算结果为复数，当前不支持复数运算")
    if isinstance(value, bool):
        raise ToolError("计算结果不是数值")
    if isinstance(value, int):
        if value.bit_length() > _MAX_RESULT_BITS:
            raise ToolError("计算结果过大，已拒绝计算")
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ToolError("数值不是有限数（溢出或无效）")
        return value
    raise ToolError(f"不支持的运算结果类型：{type(value).__name__}")


def _unsupported(node: ast.AST) -> ToolError:
    """为不支持的语法节点构造带中文说明的 ToolError。"""
    hint = _UNSUPPORTED_HINTS.get(type(node), "不支持的语法")
    return ToolError(f"{hint}：{type(node).__name__}")


def _constant_value(node: ast.Constant) -> int | float:
    """校验数字常量节点并返回数值；bool、字符串、复数、空值等一律拒绝。"""
    value = node.value
    if isinstance(value, bool):
        raise ToolError("表达式只能包含数字，不支持布尔值")
    if isinstance(value, (int, float)):
        return _normalize(value)
    if value is None:
        raise ToolError("表达式只能包含数字，不支持空值")
    if isinstance(value, complex):
        raise ToolError("表达式只能包含数字，不支持复数")
    if isinstance(value, str):
        raise ToolError("表达式只能包含数字，不支持字符串")
    if isinstance(value, bytes):
        raise ToolError("表达式只能包含数字，不支持字节串")
    raise ToolError(f"表达式只能包含数字，不支持该常量：{type(value).__name__}")


def _unary(node: ast.UnaryOp) -> int | float:
    """计算一元正负号；其余一元运算符一律拒绝。"""
    if not isinstance(node.op, (ast.UAdd, ast.USub)):
        raise ToolError(f"不支持的一元运算符：{type(node.op).__name__}")
    operand = _evaluate(node.operand)
    if isinstance(node.op, ast.USub):
        return -operand
    return +operand


def _power(left: int | float, right: int | float) -> int | float:
    """计算乘方：先限制指数绝对值，再预估整数结果规模，最后拦截零底负指数与溢出。"""
    if abs(right) > CALC_POW_MAX_EXP:
        raise ToolError(f"乘方指数绝对值不能超过 {CALC_POW_MAX_EXP}（当前为 {right}）")
    if (
        isinstance(left, int)
        and isinstance(right, int)
        and right > 0
        and abs(left) > 1
        and left.bit_length() * right > _MAX_RESULT_BITS
    ):
        raise ToolError("乘方结果过大，已拒绝计算")
    try:
        raw: object = left**right
    except ZeroDivisionError:
        raise ToolError("0 不能作为负指数底数") from None
    except OverflowError:
        raise ToolError("计算结果超出浮点数范围") from None
    return _normalize(raw)


def _binary(node: ast.BinOp) -> int | float:
    """计算二元运算：只放行加减乘除、整除、取模与乘方。"""
    op = node.op
    if not isinstance(
        op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
    ):
        raise ToolError(f"不支持的二元运算符：{type(op).__name__}")
    left = _evaluate(node.left)
    right = _evaluate(node.right)
    if isinstance(op, ast.Pow):
        return _power(left, right)
    try:
        if isinstance(op, ast.Add):
            raw: object = left + right
        elif isinstance(op, ast.Sub):
            raw = left - right
        elif isinstance(op, ast.Mult):
            raw = left * right
        elif isinstance(op, ast.Div):
            raw = left / right
        elif isinstance(op, ast.FloorDiv):
            raw = left // right
        else:
            raw = left % right
    except ZeroDivisionError:
        raise ToolError("除数不能为 0") from None
    except OverflowError:
        raise ToolError("计算结果超出浮点数范围") from None
    return _normalize(raw)


def _evaluate(node: ast.AST) -> int | float:
    """递归求值 AST 节点；只接受数字常量、一元正负号与允许的二元运算。"""
    if isinstance(node, ast.Constant):
        return _constant_value(node)
    if isinstance(node, ast.UnaryOp):
        return _unary(node)
    if isinstance(node, ast.BinOp):
        return _binary(node)
    raise _unsupported(node)


@tool(
    name="calculator",
    description=(
        "安全计算数学表达式并返回数值结果。支持整数与小数、加（+）、减（-）、"
        "乘（*）、除（/）、整除（//）、取模（%）、乘方（**）与括号。"
        "用户要求做算术计算时使用；涉及 sin、sqrt 等函数、变量、单位换算或"
        "符号运算时不要使用。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": (
                    "要计算的数学表达式，例如 (123*456+7)//2；"
                    "只允许数字与 + - * / // % ** 和括号。"
                ),
            }
        },
        "required": ["expression"],
    },
    timeout=10.0,
    permission="read",
)
def calculate(expression: str) -> str:
    """安全计算算术表达式并返回十进制数值字符串；非法表达式或运算抛出 ToolError。"""
    if not isinstance(expression, str):
        raise ToolError("参数 expression 必须是字符串")
    if len(expression) > CALC_EXPR_MAX_LEN:
        raise ToolError(
            f"表达式过长：最多 {CALC_EXPR_MAX_LEN} 个字符（当前 {len(expression)} 个）"
        )
    text = expression.strip()
    if not text:
        raise ToolError("表达式不能为空")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"表达式语法错误：{exc.msg}") from None
    except (ValueError, RecursionError, MemoryError):
        raise ToolError("表达式无法解析，请检查输入") from None
    try:
        result = _evaluate(tree.body)
    except RecursionError:
        raise ToolError("表达式嵌套过深，无法计算") from None
    try:
        return str(result)
    except ValueError:
        raise ToolError("计算结果过大，无法转换为文本") from None
