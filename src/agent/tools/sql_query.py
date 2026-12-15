"""sql_query 工具：对演示数据库执行单条只读 SELECT 查询。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from agent.executor import ToolContext, ToolError
from agent.registry import tool
from agent.tools.sandbox import validate_sql_readonly

__all__ = ["SQL_MAX_ROWS", "sql_query"]

SQL_MAX_ROWS = 100
_TRUNCATE_NOTE = "（结果超过 100 行，仅显示前 100 行）"


def _demo_db_path(ctx: ToolContext) -> Path:
    """取演示库路径：优先 ``ctx.demo_db``，缺省为当前目录下的 ``data/demo.db``。"""
    if ctx.demo_db is not None:
        return ctx.demo_db
    return Path.cwd() / "data" / "demo.db"


def _format_value(value: object) -> str:
    """把 SQLite 单元格值转成文本；NULL 显示为 ``NULL``。"""
    if value is None:
        return "NULL"
    return str(value)


@tool(
    name="sql_query",
    description=(
        "对演示数据库 data/demo.db 执行一条只读 SELECT 查询，返回带表头的文本结果。"
        "需要按条件查询学生与成绩数据时使用；"
        "写入数据、修改表结构、执行 PRAGMA/ATTACH 或一次提交多条语句时不要使用。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "sql": {
                "type": "string",
                "description": (
                    "单条 SELECT 查询语句，不能包含分号；例如 "
                    "SELECT name, class_name FROM students WHERE major = '软件技术'。"
                ),
            }
        },
        "required": ["sql"],
    },
    timeout=10.0,
    permission="read",
)
def sql_query(sql: str, ctx: ToolContext) -> str:
    """在演示数据库上执行单条只读 SELECT，返回含表头的文本；出错抛 ToolError。

    输出第一行为表头（列名用 `` | `` 连接），其后每行一条记录（值同样用
    `` | `` 连接，NULL 显示为 ``NULL``）。最多显示 100 行；超过时在末尾追加
    ``（结果超过 100 行，仅显示前 100 行）``。没有匹配行时只返回表头行。
    """
    statement = validate_sql_readonly(sql)
    db_path = _demo_db_path(ctx)
    if not db_path.is_file():
        raise ToolError(f"演示数据库不存在：{db_path}")

    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    columns: list[str] = []
    rows: list[tuple[object, ...]] = []
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(uri, uri=True)
        cursor = connection.execute(statement)
        columns = [str(item[0]) for item in (cursor.description or [])]
        rows = list(cursor.fetchmany(SQL_MAX_ROWS + 1))
    except sqlite3.Error as exc:
        raise ToolError(f"SQL 查询失败：{exc}") from None
    finally:
        if connection is not None:
            connection.close()

    truncated = len(rows) > SQL_MAX_ROWS
    lines: list[str] = []
    if columns:
        lines.append(" | ".join(columns))
    for row in rows[:SQL_MAX_ROWS]:
        lines.append(" | ".join(_format_value(value) for value in row))
    if truncated:
        lines.append(_TRUNCATE_NOTE)
    return "\n".join(lines)
