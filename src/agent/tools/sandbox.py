"""沙箱公共检查：路径解析、Shell 白名单与元字符检查、SQL 只读校验。

本模块只提供公共检查函数，不注册工具。文件工具、``shell`` 与 ``sql_query`` 在
执行前统一调用这里的函数，避免每个工具各自实现一套规则。
"""

from __future__ import annotations

from pathlib import Path

from agent.executor import ToolError

__all__ = [
    "SHELL_WHITELIST",
    "resolve_path",
    "validate_shell_command",
    "validate_sql_readonly",
]

SHELL_WHITELIST: frozenset[str] = frozenset(
    {
        "dir",
        "type",
        "echo",
        "findstr",
        "where",
        "whoami",
        "hostname",
        "ver",
        "date",
        "time",
        "tasklist",
        "ipconfig",
        "ping",
        "nslookup",
        "tree",
        "more",
        "sort",
        "find",
        "fc",
        "cd",
        "python",
        "python3",
        "py",
        "uv",
        "pip",
        "git",
        "node",
        "npm",
        "ls",
        "cat",
        "pwd",
        "head",
        "tail",
        "grep",
        "wc",
        "uname",
    }
)

_SHELL_METACHARACTERS: tuple[str, ...] = (";", "|", "&", ">", "<", "`", "\n", "\r")
_SQL_SELECT_PREFIX = "SELECT"


def resolve_path(raw: str, root: Path, mode: str) -> Path:
    """把模型给出的路径解析为绝对路径，并在非 full 模式下限制在工作区内。

    相对路径按 ``root`` 解析；绝对路径、``..`` 与符号链接都会先经 ``resolve()``
    展开，再判断是否越出 ``root``。空路径与越界路径抛出 ToolError；``full`` 模式
    跳过工作区边界检查，但仍返回解析后的绝对路径。
    """
    cleaned = raw.strip()
    if not cleaned:
        raise ToolError("路径不能为空")
    path = Path(cleaned)
    resolved = path.resolve() if path.is_absolute() else (root / path).resolve()
    if mode != "full" and not resolved.is_relative_to(root.resolve()):
        raise ToolError(f"路径越出工作区：{raw}")
    return resolved


def validate_shell_command(command: str, mode: str) -> None:
    """按权限模式校验 shell 命令；不合规抛出 ToolError。

    - ``read-only``：一律拒绝（只读模式禁用 Shell）。
    - ``workspace``：拒绝空命令；拒绝包含 ``;``、``|``、``&``、``>``、``<``、
      反引号、换行符（LF/CR）的命令；首命令名（转小写后）必须在
      :data:`SHELL_WHITELIST` 内。
    - ``full``：只拒绝空命令，不检查白名单与元字符。
    """
    if mode == "read-only":
        raise ToolError("read-only 权限模式禁用 shell 工具")
    stripped = command.strip()
    if not stripped:
        raise ToolError("shell 命令不能为空")
    if mode == "full":
        return
    for char in _SHELL_METACHARACTERS:
        if char in command:
            shown = repr(char) if char in ("\n", "\r") else char
            raise ToolError(
                f"命令包含不允许的元字符：{shown}（workspace 模式只允许单条简单命令）"
            )
    command_name = stripped.split(maxsplit=1)[0].lower()
    if command_name not in SHELL_WHITELIST:
        raise ToolError(
            f"命令不在白名单内：{command_name}（workspace 模式只允许白名单内的命令）"
        )


def validate_sql_readonly(sql: str) -> str:
    """校验 SQL 是单条只读 SELECT 语句，返回去掉首尾空白后的语句。

    规则：不能为空；不得包含分号（含末尾分号，防止拼接多条语句）；去掉首尾空白
    后必须以 ``SELECT`` 开头（不区分大小写）。因此 ``PRAGMA``、``ATTACH``、
    ``INSERT``、``UPDATE``、``DELETE``、``DROP`` 等语句以及 ``WITH ... INSERT``
    都无法通过；``sql_query`` 还会用 ``mode=ro`` 的只读连接再兜底一层。
    """
    text = sql.strip()
    if not text:
        raise ToolError("SQL 不能为空")
    if ";" in text:
        raise ToolError("SQL 只允许单条 SELECT 语句，不能包含分号")
    if text[: len(_SQL_SELECT_PREFIX)].lower() != "select":
        raise ToolError("SQL 只允许 SELECT 只读查询")
    return text
