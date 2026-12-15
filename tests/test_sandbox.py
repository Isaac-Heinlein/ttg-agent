"""沙箱公共检查的单元测试：路径解析、Shell 白名单/元字符与 SQL 只读校验。"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.executor import ToolError
from agent.tools.sandbox import (
    SHELL_WHITELIST,
    resolve_path,
    validate_shell_command,
    validate_sql_readonly,
)

# 详细规格 7.3 的白名单（36 个命令，全小写，含 Windows 与 Unix 命令）。
_SPEC_WHITELIST: frozenset[str] = frozenset(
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


# ---------------------------------------------------------------------------
# resolve_path
# ---------------------------------------------------------------------------


def test_resolve_path_relative_inside_workspace(tmp_path: Path) -> None:
    """工作区内的相对路径按 root 解析为绝对路径，允许在工作区内用 .. 归一。"""
    root = tmp_path / "ws"
    root.mkdir()
    assert resolve_path("a.txt", root, "workspace") == (root / "a.txt").resolve()
    assert (
        resolve_path("sub/deep/b.txt", root, "workspace")
        == (root / "sub" / "deep" / "b.txt").resolve()
    )
    assert resolve_path("./a.txt", root, "workspace") == (root / "a.txt").resolve()
    assert resolve_path("sub/../a.txt", root, "workspace") == (root / "a.txt").resolve()
    assert resolve_path("  a.txt  ", root, "workspace") == (root / "a.txt").resolve()


def test_resolve_path_absolute_inside_workspace(tmp_path: Path) -> None:
    """工作区内的绝对路径原样解析并允许。"""
    root = tmp_path / "ws"
    target = root / "sub" / "c.txt"
    assert resolve_path(str(target), root, "workspace") == target.resolve()
    assert resolve_path(str(target), root, "read-only") == target.resolve()


@pytest.mark.parametrize(
    "raw", ["../outside.txt", "sub/../../outside.txt", "../ws2/x.txt"]
)
def test_resolve_path_rejects_escape_with_dotdot(tmp_path: Path, raw: str) -> None:
    """相对路径用 .. 越出工作区（含同前缀兄弟目录）时抛 ToolError。"""
    root = tmp_path / "ws"
    root.mkdir()
    (tmp_path / "ws2").mkdir()
    with pytest.raises(ToolError, match="路径越出工作区"):
        resolve_path(raw, root, "workspace")


def test_resolve_path_rejects_external_absolute(tmp_path: Path) -> None:
    """工作区外的绝对路径在 workspace 与 read-only 模式下被拒绝。"""
    root = tmp_path / "ws"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    for mode in ("workspace", "read-only"):
        with pytest.raises(ToolError, match="路径越出工作区"):
            resolve_path(str(outside), root, mode)
    with pytest.raises(ToolError) as excinfo:
        resolve_path(str(outside), root, "workspace")
    assert "outside.txt" in str(excinfo.value)


def test_resolve_path_full_mode_allows_outside(tmp_path: Path) -> None:
    """验证 full 模式跳过工作区边界检查，仍返回解析后的绝对路径。"""
    root = tmp_path / "ws"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    assert resolve_path(str(outside), root, "full") == outside.resolve()
    assert resolve_path("../outside.txt", root, "full") == outside.resolve()


@pytest.mark.parametrize("raw", ["", "   ", "\t"])
def test_resolve_path_rejects_empty(tmp_path: Path, raw: str) -> None:
    """空路径或纯空白路径抛 ToolError（含 full 模式）。"""
    root = tmp_path / "ws"
    root.mkdir()
    for mode in ("workspace", "read-only", "full"):
        with pytest.raises(ToolError, match="路径不能为空"):
            resolve_path(raw, root, mode)


# ---------------------------------------------------------------------------
# Shell 白名单与元字符
# ---------------------------------------------------------------------------


def test_shell_whitelist_matches_spec() -> None:
    """白名单为规格 7.3 的 36 个命令（全小写，含 Windows 与 Unix 命令）。"""
    assert isinstance(SHELL_WHITELIST, frozenset)
    assert len(_SPEC_WHITELIST) == 36
    assert SHELL_WHITELIST == _SPEC_WHITELIST
    assert all(name == name.lower() for name in SHELL_WHITELIST)
    for name in ("dir", "echo", "python", "python3", "py", "uv", "git", "ls", "pwd"):
        assert name in SHELL_WHITELIST


def test_shell_read_only_rejects_all_commands() -> None:
    """read-only 模式禁用 shell：白名单命令与空命令都被拒绝。"""
    for command in ("echo hi", 'python -c "print(1)"', "", "   "):
        with pytest.raises(ToolError, match="read-only"):
            validate_shell_command(command, "read-only")


@pytest.mark.parametrize(
    "command",
    [
        "echo hi",
        "  echo hi",
        'python -c "print(1)"',
        "python3 script.py",
        "py -V",
        "dir",
        "ls -la",
        "git status",
        "uv run pytest",
        "grep foo bar.txt",
        "ECHO hi",
        "  \t git log",
    ],
)
def test_shell_workspace_allows_whitelisted_commands(command: str) -> None:
    """验证 workspace 模式放行白名单内的简单命令；首命令名比较时转小写。"""
    validate_shell_command(command, "workspace")


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf build",
        "del file.txt",
        "curl http://example.com",
        "powershell -Command dir",
        "sh -c echo hi",
        "cmd /c dir",
        "./script.sh",
        "C:\\Windows\\System32\\cmd.exe /c dir",
        "python.exe -V",
    ],
)
def test_shell_workspace_rejects_non_whitelisted_commands(command: str) -> None:
    """验证 workspace 模式拒绝白名单外的命令名（含 .exe 后缀与路径形式）。"""
    with pytest.raises(ToolError, match="白名单"):
        validate_shell_command(command, "workspace")


@pytest.mark.parametrize(
    "char",
    [";", "|", "&", ">", "<", "`", "\n", "\r"],
    ids=["semicolon", "pipe", "ampersand", "gt", "lt", "backtick", "lf", "cr"],
)
def test_shell_workspace_rejects_metacharacters(char: str) -> None:
    """验证 workspace 模式拒绝 ; | & > < 反引号与换行/回车。"""
    command = f"echo hi{char}echo bye"
    with pytest.raises(ToolError, match="元字符"):
        validate_shell_command(command, "workspace")


def test_shell_workspace_rejects_metacharacters_even_quoted() -> None:
    """元字符检查是简单的字符扫描：出现在引号内也一律拒绝。"""
    for command in ("echo 'a;b'", 'echo "a|b"', "echo `whoami`", "echo a\necho b"):
        with pytest.raises(ToolError, match="元字符"):
            validate_shell_command(command, "workspace")


@pytest.mark.parametrize("command", ["", "   ", "\t", "\n"])
def test_shell_empty_command_rejected_in_workspace_and_full(command: str) -> None:
    """空命令在 workspace 与 full 模式下都被拒绝。"""
    for mode in ("workspace", "full"):
        with pytest.raises(ToolError, match="不能为空"):
            validate_shell_command(command, mode)


@pytest.mark.parametrize(
    "command",
    [
        "rm -rf build",
        "echo hi && echo bye",
        "echo a; echo b",
        "echo hi > out.txt",
        "curl http://example.com | head",
        "cmd /c dir",
        "echo `whoami`",
    ],
)
def test_shell_full_allows_non_whitelisted_and_metacharacters(command: str) -> None:
    """验证 full 模式不检查白名单与元字符（只拒绝空命令）。"""
    validate_shell_command(command, "full")


# ---------------------------------------------------------------------------
# SQL 只读校验
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        ("SELECT * FROM students", "SELECT * FROM students"),
        ("  select id, name from students  ", "select id, name from students"),
        ("SeLeCt 1", "SeLeCt 1"),
        ("SELECT\n  id\nFROM students", "SELECT\n  id\nFROM students"),
        (
            "SELECT * FROM students WHERE name = '张三'",
            "SELECT * FROM students WHERE name = '张三'",
        ),
        ("SELECT 1 -- 行尾注释", "SELECT 1 -- 行尾注释"),
    ],
)
def test_validate_sql_readonly_accepts_select(sql: str, expected: str) -> None:
    """单条 SELECT（大小写不敏感、可含换行与字符串）通过并返回去空白后的语句。"""
    assert validate_sql_readonly(sql) == expected


@pytest.mark.parametrize("sql", ["", "   ", "\n\t"])
def test_validate_sql_readonly_rejects_empty(sql: str) -> None:
    """空 SQL 或纯空白 SQL 抛 ToolError。"""
    with pytest.raises(ToolError, match="不能为空"):
        validate_sql_readonly(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM students;",
        "SELECT 1; ",
        "SELECT 1; SELECT 2",
        "SELECT 1; DROP TABLE students",
        "SELECT * FROM students WHERE name = 'a;b'",
    ],
)
def test_validate_sql_readonly_rejects_semicolons(sql: str) -> None:
    """任何分号（含末尾分号与字符串内分号）都拒绝，防止多语句。"""
    with pytest.raises(ToolError, match="分号"):
        validate_sql_readonly(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "PRAGMA table_info(students)",
        "ATTACH DATABASE 'x.db' AS x",
        "INSERT INTO students (name) VALUES ('x')",
        "UPDATE students SET name = 'x'",
        "DELETE FROM students",
        "DROP TABLE students",
        "CREATE TABLE x (id INTEGER)",
        "REPLACE INTO students (id, name) VALUES (1, 'x')",
        "VACUUM",
        "WITH x AS (SELECT 1) SELECT * FROM x",
        "EXPLAIN SELECT 1",
        "-- 注释\nSELECT 1",
        "/* 注释 */ SELECT 1",
    ],
)
def test_validate_sql_readonly_rejects_non_select(sql: str) -> None:
    """非 SELECT 开头（PRAGMA/ATTACH/写语句/CTE/注释开头等）一律拒绝。"""
    with pytest.raises(ToolError, match="SELECT"):
        validate_sql_readonly(sql)
