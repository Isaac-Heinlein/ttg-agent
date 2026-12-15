"""P2a 五个工具与演示数据库的单元测试。

覆盖 ``file_read`` / ``file_write`` / ``fetch_url`` / ``sql_query`` / ``shell`` 的
正常路径、边界、权限与错误路径，以及 ``data/demo.db`` 的固定数据约束。
``fetch_url`` 全部用假 opener（替换 ``_build_opener``），不访问外网；``shell``
只真实执行白名单内的本地命令（echo、python -c 等）或 mock ``subprocess.run``。
"""

from __future__ import annotations

import hashlib
import json
import locale
import os
import sqlite3
import subprocess
import urllib.error
import urllib.request
from collections.abc import Mapping
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

import agent.tools.fetch_url as fetch_url_module
from agent.executor import (
    ConfirmCallback,
    ExecutionResult,
    Executor,
    ToolContext,
    ToolError,
    ToolTimeout,
)
from agent.model import ToolCall
from agent.registry import ToolSpec, discover_tools
from agent.tools.fetch_url import FETCH_MAX_BYTES, USER_AGENT, fetch_url
from agent.tools.file_read import file_read
from agent.tools.file_write import FILE_WRITE_LIMIT, file_write
from agent.tools.shell import shell
from agent.tools.sql_query import SQL_MAX_ROWS, sql_query

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DB = PROJECT_ROOT / "data" / "demo.db"
_FETCH_TRUNCATE_MARKER = "...[网页内容超过 512 KB，已截断]..."
_SQL_ROW_NOTE = "（结果超过 100 行，仅显示前 100 行）"


# ---------------------------------------------------------------------------
# 测试脚手架
# ---------------------------------------------------------------------------


def make_ctx(
    workspace: Path,
    *,
    mode: str = "workspace",
    timeout: float = 10.0,
    demo_db: Path | None = None,
) -> ToolContext:
    """构造工具的测试上下文；demo_db 缺省指向真实演示库。"""
    return ToolContext(
        workspace=workspace,
        mode=mode,
        timeout=timeout,
        demo_db=DEMO_DB if demo_db is None else demo_db,
    )


def make_executor(
    workspace: Path,
    *,
    confirm: ConfirmCallback | None = None,
    demo_db: Path | None = None,
    timeout_overrides: Mapping[str, float] | None = None,
) -> Executor:
    """用真实注册表构造执行器；工作区必填，避免读写项目目录。"""
    return Executor(
        discover_tools(),
        workspace=workspace,
        confirm=confirm,
        demo_db=DEMO_DB if demo_db is None else demo_db,
        timeout_overrides=timeout_overrides,
    )


async def run_tool(
    executor: Executor,
    name: str,
    arguments: dict[str, Any],
    *,
    mode: str = "workspace",
    call_id: str = "call-1",
) -> ExecutionResult:
    """通过执行器执行一次真实工具调用。"""
    call = ToolCall(
        id=call_id,
        name=name,
        arguments=json.dumps(arguments, ensure_ascii=False),
    )
    return await executor.execute(call, mode)


def allow_all(spec: ToolSpec, args: dict[str, Any]) -> bool:
    """恒真确认回调，模拟 ``--yes``。"""
    return True


def forbidden_confirm(spec: ToolSpec, args: dict[str, Any]) -> bool:
    """被调用即失败的确认回调，用于验证读工具不触发确认。"""
    raise AssertionError(f"读工具不应触发确认：{spec.name} {args}")


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """在 tmp_path 下创建独立工作区目录。"""
    ws = tmp_path / "workspace"
    ws.mkdir()
    return ws


# ---------------------------------------------------------------------------
# file_read
# ---------------------------------------------------------------------------


def test_file_read_returns_utf8_text(workspace: Path) -> None:
    """file_read 读取 UTF-8 文本（含中文、空文件），支持相对与绝对路径。"""
    (workspace / "notes").mkdir()
    note = workspace / "notes" / "note.txt"
    content = "第一行\n第二行：你好，世界！\n"
    note.write_text(content, encoding="utf-8", newline="")
    ctx = make_ctx(workspace)

    assert file_read("notes/note.txt", ctx) == content
    assert file_read(str(note), ctx) == content

    (workspace / "empty.txt").write_text("", encoding="utf-8")
    assert file_read("empty.txt", ctx) == ""


def test_file_read_normalizes_crlf_from_existing_file(workspace: Path) -> None:
    """读取既有 CRLF 文件时按文本模式归一回 LF（与 write_text 默认行为对应）。"""
    target = workspace / "crlf.txt"
    target.write_bytes("第一行\r\n第二行\r\n".encode())
    assert file_read("crlf.txt", make_ctx(workspace)) == "第一行\n第二行\n"


def test_file_read_errors(workspace: Path, tmp_path: Path) -> None:
    """文件不存在、路径是目录、非 UTF-8 内容与路径越界都抛 ToolError。"""
    ctx = make_ctx(workspace)
    with pytest.raises(ToolError, match="不存在"):
        file_read("missing.txt", ctx)

    (workspace / "folder").mkdir()
    with pytest.raises(ToolError, match="目录"):
        file_read("folder", ctx)

    (workspace / "binary.dat").write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ToolError, match="UTF-8"):
        file_read("binary.dat", ctx)

    (tmp_path / "outside.txt").write_text("secret", encoding="utf-8")
    with pytest.raises(ToolError, match="路径越出工作区"):
        file_read("../outside.txt", ctx)
    with pytest.raises(ToolError, match="路径越出工作区"):
        file_read(str(tmp_path / "outside.txt"), ctx)


def test_file_read_mode_limits(workspace: Path, tmp_path: Path) -> None:
    """read-only 模式仍限工作区；full 模式可读工作区外文件。"""
    (workspace / "a.txt").write_text("inside", encoding="utf-8")
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")

    readonly_ctx = make_ctx(workspace, mode="read-only")
    assert file_read("a.txt", readonly_ctx) == "inside"
    with pytest.raises(ToolError, match="路径越出工作区"):
        file_read(str(outside), readonly_ctx)

    full_ctx = make_ctx(workspace, mode="full")
    assert file_read(str(outside), full_ctx) == "outside"


# ---------------------------------------------------------------------------
# file_write
# ---------------------------------------------------------------------------


def test_file_write_creates_file_and_parents(workspace: Path) -> None:
    """file_write 自动创建父目录、按 UTF-8 原样写入并返回字符数与绝对路径。"""
    ctx = make_ctx(workspace)
    content = "第一行\n第二行\n"
    result = file_write("notes/deep/note.txt", content, ctx)

    target = (workspace / "notes" / "deep" / "note.txt").resolve()
    assert result == f"已写入 {len(content)} 个字符：{target}"
    assert target.read_bytes() == content.encode("utf-8")
    assert target.read_text(encoding="utf-8", newline="") == content
    assert file_read("notes/deep/note.txt", ctx) == content


def test_file_write_chinese_path_and_spaces(workspace: Path) -> None:
    """支持中文与含空格的相对路径，写入后可被 file_read 读回。"""
    ctx = make_ctx(workspace)
    target = workspace / "笔记" / "我的 笔记.txt"
    result = file_write("笔记/我的 笔记.txt", "内容", ctx)
    assert target.read_text(encoding="utf-8") == "内容"
    assert result == f"已写入 2 个字符：{target.resolve()}"
    assert file_read("笔记/我的 笔记.txt", ctx) == "内容"


def test_file_write_overwrites_existing_file(workspace: Path) -> None:
    """file_write 覆盖已有文件内容，而不是追加。"""
    target = workspace / "a.txt"
    target.write_text("旧内容旧内容", encoding="utf-8")
    result = file_write("a.txt", "新", make_ctx(workspace))
    assert result.startswith("已写入 1 个字符：")
    assert target.read_text(encoding="utf-8") == "新"


def test_file_write_empty_content(workspace: Path) -> None:
    """写入空字符串生成空文件，返回 0 个字符。"""
    result = file_write("empty.txt", "", make_ctx(workspace))
    assert result.startswith("已写入 0 个字符：")
    assert (workspace / "empty.txt").read_text(encoding="utf-8") == ""


def test_file_write_length_limit(workspace: Path) -> None:
    """恰好 200000 字符可写；200001 字符被拒且不创建文件。"""
    assert FILE_WRITE_LIMIT == 200000
    ctx = make_ctx(workspace)
    content = "a" * FILE_WRITE_LIMIT
    result = file_write("big.txt", content, ctx)
    assert f"已写入 {FILE_WRITE_LIMIT} 个字符：" in result
    assert (workspace / "big.txt").stat().st_size == FILE_WRITE_LIMIT

    too_long = "b" * (FILE_WRITE_LIMIT + 1)
    with pytest.raises(ToolError) as excinfo:
        file_write("too_big.txt", too_long, ctx)
    message = str(excinfo.value)
    assert "过长" in message
    assert "200000" in message
    assert "200001" in message
    assert not (workspace / "too_big.txt").exists()


def test_file_write_rejects_escape_and_bad_targets(
    workspace: Path, tmp_path: Path
) -> None:
    """路径越界、目标为目录或父路径是文件时抛 ToolError。"""
    ctx = make_ctx(workspace)
    outside = tmp_path / "outside.txt"
    with pytest.raises(ToolError, match="路径越出工作区"):
        file_write("../outside.txt", "x", ctx)
    assert not outside.exists()

    (workspace / "folder").mkdir()
    with pytest.raises(ToolError, match="写入文件失败"):
        file_write("folder", "x", ctx)

    (workspace / "blocker").write_text("file", encoding="utf-8")
    with pytest.raises(ToolError, match="写入文件失败"):
        file_write("blocker/child.txt", "x", ctx)
    assert not (workspace / "blocker" / "child.txt").exists()


def test_file_write_full_mode_allows_outside(workspace: Path, tmp_path: Path) -> None:
    """验证 full 模式允许写工作区外路径。"""
    outside = tmp_path / "full-outside.txt"
    result = file_write(str(outside), "full", make_ctx(workspace, mode="full"))
    assert result.startswith("已写入 4 个字符：")
    assert outside.read_text(encoding="utf-8") == "full"


async def test_file_write_requires_confirmation_via_executor(workspace: Path) -> None:
    """经执行器写文件：无回调默认拒绝、回调拒绝拒绝、回调允许成功且入参正确。"""
    target = workspace / "out.txt"

    denied = await run_tool(
        make_executor(workspace),
        "file_write",
        {"path": "out.txt", "content": "hi"},
    )
    assert denied.ok is False
    assert denied.status == "denied"
    assert "默认拒绝" in denied.text
    assert not target.exists()

    seen: list[tuple[ToolSpec, dict[str, Any]]] = []

    def reject(spec: ToolSpec, args: dict[str, Any]) -> bool:
        """记录确认入参并返回拒绝。"""
        seen.append((spec, args))
        return False

    rejected = await run_tool(
        make_executor(workspace, confirm=reject),
        "file_write",
        {"path": "out.txt", "content": "hi"},
    )
    assert rejected.status == "denied"
    assert "用户拒绝" in rejected.text
    assert len(seen) == 1
    assert seen[0][0].name == "file_write"
    assert seen[0][1] == {"path": "out.txt", "content": "hi"}
    assert not target.exists()

    allowed = await run_tool(
        make_executor(workspace, confirm=allow_all),
        "file_write",
        {"path": "out.txt", "content": "hi"},
    )
    assert allowed.ok is True
    assert allowed.status == "ok"
    assert allowed.text.startswith("已写入 2 个字符：")
    assert target.read_text(encoding="utf-8") == "hi"


async def test_file_write_denied_in_read_only_mode(workspace: Path) -> None:
    """read-only 模式拒绝 file_write：不确认、不落盘。"""
    called: list[str] = []

    def confirm(spec: ToolSpec, args: dict[str, Any]) -> bool:
        """记录调用并返回允许；若被调用说明只读拒绝未生效。"""
        called.append(spec.name)
        return True

    executor = make_executor(workspace, confirm=confirm)
    result = await run_tool(
        executor,
        "file_write",
        {"path": "x.txt", "content": "x"},
        mode="read-only",
    )
    assert result.ok is False
    assert result.status == "denied"
    assert "read-only" in result.text
    assert called == []
    assert not (workspace / "x.txt").exists()


async def test_file_write_full_mode_still_requires_confirmation(
    workspace: Path, tmp_path: Path
) -> None:
    """验证 full 模式写工作区外文件仍需确认；确认后成功，未确认则拒绝且不落盘。"""
    outside = tmp_path / "outside-full.txt"

    denied = await run_tool(
        make_executor(workspace),
        "file_write",
        {"path": str(outside), "content": "no"},
        mode="full",
    )
    assert denied.status == "denied"
    assert not outside.exists()

    allowed = await run_tool(
        make_executor(workspace, confirm=allow_all),
        "file_write",
        {"path": str(outside), "content": "full"},
        mode="full",
    )
    assert allowed.ok is True
    assert outside.read_text(encoding="utf-8") == "full"


# ---------------------------------------------------------------------------
# fetch_url（全部使用假 opener，不访问外网）
# ---------------------------------------------------------------------------


class _FakeHeaders:
    """假响应头：只实现 get_content_charset。"""

    def __init__(self, charset: str | None = None) -> None:
        """保存字符集声明。"""
        self._charset = charset

    def get_content_charset(self) -> str | None:
        """返回构造时声明的字符集（可为 None）。"""
        return self._charset


class _FakeResponse:
    """假响应：可作上下文管理器，read(size) 模拟最多读取 size 字节。"""

    def __init__(self, body: bytes, charset: str | None = None) -> None:
        """保存响应体与字符集声明，并初始化读取尺寸记录。"""
        self.body = body
        self.headers = _FakeHeaders(charset)
        self.read_sizes: list[int] = []

    def read(self, size: int = -1) -> bytes:
        """记录并返回最多 size 字节的响应体。"""
        self.read_sizes.append(size)
        if size < 0:
            return self.body
        return self.body[:size]

    def __enter__(self) -> _FakeResponse:
        """进入 with 块并返回自身。"""
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        """退出 with 块，不抑制任何异常。"""
        return None


class _FakeOpener:
    """假 opener：记录每次 open 调用，返回预设假响应或抛出预设异常。"""

    def __init__(
        self,
        *,
        response: _FakeResponse | None = None,
        error: BaseException | None = None,
    ) -> None:
        """保存预设响应/异常与调用记录列表。"""
        self._response = response
        self._error = error
        self.calls: list[dict[str, Any]] = []

    def open(
        self, request: Any, timeout: float | None = None, **kwargs: Any
    ) -> _FakeResponse:
        """记录调用参数后返回假响应或抛出预设异常。"""
        self.calls.append({"request": request, "timeout": timeout, "kwargs": kwargs})
        if self._error is not None:
            raise self._error
        assert self._response is not None, "测试未提供假响应"
        return self._response


def install_fake_opener(
    monkeypatch: pytest.MonkeyPatch,
    *,
    response: _FakeResponse | None = None,
    error: BaseException | None = None,
) -> list[dict[str, Any]]:
    """用假 opener 替换 ``fetch_url._build_opener``，返回调用记录列表。

    记录项形如 ``{"request", "timeout", "kwargs"}``，与真实 opener.open 的调用
    参数一一对应，便于沿用原有用例断言请求内容与超时。
    """
    opener = _FakeOpener(response=response, error=error)

    def fake_build_opener() -> _FakeOpener:
        """返回预设的假 opener（调用记录保存在 opener.calls）。"""
        return opener

    monkeypatch.setattr(fetch_url_module, "_build_opener", fake_build_opener)
    return opener.calls


def _make_http_error(
    url: str,
    code: int,
    reason: str = "Found",
    *,
    location: str | None = None,
) -> urllib.error.HTTPError:
    """构造带可选 Location 头的 HTTPError，模拟服务端返回重定向。"""
    headers = Message()
    if location is not None:
        headers["Location"] = location
    return urllib.error.HTTPError(url, code, reason, headers, None)


def test_fetch_url_gets_page_and_extracts_text(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    """fetch_url 发一次带 UA 的 GET，去掉 script/style 与标签，块级元素分行。"""
    html = (
        "<html><head><title>示例页面</title></head><body>"
        "<h1>标题</h1><p>第一段 &amp; 内容</p>"
        "<script>alert('xss')</script><style>body{color:red}</style>"
        "<p>第二段 <b>加粗</b> 结束</p><p>a&nbsp;b</p>"
        "</body></html>"
    )
    response = _FakeResponse(html.encode("utf-8"))
    calls = install_fake_opener(monkeypatch, response=response)
    ctx = make_ctx(workspace, timeout=7.5)

    result = fetch_url("https://example.com/page?a=1&b=2", ctx)

    assert result == ("示例页面\n标题\n第一段 & 内容\n第二段 加粗 结束\na b")
    assert "alert" not in result
    assert "color:red" not in result
    assert "<p>" not in result
    assert "</" not in result

    assert len(calls) == 1
    assert calls[0]["timeout"] == 7.5
    request = calls[0]["request"]
    assert isinstance(request, urllib.request.Request)
    assert request.full_url == "https://example.com/page?a=1&b=2"
    assert request.get_method() == "GET"
    assert request.data is None
    assert request.get_header("User-agent") == USER_AGENT
    assert response.read_sizes == [FETCH_MAX_BYTES + 1]


def test_fetch_url_unescapes_entities(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    """HTML 命名与数字实体都被反转义为对应字符。"""
    html = "<p>Tom &amp; Jerry &lt;3 &quot;hi&quot; &#20320;&#22909; a&nbsp;b</p>"
    install_fake_opener(monkeypatch, response=_FakeResponse(html.encode("utf-8")))
    result = fetch_url("http://example.com/", make_ctx(workspace))
    assert result == 'Tom & Jerry <3 "hi" 你好 a b'


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"   \n\t ",
        b"<html><body><script>var x = 1;</script><style>p{}</style></body></html>",
        b"<!-- only comment -->",
    ],
    ids=["empty", "whitespace", "only-script-style", "only-comment"],
)
def test_fetch_url_empty_body_returns_placeholder(
    monkeypatch: pytest.MonkeyPatch, workspace: Path, body: bytes
) -> None:
    """没有可见正文时返回“（页面无正文）”。"""
    install_fake_opener(monkeypatch, response=_FakeResponse(body))
    assert fetch_url("https://example.com/", make_ctx(workspace)) == "（页面无正文）"


def test_fetch_url_decodes_by_charset_and_replaces_invalid_bytes(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    """按响应头字符集解码（GBK 示例）；未知字符集回退 UTF-8；非法字节用替换符。"""
    install_fake_opener(
        monkeypatch,
        response=_FakeResponse("<p>中文内容</p>".encode("gbk"), charset="gbk"),
    )
    assert fetch_url("https://example.com/", make_ctx(workspace)) == "中文内容"

    install_fake_opener(
        monkeypatch,
        response=_FakeResponse("<p>回退内容</p>".encode(), charset="no-such-charset"),
    )
    assert fetch_url("https://example.com/", make_ctx(workspace)) == "回退内容"

    install_fake_opener(
        monkeypatch, response=_FakeResponse(b"<p>ok\xff\xfe</p>", charset=None)
    )
    decoded = fetch_url("https://example.com/", make_ctx(workspace))
    assert decoded.startswith("ok")
    assert "\ufffd" in decoded


def test_fetch_url_truncates_body_over_512kb(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    """响应超过 512 KB 时保留前 512 KB 并追加截断标记；恰好 512 KB 不截断。"""
    over = b"a" * (FETCH_MAX_BYTES + 100)
    response = _FakeResponse(over)
    install_fake_opener(monkeypatch, response=response)
    result = fetch_url("https://example.com/big", make_ctx(workspace))
    assert result == "a" * FETCH_MAX_BYTES + "\n" + _FETCH_TRUNCATE_MARKER
    assert result.endswith(_FETCH_TRUNCATE_MARKER)
    assert response.read_sizes == [FETCH_MAX_BYTES + 1]

    exact = _FakeResponse(b"b" * FETCH_MAX_BYTES)
    install_fake_opener(monkeypatch, response=exact)
    exact_result = fetch_url("https://example.com/exact", make_ctx(workspace))
    assert _FETCH_TRUNCATE_MARKER not in exact_result
    assert exact_result == "b" * FETCH_MAX_BYTES


@pytest.mark.parametrize(
    ("url", "keyword"),
    [
        ("ftp://example.com/a", "http"),
        ("file:///etc/passwd", "http"),
        ("javascript:alert(1)", "http"),
        ("example.com", "http"),
        ("http://", "链接格式"),
        ("", "不能为空"),
        ("   ", "不能为空"),
    ],
    ids=["ftp", "file", "javascript", "no-scheme", "no-host", "empty", "blank"],
)
def test_fetch_url_rejects_non_http_or_invalid_url(
    monkeypatch: pytest.MonkeyPatch, workspace: Path, url: str, keyword: str
) -> None:
    """非 http/https、缺主机或空链接都在发起请求前被拒绝。"""
    calls = install_fake_opener(monkeypatch, response=_FakeResponse(b"<p>x</p>"))
    with pytest.raises(ToolError) as excinfo:
        fetch_url(url, make_ctx(workspace))
    assert keyword in str(excinfo.value)
    assert calls == []


def test_fetch_url_maps_network_errors_to_tool_error(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    """URLError 与 HTTPError 转为 ToolError，文本包含原因或状态码。"""
    install_fake_opener(monkeypatch, error=urllib.error.URLError("连接被拒绝"))
    with pytest.raises(ToolError, match="请求网页失败") as excinfo:
        fetch_url("https://example.com/", make_ctx(workspace))
    assert "连接被拒绝" in str(excinfo.value)

    http_error = urllib.error.HTTPError(
        "https://example.com/404", 404, "Not Found", Message(), None
    )
    install_fake_opener(monkeypatch, error=http_error)
    with pytest.raises(ToolError) as http_excinfo:
        fetch_url("https://example.com/404", make_ctx(workspace))
    assert "HTTP 404" in str(http_excinfo.value)
    assert "Not Found" in str(http_excinfo.value)


def test_fetch_url_opener_disables_redirects() -> None:
    """真实 opener 用 _NoRedirectHandler 取代默认处理器，redirect_request 返回 None。"""
    opener = fetch_url_module._build_opener()
    # typeshed 未声明 OpenerDirector.handlers；运行时 build_opener 的对象带该列表。
    handlers: list[Any] = list(getattr(opener, "handlers", []))
    candidates = [
        handler
        for handler in handlers
        if isinstance(handler, fetch_url_module._NoRedirectHandler)
    ]
    assert len(candidates) == 1
    assert not any(
        type(handler) is urllib.request.HTTPRedirectHandler for handler in handlers
    )
    handler = candidates[0]
    assert isinstance(handler, fetch_url_module._NoRedirectHandler)
    request = urllib.request.Request("https://example.com/old", method="GET")
    result = handler.redirect_request(
        request, None, 302, "Found", Message(), "https://example.com/new"
    )
    assert result is None


@pytest.mark.parametrize(
    ("code", "reason", "location"),
    [
        (301, "Moved Permanently", "https://example.com/new"),
        (302, "Found", "https://example.com/new"),
        (303, "See Other", "/other"),
        (307, "Temporary Redirect", "https://example.com/moved"),
        (308, "Permanent Redirect", "https://example.com/perm"),
    ],
    ids=["301", "302", "303", "307", "308"],
)
def test_fetch_url_does_not_follow_redirects(
    monkeypatch: pytest.MonkeyPatch,
    workspace: Path,
    code: int,
    reason: str,
    location: str,
) -> None:
    """3xx 重定向不被跟随：抛 ToolError，文本含状态码与 Location，且只发一次请求。"""
    error = _make_http_error("https://example.com/old", code, reason, location=location)
    calls = install_fake_opener(monkeypatch, error=error)
    with pytest.raises(ToolError) as excinfo:
        fetch_url("https://example.com/old", make_ctx(workspace))
    message = str(excinfo.value)
    assert f"网页返回重定向（HTTP {code}）" in message
    assert "未自动跟随" in message
    assert f"Location={location}" in message
    assert "请求网页失败" not in message
    assert len(calls) == 1
    assert calls[0]["timeout"] == 10.0
    assert calls[0]["request"].full_url == "https://example.com/old"


@pytest.mark.parametrize(
    "location", [None, "", "   "], ids=["missing", "empty", "blank"]
)
def test_fetch_url_redirect_without_location(
    monkeypatch: pytest.MonkeyPatch, workspace: Path, location: str | None
) -> None:
    """3xx 缺少或只有空白 Location 时仍报重定向错误，Location 显示（未提供）。"""
    error = _make_http_error("https://example.com/old", 302, location=location)
    install_fake_opener(monkeypatch, error=error)
    with pytest.raises(ToolError) as excinfo:
        fetch_url("https://example.com/old", make_ctx(workspace))
    message = str(excinfo.value)
    assert "网页返回重定向（HTTP 302）" in message
    assert "未自动跟随" in message
    assert "Location=（未提供）" in message


async def test_fetch_url_redirect_maps_to_error_status_via_executor(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    """3xx 重定向经执行器返回 status=error，文本含状态码与 Location。"""
    error = _make_http_error(
        "https://example.com/old", 302, location="https://example.com/new"
    )
    install_fake_opener(monkeypatch, error=error)
    executor = make_executor(workspace)
    result = await run_tool(executor, "fetch_url", {"url": "https://example.com/old"})
    assert result.ok is False
    assert result.status == "error"
    assert "网页返回重定向（HTTP 302）" in result.text
    assert "Location=https://example.com/new" in result.text


def test_fetch_url_timeout_keeps_timeout_error_semantics(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    """验证 opener.open 抛 TimeoutError 或 URLError(TimeoutError) 时保留超时语义。"""
    install_fake_opener(monkeypatch, error=TimeoutError("timed out"))
    with pytest.raises(TimeoutError, match="超时"):
        fetch_url("https://example.com/", make_ctx(workspace))

    install_fake_opener(
        monkeypatch, error=urllib.error.URLError(TimeoutError("timed out"))
    )
    with pytest.raises(TimeoutError, match="超时"):
        fetch_url("https://example.com/", make_ctx(workspace))


async def test_fetch_url_timeout_maps_to_timeout_status_via_executor(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    """fetch_url 的超时经执行器映射为 timeout；timeout_overrides 传入底层 opener。"""
    install_fake_opener(monkeypatch, error=TimeoutError("timed out"))
    executor = make_executor(workspace, timeout_overrides={"fetch_url": 2.5})
    result = await run_tool(executor, "fetch_url", {"url": "https://example.com/"})
    assert result.ok is False
    assert result.status == "timeout"
    assert "超时" in result.text

    calls = install_fake_opener(monkeypatch, response=_FakeResponse(b"<p>ok</p>"))
    executor = make_executor(workspace, timeout_overrides={"fetch_url": 2.5})
    ok_result = await run_tool(executor, "fetch_url", {"url": "https://example.com/"})
    assert ok_result.ok is True
    assert ok_result.text == "ok"
    assert calls[0]["timeout"] == 2.5


async def test_fetch_url_large_page_is_truncated_by_executor(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    """抓取 512 KB 页面时 handler 返回大文本，执行器再按 8000 字符截断。"""
    install_fake_opener(
        monkeypatch, response=_FakeResponse(b"x" * (FETCH_MAX_BYTES + 50))
    )
    executor = make_executor(workspace)
    result = await run_tool(executor, "fetch_url", {"url": "https://example.com/big"})
    assert result.ok is True
    full_text = "x" * FETCH_MAX_BYTES + "\n" + _FETCH_TRUNCATE_MARKER
    omitted = len(full_text) - 7500
    assert result.text.startswith("x" * 6000)
    assert f"...[已截断 {omitted} 字符]..." in result.text
    assert result.text.endswith(_FETCH_TRUNCATE_MARKER)


# ---------------------------------------------------------------------------
# demo.db 固定数据约束
# ---------------------------------------------------------------------------


def _open_demo_readonly() -> sqlite3.Connection:
    """以只读 URI 打开演示库，供数据约束测试直接校验。"""
    uri = f"file:{DEMO_DB.resolve().as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def test_demo_db_schema_and_fixed_data() -> None:
    """demo.db 表结构、学生数、成绩数、课程分布与代表值固定。"""
    assert DEMO_DB.is_file(), "data/demo.db 应随项目提交"
    connection = _open_demo_readonly()
    try:
        students_info = connection.execute("PRAGMA table_info(students)").fetchall()
        scores_info = connection.execute("PRAGMA table_info(scores)").fetchall()
        assert [(row[1], row[2]) for row in students_info] == [
            ("id", "INTEGER"),
            ("name", "TEXT"),
            ("class_name", "TEXT"),
            ("major", "TEXT"),
        ]
        assert [(row[1], row[2]) for row in scores_info] == [
            ("id", "INTEGER"),
            ("student_id", "INTEGER"),
            ("course", "TEXT"),
            ("score", "REAL"),
        ]
        assert [row[1] for row in students_info if row[5]] == ["id"]
        assert [row[1] for row in scores_info if row[5]] == ["id"]

        assert connection.execute("SELECT COUNT(*) FROM students").fetchone() == (8,)
        assert connection.execute("SELECT COUNT(*) FROM scores").fetchone() == (22,)
        courses = dict(
            connection.execute(
                "SELECT course, COUNT(*) FROM scores GROUP BY course"
            ).fetchall()
        )
        assert courses == {"高等数学": 8, "大学英语": 8, "Python程序设计": 6}
        per_student = connection.execute(
            "SELECT student_id, COUNT(*) FROM scores GROUP BY student_id "
            "ORDER BY student_id"
        ).fetchall()
        assert len(per_student) == 8
        assert all(count >= 2 for _, count in per_student)
        assert sum(count for _, count in per_student) == 22
        assert [row[0] for row in per_student] == list(range(1, 9))

        students = connection.execute(
            "SELECT id, name, class_name, major FROM students ORDER BY id"
        ).fetchall()
        assert students == [
            (1, "张三", "计科2301", "计算机应用技术"),
            (2, "李四", "计科2301", "计算机应用技术"),
            (3, "王五", "计科2302", "计算机应用技术"),
            (4, "赵六", "计科2302", "计算机应用技术"),
            (5, "陈静", "软件2301", "软件技术"),
            (6, "刘洋", "软件2301", "软件技术"),
            (7, "周婷", "软件2302", "软件技术"),
            (8, "吴磊", "软件2302", "软件技术"),
        ]
        scores = connection.execute(
            "SELECT id, student_id, course, score FROM scores ORDER BY id"
        ).fetchall()
        assert len(scores) == 22
        assert scores[0] == (1, 1, "高等数学", 85.5)
        assert scores[2] == (3, 1, "Python程序设计", 88.0)
        assert scores[-1] == (22, 8, "大学英语", 74.5)
        assert all(0.0 <= row[3] <= 100.0 for row in scores)
        assert all(1 <= row[1] <= 8 for row in scores)
        assert {row[0] for row in scores} == set(range(1, 23))
    finally:
        connection.close()


# ---------------------------------------------------------------------------
# sql_query
# ---------------------------------------------------------------------------


def test_sql_query_returns_header_and_rows(workspace: Path) -> None:
    """sql_query 输出表头与数据行，列和值都用 `` | `` 连接。"""
    ctx = make_ctx(workspace)
    result = sql_query(
        "SELECT id, name, class_name, major FROM students WHERE id <= 2 ORDER BY id",
        ctx,
    )
    assert result == (
        "id | name | class_name | major\n"
        "1 | 张三 | 计科2301 | 计算机应用技术\n"
        "2 | 李四 | 计科2301 | 计算机应用技术"
    )


def test_sql_query_join_aggregate_and_null(workspace: Path) -> None:
    """join、聚合、表达式与 NULL 的输出符合约定（NULL 显示为 NULL）。"""
    ctx = make_ctx(workspace)
    joined = sql_query(
        "SELECT s.name, c.course, c.score FROM scores AS c "
        "JOIN students AS s ON s.id = c.student_id "
        "WHERE s.id = 1 ORDER BY c.id",
        ctx,
    )
    assert joined == (
        "name | course | score\n"
        "张三 | 高等数学 | 85.5\n"
        "张三 | 大学英语 | 90.0\n"
        "张三 | Python程序设计 | 88.0"
    )
    assert sql_query("SELECT COUNT(*) AS total FROM students", ctx) == "total\n8"
    assert sql_query("SELECT NULL AS empty_value, 1 + 1 AS two", ctx) == (
        "empty_value | two\nNULL | 2"
    )


def test_sql_query_empty_result_returns_header_only(workspace: Path) -> None:
    """没有匹配行时只返回表头行。"""
    ctx = make_ctx(workspace)
    assert sql_query("SELECT name FROM students WHERE id = 999", ctx) == "name"
    assert (
        sql_query("SELECT student_id, score FROM scores WHERE score > 100", ctx)
        == "student_id | score"
    )


def test_sql_query_accepts_lowercase_and_multiline(workspace: Path) -> None:
    """SELECT 大小写不敏感，语句可包含换行与首尾空白。"""
    ctx = make_ctx(workspace)
    assert sql_query("  select name from students where id = 1  ", ctx) == "name\n张三"
    assert (
        sql_query("SELECT id,\n       name\nFROM students\nWHERE id = 2", ctx)
        == "id | name\n2 | 李四"
    )


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM students",
        "UPDATE students SET name = 'x'",
        "INSERT INTO students (id, name, class_name, major) VALUES (99, 'x', 'y', 'z')",
        "DROP TABLE students",
        "PRAGMA table_info(students)",
        "ATTACH DATABASE ':memory:' AS m",
        "SELECT * FROM students;",
        "SELECT 1; DROP TABLE students",
    ],
)
def test_sql_query_rejects_writes_and_multi_statements(
    workspace: Path, sql: str
) -> None:
    """写语句、PRAGMA/ATTACH、分号与多语句都在连接数据库前被拒绝。"""
    with pytest.raises(ToolError) as excinfo:
        sql_query(sql, make_ctx(workspace))
    message = str(excinfo.value)
    assert "SELECT" in message or "分号" in message


def test_sql_query_never_modifies_demo_db(workspace: Path) -> None:
    """正常查询与写尝试前后，demo.db 的 SHA-256 不变（只读打开）。"""
    before = hashlib.sha256(DEMO_DB.read_bytes()).hexdigest()
    ctx = make_ctx(workspace)
    assert sql_query("SELECT COUNT(*) AS n FROM scores", ctx) == "n\n22"
    for bad in (
        "DELETE FROM students",
        "UPDATE students SET score = 0",
        "INSERT INTO scores (student_id, course, score) VALUES (1, 'x', 1)",
        "DROP TABLE scores",
        "PRAGMA writable_schema = ON",
        "SELECT 1; DELETE FROM students",
    ):
        with pytest.raises(ToolError):
            sql_query(bad, ctx)
    after = hashlib.sha256(DEMO_DB.read_bytes()).hexdigest()
    assert before == after


def test_sql_query_connects_with_readonly_uri(
    monkeypatch: pytest.MonkeyPatch, workspace: Path
) -> None:
    """sql_query 以 file:...?mode=ro 与 uri=True 打开 ctx.demo_db。"""
    recorded: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    real_connect = sqlite3.connect

    def spy_connect(*args: Any, **kwargs: Any) -> sqlite3.Connection:
        """记录连接参数后转交真正的 sqlite3.connect。"""
        recorded.append((args, kwargs))
        connection: sqlite3.Connection = real_connect(*args, **kwargs)
        return connection

    monkeypatch.setattr(sqlite3, "connect", spy_connect)
    result = sql_query("SELECT COUNT(*) AS n FROM students", make_ctx(workspace))
    assert result == "n\n8"
    assert len(recorded) == 1
    args, kwargs = recorded[0]
    uri = args[0]
    assert isinstance(uri, str)
    assert uri.startswith("file:")
    assert uri.endswith("?mode=ro")
    assert DEMO_DB.resolve().as_posix() in uri
    assert kwargs.get("uri") is True


def test_sql_query_missing_db_and_default_fallback(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """指定库不存在时报错且不创建；ctx.demo_db 为 None 时回退 cwd/data/demo.db。"""
    missing = tmp_path / "no-such-demo.db"
    with pytest.raises(ToolError, match="演示数据库不存在"):
        sql_query("SELECT 1", make_ctx(workspace, demo_db=missing))
    assert not missing.exists()

    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    fallback_ctx = ToolContext(workspace=workspace, mode="workspace", timeout=10.0)
    assert fallback_ctx.demo_db is None
    with pytest.raises(ToolError, match="演示数据库不存在"):
        sql_query("SELECT 1", fallback_ctx)

    monkeypatch.chdir(PROJECT_ROOT)
    assert sql_query("SELECT COUNT(*) AS n FROM students", fallback_ctx) == "n\n8"


def test_sql_query_sqlite_errors_become_tool_error(workspace: Path) -> None:
    """表不存在、语法错误等 sqlite3 错误转为 ToolError，文本说明原因。"""
    ctx = make_ctx(workspace)
    with pytest.raises(ToolError, match="SQL 查询失败") as excinfo:
        sql_query("SELECT * FROM no_such_table", ctx)
    assert "no such table" in str(excinfo.value)
    with pytest.raises(ToolError, match="SQL 查询失败"):
        sql_query("SELECT FROM WHERE", ctx)


def _make_big_db(path: Path) -> Path:
    """创建临时数据库：numbers 150 行、hundred 100 行。"""
    connection = sqlite3.connect(path)
    try:
        connection.execute("CREATE TABLE numbers (n INTEGER)")
        connection.execute("CREATE TABLE hundred (n INTEGER)")
        connection.executemany(
            "INSERT INTO numbers (n) VALUES (?)", [(i,) for i in range(1, 151)]
        )
        connection.executemany(
            "INSERT INTO hundred (n) VALUES (?)", [(i,) for i in range(1, 101)]
        )
        connection.commit()
    finally:
        connection.close()
    return path


def test_sql_query_limits_rows_to_100(workspace: Path, tmp_path: Path) -> None:
    """超过 100 行只显示前 100 行并追加提示；恰好 100 行不加提示。"""
    assert SQL_MAX_ROWS == 100
    big_db = _make_big_db(tmp_path / "big.db")
    ctx = make_ctx(workspace, demo_db=big_db)

    result = sql_query("SELECT n FROM numbers ORDER BY n", ctx)
    lines = result.splitlines()
    assert lines[0] == "n"
    assert lines[1] == "1"
    assert lines[100] == "100"
    assert lines[-1] == _SQL_ROW_NOTE
    assert len(lines) == 102
    assert "101" not in lines

    exactly = sql_query("SELECT n FROM hundred ORDER BY n", ctx)
    exact_lines = exactly.splitlines()
    assert len(exact_lines) == 101
    assert exact_lines[-1] == "100"
    assert _SQL_ROW_NOTE not in exactly

    filtered = sql_query("SELECT n FROM numbers WHERE n <= 100 ORDER BY n", ctx)
    assert len(filtered.splitlines()) == 101
    assert _SQL_ROW_NOTE not in filtered


# ---------------------------------------------------------------------------
# shell（真实执行白名单内的本地命令；其余用 mock subprocess.run）
# ---------------------------------------------------------------------------


class _FakeCompleted:
    """模拟 subprocess.CompletedProcess 的最小属性集合。"""

    def __init__(
        self, returncode: int, stdout: bytes = b"", stderr: bytes = b""
    ) -> None:
        """保存退出码与原始字节输出。"""
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def patch_run(
    monkeypatch: pytest.MonkeyPatch, completed: _FakeCompleted
) -> list[dict[str, Any]]:
    """替换 subprocess.run，记录调用参数并返回预设结果。"""
    calls: list[dict[str, Any]] = []

    def fake_run(command: str, **kwargs: Any) -> _FakeCompleted:
        """记录调用参数并返回预设结果。"""
        calls.append({"command": command, **kwargs})
        return completed

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_shell_runs_echo(workspace: Path) -> None:
    """真实执行白名单命令 echo，返回去掉首尾空白后的输出。"""
    assert shell("echo hello", make_ctx(workspace)) == "hello"
    assert shell("  echo hello world  ", make_ctx(workspace)) == "hello world"


def test_shell_cwd_is_workspace(workspace: Path) -> None:
    """真实执行 python -c 打印 cwd，确认 cwd 固定为工作区。"""
    result = shell(
        "python -c \"print(__import__('os').getcwd())\"", make_ctx(workspace)
    )
    assert Path(result).resolve() == workspace.resolve()


def test_shell_nonzero_exit_raises_tool_error(workspace: Path) -> None:
    """退出码非 0 视为 ToolError，文本包含退出码与合并输出（stderr 也合并）。"""
    ctx = make_ctx(workspace)
    with pytest.raises(ToolError) as excinfo:
        shell("python -c \"raise SystemExit('bad')\"", ctx)
    message = str(excinfo.value)
    assert "退出码 1" in message
    assert "bad" in message

    with pytest.raises(ToolError) as code_excinfo:
        shell('python -c "raise SystemExit(3)"', ctx)
    code_message = str(code_excinfo.value)
    assert "退出码 3" in code_message
    assert "（无输出）" in code_message


def test_shell_real_timeout_raises_tool_timeout(workspace: Path) -> None:
    """真实命令超时：subprocess.TimeoutExpired 转为 ToolTimeout。"""
    ctx = make_ctx(workspace, timeout=0.1)
    with pytest.raises(ToolTimeout) as excinfo:
        shell("python -c \"__import__('time').sleep(0.5)\"", ctx)
    message = str(excinfo.value)
    assert "超时" in message
    assert "0.1" in message


def test_shell_validates_before_running(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """白名单、元字符、空命令、只读与工作区缺失都在启动子进程前被拒。"""
    calls: list[Any] = []

    def spy_run(*args: Any, **kwargs: Any) -> Any:
        """记录调用并直接失败，确认校验失败时不会启动子进程。"""
        calls.append((args, kwargs))
        raise AssertionError("校验失败时不应调用 subprocess.run")

    monkeypatch.setattr(subprocess, "run", spy_run)
    ctx = make_ctx(workspace)

    with pytest.raises(ToolError, match="白名单"):
        shell("rm -rf build", ctx)
    with pytest.raises(ToolError, match="元字符"):
        shell("echo hi; echo bye", ctx)
    with pytest.raises(ToolError, match="不能为空"):
        shell("   ", ctx)
    with pytest.raises(ToolError, match="read-only"):
        shell("echo hi", make_ctx(workspace, mode="read-only"))
    with pytest.raises(ToolError, match="工作区目录不存在"):
        shell("echo hi", make_ctx(workspace / "missing"))
    assert calls == []


def test_shell_passes_expected_subprocess_arguments(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """验证 shell 以 shell=True、cwd=工作区、capture_output、timeout 调用。"""
    calls = patch_run(monkeypatch, _FakeCompleted(0, stdout=b"ok\n"))
    ctx = make_ctx(workspace, timeout=4.5)
    assert shell("echo ok", ctx) == "ok"
    assert len(calls) == 1
    call = calls[0]
    assert call["command"] == "echo ok"
    assert call["shell"] is True
    assert call["cwd"] == workspace
    assert call["capture_output"] is True
    assert call["timeout"] == 4.5
    assert call["check"] is False

    full_ctx = make_ctx(workspace, mode="full", timeout=3.0)
    full_calls = patch_run(monkeypatch, _FakeCompleted(0, stdout=b"done\n"))
    assert shell("rm -rf nothing && echo done", full_ctx) == "done"
    assert full_calls[0]["cwd"] == workspace
    assert full_calls[0]["timeout"] == 3.0


def test_shell_merges_stdout_and_stderr(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """stdout/stderr 合并规则、成功空输出占位与非零退出码报错。"""
    patch_run(monkeypatch, _FakeCompleted(0, stdout=b"out\n", stderr=b"warn\n"))
    assert shell("echo out", make_ctx(workspace)) == "out\nwarn"

    patch_run(monkeypatch, _FakeCompleted(0, stdout=b"", stderr=b"only-err\n"))
    assert shell("echo out", make_ctx(workspace)) == "only-err"

    patch_run(monkeypatch, _FakeCompleted(0))
    assert shell("echo out", make_ctx(workspace)) == "（无输出）"

    patch_run(monkeypatch, _FakeCompleted(1, stdout=b"out\n", stderr=b"bad\n"))
    with pytest.raises(ToolError) as excinfo:
        shell("echo out", make_ctx(workspace))
    message = str(excinfo.value)
    assert "退出码 1" in message
    assert "out" in message
    assert "bad" in message

    patch_run(monkeypatch, _FakeCompleted(2))
    with pytest.raises(ToolError) as empty_excinfo:
        shell("echo out", make_ctx(workspace))
    assert "退出码 2" in str(empty_excinfo.value)
    assert "（无输出）" in str(empty_excinfo.value)


def test_shell_decodes_local_encoding_and_replaces_invalid_bytes(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """输出按系统本地编码解码；非法字节用替换字符代替而不抛异常。"""
    encoding = locale.getpreferredencoding(False) or "utf-8"
    text = "执行成功"
    patch_run(monkeypatch, _FakeCompleted(0, stdout=text.encode(encoding) + b"\n"))
    assert shell("echo x", make_ctx(workspace)) == text

    patch_run(monkeypatch, _FakeCompleted(0, stdout=b"prefix-\xff\xfe-suffix\n"))
    decoded = shell("echo x", make_ctx(workspace))
    assert decoded.startswith("prefix-")
    assert decoded.endswith("-suffix")
    assert "\ufffd" in decoded


def test_shell_timeout_maps_to_tool_timeout(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """subprocess.run 抛 TimeoutExpired 时转为 ToolTimeout，文本含有效超时值。"""
    calls: list[dict[str, Any]] = []

    def fake_run(command: str, **kwargs: Any) -> Any:
        """记录参数后抛出 TimeoutExpired，模拟命令超时。"""
        calls.append({"command": command, **kwargs})
        raise subprocess.TimeoutExpired(cmd=command, timeout=kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    ctx = make_ctx(workspace, timeout=0.25)
    with pytest.raises(ToolTimeout) as excinfo:
        shell("echo slow", ctx)
    message = str(excinfo.value)
    assert "超时" in message
    assert "0.25" in message
    assert calls[0]["timeout"] == 0.25


def test_shell_full_mode_allows_metacharacters_and_non_whitelisted(
    workspace: Path,
) -> None:
    """验证 full 模式允许元字符与非白名单命令（真实执行），cwd 仍是工作区。"""
    full_ctx = make_ctx(workspace, mode="full")
    output = shell("echo hi && echo bye", full_ctx)
    assert "hi" in output
    assert "bye" in output

    if os.name == "nt":
        non_whitelisted = "vol"
        cwd_command = "cd"
    else:
        non_whitelisted = "sh -c 'echo full-ok'"
        cwd_command = "pwd"
    result = shell(non_whitelisted, full_ctx)
    assert result != "（无输出）"
    if os.name != "nt":
        assert "full-ok" in result
    cwd_output = shell(cwd_command, full_ctx)
    assert Path(cwd_output).resolve() == workspace.resolve()


async def test_shell_via_executor_requires_confirmation(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """经执行器调用 shell：需确认、只读拒绝；拒绝时不启动子进程。"""
    calls: list[dict[str, Any]] = []

    def fake_run(command: str, **kwargs: Any) -> _FakeCompleted:
        """记录参数并返回输出，避免真实执行。"""
        calls.append({"command": command, **kwargs})
        return _FakeCompleted(0, stdout=b"done\n")

    monkeypatch.setattr(subprocess, "run", fake_run)

    seen: list[tuple[ToolSpec, dict[str, Any]]] = []

    def reject(spec: ToolSpec, args: dict[str, Any]) -> bool:
        """记录确认入参并拒绝。"""
        seen.append((spec, args))
        return False

    denied = await run_tool(
        make_executor(workspace, confirm=reject), "shell", {"command": "echo hi"}
    )
    assert denied.ok is False
    assert denied.status == "denied"
    assert "用户拒绝" in denied.text
    assert calls == []
    assert len(seen) == 1
    assert seen[0][0].name == "shell"
    assert seen[0][1] == {"command": "echo hi"}

    readonly = await run_tool(
        make_executor(workspace, confirm=allow_all),
        "shell",
        {"command": "echo hi"},
        mode="read-only",
    )
    assert readonly.ok is False
    assert readonly.status == "denied"
    assert "read-only" in readonly.text
    assert calls == []

    allowed = await run_tool(
        make_executor(workspace, confirm=allow_all), "shell", {"command": "echo hi"}
    )
    assert allowed.ok is True
    assert allowed.status == "ok"
    assert allowed.text == "done"
    assert len(calls) == 1
    assert calls[0]["command"] == "echo hi"
    assert calls[0]["cwd"] == workspace


async def test_shell_timeout_override_reaches_subprocess_and_executor(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """timeout_overrides['shell'] 同时作为 ctx.timeout 与执行器 wait_for 超时。"""
    calls: list[dict[str, Any]] = []

    def fake_run(command: str, **kwargs: Any) -> Any:
        """记录参数后按有效超时抛 TimeoutExpired，验证覆盖值已传入底层。"""
        calls.append({"command": command, **kwargs})
        raise subprocess.TimeoutExpired(cmd=command, timeout=kwargs["timeout"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    executor = make_executor(
        workspace, confirm=allow_all, timeout_overrides={"shell": 0.4}
    )
    result = await run_tool(executor, "shell", {"command": "echo slow"})
    assert result.ok is False
    assert result.status == "timeout"
    assert "超时" in result.text
    assert "0.4" in result.text
    assert calls[0]["timeout"] == 0.4
    assert calls[0]["cwd"] == workspace


async def test_large_file_read_is_truncated_by_executor(workspace: Path) -> None:
    """读取 9000 字符文件时执行器按 8000 上限截断（前 6000 + 标记 + 后 1500）。"""
    content = "".join(chr(ord("a") + i % 26) for i in range(9000))
    file_write("big.txt", content, make_ctx(workspace))
    executor = make_executor(workspace)
    result = await run_tool(executor, "file_read", {"path": "big.txt"})
    assert result.ok is True
    assert result.status == "ok"
    assert result.text == (f"{content[:6000]}...[已截断 1500 字符]...{content[-1500:]}")


async def test_read_tools_do_not_trigger_confirmation(workspace: Path) -> None:
    """file_read 与 sql_query 是读工具，经执行器调用不触发确认回调。"""
    (workspace / "a.txt").write_text("hello", encoding="utf-8")
    executor = make_executor(workspace, confirm=forbidden_confirm)

    read_result = await run_tool(executor, "file_read", {"path": "a.txt"})
    assert read_result.ok is True
    assert read_result.text == "hello"

    sql_result = await run_tool(
        executor, "sql_query", {"sql": "SELECT COUNT(*) AS n FROM students"}
    )
    assert sql_result.ok is True
    assert sql_result.text == "n\n8"
