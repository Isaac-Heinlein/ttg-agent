"""fetch_url 工具：抓取 http/https 网页并提取去标签后的正文。

只发一次 GET，带 User-Agent，超时取 ``ctx.timeout``；**不自动跟随重定向**：
opener 使用自定义 ``HTTPRedirectHandler`` 让 3xx 直接以 ``HTTPError`` 抛出，再转成
带状态码与 ``Location`` 的 ToolError。响应最多读取 512 KB，超出部分保留前 512 KB
并追加截断标记。HTML 用标准库 ``html.parser`` 解析：丢弃 ``script``/``style``
内容与所有标签，块级元素之间换行，实体自动反转义；不执行 JavaScript。
"""

from __future__ import annotations

import http.client
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from typing import Any

from agent.executor import ToolContext, ToolError, ToolTimeout
from agent.registry import tool

__all__ = ["FETCH_MAX_BYTES", "USER_AGENT", "fetch_url"]

FETCH_MAX_BYTES = 512 * 1024
USER_AGENT = "agent-platform/0.1"

_TRUNCATE_MARKER = "...[网页内容超过 512 KB，已截断]..."
_EMPTY_TEXT = "（页面无正文）"

_BLOCK_TAGS: frozenset[str] = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "br",
        "dd",
        "div",
        "dl",
        "dt",
        "fieldset",
        "figcaption",
        "figure",
        "footer",
        "form",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "pre",
        "section",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "title",
        "tr",
        "ul",
    }
)
_SKIP_TAGS: frozenset[str] = frozenset({"script", "style"})


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """禁止自动跟随重定向的处理器：3xx 不再跳转，而是以 HTTPError 抛给调用方。"""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        """始终返回 None；urllib 收到 3xx 后不再发起第二次请求，改抛 HTTPError。"""
        return None


def _build_opener() -> urllib.request.OpenerDirector:
    """构造禁用自动重定向的 opener；每次调用新建，避免跨线程共享状态。"""
    return urllib.request.build_opener(_NoRedirectHandler())


def _redirect_message(error: urllib.error.HTTPError) -> str:
    """构造“不跟随重定向”的中文错误文本：含状态码与 Location（缺失时注明）。"""
    location: str | None = None
    headers = error.headers
    if headers is not None:
        raw_location = headers.get("Location")
        if isinstance(raw_location, str) and raw_location.strip():
            location = raw_location.strip()
    shown_location = location if location is not None else "（未提供）"
    return f"网页返回重定向（HTTP {error.code}），未自动跟随：Location={shown_location}"


class _TextExtractor(HTMLParser):
    """把 HTML 转成纯文本：跳过 script/style 内容与标签，块级元素之间换行。"""

    def __init__(self) -> None:
        """启用实体反转义并初始化文本片段与跳过深度。"""
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """进入 script/style 时开始跳过；进入块级标签时插入换行。"""
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        """离开 script/style 时结束跳过；离开块级标签时插入换行。"""
        if tag in _SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        """收集可见文本；处于 script/style 内部时丢弃。"""
        if self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        """返回规范化的正文：不换行空格转普通空格、逐行去空白、丢弃空行。"""
        raw = "".join(self._parts).replace("\xa0", " ")
        lines = [line.strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def _html_to_text(html_text: str) -> str:
    """把 HTML 文本转换为纯文本正文；没有可见文本时返回空字符串。"""
    parser = _TextExtractor()
    parser.feed(html_text)
    parser.close()
    return parser.text()


def _validate_url(url: str) -> str:
    """校验链接为非空 http/https 地址，返回去掉首尾空白后的链接。"""
    target = url.strip()
    if not target:
        raise ToolError("URL 不能为空")
    parsed = urllib.parse.urlparse(target)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ToolError(f"只允许 http/https 链接：{url}")
    if not parsed.netloc:
        raise ToolError(f"链接格式无效：{url}")
    return target


@tool(
    name="fetch_url",
    description=(
        "抓取一个 http/https 网页并返回去掉标签后的正文文本（只发一次 GET，"
        "不自动跟随重定向，3xx 会直接报错）。"
        "需要读取某个公开网页上的文字信息时使用；"
        "访问非 http/https 链接、需要登录或依赖 JavaScript 动态渲染的页面、"
        "下载大文件或二进制内容时不要使用。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "要抓取的网页地址，必须以 http:// 或 https:// 开头。",
            }
        },
        "required": ["url"],
    },
    timeout=10.0,
    permission="read",
)
def fetch_url(url: str, ctx: ToolContext) -> str:
    """抓取一个 http/https 网页并返回正文纯文本。

    只发一次 GET 且不自动跟随重定向：3xx 抛 ToolError（含状态码与 Location）；
    其他网络或 HTTP 错误抛 ToolError；超时保留 TimeoutError/ToolTimeout 语义，
    由执行器映射为 ``status=timeout``；响应超过 512 KB 时保留前 512 KB 并加标记。
    """
    target = _validate_url(url)
    request = urllib.request.Request(
        target, headers={"User-Agent": USER_AGENT}, method="GET"
    )
    opener = _build_opener()
    try:
        with opener.open(request, timeout=ctx.timeout) as response:
            raw = response.read(FETCH_MAX_BYTES + 1)
            headers = getattr(response, "headers", None)
    except ToolTimeout:
        raise
    except TimeoutError as exc:
        detail = str(exc).strip()
        message = f"请求网页超时：{target}"
        if detail:
            message = f"{message}（{detail}）"
        raise TimeoutError(message) from None
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            raise ToolError(_redirect_message(exc)) from None
        raise ToolError(f"请求网页失败：HTTP {exc.code}（{exc.reason}）") from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise TimeoutError(f"请求网页超时：{target}") from None
        raise ToolError(f"请求网页失败：{target}（{exc.reason}）") from None
    except (OSError, http.client.HTTPException) as exc:
        raise ToolError(f"请求网页失败：{type(exc).__name__}: {exc}") from None
    except ValueError as exc:
        raise ToolError(f"链接格式无效：{target}（{exc}）") from None

    charset: str | None = None
    get_charset = getattr(headers, "get_content_charset", None)
    if callable(get_charset):
        charset = get_charset()
    encoding = charset or "utf-8"

    truncated = len(raw) > FETCH_MAX_BYTES
    body = raw[:FETCH_MAX_BYTES]
    try:
        html_text = body.decode(encoding, errors="replace")
    except LookupError:
        html_text = body.decode("utf-8", errors="replace")

    text = _html_to_text(html_text)
    if truncated:
        text = f"{text}\n{_TRUNCATE_MARKER}" if text else _TRUNCATE_MARKER
    return text or _EMPTY_TEXT
