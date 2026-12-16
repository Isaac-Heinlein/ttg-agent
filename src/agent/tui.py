"""rich 终端界面（P2b/P3）：行模式与全屏客户端模式共用的对话渲染与命令。

两种模式由构造参数 ``screen`` 选择：``screen=None`` 时仅当 ``console.is_terminal``、
``sys.stdin.isatty()`` 且未注入 ``read_line`` 才进入全屏客户端；否则保持逐行输入
的行模式（管道、重定向与注入 ``read_line`` 的测试仍走原路径）。全屏模式用
``rich.live.Live(..., screen=True)`` 全程托管布局：标题 1 行、可滚动对话区
（ratio=1）、3 行直角输入框与 2 行状态栏，按键由 :mod:`agent.keys` 读取，退出或
异常时恢复终端。两种模式共用事件语义：状态栏轮次取自 ``turn``，``thinking``
（``phase=end``）的用量显示为“本轮 token”，``done.usage`` 累加到本次会话的
“累计 token”；写工具执行前通过 :meth:`TUI.ask_confirm` 确认，默认拒绝；运行中
Ctrl+C 调用 ``Agent.cancel()`` 由内核产出 ``done(cancelled)``，空闲退出、确认
拒绝；``/compact`` 调用 ``Agent.compact`` 压缩较早历史。

视觉层采用 AALTO 双色 DNA（field 紫底 / ink 粉墨，反转=归属/激活，虚线=错误），
品牌为 TTG Agent；只换观感与品牌字符串，交互逻辑与 plain 文本输出保持不变。
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import signal
import sys
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from types import FrameType
from typing import Any, ClassVar, Literal, cast

from pygments.style import Style as PygmentsStyle  # type: ignore[import-untyped]
from pygments.token import (  # type: ignore[import-untyped]
    Comment,
    Generic,
    Keyword,
    Name,
    String,
    Token,
)
from rich import box
from rich.cells import cell_len
from rich.console import Console, ConsoleOptions, Group, RenderableType, RenderResult
from rich.layout import Layout
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.segment import Segment, SegmentLines
from rich.style import Style
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from agent.config import Config
from agent.events import Event
from agent.keys import (
    KEY_BACKSPACE,
    KEY_CTRL_C,
    KEY_CTRL_D,
    KEY_CTRL_U,
    KEY_DELETE,
    KEY_DOWN,
    KEY_END,
    KEY_ENTER,
    KEY_ESC,
    KEY_HOME,
    KEY_LEFT,
    KEY_PAGE_DOWN,
    KEY_PAGE_UP,
    KEY_RIGHT,
    KEY_UP,
    KEY_WHEEL_DOWN,
    KEY_WHEEL_UP,
    SPECIAL_KEYS,
    read_key,
    windows_input_mode,
)
from agent.loop import Agent
from agent.model import ModelError
from agent.registry import ToolSpec
from agent.storage import SQLiteStore

__all__ = [
    "ARG_SUMMARY_LIMIT",
    "BANNER",
    "BANNER_MIN_WIDTH",
    "CONFIRM_PROMPT",
    "FAILURE_SYMBOL",
    "FIELD",
    "FIELD_DEEP",
    "INK",
    "INK_08",
    "INK_14",
    "INK_25",
    "INK_40",
    "INK_55",
    "INK_70",
    "INPUT_PROMPT",
    "INV_55",
    "INV_70",
    "LIVE_REFRESH_PER_SECOND",
    "SUCCESS_SYMBOL",
    "TOOL_RESULT_LINES",
    "TTG_THEME",
    "TUI",
    "VERSION_LINE",
    "WHEEL_SCROLL_LINES",
    "banner_lines",
    "build_tool_block",
    "build_tools_table",
    "build_welcome_lines",
    "format_arguments_summary",
    "format_confirm_message",
    "format_error_message",
    "format_screen_status_lines",
    "format_screen_title",
    "format_status_bar",
    "render_input_line",
    "usage_total_tokens",
]

# AALTO 双色 DNA 令牌（规格 §1）：终端无 alpha 透明，Web 的 ink 透明档已按
# round(a*ink + (1-a)*field) 预混到 field 底成不透明 hex；全屏只有 field/ink 两个
# 色相（FIELD_DEEP 是 field 深一档，除外），状态语义用反转/虚线/微标签表达。
FIELD = "#593EFF"  # 电紫 · 全屏底色
FIELD_DEEP = "#4A31E8"  # 深一档紫 · 代码块底（不是第三色相）
INK = "#FFCDD8"  # blush 粉 · 主墨
INK_70 = "#CDA2E4"  # 次级功能文字（提示/版本/状态副行）
INK_55 = "#B48DEA"  # 弱功能文字（思考过程、就绪态）
INK_40 = "#9B77EF"  # 装饰/禁用态
INK_25 = "#8262F5"  # 发丝线/边框/树形符号
INK_14 = "#7052FA"  # 极弱分隔
INK_08 = "#6649FC"  # 极弱底
INV_70 = "#8B69F3"  # 反转块（ink 底）内次级文字
INV_55 = "#A47EED"  # 反转块（ink 底）内弱文字

# 反转 = 归属/激活：用户拥有的块（用户消息、确认、标题栏、工具盖章、表头）ink 底
# field 字；智能体回复 field 底 ink 字。BASE 是全屏底 coat，垫在一切样式之下。
BASE = Style(color=INK, bgcolor=FIELD)
INVERTED = Style(bgcolor=INK, color=FIELD, bold=True)
INK_STYLE = Style(color=INK)
INK_BOLD = Style(color=INK, bold=True)
INK_70_STYLE = Style(color=INK_70)
INK_55_STYLE = Style(color=INK_55)
INK_40_STYLE = Style(color=INK_40)
INK_25_STYLE = Style(color=INK_25)

# Markdown 统一主题：把 rich 默认 markdown.* 的彩色全部映射到 ink 系预混色。
TTG_THEME = Theme(
    {
        "markdown.h1": INK_BOLD,
        "markdown.h2": INK_BOLD,
        "markdown.h3": INK_BOLD,
        "markdown.h4": INK_BOLD,
        "markdown.h5": INK_BOLD,
        "markdown.h6": INK_BOLD,
        "markdown.h7": Style(color=INK, italic=True),
        "markdown.h1.border": INK_25_STYLE,
        "markdown.paragraph": INK_STYLE,
        "markdown.text": INK_STYLE,
        "markdown.strong": INK_BOLD,
        "markdown.em": Style(color=INK, italic=True),
        "markdown.emph": Style(color=INK, italic=True),
        "markdown.s": Style(color=INK_70, strike=True),
        "markdown.link": Style(color=INK, underline=True),
        "markdown.link_url": INK_70_STYLE,
        "markdown.block_quote": INK_70_STYLE,
        "markdown.list": INK_STYLE,
        "markdown.item": INK_STYLE,
        "markdown.item.bullet": INK_STYLE,
        "markdown.item.number": INK_70_STYLE,
        "markdown.hr": INK_25_STYLE,
        "markdown.code": Style(bgcolor=FIELD_DEEP, color=INK),
        "markdown.code_block": Style(bgcolor=FIELD_DEEP, color=INK),
        "markdown.table.border": INK_25_STYLE,
        "markdown.table.header": INVERTED,
        "markdown.kbd": INK_BOLD,
    }
)


class _TTGCodeTheme(PygmentsStyle):  # type: ignore[misc]
    """单色代码主题：ink 字落 FIELD_DEEP 底，子 token 只加字重/斜体，不给彩色。

    pygments 无 py.typed 标记且项目不新增声明依赖，基类按 Any 处理（import-untyped
    与 misc 两处忽略）。Token 基色必须给 INK：rich 的 PygmentsSyntaxTheme 对无颜色
    token 强制 #000000 黑字（实测），只给 bold/italic 会落成黑字而非单色 ink。
    """

    background_color = FIELD_DEEP
    styles: ClassVar[dict[Any, str]] = {
        Token: INK,
        Comment: "italic",
        Comment.Preproc: "bold",
        Keyword: "bold",
        Keyword.Type: "italic",
        Name.Builtin: "bold",
        Name.Function: "bold",
        Name.Class: "bold",
        Name.Decorator: "bold",
        String: "italic",
        Generic.Heading: "bold",
        Generic.Subheading: "bold",
        Generic.Emph: "italic",
        Generic.Strong: "bold",
    }


# 错误母题：虚线框（承接 Web error-card dashed），直角纪律的虚线变体。
# rich 15 的 Box 接收 8 行×4 列字符串（规格 §5.6 的 8 参数写法已按实测纠正）。
_DASHED_BOX = box.Box("┌┄┬┐\n┆ ┆┆\n┆┄┼┆\n┆ ┆┆\n┆┄┼┆\n┆┄┼┆\n┆ ┆┆\n└┄┴┘\n")

# 启动字符画（TTG 3 字母块画，规格 §4），每行显示宽度均不超过 60 列。
_BANNER_ART: tuple[str, ...] = (
    "████████╗████████╗ ██████╗ ",
    "╚══██╔══╝╚══██╔══╝██╔════╝ ",
    "   ██║      ██║   ██║  ███╗",
    "   ██║      ██║   ██║   ██║",
    "   ██║      ██║   ╚██████╔╝",
    "   ╚═╝      ╚═╝    ╚═════╝ ",
)

BANNER: str = "\n".join(_BANNER_ART)
BANNER_MIN_WIDTH = 40
VERSION_LINE: str = "TTG AGENT 0.1.0 · 输入 /exit 或 /quit 退出 · /tools 查看工具"
INPUT_PROMPT = "› "
CONFIRM_PROMPT = "允许执行? [y/N] "
LIVE_REFRESH_PER_SECOND = 8.0
ARG_SUMMARY_LIMIT = 80
TOOL_RESULT_LINES = 4
WHEEL_SCROLL_LINES = 3
TOOL_INDENT = "  "
RESULT_INDENT = "    "
SUCCESS_SYMBOL = "⏺"
FAILURE_SYMBOL = "✗"

CLEAR_HINT = (
    "已清除当前会话：下一条消息将新建会话（新会话不带旧历史；数据库中的历史仍保留）。"
)
WELCOME_COMMANDS_HINT = (
    "命令：/tools 工具 · /thinking 思考 · /compact 压缩 · /clear 清屏 · /exit /quit"
)
WELCOME_KEYS_HINT = (
    "快捷键：Enter 发送 · Up/Down 历史 · PgUp/PgDn 滚动 · Ctrl+U 清空 · Ctrl+C 退出"
)
SCREEN_BUSY_INPUT_HINT = "任务运行中…（Ctrl+C 可中断）"
SCREEN_COMPACT_INPUT_HINT = "正在压缩上下文…（请稍候）"
SCREEN_TITLE = "TTG AGENT 0.1.0"
_SCREEN_SCROLL_HINT = " │ PgUp/PgDn 滚动 · Enter 发送 · Ctrl+C 退出"
_SCREEN_SCROLL_HINT_SHORT = " │ PgUp/PgDn 滚动 · Ctrl+C 退出"

_Phase = Literal["idle", "confirm", "running"]
_ScreenState = Literal[
    "idle",
    "thinking",
    "responding",
    "calling_tool",
    "confirming",
    "compacting",
]

_SCREEN_STATUS_LABELS: dict[str, str] = {
    "idle": "● 就绪",
    "thinking": "◐ 思考中…",
    "responding": "◐ 生成回答…",
    "calling_tool": "◐ 调用工具 {name}…",
    "confirming": "◒ 等待确认…",
    "compacting": "◒ 压缩上下文…",
}


@dataclass
class _TurnState:
    """一次任务运行中的流式渲染状态（内部使用，不属于公开接口）。"""

    live: Live | None = None
    reasoning: str = ""
    answer: str = ""
    reasoning_printed: bool = False
    answer_printed: bool = False
    pending_calls: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(eq=False)
class _ScreenBlock:
    """全屏对话区的一个块；欢迎块按当前终端宽度动态生成，其余块缓存预渲染行。"""

    renderable: RenderableType | None = None
    kind: str = "block"
    cache: list[list[Segment]] | None = None
    cache_width: int = 0


class _FieldScreen:
    """全屏底 coat：把整屏（含空白/padding）垫上 FIELD 紫底 ink 字，无默认底缝隙。"""

    def __init__(self, layout: Layout) -> None:
        """保存待包装的全屏布局。"""
        self._layout = layout

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        """渲染布局并把 BASE 垫在已有样式之下（control 段透传）。"""
        yield from Segment.apply_style(console.render(self._layout, options), BASE)


class _InvertedLines:
    """整行反转包装：render_lines(style=反转, pad=True) 铺满整行宽（含 padding）。"""

    def __init__(self, renderable: RenderableType) -> None:
        """保存待整行反转的渲染对象。"""
        self._renderable = renderable

    def __rich_console__(
        self, console: Console, options: ConsoleOptions
    ) -> RenderResult:
        """按当前宽度整行反转渲染（标题栏用）。"""
        yield SegmentLines(
            console.render_lines(self._renderable, options, style=INVERTED, pad=True)
        )


def _stdin_is_tty() -> bool:
    """判断标准输入是否连接到交互终端；无 stdin 或异常时按非 TTY 处理。"""
    try:
        return bool(sys.stdin is not None and sys.stdin.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def banner_lines(width: int) -> list[str]:
    """返回启动字符画行；终端宽度不足 40 列时降级为单行 ``TTG AGENT`` 文字。"""
    if width < BANNER_MIN_WIDTH:
        return ["TTG AGENT"]
    return BANNER.splitlines()


def format_status_bar(
    *,
    model: str,
    mode: str,
    thinking: str,
    turn: int,
    tokens: int,
    turn_tokens: int | None = None,
) -> str:
    """格式化状态栏：模型、权限模式、思考档位、轮次、本轮 token 与累计 token。

    ``turn_tokens`` 为 None 时不显示“本轮 token”（启动与任务结束后的空闲态）；
    ``tokens`` 是本次会话累计 token，由界面把每次 ``done.usage`` 的
    ``total_tokens`` 累加得到，不自行推算或分项统计 token。
    """
    fields = [
        f"模型 {model}",
        f"权限 {mode}",
        f"思考 {thinking}",
        f"轮次 {turn}",
    ]
    if turn_tokens is not None:
        fields.append(f"本轮 token {turn_tokens}")
    fields.append(f"累计 token {tokens}")
    return " │ ".join(fields)


def usage_total_tokens(usage: Any) -> int | None:
    """从事件 ``usage`` 字典读取 ``total_tokens``；缺失或类型非法时返回 None。"""
    if not isinstance(usage, dict):
        return None
    value = usage.get("total_tokens")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def format_arguments_summary(arguments: Any, limit: int = ARG_SUMMARY_LIMIT) -> str:
    """把工具参数格式化为单行 JSON 摘要；超过 ``limit`` 个字符时截断并加省略号。

    事件里的 ``arguments`` 通常是解析后的对象（dict/list），解析失败时是原始
    字符串；两种都压成单行。超过限制时保留前 ``limit`` 个字符再追加 ``…``。
    """
    if isinstance(arguments, str):
        text = arguments
    elif isinstance(arguments, (dict, list)):
        text = json.dumps(arguments, ensure_ascii=False)
    elif arguments is None:
        text = "{}"
    else:
        text = json.dumps(arguments, ensure_ascii=False, default=str)
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    if len(text) > limit:
        return f"{text[:limit]}…"
    return text


def format_confirm_message(spec: ToolSpec, args: dict[str, Any]) -> str:
    """格式化写前确认消息：工具名与完整参数 JSON（保留中文、不截断）。"""
    payload = json.dumps(args, ensure_ascii=False)
    return f"[确认] 工具 {spec.name} 请求执行：{payload}"


def format_error_message(code: str, message: str) -> str:
    """格式化错误事件文本：同时保留错误码与可读原因。"""
    return f"错误（{code}）：{message}"


def build_tools_table(specs: list[ToolSpec]) -> Table:
    """构造 ``/tools`` 使用的工具表：名称、描述、权限与超时（直角框、表头反转）。"""
    table = Table(
        title="可用工具",
        title_style=INK_BOLD,
        box=box.SQUARE,
        border_style=INK_25_STYLE,
        header_style=INVERTED,
        show_lines=False,
    )
    table.add_column("名称", style=INK_BOLD, no_wrap=True)
    table.add_column("描述", style=INK_STYLE, overflow="fold")
    table.add_column("权限", style=INK_70_STYLE, no_wrap=True)
    table.add_column("超时", style=INK_70_STYLE, justify="right", no_wrap=True)
    for spec in specs:
        # 用 Text 包住单元格，避免工具描述里的方括号被当成 Rich 标记解析。
        table.add_row(
            Text(spec.name),
            Text(spec.description),
            Text(spec.permission),
            Text(f"{spec.timeout:g} 秒"),
        )
    return table


def build_tool_block(
    *,
    name: str,
    arguments: Any,
    ok: bool,
    status: str,
    output: str,
    elapsed_ms: int,
) -> list[Text]:
    """构造工具调用块的富文本行。

    首行为两个空格缩进的状态符号、工具名与单行参数摘要；随后是最多四行结果
    摘要（``├─`` 开头）与一行耗时（``└─`` 开头）。成功用反转盖章 ``⏺``（ink 底
    field 字加粗）；失败与确认拒绝（``status=denied``）用 INK 加粗 ``✗``，结果
    文本与耗时行标 INK，并在耗时行附上 ``status`` 便于核对。
    """
    summary = format_arguments_summary(arguments)
    symbol = SUCCESS_SYMBOL if ok else FAILURE_SYMBOL
    first = Text(TOOL_INDENT)
    first.append(f"{symbol} {name} ", style=INVERTED if ok else INK_BOLD)
    first.append(summary, style=INK_70_STYLE)
    rows: list[Text] = [first]

    result_style = INK_70_STYLE if ok else INK_STYLE
    result_lines = [] if not output.strip() else output.splitlines()[:TOOL_RESULT_LINES]
    for line in result_lines:
        row = Text(f"{RESULT_INDENT}├─ ", style=INK_25_STYLE)
        row.append(line, style=result_style)
        rows.append(row)

    if ok:
        elapsed_text = f"{elapsed_ms} ms"
        elapsed_style = INK_40_STYLE
    else:
        elapsed_text = f"{elapsed_ms} ms（status={status}）"
        elapsed_style = INK_STYLE
    last = Text(f"{RESULT_INDENT}└─ ", style=INK_25_STYLE)
    last.append(elapsed_text, style=elapsed_style)
    rows.append(last)
    return rows


def _coerce_elapsed_ms(value: Any) -> int:
    """把事件里的 ``elapsed_ms`` 规范为非负整数；缺失或非法值按 0 处理。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


def build_welcome_lines(width: int) -> list[Text]:
    """构造全屏欢迎页文本行：字符画（窄宽降级）、波浪下划线、版本行与提示。"""
    art = banner_lines(width)
    lines = [Text(line, style=INK_BOLD) for line in art]
    if width >= BANNER_MIN_WIDTH:
        # 一笔不完美：字符画下的一笔波浪下划线（承接 Web 手绘母题，仅字符画显示时）。
        art_width = max(cell_len(line) for line in art)
        lines.append(Text("﹏" * (art_width // 2), style=INK_25_STYLE))
    lines.append(Text(VERSION_LINE, style=INK_70_STYLE))
    lines.append(Text(WELCOME_COMMANDS_HINT, style=INK_70_STYLE))
    lines.append(Text(WELCOME_KEYS_HINT, style=INK_70_STYLE))
    return lines


def _markdown(text: str) -> Markdown:
    """统一 Markdown 渲染入口：TTG 代码主题让代码单色 ink 落 FIELD_DEEP 底。"""
    # rich 运行时接受 pygments Style 子类作 code_theme（已验证），标注为 str 需 cast。
    return Markdown(text, code_theme=cast(str, _TTGCodeTheme))


def _error_panel(text: str) -> Panel:
    """错误母题：虚线框（┄/┆）+ INK 字、INK_40 边框（承接 Web error-card dashed）。"""
    return Panel(
        Text(text, style=INK_STYLE), box=_DASHED_BOX, border_style=INK_40_STYLE
    )


def format_screen_title(*, model: str) -> str:
    """格式化全屏模式顶部标题栏：产品名与当前模型。"""
    return f"{SCREEN_TITLE} │ 模型 {model}"


def format_screen_status_lines(
    *,
    state: str,
    tool_name: str = "",
    mode: str,
    thinking: str,
    model: str,
    turn: int,
    turn_tokens: int,
    tokens: int,
    width: int,
) -> tuple[str, str]:
    """格式化全屏模式的两行状态栏文本。

    第 1 行：界面状态（就绪/思考中/生成回答/调用工具/等待确认/压缩上下文）、权限
    模式、思考档位与模型；第 2 行：轮次、本轮 token、会话累计 token 与快捷键
    提示。宽度不足时先省略“Enter 发送”、再省略快捷键提示，其余由渲染层截断。
    """
    label = _SCREEN_STATUS_LABELS.get(state, _SCREEN_STATUS_LABELS["idle"])
    if state == "calling_tool":
        label = label.format(name=tool_name or "?")
    line1 = f"{label} │ 权限 {mode} │ 思考 {thinking} │ 模型 {model}"
    core = f"轮次 {turn} │ 本轮 token {turn_tokens} │ 会话累计 token {tokens}"
    line2 = core
    for hint in (_SCREEN_SCROLL_HINT, _SCREEN_SCROLL_HINT_SHORT):
        if cell_len(core + hint) <= width:
            line2 = core + hint
            break
    return line1, line2


def render_input_line(buffer: str, cursor: int, width: int) -> str:
    """渲染输入框单行内容：``› <可视缓冲>▌``，超宽时水平滚动保持光标可见。

    ``width`` 为输入框内可用列数（已扣除边框与内边距）；光标始终可见，光标右侧
    尽量保留后续字符，返回值显示宽度不超过 ``width``。
    """
    cursor = max(0, min(cursor, len(buffer)))
    available = max(1, width - 3)  # 提示符 "› " 占 2 列，光标 "▌" 占 1 列
    before = buffer[:cursor]
    after = buffer[cursor:]
    after_cells = sum(cell_len(char) for char in after)
    right_reserve = min(after_cells, available // 2)
    left_budget = available - right_reserve
    left_chars: list[str] = []
    used = 0
    for char in reversed(before):
        char_width = cell_len(char)
        if used + char_width > left_budget:
            break
        left_chars.append(char)
        used += char_width
    left = "".join(reversed(left_chars))
    remaining = available - used
    right_chars: list[str] = []
    right_used = 0
    for char in after:
        char_width = cell_len(char)
        if right_used + char_width > remaining:
            break
        right_chars.append(char)
        right_used += char_width
    return f"› {left}▌{''.join(right_chars)}"


class TUI:
    """基于 rich 的终端交互界面：行模式与全屏客户端模式共用事件渲染与命令。

    依赖全部由构造方注入：``agent`` 提供事件流、工具注册表与取消/压缩接口，
    ``store`` 用于校验和恢复会话，``config`` 提供模型名与权限模式；``console``
    与 ``read_line`` 可注入以便测试。``screen=None`` 时自动选择：仅当
    ``console.is_terminal``、``sys.stdin.isatty()`` 且未注入 ``read_line`` 时进入
    全屏客户端，否则保持行模式；``screen=True/False`` 可强制选择。界面本身不
    调用模型统计 token，轮次与用量全部取自事件（``done.usage`` 只累加到本次
    会话累计，不推算分项）。行模式输入直接同步调用 ``self._read_line``；全屏
    模式用 ``key_reader``（默认 :func:`agent.keys.read_key`）读取按键。
    """

    def __init__(
        self,
        agent: Agent,
        *,
        store: SQLiteStore,
        config: Config,
        console: Console | None = None,
        read_line: Callable[[str], str] | None = None,
        screen: bool | None = None,
        key_reader: Callable[[], str] | None = None,
    ) -> None:
        """保存注入的依赖，决定行模式或全屏模式，并初始化界面状态与信号字段。"""
        self.agent = agent
        self.store = store
        self.config = config
        self.console: Console = Console(theme=TTG_THEME) if console is None else console
        self._read_line: Callable[[str], str] = (
            input if read_line is None else read_line
        )
        if screen is None:
            self.screen_mode = bool(
                self.console.is_terminal and _stdin_is_tty() and read_line is None
            )
        else:
            self.screen_mode = screen
        self._key_reader: Callable[[], str] = (
            read_key if key_reader is None else key_reader
        )
        self._session_id: str | None = None
        self._total_tokens = 0
        self._turn = 0
        self._turn_tokens: int | None = None
        self._state = _TurnState()
        self._phase: _Phase = "idle"
        self._previous_sigint: Any = None
        self._sigint_installed = False
        # 全屏客户端模式状态：持久 Live、界面状态机、对话块与输入框编辑状态。
        self._screen_live: Live | None = None
        self._screen_state: _ScreenState = "idle"
        self._calling_tool_name = ""
        self._blocks: list[_ScreenBlock] = []
        self._screen_stream_block: _ScreenBlock | None = None
        self._scroll_offset = 0
        self._input_buffer = ""
        self._input_cursor = 0
        self._input_history: list[str] = []
        self._history_index: int | None = None
        self._history_draft = ""
        self._confirm_prompt = False

    async def ask_confirm(self, spec: ToolSpec, args: dict[str, Any]) -> bool:
        """写工具执行前向用户确认：展示工具名与完整参数，仅 ``y``/``yes`` 放行。

        行模式打印确认消息并从 ``read_line`` 读取一行；全屏模式把确认消息作为
        反转提示块加入对话区，输入框显示 ``允许执行? [y/N]`` 并读取单键。默认
        拒绝：空输入、其它按键/文本、EOF 与 Ctrl+C 都返回 False。等待输入期间
        SIGINT 处理函数会抛出 KeyboardInterrupt，这里捕获并按拒绝处理。
        """
        if self.screen_mode:
            return self._screen_ask_confirm(spec, args)
        self._stop_live()
        self.console.print(Text(format_confirm_message(spec, args), style=INVERTED))
        previous_phase = self._phase
        self._phase = "confirm"
        try:
            answer = self._read_line(CONFIRM_PROMPT)
        except (EOFError, KeyboardInterrupt):
            return False
        finally:
            self._phase = previous_phase
        return answer.strip().lower() in ("y", "yes")

    async def run(self, session_id: str | None = None) -> int:
        """启动终端界面：校验并恢复会话，按模式进入行输入或全屏输入循环。

        传入的 ``session_id`` 非空但不存在时打印错误并返回 1；否则打印字符画、
        版本行与初始状态栏（全屏模式在布局内展示），恢复该会话已有的用户/助手
        消息，再循环读取输入。``/exit``、``/quit``、输入结束或空闲时 Ctrl+C
        返回 0；任务运行中按 Ctrl+C 调用 ``Agent.cancel()``，内核产出
        ``done(cancelled)`` 后打印中断提示并回到输入循环。全屏模式的持久 Live
        在 ``finally`` 中停止并恢复终端。
        """
        self._install_sigint()
        self._phase = "idle"
        try:
            restored = session_id if session_id else None
            if restored is not None and self.store.get_conversation(restored) is None:
                self._print_error(f"会话不存在：{restored}")
                return 1
            self._session_id = restored
            self._total_tokens = 0
            self._turn = 0
            self._turn_tokens = None
            self._state = _TurnState()
            if self.screen_mode:
                return await self._run_screen(restored)
            self._print_startup()
            if restored is not None:
                self._restore_history(restored)
            return await self._input_loop()
        except KeyboardInterrupt:
            if not self.screen_mode:
                self._print("已退出。", style=INK_70)
            return 0
        finally:
            self._phase = "idle"
            try:
                self._stop_live()
                self._stop_screen_live()
            finally:
                self._restore_sigint()

    async def _input_loop(self) -> int:
        """输入循环：空输入忽略，斜杠命令就地处理（含 /compact），其余作为任务运行。"""
        while True:
            self._phase = "idle"
            try:
                line = self._read_line(INPUT_PROMPT)
            except EOFError:
                self._print("已退出。", style=INK_70)
                return 0
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("/"):
                exit_code = await self._handle_command(stripped)
                if exit_code is not None:
                    return exit_code
                continue
            await self._run_task(stripped)

    async def _run_task(self, prompt: str) -> None:
        """运行一次任务：消费事件流并渲染；取消由内核产出 ``done(cancelled)``。

        正常路径下 Ctrl+C 只调用 ``Agent.cancel()``；这里的 KeyboardInterrupt 与
        ``asyncio.CancelledError`` 分支是外部中断的兜底，不作为正常取消路径。
        """
        self._phase = "running"
        self._stop_live()
        self._state = _TurnState()
        self._screen_stream_block = None
        self._refresh_screen()
        agen = self.agent.run(prompt, session_id=self._session_id)
        try:
            async for event in agen:
                if self._session_id is None:
                    self._session_id = event.session_id
                self._handle_event(event)
        except KeyboardInterrupt:
            self._phase = "idle"
            self._stop_live()
            await self._close_stream(agen)
            self._abort_turn()
        except asyncio.CancelledError:
            # 兜底：外部 task.cancel() 等取消（非 SIGINT 正常路径）时恢复输入循环。
            self._phase = "idle"
            self._stop_live()
            await self._close_stream(agen)
            current = asyncio.current_task()
            if current is not None:
                current.uncancel()
            self._abort_turn()
        finally:
            self._stop_live()
            self._phase = "idle"
            self._refresh_screen()
        # Ctrl+C 若恰好落在定稿打印等同步阶段，取消请求会在任务收尾后才送达；
        # 这里让出一次事件循环把它消化掉，避免泄漏到下一次任务或退出时。
        await self._drain_pending_cancel()

    async def _close_stream(self, agen: AsyncIterator[Event]) -> None:
        """关闭事件流生成器；关闭时的普通异常不阻断界面回到输入循环。"""
        aclose = getattr(agen, "aclose", None)
        if aclose is None:
            return
        with contextlib.suppress(Exception):
            await aclose()

    async def _drain_pending_cancel(self) -> None:
        """消化兜底路径中任务收尾阶段到达的取消请求，避免泄漏到下一次任务或退出时。"""
        task = asyncio.current_task()
        if task is None or task.cancelling() == 0:
            return
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.sleep(0)
        while task.cancelling() > 0:
            task.uncancel()

    def _abort_turn(self) -> None:
        """兜底中断后的复位：行模式打印中断提示；全屏模式丢弃流式块并加入提示块。"""
        if self.screen_mode:
            self._screen_discard_stream()
            self._state.pending_calls.clear()
            self._turn = 0
            self._turn_tokens = None
            self._screen_state = "idle"
            self._calling_tool_name = ""
            self._append_block(Text("已中断当前任务。", style=INK_70))
            self._refresh_screen()
            return
        state = self._state
        state.reasoning = ""
        state.answer = ""
        state.reasoning_printed = True
        state.answer_printed = True
        state.pending_calls.clear()
        self._turn = 0
        self._turn_tokens = None
        self._print("已中断当前任务。", style=INK_70)
        self._print_status()

    async def _handle_command(self, line: str) -> int | None:
        """处理斜杠命令（含异步的 /compact）；返回退出码表示退出，None 表示继续循环。"""
        parts = line.split(maxsplit=1)
        command = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""
        if command in ("/exit", "/quit"):
            self._emit_info("已退出。")
            return 0
        if command == "/tools":
            self._emit_renderable(build_tools_table(self.agent.registry.specs()))
            return None
        if command == "/thinking":
            self._handle_thinking_command(argument)
            return None
        if command == "/compact":
            await self._handle_compact_command()
            return None
        if command == "/clear":
            self._handle_clear_command()
            return None
        self._emit_info(
            f"未识别的命令：{line}"
            "（可用：/tools、/thinking、/compact、/clear、/exit、/quit）"
        )
        return None

    def _handle_thinking_command(self, argument: str) -> None:
        """执行 ``/thinking``：无参数显示当前档位，带参数切换；非法档位提示可选值。"""
        if not argument:
            self._emit_info(f"当前思考档位：{self.agent.thinking}")
            return
        try:
            self.agent.set_thinking(argument)
        except ValueError:
            self._emit_error_text(
                f"错误：思考档位无效：{argument}（可选：low/high/max）"
            )
            return
        self._emit_info(f"思考档位已切换为：{self.agent.thinking}")

    def _handle_clear_command(self) -> None:
        """执行 ``/clear``：丢弃当前会话编号与界面累计 token，不删除数据库历史。"""
        self._reset_session_state()
        if self.screen_mode:
            self._reset_view()
            self._screen_state = "idle"
            self._emit_info(CLEAR_HINT)
            return
        self._print(CLEAR_HINT, style=INK_70)
        self._print_status()

    async def _handle_compact_command(self) -> None:
        """执行 ``/compact``：把较早历史压缩为摘要并保留最近一组，错误留在输入循环。"""
        if self._session_id is None:
            self._emit_info("当前没有可压缩的会话。")
            return
        self._screen_state = "compacting"
        self._refresh_screen()
        try:
            summary, replaced = await self.agent.compact(self._session_id)
        except ModelError as exc:
            self._emit_error_text(format_error_message(exc.code, exc.message))
            return
        finally:
            self._screen_state = "idle"
            self._refresh_screen()
        if replaced == 0:
            self._emit_info("无需压缩：没有更早的消息。")
            return
        self._emit_info(f"已把 {replaced} 条消息压缩为 {len(summary)} 字摘要")

    def _handle_event(self, event: Event) -> None:
        """按事件类型分发渲染：行模式打印，全屏模式更新对话块与状态机。"""
        if self.screen_mode:
            self._screen_event(event)
            return
        data = event.data
        if event.type == "thinking":
            self._handle_thinking(data, event.turn)
        elif event.type == "message":
            self._state.answer += str(data.get("delta", ""))
            self._refresh_live()
        elif event.type == "tool_call":
            self._record_tool_call(data)
        elif event.type == "tool_result":
            self._render_tool_result(data)
        elif event.type == "done":
            self._handle_done(data)
        elif event.type == "error":
            self._handle_error(data)

    def _handle_thinking(self, data: dict[str, Any], turn: int) -> None:
        """处理 thinking 事件：开始新一轮、累加推理增量、记录本轮用量。"""
        phase = str(data.get("phase", ""))
        if phase == "start":
            self._begin_turn(turn)
        elif phase == "delta":
            self._state.reasoning += str(data.get("delta", ""))
            self._refresh_live()
        elif phase == "end":
            self._turn_tokens = usage_total_tokens(data.get("usage"))
            if self._state.live is not None:
                self._refresh_live()

    def _begin_turn(self, turn: int) -> None:
        """新一轮开始：定稿上一轮残余内容，清空缓冲并启动新的 Live 区域。"""
        self._finalize_content()
        state = self._state
        state.reasoning = ""
        state.answer = ""
        state.reasoning_printed = False
        state.answer_printed = False
        self._turn = turn
        self._turn_tokens = None
        self._start_live()

    def _record_tool_call(self, data: dict[str, Any]) -> None:
        """记录工具调用参数并定稿当前回答；工具块在收到结果后整块打印。"""
        self._finalize_content()
        call_id = str(data.get("call_id", ""))
        self._state.pending_calls[call_id] = {
            "name": str(data.get("name", "")),
            "arguments": data.get("arguments"),
        }

    def _tool_result_rows(self, data: dict[str, Any]) -> list[Text]:
        """从 tool_result 事件取配对参数并构造工具块行（行模式与全屏模式共用）。"""
        call_id = str(data.get("call_id", ""))
        pending = self._state.pending_calls.pop(call_id, None)
        name = str(data.get("name", ""))
        arguments: Any = None
        if pending is not None:
            if not name:
                name = str(pending.get("name", ""))
            arguments = pending.get("arguments")
        raw_ok = bool(data.get("ok"))
        status = str(data.get("status", "ok" if raw_ok else "error"))
        ok = raw_ok and status == "ok"
        return build_tool_block(
            name=name,
            arguments=arguments,
            ok=ok,
            status=status,
            output=str(data.get("output", "")),
            elapsed_ms=_coerce_elapsed_ms(data.get("elapsed_ms")),
        )

    def _render_tool_result(self, data: dict[str, Any]) -> None:
        """收到工具结果后打印完整工具块：状态符号、参数摘要、结果摘要与耗时。"""
        for row in self._tool_result_rows(data):
            self.console.print(row)

    def _handle_done(self, data: dict[str, Any]) -> None:
        """处理 done：先按 reason 提示，再定稿、累加 token、清轮次并打印状态栏。"""
        raw_reason = data.get("reason")
        reason = raw_reason if isinstance(raw_reason, str) else ""
        if reason == "cancelled":
            self._stop_live()
            self._print("已中断当前任务。", style=INK_70)
        elif reason and reason != "completed":
            self._stop_live()
            self._print(f"任务结束：{reason}。", style=INK_70)
        self._finalize_content()
        total = usage_total_tokens(data.get("usage"))
        if total is not None:
            self._total_tokens += total
        self._turn = 0
        self._turn_tokens = None
        self._state.pending_calls.clear()
        self._print_status()

    def _handle_error(self, data: dict[str, Any]) -> None:
        """处理 error：停止 Live、丢弃未定稿内容，INK 加粗输出错误码与原因。"""
        self._stop_live()
        state = self._state
        state.reasoning = ""
        state.answer = ""
        state.reasoning_printed = True
        state.answer_printed = True
        state.pending_calls.clear()
        self._turn = 0
        self._turn_tokens = None
        code = str(data.get("code", "internal_error"))
        message = str(data.get("message", ""))
        self.console.print(Text(format_error_message(code, message), style=INK_BOLD))
        self._print_status()

    def _finalize_content(self) -> None:
        """停止 Live 并把本轮思考与回答各定稿打印一次（历史内容只在 Live 外打印）。"""
        state = self._state
        self._stop_live()
        if not state.reasoning_printed:
            state.reasoning_printed = True
            if state.reasoning.strip():
                self.console.print(Text(f"思考：{state.reasoning}", style=INK_55_STYLE))
        if not state.answer_printed:
            state.answer_printed = True
            if state.answer.strip():
                self.console.print(_markdown(state.answer))

    def _build_live_renderable(self) -> Group:
        """构造 Live 区域内容：状态栏、弱色思考文本与流式回答正文。"""
        state = self._state
        items: list[RenderableType] = [self._status_text()]
        if state.reasoning:
            items.append(Text(f"思考：{state.reasoning}", style=INK_55_STYLE))
        if state.answer:
            items.append(Text(state.answer))
        elif not state.reasoning:
            items.append(Text("思考中…", style=INK_55_STYLE))
        return Group(*items)

    def _start_live(self) -> None:
        """启动 Live 区域，托管状态栏、当前思考与流式回答。"""
        state = self._state
        if state.live is not None:
            return
        state.live = Live(
            self._build_live_renderable(),
            console=self.console,
            refresh_per_second=LIVE_REFRESH_PER_SECOND,
            transient=True,
        )
        state.live.start(refresh=True)

    def _refresh_live(self) -> None:
        """刷新 Live 区域内容；Live 未启动时按需启动。"""
        state = self._state
        if state.live is None:
            self._start_live()
            return
        state.live.update(self._build_live_renderable())

    def _stop_live(self) -> None:
        """停止当前 Live 区域（若正在运行）；其内容由定稿打印负责。"""
        state = self._state
        live = state.live
        state.live = None
        if live is not None:
            live.stop()

    def _print_startup(self) -> None:
        """打印启动字符画（窄终端降级）、版本提示与初始状态栏。"""
        for line in banner_lines(self.console.width):
            self.console.print(Text(line, style=INK_BOLD))
        self.console.print(Text(VERSION_LINE, style=INK_70))
        self._print_status()

    def _history_items(self, session_id: str) -> list[tuple[str, str]]:
        """提取可回放的历史消息：``(user/assistant, 内容)``，跳过工具、系统与空正文。"""
        items: list[tuple[str, str]] = []
        for message in self.store.load_messages(session_id):
            role = str(message.get("role", ""))
            content = str(message.get("content") or "")
            if role == "user":
                items.append(("user", content))
            elif role == "assistant" and content.strip():
                items.append(("assistant", content))
        return items

    def _restore_history(self, session_id: str) -> None:
        """回放会话历史：用户消息加 ``› `` 前缀，助手正文按 Markdown 渲染。

        工具消息、系统摘要与助手推理内容不显示；空正文的助手消息（例如只含
        工具调用的中间消息）跳过。
        """
        for role, content in self._history_items(session_id):
            if role == "user":
                self._print(f"› {content}")
            else:
                self.console.print(_markdown(content))

    def _status_text(self) -> Text:
        """按当前界面状态构造状态栏富文本。"""
        line = format_status_bar(
            model=self.config.model,
            mode=self.config.mode,
            thinking=self.agent.thinking,
            turn=self._turn,
            tokens=self._total_tokens,
            turn_tokens=self._turn_tokens,
        )
        return Text(line, style="bold")

    def _print_status(self) -> None:
        """打印当前状态栏为普通文本（初始、任务结束、清除与中断后调用）。"""
        self.console.print(self._status_text())

    def _print(self, text: str, *, style: str = "") -> None:
        """以纯文本打印一行，不把用户输入或模型文本当作 Rich 标记解析。"""
        self.console.print(Text(text, style=style))

    def _print_error(self, message: str) -> None:
        """以 INK 加粗打印带“错误：”前缀的错误信息（行模式无框）。"""
        self.console.print(Text(f"错误：{message}", style=INK_BOLD))

    def _emit_info(self, text: str, *, style: str = INK_70) -> None:
        """输出普通提示：行模式打印一行，全屏模式加入对话区作为提示块并刷新。"""
        if self.screen_mode:
            self._append_block(Text(text, style=style))
            self._refresh_screen()
        else:
            self._print(text, style=style)

    def _emit_error_text(self, text: str) -> None:
        """输出完整错误文本：全屏虚线框，行模式 INK 加粗（调用方已带前缀或错误码）。"""
        if self.screen_mode:
            self._append_block(_error_panel(text))
            self._refresh_screen()
        else:
            self.console.print(Text(text, style=INK_BOLD))

    def _emit_renderable(self, renderable: RenderableType) -> None:
        """输出富文本块（如 /tools 表格）：行模式打印，全屏模式加入对话区。"""
        if self.screen_mode:
            self._append_block(renderable)
            self._refresh_screen()
        else:
            self.console.print(renderable)

    def _reset_session_state(self) -> None:
        """丢弃当前会话编号、轮次、本轮/累计 token 与待配对调用（不删数据库）。"""
        self._session_id = None
        self._total_tokens = 0
        self._turn = 0
        self._turn_tokens = None
        self._state.pending_calls.clear()

    # ------------------------------------------------------------------
    # 全屏客户端模式：对话块、视口渲染与布局
    # ------------------------------------------------------------------

    def _reset_view(self) -> None:
        """把对话区重置为欢迎页并回到最底部（/clear 与全屏启动共用）。"""
        self._blocks = [_ScreenBlock(kind="welcome")]
        if self.config.mode == "full":
            # 全屏备用屏幕会遮住 __main__ 启动时的 stderr 警告，这里在欢迎页后保留
            # 一条同等含义的提示，保证 full 权限在界面内始终可见。
            self._blocks.append(
                _ScreenBlock(
                    renderable=Text(
                        "[警告] 权限模式 full：已取消工作区路径与 Shell 白名单限制，"
                        "模型可访问本机任意路径，请谨慎使用。",
                        style=INK_BOLD,
                    )
                )
            )
        self._screen_stream_block = None
        self._scroll_offset = 0

    def _append_block(
        self, renderable: RenderableType, kind: str = "block"
    ) -> _ScreenBlock:
        """向全屏对话区追加一个块（不立即刷新）；返回块对象以便流式更新。

        ``kind="user"`` 的块整行反转（用户归属/激活），其余块 field 底 ink 字。
        """
        block = _ScreenBlock(renderable=renderable, kind=kind)
        self._blocks.append(block)
        return block

    def _block_lines(self, block: _ScreenBlock, width: int) -> list[list[Segment]]:
        """返回一个块在当前宽度下的预渲染行；宽度未变时复用缓存。"""
        if block.cache is not None and block.cache_width == width:
            return block.cache
        if block.kind == "welcome":
            renderable: RenderableType = Group(*build_welcome_lines(width))
        elif block.renderable is not None:
            renderable = block.renderable
        else:
            renderable = Text("")
        options = self.console.options.update_width(width)
        if block.kind == "user":
            lines = self.console.render_lines(
                renderable, options, style=INVERTED, pad=True
            )
        else:
            lines = self.console.render_lines(renderable, options, pad=False)
        block.cache = lines
        block.cache_width = width
        return lines

    def _all_lines(self) -> list[list[Segment]]:
        """拼出全部对话行（块间空一行）；只做列表拼接，已缓存块不重渲染。"""
        width = self.console.width
        lines: list[list[Segment]] = []
        for index, block in enumerate(self._blocks):
            if index:
                lines.append([])
            lines.extend(self._block_lines(block, width))
        return lines

    def _viewport_height(self) -> int:
        """对话区可视行数：总高减去标题 1 行、输入框 3 行与状态栏 2 行，至少 1。"""
        return max(1, self.console.height - 1 - 3 - 2)

    def _visible_lines(self) -> list[list[Segment]]:
        """按滚动偏移截取可见行：距底部 ``_scroll_offset`` 行，最多一屏。"""
        lines = self._all_lines()
        height = self._viewport_height()
        max_offset = max(0, len(lines) - height)
        offset = max(0, min(self._scroll_offset, max_offset))
        end = len(lines) - offset
        start = max(0, end - height)
        return lines[start:end]

    def _input_inner_width(self) -> int:
        """输入框内可显示列数：终端宽度减去直角边框 2 列与左右内边距 2 列。"""
        return max(1, self.console.width - 4)

    def _render_title(self) -> _InvertedLines:
        """顶部 1 行标题栏：TTG AGENT 版本与模型名，整行反转铺满。"""
        return _InvertedLines(
            Text(
                format_screen_title(model=self.config.model),
                style=INVERTED,
                no_wrap=True,
                overflow="ellipsis",
            )
        )

    def _render_viewport(self) -> SegmentLines:
        """对话区视口：只渲染当前可见行（已完成块的行片段来自缓存）。"""
        return SegmentLines(self._visible_lines(), new_lines=True)

    def _render_input(self) -> Panel:
        """底部 3 行直角输入框：确认提示、任务运行中提示或输入编辑行。"""
        content: Text
        border: Style
        style: Style | str = "none"
        if self._confirm_prompt:
            content = Text(
                f"{CONFIRM_PROMPT}▌",
                style=INVERTED,
                no_wrap=True,
                overflow="ellipsis",
            )
            # rich Panel 把 style 叠加进 border_style（style + border_style），确认框
            # 为 ink 底，边框须显式 bgcolor=FIELD 才保持 INK 紫底可见（实测纠正）。
            border = Style(color=INK, bgcolor=FIELD)
            style = Style(bgcolor=INK)
        elif self._phase == "running":
            content = Text(
                SCREEN_BUSY_INPUT_HINT,
                style=INK_55_STYLE,
                no_wrap=True,
                overflow="ellipsis",
            )
            border = INK_40_STYLE
        elif self._screen_state == "compacting":
            content = Text(
                SCREEN_COMPACT_INPUT_HINT,
                style=INK_55_STYLE,
                no_wrap=True,
                overflow="ellipsis",
            )
            border = INK_40_STYLE
        else:
            line = render_input_line(
                self._input_buffer,
                self._input_cursor,
                self._input_inner_width(),
            )
            content = Text(line, style=INK_STYLE, no_wrap=True, overflow="ellipsis")
            border = INK_STYLE
        return Panel(
            content,
            box=box.SQUARE,
            height=3,
            padding=(0, 1),
            border_style=border,
            style=style,
        )

    def _render_status(self) -> Group:
        """输入框下方 2 行状态栏：状态/权限/思考/模型与轮次/token/快捷键。"""
        line1, line2 = format_screen_status_lines(
            state=self._screen_state,
            tool_name=self._calling_tool_name,
            mode=self.config.mode,
            thinking=self.agent.thinking,
            model=self.config.model,
            turn=self._turn,
            turn_tokens=self._turn_tokens if self._turn_tokens is not None else 0,
            tokens=self._total_tokens,
            width=self.console.width,
        )
        label, sep, rest = line1.partition(" │ ")
        text1 = Text(no_wrap=True, overflow="ellipsis")
        label_style = INK_55_STYLE if self._screen_state == "idle" else INK_BOLD
        text1.append(label, style=label_style)
        if sep:
            text1.append(sep + rest, style=INK_70_STYLE)
        text2 = Text(no_wrap=True, overflow="ellipsis")
        for hint in (_SCREEN_SCROLL_HINT, _SCREEN_SCROLL_HINT_SHORT):
            if line2.endswith(hint):
                text2.append(line2[: -len(hint)], style=INK_70_STYLE)
                text2.append(hint, style=INK_55_STYLE)
                break
        else:
            text2.append(line2, style=INK_70_STYLE)
        return Group(text1, text2)

    def _render_screen(self) -> Layout:
        """构造全屏布局：标题 1 行、对话区 ratio=1、输入框 3 行、状态栏 2 行。"""
        layout = Layout()
        layout.split_column(
            Layout(self._render_title(), name="title", size=1),
            Layout(self._render_viewport(), name="conversation", ratio=1),
            Layout(self._render_input(), name="input", size=3),
            Layout(self._render_status(), name="status", size=2),
        )
        return layout

    def _render_screen_coat(self) -> _FieldScreen:
        """全屏底 coat 包装：Live 与纯文本快照共用，整屏铺 FIELD 无默认底缝隙。"""
        return _FieldScreen(self._render_screen())

    def render_screen_text(self) -> str:
        """把当前全屏画面渲染为无样式纯文本快照（测试与调试用，不写真实终端）。"""
        buffer = io.StringIO()
        console = Console(
            file=buffer,
            force_terminal=False,
            width=self.console.width,
            height=self.console.height,
            color_system=None,
            legacy_windows=False,
        )
        console.print(self._render_screen_coat())
        return buffer.getvalue()

    def _refresh_screen(self) -> None:
        """立即刷新全屏 Live 画面（行模式或 Live 未启动时为空操作）。"""
        live = self._screen_live
        if live is not None:
            live.refresh()

    def _stop_screen_live(self) -> None:
        """停止全屏 Live 并兜底恢复终端（可见光标、离开备用屏幕）。"""
        live = self._screen_live
        self._screen_live = None
        if live is None:
            return
        try:
            live.stop()
        finally:
            with contextlib.suppress(Exception):
                self.console.show_cursor(True)
            with contextlib.suppress(Exception):
                self.console.set_alt_screen(False)

    def _restore_history_screen(self, session_id: str) -> None:
        """全屏模式回放会话历史：用户/助手文本作为对话块，跳过工具与系统消息。"""
        for role, content in self._history_items(session_id):
            if role == "user":
                self._append_block(Text(f"› {content}", style=INVERTED), kind="user")
            else:
                self._append_block(_markdown(content))

    # ------------------------------------------------------------------
    # 全屏客户端模式：输入编辑、历史、滚动与按键分发
    # ------------------------------------------------------------------

    def _reset_history_browse(self) -> None:
        """退出历史浏览状态（继续编辑或提交后调用）。"""
        self._history_index = None
        self._history_draft = ""

    def _history_prev(self) -> None:
        """Up：取回更早的提交历史；首次进入时暂存当前输入草稿。"""
        if not self._input_history:
            return
        if self._history_index is None:
            self._history_draft = self._input_buffer
            self._history_index = len(self._input_history) - 1
        elif self._history_index > 0:
            self._history_index -= 1
        if self._history_index is not None:
            self._input_buffer = self._input_history[self._history_index]
            self._input_cursor = len(self._input_buffer)

    def _history_next(self) -> None:
        """Down：取回较新的提交历史；越过最新一条后恢复进入浏览前的草稿。"""
        if self._history_index is None:
            return
        if self._history_index < len(self._input_history) - 1:
            self._history_index += 1
            self._input_buffer = self._input_history[self._history_index]
        else:
            self._history_index = None
            self._input_buffer = self._history_draft
            self._history_draft = ""
        self._input_cursor = len(self._input_buffer)

    def _screen_insert(self, text: str) -> None:
        """在光标处插入文本并后移光标，同时退出历史浏览。"""
        cursor = self._input_cursor
        self._input_buffer = (
            self._input_buffer[:cursor] + text + self._input_buffer[cursor:]
        )
        self._input_cursor = cursor + len(text)
        self._reset_history_browse()

    def _screen_backspace(self) -> None:
        """删除光标前一个字符；光标在行首时为空操作。"""
        cursor = self._input_cursor
        if cursor <= 0:
            return
        self._input_buffer = (
            self._input_buffer[: cursor - 1] + self._input_buffer[cursor:]
        )
        self._input_cursor = cursor - 1
        self._reset_history_browse()

    def _screen_delete(self) -> None:
        """删除光标处字符；光标在行尾时为空操作。"""
        cursor = self._input_cursor
        if cursor >= len(self._input_buffer):
            return
        self._input_buffer = (
            self._input_buffer[:cursor] + self._input_buffer[cursor + 1 :]
        )
        self._reset_history_browse()

    def _scroll_by_lines(self, lines: int) -> None:
        """按行数滚动对话区（正=上滚看更早，负=下滚），并限制在有效范围内。"""
        total = len(self._all_lines())
        height = self._viewport_height()
        max_offset = max(0, total - height)
        self._scroll_offset = max(0, min(max_offset, self._scroll_offset + lines))

    def _scroll_by_page(self, direction: int) -> None:
        """按一页滚动对话区（direction=1 上滚，-1 下滚），并限制在有效范围内。"""
        self._scroll_by_lines(direction * max(1, self._viewport_height()))

    async def _screen_submit(self) -> int | None:
        """提交输入框内容：空白忽略；记录历史、清空输入、回底，再分发命令或任务。"""
        raw = self._input_buffer
        stripped = raw.strip()
        if not stripped:
            self._input_buffer = ""
            self._input_cursor = 0
            self._reset_history_browse()
            self._refresh_screen()
            return None
        self._input_history.append(stripped)
        self._reset_history_browse()
        self._input_buffer = ""
        self._input_cursor = 0
        self._scroll_offset = 0
        self._refresh_screen()
        if stripped.startswith("/"):
            return await self._handle_command(stripped)
        self._append_block(Text(f"› {stripped}", style=INVERTED), kind="user")
        self._refresh_screen()
        await self._run_task(stripped)
        self._scroll_offset = 0
        self._refresh_screen()
        return None

    async def _handle_screen_key(self, key: str) -> int | None:
        """处理一个按键 token：编辑输入、提交、滚动或退出；返回退出码或 None。"""
        if key == "":
            return None
        if key == KEY_ENTER:
            exit_code = await self._screen_submit()
            self._refresh_screen()
            return exit_code
        if key == KEY_CTRL_C:
            return 0
        if key == KEY_CTRL_D:
            if not self._input_buffer:
                return 0
            self._refresh_screen()
            return None
        if key == KEY_UP:
            self._history_prev()
        elif key == KEY_DOWN:
            self._history_next()
        elif key == KEY_LEFT:
            self._input_cursor = max(0, self._input_cursor - 1)
        elif key == KEY_RIGHT:
            self._input_cursor = min(len(self._input_buffer), self._input_cursor + 1)
        elif key == KEY_HOME:
            self._input_cursor = 0
        elif key == KEY_END:
            self._input_cursor = len(self._input_buffer)
        elif key == KEY_BACKSPACE:
            self._screen_backspace()
        elif key == KEY_DELETE:
            self._screen_delete()
        elif key == KEY_CTRL_U:
            self._input_buffer = ""
            self._input_cursor = 0
            self._reset_history_browse()
        elif key == KEY_PAGE_UP:
            self._scroll_by_page(1)
        elif key == KEY_PAGE_DOWN:
            self._scroll_by_page(-1)
        elif key == KEY_WHEEL_UP:
            self._scroll_by_lines(WHEEL_SCROLL_LINES)
        elif key == KEY_WHEEL_DOWN:
            self._scroll_by_lines(-WHEEL_SCROLL_LINES)
        elif key in SPECIAL_KEYS or key == KEY_ESC:
            pass
        else:
            self._screen_insert(key)
        self._refresh_screen()
        return None

    def _init_screen_session(self, restored: str | None) -> None:
        """初始化全屏视图（欢迎页 + 历史回放）、输入缓冲与界面状态机。"""
        self._reset_session_state()
        self._state = _TurnState()
        self._session_id = restored
        self._screen_state = "idle"
        self._calling_tool_name = ""
        self._scroll_offset = 0
        self._input_buffer = ""
        self._input_cursor = 0
        self._history_index = None
        self._history_draft = ""
        self._confirm_prompt = False
        self._reset_view()
        if restored is not None:
            self._restore_history_screen(restored)

    async def _run_screen(self, restored: str | None) -> int:
        """进入全屏客户端模式：初始化视图与持久 Live，运行按键循环，退出恢复终端。

        用 :func:`agent.keys.windows_input_mode` 临时启用鼠标滚轮输入（Windows），
        退出时恢复控制台模式，避免污染用户终端。
        """
        self._init_screen_session(restored)
        live = Live(
            self._render_screen_coat(),
            console=self.console,
            screen=True,
            refresh_per_second=LIVE_REFRESH_PER_SECOND,
            auto_refresh=True,
            redirect_stdout=False,
            redirect_stderr=False,
            get_renderable=self._render_screen_coat,
        )
        self._screen_live = live
        with windows_input_mode():
            try:
                live.start(refresh=True)
                return await self._screen_input_loop()
            finally:
                self._stop_screen_live()

    async def _screen_input_loop(self) -> int:
        """全屏输入循环：逐键读取并分发；EOF、Ctrl+C 或 Ctrl+D 空行返回 0。"""
        while True:
            self._phase = "idle"
            try:
                key = self._key_reader()
            except EOFError:
                return 0
            except KeyboardInterrupt:
                return 0
            exit_code = await self._handle_screen_key(key)
            if exit_code is not None:
                return exit_code

    # ------------------------------------------------------------------
    # 全屏客户端模式：事件渲染、状态机与确认
    # ------------------------------------------------------------------

    def _screen_event(self, event: Event) -> None:
        """全屏模式事件渲染：更新流式块、工具块、提示块与界面状态机。"""
        data = event.data
        if event.type == "thinking":
            self._screen_thinking(data, event.turn)
        elif event.type == "message":
            self._state.answer += str(data.get("delta", ""))
            self._screen_state = "responding"
            self._screen_sync_stream()
            self._refresh_screen()
        elif event.type == "tool_call":
            self._screen_tool_call(data)
        elif event.type == "tool_result":
            self._screen_tool_result(data)
        elif event.type == "done":
            self._screen_done(data)
        elif event.type == "error":
            self._screen_error(data)

    def _screen_thinking(self, data: dict[str, Any], turn: int) -> None:
        """全屏模式处理 thinking 事件：开始新一轮、推理增量、记录本轮用量。"""
        phase = str(data.get("phase", ""))
        if phase == "start":
            self._screen_begin_turn(turn)
        elif phase == "delta":
            self._state.reasoning += str(data.get("delta", ""))
            self._screen_sync_stream()
            self._refresh_screen()
        elif phase == "end":
            self._turn_tokens = usage_total_tokens(data.get("usage"))
            self._refresh_screen()

    def _screen_begin_turn(self, turn: int) -> None:
        """全屏模式新一轮开始：定稿上一轮残余流式块、清空缓冲并置思考状态。"""
        self._screen_finalize_stream()
        state = self._state
        state.reasoning = ""
        state.answer = ""
        state.reasoning_printed = False
        state.answer_printed = False
        self._turn = turn
        self._turn_tokens = None
        self._screen_state = "thinking"
        self._calling_tool_name = ""
        self._refresh_screen()

    def _screen_sync_stream(self) -> None:
        """创建或更新当前流式块（推理弱色 + 正文纯文本），使其缓存失效。"""
        block = self._screen_stream_block
        if block is None:
            block = _ScreenBlock()
            self._blocks.append(block)
            self._screen_stream_block = block
        block.renderable = self._screen_stream_renderable()
        block.cache = None
        block.cache_width = 0

    def _screen_stream_renderable(self) -> RenderableType:
        """构造流式阶段块内容：思考弱色、正文纯文本；尚无内容时提示思考中。"""
        state = self._state
        parts: list[RenderableType] = []
        if state.reasoning:
            parts.append(Text(f"思考：{state.reasoning}", style=INK_55_STYLE))
        if state.answer:
            parts.append(Text(state.answer))
        if not parts:
            return Text("思考中…", style=INK_55_STYLE)
        if len(parts) == 1:
            return parts[0]
        return Group(*parts)

    def _screen_finalize_stream(self) -> None:
        """把流式块定稿：推理保持弱色、正文改为 Markdown；空内容块直接移除。"""
        block = self._screen_stream_block
        if block is None:
            return
        self._screen_stream_block = None
        state = self._state
        if not state.reasoning.strip() and not state.answer.strip():
            self._blocks = [item for item in self._blocks if item is not block]
            return
        parts: list[RenderableType] = []
        if state.reasoning.strip():
            parts.append(Text(f"思考：{state.reasoning}", style=INK_55_STYLE))
        if state.answer.strip():
            parts.append(_markdown(state.answer))
        block.renderable = parts[0] if len(parts) == 1 else Group(*parts)
        block.cache = None
        block.cache_width = 0

    def _screen_discard_stream(self) -> None:
        """丢弃尚未定稿的流式块与缓冲（出错或兜底中断时使用）。"""
        block = self._screen_stream_block
        self._screen_stream_block = None
        if block is not None:
            self._blocks = [item for item in self._blocks if item is not block]
        self._state.reasoning = ""
        self._state.answer = ""

    def _screen_tool_call(self, data: dict[str, Any]) -> None:
        """全屏模式处理 tool_call：定稿当前回答、记录待配对调用并置调用工具状态。"""
        self._screen_finalize_stream()
        call_id = str(data.get("call_id", ""))
        name = str(data.get("name", ""))
        self._state.pending_calls[call_id] = {
            "name": name,
            "arguments": data.get("arguments"),
        }
        self._screen_state = "calling_tool"
        self._calling_tool_name = name
        self._refresh_screen()

    def _screen_tool_result(self, data: dict[str, Any]) -> None:
        """全屏模式处理 tool_result：整块加入工具调用块，随后回到就绪状态。"""
        self._append_block(Group(*self._tool_result_rows(data)))
        if self._screen_state == "calling_tool":
            self._screen_state = "idle"
            self._calling_tool_name = ""
        self._refresh_screen()

    def _screen_done(self, data: dict[str, Any]) -> None:
        """全屏模式处理 done：定稿流式块、按原因追加提示块、累加 token 并清轮次。"""
        self._screen_finalize_stream()
        raw_reason = data.get("reason")
        reason = raw_reason if isinstance(raw_reason, str) else ""
        if reason == "cancelled":
            self._append_block(Text("已中断当前任务。", style=INK_70))
        elif reason and reason != "completed":
            self._append_block(Text(f"任务结束：{reason}。", style=INK_70))
        total = usage_total_tokens(data.get("usage"))
        if total is not None:
            self._total_tokens += total
        self._turn = 0
        self._turn_tokens = None
        self._state.pending_calls.clear()
        self._screen_state = "idle"
        self._calling_tool_name = ""
        self._refresh_screen()

    def _screen_error(self, data: dict[str, Any]) -> None:
        """全屏模式处理 error：丢弃未定稿流式块，追加虚线错误块并回到就绪状态。"""
        self._screen_discard_stream()
        code = str(data.get("code", "internal_error"))
        message = str(data.get("message", ""))
        self._append_block(_error_panel(format_error_message(code, message)))
        self._state.pending_calls.clear()
        self._turn = 0
        self._turn_tokens = None
        self._screen_state = "idle"
        self._calling_tool_name = ""
        self._refresh_screen()

    def _screen_ask_confirm(self, spec: ToolSpec, args: dict[str, Any]) -> bool:
        """全屏模式确认：反转提示块 + 输入框 ``允许执行? [y/N]``，单键 y/Y 放行。"""
        self._append_block(
            Text(format_confirm_message(spec, args), style=INVERTED), kind="user"
        )
        previous_phase = self._phase
        self._phase = "confirm"
        self._confirm_prompt = True
        self._screen_state = "confirming"
        self._refresh_screen()
        try:
            key = self._key_reader()
        except (EOFError, KeyboardInterrupt):
            return False
        finally:
            self._confirm_prompt = False
            self._phase = previous_phase
            self._screen_state = "idle"
            self._calling_tool_name = ""
            self._refresh_screen()
        return key.strip().lower() in ("y", "yes")

    def _handle_sigint(self, signum: int, frame: FrameType | None) -> None:
        """SIGINT 处理：运行中调用 ``Agent.cancel()`` 请求取消。

        空闲或确认等待输入时抛出 KeyboardInterrupt，由对应调用方捕获处理。
        """
        if self._phase == "running":
            self.agent.cancel()
            return
        raise KeyboardInterrupt

    def _install_sigint(self) -> None:
        """安装本实例的 SIGINT 处理函数并保存旧处理函数；非主线程时静默跳过。"""
        try:
            previous = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGINT, self._handle_sigint)
        except (ValueError, OSError):
            return
        self._previous_sigint = previous
        self._sigint_installed = True

    def _restore_sigint(self) -> None:
        """恢复 ``run`` 之前保存的 SIGINT 处理函数。"""
        previous = self._previous_sigint
        installed = self._sigint_installed
        self._previous_sigint = None
        self._sigint_installed = False
        if not installed or previous is None:
            return
        with contextlib.suppress(ValueError, OSError):
            signal.signal(signal.SIGINT, previous)
