"""全屏客户端模式 TUI 单测（离线）：模式选择、输入编辑、滚动、事件与命令。

全部使用 FakeModel 与注入的按键脚本；Console 强制终端为 True 并写入 StringIO，
不依赖真实 TTY、不发送真实信号、不访问网络或真实 ``.env``。多数用例直接驱动
``_handle_screen_key`` / ``_handle_event`` 并用 ``render_screen_text()`` 断言确定性
画面快照；另有完整 ``run()`` 用例覆盖 Live 备用屏幕的进入/退出与清理。
"""

from __future__ import annotations

import asyncio
import io
import re
import signal
import sys
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeModel, make_usage
from rich.cells import cell_len
from rich.color import Color
from rich.color_triplet import ColorTriplet
from rich.console import Console, Group
from rich.style import Style
from rich.text import Text

from agent.config import Config
from agent.events import Event
from agent.executor import Executor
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
)
from agent.loop import Agent
from agent.model import StreamItem, ToolCall
from agent.registry import ToolRegistry, ToolSpec, discover_tools
from agent.storage import SQLiteStore
from agent.tui import (
    CLEAR_HINT,
    CONFIRM_PROMPT,
    FIELD,
    FIELD_DEEP,
    INK,
    INK_08,
    INK_14,
    INK_25,
    INK_40,
    INK_55,
    INK_70,
    INV_55,
    INV_70,
    INVERTED,
    SCREEN_BUSY_INPUT_HINT,
    SCREEN_COMPACT_INPUT_HINT,
    TTG_THEME,
    TUI,
    _error_panel,
    _markdown,
    build_tool_block,
    build_welcome_lines,
    format_screen_status_lines,
    format_screen_title,
    render_input_line,
)

TEST_API_KEY = "test-secret-key"


def make_config(
    tmp_path: Path,
    *,
    model: str = "fake-model",
    mode: str = "workspace",
    thinking: str = "high",
) -> Config:
    """构造测试配置：工作区落在 tmp_path 下，避免读写项目目录。"""
    return Config(
        model=model,
        base_url="https://example.test",
        api_key=TEST_API_KEY,
        thinking=thinking,
        mode=mode,
        workspace=(tmp_path / "workspace").resolve(),
        shell_timeout=10.0,
    )


def make_terminal(width: int = 100, height: int = 30) -> tuple[Console, io.StringIO]:
    """构造强制终端 Console（写入 StringIO，关闭颜色），可断言 ANSI 控制序列。"""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        force_terminal=True,
        width=width,
        height=height,
        color_system=None,
        legacy_windows=False,
    )
    return console, buffer


def stream_script(
    *,
    reasoning: tuple[str, ...] = (),
    texts: tuple[str, ...] = (),
    tool_calls: tuple[ToolCall, ...] = (),
    usage: dict[str, int] | None = None,
    finish_reason: str | None = "stop",
) -> list[StreamItem]:
    """构造一轮假模型响应：推理增量 → 正文增量 → end（工具调用与 usage）。"""
    items: list[StreamItem] = [
        StreamItem(kind="reasoning", text=part) for part in reasoning
    ]
    items.extend(StreamItem(kind="text", text=part) for part in texts)
    items.append(
        StreamItem(
            kind="end",
            tool_calls=list(tool_calls),
            usage=usage,
            finish_reason=finish_reason,
        )
    )
    return items


class KeyScript:
    """按脚本返回按键 token；多字符字符串逐字符展开，尖括号特殊 token 原样保留。"""

    def __init__(self, script: Sequence[str | BaseException]) -> None:
        """把脚本展开为按键队列并初始化读取计数与回调。"""
        self._queue: list[str | BaseException] = []
        for item in script:
            if isinstance(item, BaseException) or item in SPECIAL_KEYS:
                self._queue.append(item)
            else:
                self._queue.extend(list(item))
        self.reads = 0
        self.on_read: Callable[[], None] | None = None

    def __call__(self) -> str:
        """记录读取、触发回调后返回下一个按键；队列耗尽时抛 EOFError。"""
        self.reads += 1
        if self.on_read is not None:
            self.on_read()
        if not self._queue:
            raise EOFError
        item = self._queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def remaining(self) -> int:
        """返回尚未读取的按键数量。"""
        return len(self._queue)


class FakeStdin:
    """假标准输入：仅实现 isatty 以满足模式自动选择测试。"""

    def __init__(self, tty: bool) -> None:
        """保存是否为 TTY 的标记。"""
        self._tty = tty

    def isatty(self) -> bool:
        """返回预设的 TTY 标记。"""
        return self._tty


class SignallingModel:
    """在流式响应中调用界面 SIGINT 处理函数的假模型，用于验证运行中取消。"""

    def __init__(self, tui_ref: list[TUI]) -> None:
        """保存界面引用并初始化请求记录与思考档位。"""
        self.tui_ref = tui_ref
        self.calls: list[list[dict[str, Any]]] = []
        self.thinking = "high"

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> AsyncIterator[StreamItem]:
        """记录请求后先触发 SIGINT 处理函数（运行阶段 → agent.cancel()）再产出。"""
        self.calls.append(messages)
        self.tui_ref[0]._handle_sigint(signal.SIGINT, None)
        yield StreamItem(kind="text", text="不应显示")
        yield StreamItem(kind="end", usage=make_usage(10, 5), finish_reason="stop")


class CaptureCompleteModel:
    """在 complete 被调用时拍下界面快照的假模型，用于断言“压缩上下文”状态。"""

    def __init__(self, summary: str, tui_ref: list[TUI]) -> None:
        """保存摘要文本、界面引用与调用记录。"""
        self.summary = summary
        self.tui_ref = tui_ref
        self.thinking = "high"
        self.calls: list[list[dict[str, Any]]] = []
        self.complete_calls: list[list[dict[str, Any]]] = []
        self.snapshots: list[str] = []

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> AsyncIterator[StreamItem]:
        """本用例不应调用流式接口；若被调用立即报错。"""
        self.calls.append(messages)
        raise AssertionError("CaptureCompleteModel 不应收到 stream 请求")
        yield StreamItem(kind="end")

    async def complete(self, messages: list[dict[str, Any]]) -> str:
        """记录请求并拍摄当前界面快照，然后返回预设摘要。"""
        self.complete_calls.append(messages)
        self.snapshots.append(self.tui_ref[0].render_screen_text())
        return self.summary


@dataclass
class ScreenHarness:
    """全屏模式测试装配：界面、假模型、存储、终端输出缓冲与按键脚本。"""

    tui: TUI
    model: Any
    store: SQLiteStore
    output: io.StringIO
    keys: KeyScript
    config: Config


@contextmanager
def screen_harness(
    tmp_path: Path,
    *,
    scripts: list[list[StreamItem]] | None = None,
    complete_script: list[str] | None = None,
    keys: Sequence[str | BaseException] | None = None,
    model: Any = None,
    config: Config | None = None,
    registry: ToolRegistry | None = None,
    width: int = 100,
    height: int = 30,
    console: Console | None = None,
    key_reader: Callable[[], str] | None = None,
    screen: bool | None = True,
    read_line: Callable[[str], str] | None = None,
) -> Iterator[ScreenHarness]:
    """装配全屏测试环境（真实 Agent/Executor/SQLiteStore + 假模型/注入按键）。

    退出时关闭 SQLite 连接；``model`` 与 ``scripts``/``complete_script`` 二选一。
    """
    resolved_config = make_config(tmp_path) if config is None else config
    resolved_registry = discover_tools() if registry is None else registry
    if model is None:
        resolved_model: Any = FakeModel(
            [] if scripts is None else scripts,
            complete_script=complete_script,
        )
        resolved_model.thinking = resolved_config.thinking
    else:
        assert scripts is None and complete_script is None, (
            "model 与 scripts/complete_script 不能同时传入"
        )
        resolved_model = model
    if console is None:
        resolved_console, buffer = make_terminal(width, height)
    else:
        resolved_console = console
        console_file = console.file
        buffer = (
            console_file if isinstance(console_file, io.StringIO) else io.StringIO()
        )
    key_script = KeyScript([] if keys is None else keys)
    store = SQLiteStore(tmp_path / "data" / "agent.db")
    resolved_config.workspace.mkdir(parents=True, exist_ok=True)
    executor = Executor(
        resolved_registry,
        workspace=resolved_config.workspace,
        demo_db=tmp_path / "data" / "demo.db",
        timeout_overrides={"shell": resolved_config.shell_timeout},
    )
    agent = Agent(
        model=resolved_model,
        registry=resolved_registry,
        executor=executor,
        store=store,
        config=resolved_config,
    )
    tui = TUI(
        agent,
        store=store,
        config=resolved_config,
        console=resolved_console,
        read_line=read_line,
        screen=screen,
        key_reader=key_script if key_reader is None else key_reader,
    )
    executor.confirm = tui.ask_confirm
    try:
        yield ScreenHarness(
            tui=tui,
            model=resolved_model,
            store=store,
            output=buffer,
            keys=key_script,
            config=resolved_config,
        )
    finally:
        store.close()


def make_event(
    event_type: str,
    data: dict[str, Any],
    *,
    turn: int = 1,
    seq: int = 1,
    session_id: str = "session-1",
) -> Event:
    """构造一条事件，供直接驱动全屏事件渲染的测试使用。"""
    return Event(
        type=event_type,
        session_id=session_id,
        turn=turn,
        seq=seq,
        ts=1_000_000_000_000.0,
        data=data,
    )


def make_write_spec() -> ToolSpec:
    """构造一个写工具定义，供确认回调单测使用。"""
    return ToolSpec(
        name="file_write",
        description="写入测试文件",
        parameters={"type": "object", "properties": {}},
        timeout=10.0,
        permission="write",
    )


def make_custom_registry() -> ToolRegistry:
    """构造只含两个短描述工具的注册表，便于全屏 /tools 表格断言。"""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="alpha",
            description="读取测试文件",
            parameters={"type": "object"},
            timeout=5.0,
            permission="read",
        )
    )
    registry.register(
        ToolSpec(
            name="beta",
            description="写入测试文件",
            parameters={"type": "object"},
            timeout=30.0,
            permission="write",
        )
    )
    return registry


def seed_session(
    tmp_path: Path,
    session_id: str,
    messages: list[dict[str, Any]],
) -> None:
    """把指定消息写入临时数据库中的某个会话，供全屏恢复与压缩测试使用。"""
    with SQLiteStore(tmp_path / "data" / "agent.db") as store:
        store.ensure_conversation(session_id, "fake-model")
        for message in messages:
            store.append_message(session_id, message)


def seed_long_history(tmp_path: Path, session_id: str, pairs: int = 30) -> None:
    """写入多轮问答历史，使对话区超过一屏以测试滚动。"""
    messages: list[dict[str, Any]] = []
    for index in range(1, pairs + 1):
        messages.append({"role": "user", "content": f"问题{index:02d}"})
        messages.append({"role": "assistant", "content": f"回答{index:02d}"})
    seed_session(tmp_path, session_id, messages)


async def press(tui: TUI, *keys: str) -> int | None:
    """依次把按键 token 交给全屏按键处理；遇到退出码立即返回，否则返回 None。"""
    exit_code: int | None = None
    for key in keys:
        exit_code = await tui._handle_screen_key(key)
        if exit_code is not None:
            return exit_code
    return exit_code


async def type_and_submit(tui: TUI, text: str) -> int | None:
    """逐字符输入文本后按 Enter 提交，返回退出码或 None。"""
    return await press(tui, *list(text), KEY_ENTER)


def snapshot(tui: TUI) -> str:
    """返回当前全屏画面的纯文本快照。"""
    return tui.render_screen_text()


def input_line(snap: str) -> str:
    """从画面快照中取出输入框内容行（去掉边框与内边距并去掉右侧填充）。"""
    lines = snap.splitlines()
    return lines[-4][2:-2].rstrip()


def status_lines(snap: str) -> tuple[str, str]:
    """从画面快照中取出输入框下方两行状态栏（去掉右侧填充）。"""
    lines = snap.splitlines()
    return lines[-2].rstrip(), lines[-1].rstrip()


def assert_layout_intact(snap: str, *, width: int, height: int) -> None:
    """校验画面快照恰为终端高度，所有行不超过宽度，且输入框占 3 行。"""
    lines = snap.splitlines()
    assert len(lines) == height
    assert all(cell_len(line) <= width for line in lines)
    assert lines[-5].startswith("┌")
    assert lines[-4].startswith("│")
    assert lines[-3].startswith("└")


def _as_style(style: object) -> Style:
    """把 span.style（str 或 Style）规范为 Style，便于断言颜色属性。"""
    return style if isinstance(style, Style) else Style.parse(str(style))


def _ansi_truecolors(ansi: str) -> set[ColorTriplet]:
    """提取 ANSI 真彩前景/背景三元组集合。"""
    out: set[ColorTriplet] = set()
    for match in re.finditer(r"\x1b\[([0-9;]*)m", ansi):
        params = match.group(1).split(";")
        for i, p in enumerate(params):
            if p in ("38", "48") and i + 4 < len(params) and params[i + 1] == "2":
                out.add(
                    ColorTriplet(
                        int(params[i + 2]), int(params[i + 3]), int(params[i + 4])
                    )
                )
    return out


def _sgr_attributes(ansi: str) -> set[str]:
    """提取 SGR 属性码（跳过真彩子参数），用于断言无 dim/标准状态色。"""
    attrs: set[str] = set()
    for match in re.finditer(r"\x1b\[([0-9;]*)m", ansi):
        params = match.group(1).split(";") if match.group(1) else ["0"]
        i = 0
        while i < len(params):
            if (
                params[i] in ("38", "48")
                and i + 1 < len(params)
                and params[i + 1] == "2"
            ):
                i += 5
                continue
            attrs.add(params[i])
            i += 1
    return attrs


def _truecolor_console(
    width: int = 100, height: int = 30
) -> tuple[Console, io.StringIO]:
    """构造真彩 Console（_environ={} 绕过 DSH 进程 NO_COLOR），供颜色断言。

    带 TTG_THEME 与生产 TUI.console 一致，保证 Markdown 走 ink 系而非 rich 默认彩色。
    """
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        force_terminal=True,
        width=width,
        height=height,
        color_system="truecolor",
        legacy_windows=False,
        _environ={},
        theme=TTG_THEME,
    )
    return console, buffer


def _palette() -> set[ColorTriplet]:
    """field/ink 双色预混调色板的真彩三元组集合。"""
    return {
        Color.parse(h).get_truecolor()
        for h in (
            FIELD,
            FIELD_DEEP,
            INK,
            INK_70,
            INK_55,
            INK_40,
            INK_25,
            INK_14,
            INK_08,
            INV_70,
            INV_55,
        )
    }


# ---------------------------------------------------------------------------
# 纯格式辅助函数
# ---------------------------------------------------------------------------


def test_format_screen_status_lines_states_and_width() -> None:
    """两行状态栏：各状态标签、权限/思考/模型、轮次/token 与窄宽省略快捷键。"""
    line1, line2 = format_screen_status_lines(
        state="idle",
        mode="workspace",
        thinking="high",
        model="fake-model",
        turn=0,
        turn_tokens=0,
        tokens=0,
        width=100,
    )
    assert line1 == "● 就绪 │ 权限 workspace │ 思考 high │ 模型 fake-model"
    assert line2 == (
        "轮次 0 │ 本轮 token 0 │ 会话累计 token 0"
        " │ PgUp/PgDn 滚动 · Enter 发送 · Ctrl+C 退出"
    )

    labels = {
        "thinking": "◐ 思考中…",
        "responding": "◐ 生成回答…",
        "confirming": "◒ 等待确认…",
        "compacting": "◒ 压缩上下文…",
    }
    for state, label in labels.items():
        first, _ = format_screen_status_lines(
            state=state,
            mode="full",
            thinking="low",
            model="m",
            turn=2,
            turn_tokens=7,
            tokens=15,
            width=100,
        )
        assert first == f"{label} │ 权限 full │ 思考 low │ 模型 m"

    tool_first, _ = format_screen_status_lines(
        state="calling_tool",
        tool_name="calculator",
        mode="workspace",
        thinking="high",
        model="m",
        turn=1,
        turn_tokens=0,
        tokens=0,
        width=100,
    )
    assert tool_first == "◐ 调用工具 calculator… │ 权限 workspace │ 思考 high │ 模型 m"

    _, narrow = format_screen_status_lines(
        state="idle",
        mode="workspace",
        thinking="high",
        model="fake-model",
        turn=3,
        turn_tokens=12,
        tokens=34,
        width=40,
    )
    assert narrow == "轮次 3 │ 本轮 token 12 │ 会话累计 token 34"
    assert "PgUp" not in narrow

    # 80 列：省略“Enter 发送”，保留精简快捷键提示；100 列显示完整提示。
    _, medium = format_screen_status_lines(
        state="idle",
        mode="workspace",
        thinking="high",
        model="fake-model",
        turn=0,
        turn_tokens=0,
        tokens=0,
        width=80,
    )
    assert medium.endswith(" │ PgUp/PgDn 滚动 · Ctrl+C 退出")
    assert "Enter 发送" not in medium


def test_format_screen_title_and_welcome_lines() -> None:
    """标题含产品名与模型；欢迎页含字符画、版本行、命令与快捷键提示。"""
    assert (
        format_screen_title(model="fake-model") == "TTG AGENT 0.1.0 │ 模型 fake-model"
    )
    wide = build_welcome_lines(100)
    wide_text = "\n".join(line.plain for line in wide)
    assert "█████" in wide_text
    assert "﹏" in wide_text  # 一笔不完美波浪下划线
    for expected in (
        "/tools",
        "/thinking",
        "/compact",
        "/clear",
        "/exit",
        "/quit",
        "PgUp/PgDn",
        "Enter",
        "Ctrl+C",
    ):
        assert expected in wide_text
    narrow = build_welcome_lines(30)
    assert narrow[0].plain == "TTG AGENT"
    narrow_text = "\n".join(line.plain for line in narrow)
    assert "█████" not in narrow_text
    assert "﹏" not in narrow_text  # 降级时无波浪线


def test_render_input_line_editing_and_horizontal_scroll() -> None:
    """输入行：提示符、光标标记与超宽水平滚动，光标始终可见且不超宽。"""
    assert render_input_line("", 0, 20) == "› ▌"
    assert render_input_line("abc", 3, 20) == "› abc▌"
    assert render_input_line("abc", 1, 20) == "› a▌bc"
    assert render_input_line("abc", 0, 20) == "› ▌abc"
    assert render_input_line("你好", 2, 20) == "› 你好▌"

    buffer = "0123456789" * 10
    end_line = render_input_line(buffer, len(buffer), 30)
    assert cell_len(end_line) == 30
    assert end_line.startswith("› ")
    assert end_line.endswith("▌")
    assert "789" in end_line

    middle = render_input_line(buffer, 50, 30)
    assert cell_len(middle) == 30
    assert middle.startswith("› ")
    assert not middle.endswith("▌")
    assert "▌" in middle

    chinese = render_input_line("你好世界你好世界", 8, 10)
    assert cell_len(chinese) <= 10
    assert chinese.startswith("› ")
    assert "▌" in chinese


# ---------------------------------------------------------------------------
# 模式自动选择
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("force_terminal", "stdin_tty", "has_read_line", "screen", "expected"),
    [
        (True, True, False, None, True),
        (True, False, False, None, False),
        (True, True, True, None, False),
        (False, True, False, None, False),
        (True, True, False, True, True),
        (False, False, False, True, True),
        (True, True, False, False, False),
    ],
    ids=[
        "interactive-auto-screen",
        "stdin-not-tty",
        "injected-read-line",
        "console-not-tty",
        "force-screen",
        "force-screen-non-tty",
        "force-line",
    ],
)
async def test_screen_mode_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    force_terminal: bool,
    stdin_tty: bool,
    has_read_line: bool,
    screen: bool | None,
    expected: bool,
) -> None:
    """screen=None 仅在终端 + TTY + 未注入 read_line 时选全屏；强制参数优先生效。"""
    monkeypatch.setattr(sys, "stdin", FakeStdin(stdin_tty))
    console, _ = make_terminal()
    if not force_terminal:
        console = Console(
            file=io.StringIO(),
            force_terminal=False,
            width=100,
            color_system=None,
        )
    read_line: Callable[[str], str] | None = (
        (lambda prompt: "/exit") if has_read_line else None
    )
    with screen_harness(
        tmp_path,
        console=console,
        screen=screen,
        read_line=read_line,
    ) as h:
        assert h.tui.screen_mode is expected


# ---------------------------------------------------------------------------
# 输入编辑、历史与长输入
# ---------------------------------------------------------------------------


async def test_screen_input_editing_character_cursor_and_delete(
    tmp_path: Path,
) -> None:
    """字符插入、左右移动、Home/End、Backspace/Delete 与 Ctrl+U 清空。"""
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)
        await press(tui, *"abc")
        assert tui._input_buffer == "abc"
        assert input_line(snapshot(tui)) == "› abc▌"
        await press(tui, KEY_LEFT)
        assert input_line(snapshot(tui)) == "› ab▌c"
        await press(tui, "X")
        assert tui._input_buffer == "abXc"
        assert input_line(snapshot(tui)) == "› abX▌c"
        await press(tui, KEY_HOME)
        await press(tui, "Z")
        assert input_line(snapshot(tui)) == "› Z▌abXc"
        await press(tui, KEY_END)
        assert input_line(snapshot(tui)) == "› ZabXc▌"
        await press(tui, KEY_BACKSPACE)
        assert tui._input_buffer == "ZabX"
        assert input_line(snapshot(tui)) == "› ZabX▌"
        await press(tui, KEY_HOME, KEY_DELETE)
        assert tui._input_buffer == "abX"
        assert input_line(snapshot(tui)) == "› ▌abX"
        await press(tui, KEY_RIGHT, KEY_RIGHT)
        await press(tui, KEY_DELETE)
        assert tui._input_buffer == "ab"
        await press(tui, "你", "好")
        assert tui._input_buffer == "ab你好"
        assert input_line(snapshot(tui)) == "› ab你好▌"
        await press(tui, KEY_CTRL_U)
        assert tui._input_buffer == ""
        assert tui._input_cursor == 0
        assert input_line(snapshot(tui)) == "› ▌"
        assert_layout_intact(snapshot(tui), width=100, height=30)


async def test_screen_input_history_up_down_and_empty_not_recorded(
    tmp_path: Path,
) -> None:
    """Up/Down 浏览提交历史；空输入不入历史；草稿可恢复；编辑后退出浏览。"""
    scripts = [
        stream_script(texts=("第一次回答。",), usage=make_usage(5, 5)),
        stream_script(texts=("第二次回答。",), usage=make_usage(5, 5)),
    ]
    with screen_harness(tmp_path, scripts=scripts) as h:
        tui = h.tui
        tui._init_screen_session(None)
        assert await type_and_submit(tui, "第一问") is None
        assert await type_and_submit(tui, "第二问") is None
        assert tui._input_history == ["第一问", "第二问"]
        model_calls = len(h.model.calls)
        # 空行与纯空白行忽略：不调用模型、不进历史、清空输入框。
        assert await type_and_submit(tui, "   ") is None
        assert len(h.model.calls) == model_calls
        assert tui._input_history == ["第一问", "第二问"]
        assert input_line(snapshot(tui)) == "› ▌"
        # 空输入时 Up 仍能取回最近一次提交。
        await press(tui, KEY_UP)
        assert tui._input_buffer == "第二问"
        assert input_line(snapshot(tui)) == "› 第二问▌"
        await press(tui, KEY_UP)
        assert tui._input_buffer == "第一问"
        await press(tui, KEY_UP)
        assert tui._input_buffer == "第一问"
        await press(tui, KEY_DOWN)
        assert tui._input_buffer == "第二问"
        await press(tui, KEY_DOWN)
        assert tui._input_buffer == ""
        assert input_line(snapshot(tui)) == "› ▌"
        await press(tui, KEY_DOWN)
        assert tui._input_buffer == ""
        # 草稿：输入未提交内容后浏览历史，再 Down 回到底部恢复草稿。
        await press(tui, *"草稿")
        await press(tui, KEY_UP)
        assert tui._input_buffer == "第二问"
        await press(tui, KEY_DOWN)
        assert tui._input_buffer == "草稿"
        assert input_line(snapshot(tui)) == "› 草稿▌"
        # 浏览历史后编辑会退出浏览状态，Down 不再改动输入。
        await press(tui, KEY_UP)
        await press(tui, "!")
        assert tui._input_buffer == "第二问!"
        await press(tui, KEY_DOWN)
        assert tui._input_buffer == "第二问!"
        await press(tui, KEY_CTRL_U)
        assert tui._input_buffer == ""


async def test_screen_long_input_keeps_layout_and_scrolls_horizontally(
    tmp_path: Path,
) -> None:
    """超长输入水平滚动且输入框保持 3 行、布局不被撑破；Home 后光标可见。"""
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)
        long_text = "0123456789" * 10
        await press(tui, *long_text)
        snap = snapshot(tui)
        assert_layout_intact(snap, width=100, height=30)
        line = input_line(snap)
        assert line.startswith("› ")
        assert line.endswith("▌")
        assert cell_len(line) == 96
        assert "0123456789" in line
        # 光标移到行首：可见窗口切到开头，光标仍在可视范围内。
        await press(tui, KEY_HOME)
        snap = snapshot(tui)
        assert_layout_intact(snap, width=100, height=30)
        start_line = input_line(snap)
        assert start_line.startswith("› ▌")
        assert cell_len(start_line) <= 96
        assert tui._input_cursor == 0


async def test_screen_narrow_width_layout_and_status(tmp_path: Path) -> None:
    """窄终端（40 列）：布局不撑破、状态栏省略快捷键、新字符画（27 列）仍显示。"""
    with screen_harness(tmp_path, width=40, height=20) as h:
        tui = h.tui
        tui._init_screen_session(None)
        snap = snapshot(tui)
        assert_layout_intact(snap, width=40, height=20)
        assert "█████" in snap
        assert "TTG AGENT" in snap
        status1, status2 = status_lines(snap)
        assert "● 就绪" in status1
        assert "权限 workspace" in status1
        assert "思考 high" in status1
        assert status2 == "轮次 0 │ 本轮 token 0 │ 会话累计 token 0"
        assert "PgUp" not in status2


async def test_screen_resize_recomputes_viewport_and_rerenders_blocks(
    tmp_path: Path,
) -> None:
    """终端尺寸变化：按新高度重算视口、按新宽度重渲染缓存块（含欢迎页降级）。"""
    with screen_harness(tmp_path, width=100, height=30) as h:
        tui = h.tui
        tui._init_screen_session(None)
        before = snapshot(tui)
        assert "█████" in before
        assert tui._viewport_height() == 24
        # 模拟窗口缩放（Rich Console.size 可写）：欢迎块与视口应按新尺寸重算。
        h.tui.console.size = (30, 20)
        after = snapshot(tui)
        assert_layout_intact(after, width=30, height=20)
        assert tui._viewport_height() == 14
        assert "█████" not in after
        assert "TTG AGENT" in after
        assert all(block.cache_width == 30 for block in tui._blocks)
        assert status_lines(after)[1] == "轮次 0 │ 本轮 token 0 │ 会话 …"


async def test_screen_resize_with_long_history_keeps_bottom_and_layout(
    tmp_path: Path,
) -> None:
    """长对话在窗口缩小后仍停在底部、按新宽度重渲染且布局不撑破。"""
    session_id = "resize123456"
    seed_long_history(tmp_path, session_id, pairs=20)
    with screen_harness(tmp_path, width=100, height=30) as h:
        tui = h.tui
        tui._init_screen_session(session_id)
        assert "› 问题20" in snapshot(tui)
        h.tui.console.size = (60, 18)
        after = snapshot(tui)
        assert_layout_intact(after, width=60, height=18)
        assert tui._viewport_height() == 12
        assert "› 问题20" in after
        assert "回答20" in after
        assert "› 问题01" not in after
        assert all(block.cache_width == 60 for block in tui._blocks)


# ---------------------------------------------------------------------------
# 事件渲染与状态机
# ---------------------------------------------------------------------------


async def test_screen_event_stream_states_and_blocks(tmp_path: Path) -> None:
    """思考→生成回答→调用工具→就绪→新一轮→完成：对话块、状态与 token 语义。"""
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)
        assert "● 就绪" in status_lines(snapshot(tui))[0]

        tui._handle_event(make_event("thinking", {"phase": "start"}, turn=1, seq=1))
        snap = snapshot(tui)
        assert "◐ 思考中…" in status_lines(snap)[0]
        assert "轮次 1" in status_lines(snap)[1]
        tui._handle_event(
            make_event(
                "thinking", {"phase": "delta", "delta": "先想一想"}, turn=1, seq=2
            )
        )
        snap = snapshot(tui)
        assert "思考：先想一想" in snap
        assert "◐ 思考中…" in status_lines(snap)[0]
        tui._handle_event(
            make_event(
                "thinking",
                {"phase": "end", "usage": make_usage(10, 5)},
                turn=1,
                seq=3,
            )
        )
        assert "本轮 token 15" in status_lines(snapshot(tui))[1]

        tui._handle_event(
            make_event("message", {"delta": "我来算一下。"}, turn=1, seq=4)
        )
        snap = snapshot(tui)
        assert "◐ 生成回答…" in status_lines(snap)[0]
        assert "我来算一下。" in snap
        tui._handle_event(
            make_event(
                "tool_call",
                {
                    "call_id": "c1",
                    "name": "calculator",
                    "arguments": {"expression": "1+1"},
                },
                turn=1,
                seq=5,
            )
        )
        snap = snapshot(tui)
        assert "◐ 调用工具 calculator…" in status_lines(snap)[0]
        assert "⏺ calculator" not in snap
        tui._handle_event(
            make_event(
                "tool_result",
                {
                    "call_id": "c1",
                    "name": "calculator",
                    "ok": True,
                    "status": "ok",
                    "output": "2",
                    "elapsed_ms": 3,
                },
                turn=1,
                seq=6,
            )
        )
        snap = snapshot(tui)
        assert "● 就绪" in status_lines(snap)[0]
        assert '  ⏺ calculator {"expression": "1+1"}' in snap
        assert "    ├─ 2" in snap
        assert "    └─ 3 ms" in snap
        assert "我来算一下。" in snap

        tui._handle_event(make_event("thinking", {"phase": "start"}, turn=2, seq=7))
        assert "◐ 思考中…" in status_lines(snapshot(tui))[0]
        tui._handle_event(make_event("message", {"delta": "最终回答。"}, turn=2, seq=8))
        assert "◐ 生成回答…" in status_lines(snapshot(tui))[0]
        tui._handle_event(
            make_event(
                "done",
                {"reason": "completed", "turns": 2, "usage": make_usage(20, 10)},
                turn=2,
                seq=9,
            )
        )
        snap = snapshot(tui)
        status1, status2 = status_lines(snap)
        assert "● 就绪" in status1
        assert "轮次 0" in status2
        assert "本轮 token 0" in status2
        assert "会话累计 token 30" in status2
        assert "最终回答。" in snap
        assert "任务结束" not in snap
        assert "已中断当前任务" not in snap
        assert tui._screen_state == "idle"
        assert tui._total_tokens == 30


@pytest.mark.parametrize(
    ("reason", "expected_text", "absent_text"),
    [
        ("completed", None, "任务结束"),
        ("cancelled", "已中断当前任务。", "任务结束"),
        ("max_turns", "任务结束：max_turns。", "已中断当前任务"),
        ("timeout", "任务结束：timeout。", "已中断当前任务"),
        ("loop_detected", "任务结束：loop_detected。", "已中断当前任务"),
        ("no_progress", "任务结束：no_progress。", "已中断当前任务"),
    ],
)
async def test_screen_done_reasons_render_notice_blocks(
    tmp_path: Path,
    reason: str,
    expected_text: str | None,
    absent_text: str,
) -> None:
    """按 done 原因追加提示块：cancelled/非 completed 有提示；completed 无提示。"""
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)
        tui._handle_event(make_event("thinking", {"phase": "start"}, turn=1, seq=1))
        tui._handle_event(make_event("message", {"delta": "半截回答"}, turn=1, seq=2))
        tui._handle_event(
            make_event(
                "done",
                {"reason": reason, "turns": 1, "usage": make_usage(10, 5)},
                turn=1,
                seq=3,
            )
        )
        snap = snapshot(tui)
        assert "半截回答" in snap
        if expected_text is not None:
            assert expected_text in snap
        else:
            assert "已中断当前任务" not in snap
            assert "任务结束" not in snap
        assert absent_text not in snap
        status1, status2 = status_lines(snap)
        assert "● 就绪" in status1
        assert "轮次 0" in status2
        assert "会话累计 token 15" in status2
        assert tui._screen_state == "idle"
        assert tui._turn == 0
        assert tui._total_tokens == 15


async def test_screen_error_event_discards_partial_and_renders_error(
    tmp_path: Path,
) -> None:
    """错误事件：丢弃未定稿流式块、追加虚线错误块并回到就绪状态。"""
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)
        tui._handle_event(make_event("thinking", {"phase": "start"}, turn=1, seq=1))
        tui._handle_event(make_event("message", {"delta": "半截内容"}, turn=1, seq=2))
        assert "半截内容" in snapshot(tui)
        tui._handle_event(
            make_event(
                "error",
                {"code": "model_error", "message": "模型请求失败"},
                turn=1,
                seq=3,
            )
        )
        snap = snapshot(tui)
        assert "错误（model_error）：模型请求失败" in snap
        assert "┄" in snap and "┆" in snap  # 虚线框母题
        assert "半截内容" not in snap
        assert "● 就绪" in status_lines(snap)[0]
        assert "轮次 0" in status_lines(snap)[1]
        assert tui._screen_state == "idle"


async def test_screen_running_sigint_cancels_via_agent_cancel(
    tmp_path: Path,
) -> None:
    """运行中 SIGINT：handler 调 agent.cancel()，内核 done(cancelled) 产出提示块。"""
    tui_ref: list[TUI] = []
    model = SignallingModel(tui_ref)
    with screen_harness(tmp_path, model=model) as h:
        tui_ref.append(h.tui)
        tui = h.tui
        tui._init_screen_session(None)
        # 初始状态：确认 handler 不会直接取消任务；取消由内核检查点完成。
        assert await type_and_submit(tui, "任务") is None
        snap = snapshot(tui)
        assert "已中断当前任务。" in snap
        assert "不应显示" not in snap
        assert "半截" not in snap
        status1, status2 = status_lines(snap)
        assert "● 就绪" in status1
        assert "轮次 0" in status2
        assert "本轮 token 0" in status2
        assert "会话累计 token 0" in status2
        assert tui._turn == 0
        assert len(model.calls) == 1
        assert await type_and_submit(tui, "/exit") == 0


# ---------------------------------------------------------------------------
# 确认提示
# ---------------------------------------------------------------------------


async def test_screen_confirm_state_prompt_and_yes_allows(tmp_path: Path) -> None:
    """确认等待：反转提示块 + 输入框允许执行? [y/N] + 状态等待确认；单键 y 放行。"""
    captures: list[str] = []
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)

        def capture_reader() -> str:
            """读取按键前拍下界面快照。"""
            captures.append(snapshot(tui))
            return "y"

        tui._key_reader = capture_reader
        args = {"path": "a.txt", "content": "你好"}
        result = await tui.ask_confirm(make_write_spec(), args)
        after = snapshot(tui)
        assert result is True
        assert len(captures) == 1
        waiting = captures[0]
        assert "◒ 等待确认…" in status_lines(waiting)[0]
        assert "权限 workspace" in status_lines(waiting)[0]
        assert "允许执行? [y/N]" in input_line(waiting)
        assert "[确认] 工具 file_write 请求执行：" in waiting
        assert '{"path": "a.txt", "content": "你好"}' in waiting
        assert "● 就绪" in status_lines(after)[0]
        assert input_line(after) == "› ▌"
        assert tui._screen_state == "idle"
        assert tui._phase == "idle"


@pytest.mark.parametrize(
    ("key", "should_allow"),
    [
        ("y", True),
        ("Y", True),
        ("n", False),
        ("N", False),
        ("x", False),
        (KEY_ESC, False),
        (KEY_CTRL_C, False),
        (KEY_ENTER, False),
    ],
)
async def test_screen_confirm_single_key_decisions(
    tmp_path: Path, key: str, should_allow: bool
) -> None:
    """确认只接受 y/Y；n、其它键、ESC、Ctrl+C、Enter 都按拒绝处理。"""
    capture: list[str] = []
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)

        def capture_reader() -> str:
            """读取按键前拍下界面快照。"""
            capture.append(snapshot(tui))
            return key

        tui._key_reader = capture_reader
        result = await tui.ask_confirm(
            make_write_spec(), {"path": "a.txt", "content": "x"}
        )
        assert result is should_allow
        assert "◒ 等待确认…" in status_lines(capture[0])[0]
        assert input_line(capture[0]) == f"{CONFIRM_PROMPT}▌"
        assert tui._screen_state == "idle"
        assert input_line(snapshot(tui)) == "› ▌"


@pytest.mark.parametrize("trigger", ["eof", "keyboard-interrupt"])
async def test_screen_confirm_reader_errors_deny(tmp_path: Path, trigger: str) -> None:
    """确认阶段读取按键遇 EOFError 或 SIGINT 的 KeyboardInterrupt 均拒绝。"""
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)

        def failing_reader() -> str:
            """模拟 EOF 或空闲/确认阶段的 Ctrl+C 中断。"""
            if trigger == "eof":
                raise EOFError
            raise KeyboardInterrupt

        tui._key_reader = failing_reader
        assert (
            await tui.ask_confirm(make_write_spec(), {"path": "a.txt", "content": "x"})
            is False
        )
        assert tui._screen_state == "idle"
        assert input_line(snapshot(tui)) == "› ▌"


@pytest.mark.parametrize(
    "deny_key",
    ["n", KEY_ESC, KEY_CTRL_C, KeyboardInterrupt()],
    ids=["n", "esc", "ctrl-c", "keyboard-interrupt"],
)
async def test_screen_write_tool_denied_does_not_write(
    tmp_path: Path, deny_key: str | BaseException
) -> None:
    """确认拒绝（n/ESC/Ctrl+C/SIGINT）：写文件不落盘，deleted 块渲染为失败块。"""
    call = ToolCall(
        id="c1",
        name="file_write",
        arguments='{"path": "notes.txt", "content": "你好"}',
    )
    scripts = [
        stream_script(
            texts=("准备写文件。",), tool_calls=(call,), usage=make_usage(10, 5)
        ),
        stream_script(texts=("写入已取消。",), usage=make_usage(10, 5)),
    ]
    waiting: list[str] = []
    with screen_harness(tmp_path, scripts=scripts, keys=[deny_key]) as h:
        tui = h.tui
        tui._init_screen_session(None)

        def capture_on_read() -> None:
            """确认等待按键前拍下界面快照。"""
            waiting.append(snapshot(tui))

        h.keys.on_read = capture_on_read
        await press(tui, *"写文件")
        assert await press(tui, KEY_ENTER) is None
        snap = snapshot(tui)
        written = (h.config.workspace / "notes.txt").exists()
        logs = h.store.get_tool_logs(h.store.list_conversations()[0].id)
        assert written is False
        assert len(waiting) == 1
        assert "◒ 等待确认…" in status_lines(waiting[0])[0]
        assert "允许执行? [y/N]" in input_line(waiting[0])
        assert "✗ file_write" in snap
        assert "用户拒绝执行写工具：file_write" in snap
        assert "status=denied" in snap
        assert "写入已取消。" in snap
        assert "● 就绪" in status_lines(snap)[0]
        assert "累计 token 30" in status_lines(snap)[1]
        assert logs[0].status == "denied"
        assert await type_and_submit(tui, "/exit") == 0


async def test_screen_write_tool_allowed_writes_file(tmp_path: Path) -> None:
    """确认 y：写工具落盘，工具块与最终回答进入对话区。"""
    call = ToolCall(
        id="c1",
        name="file_write",
        arguments='{"path": "notes.txt", "content": "你好"}',
    )
    scripts = [
        stream_script(tool_calls=(call,), usage=make_usage(10, 5)),
        stream_script(texts=("写入完成。",), usage=make_usage(10, 5)),
    ]
    with screen_harness(tmp_path, scripts=scripts, keys=["y"]) as h:
        tui = h.tui
        tui._init_screen_session(None)
        await press(tui, *"写文件")
        assert await press(tui, KEY_ENTER) is None
        snap = snapshot(tui)
        content = (h.config.workspace / "notes.txt").read_text(encoding="utf-8")
        logs = h.store.get_tool_logs(h.store.list_conversations()[0].id)
        assert content == "你好"
        assert "[确认] 工具 file_write 请求执行：" in snap
        assert "⏺ file_write" in snap
        assert "写入完成。" in snap
        assert "● 就绪" in status_lines(snap)[0]
        assert "累计 token 30" in status_lines(snap)[1]
        assert logs[0].status == "ok"
        assert await type_and_submit(tui, "/exit") == 0


# ---------------------------------------------------------------------------
# 斜杠命令
# ---------------------------------------------------------------------------


async def test_screen_tools_command_renders_table_block(tmp_path: Path) -> None:
    """/tools 以表格块加入对话区，列出名称/描述/权限/超时；不调用模型。"""
    with screen_harness(tmp_path, registry=make_custom_registry()) as h:
        tui = h.tui
        tui._init_screen_session(None)
        assert await type_and_submit(tui, "/tools") is None
        snap = snapshot(tui)
        assert "可用工具" in snap
        for expected in (
            "名称",
            "描述",
            "权限",
            "超时",
            "alpha",
            "beta",
            "读取测试文件",
            "写入测试文件",
            "read",
            "write",
            "5 秒",
            "30 秒",
        ):
            assert expected in snap
        assert h.model.calls == []
        assert "● 就绪" in status_lines(snap)[0]
        assert input_line(snap) == "› ▌"
        assert await type_and_submit(tui, "/exit") == 0


async def test_screen_tools_real_registry_scrolls_up_to_title(tmp_path: Path) -> None:
    """真实 7 工具表格高于视口：底部自动跟随，PgUp 后可见表头与 calculator。"""
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)
        assert await type_and_submit(tui, "/tools") is None
        bottom = snapshot(tui)
        assert "sql_query" in bottom or "shell" in bottom
        await press(tui, KEY_PAGE_UP)
        top = snapshot(tui)
        assert "可用工具" in top
        assert "calculator" in top
        assert h.model.calls == []


async def test_screen_thinking_command_shows_switches_and_rejects(
    tmp_path: Path,
) -> None:
    """/thinking 无参显示、带参切换并即时更新状态栏；非法档位虚线错误提示且不改档位。"""
    with screen_harness(tmp_path, keys=[]) as h:
        tui = h.tui
        tui._init_screen_session(None)
        assert await type_and_submit(tui, "/thinking") is None
        snap = snapshot(tui)
        assert "当前思考档位：high" in snap
        assert "思考 high" in status_lines(snap)[0]
        assert await type_and_submit(tui, "/thinking low") is None
        snap = snapshot(tui)
        assert "思考档位已切换为：low" in snap
        assert "思考 low" in status_lines(snap)[0]
        assert tui.agent.thinking == "low"
        assert await type_and_submit(tui, "/thinking") is None
        assert "当前思考档位：low" in snapshot(tui)
        assert await type_and_submit(tui, "/thinking turbo") is None
        snap = snapshot(tui)
        assert "错误：思考档位无效：turbo（可选：low/high/max）" in snap
        assert "思考 low" in status_lines(snap)[0]
        assert h.model.calls == []
        assert await type_and_submit(tui, "/exit") == 0


async def test_screen_compact_success_and_continue(tmp_path: Path) -> None:
    """/compact 成功：提示文案、DB 替换为 system 摘要 + 最近组、后续任务沿用摘要。"""
    session_id = "compact123456"
    summary_text = "较早对话的摘要"
    seed_session(
        tmp_path,
        session_id,
        [
            {"role": "user", "content": "问题一"},
            {"role": "assistant", "content": "回答一"},
            {"role": "user", "content": "问题二"},
            {"role": "assistant", "content": "回答二"},
            {"role": "user", "content": "最近问题"},
            {"role": "assistant", "content": "最近回答"},
        ],
    )
    scripts = [stream_script(texts=("继续回答。",), usage=make_usage(5, 5))]
    with screen_harness(
        tmp_path,
        scripts=scripts,
        complete_script=[summary_text],
    ) as h:
        tui = h.tui
        tui._init_screen_session(session_id)
        initial = snapshot(tui)
        assert "› 问题一" in initial
        assert "› 最近问题" in initial
        assert await type_and_submit(tui, "/compact") is None
        after_compact = snapshot(tui)
        assert "已把 4 条消息压缩为 7 字摘要" in after_compact
        stored = h.store.load_messages(session_id)
        assert stored == [
            {"role": "system", "content": summary_text},
            {"role": "user", "content": "最近问题"},
            {"role": "assistant", "content": "最近回答"},
        ]
        # 压缩后的会话继续对话：请求带 system 摘要 + 最近组 + 新问题。
        assert await type_and_submit(tui, "继续问") is None
        snap = snapshot(tui)
        assert "› 继续问" in snap
        assert "继续回答。" in snap
        assert "累计 token 10" in status_lines(snap)[1]
        request = h.model.calls[0]
        assert request[1] == {"role": "system", "content": summary_text}
        assert request[2] == {"role": "user", "content": "最近问题"}
        assert request[-1] == {"role": "user", "content": "继续问"}
        assert await type_and_submit(tui, "/exit") == 0


async def test_screen_compact_without_session_and_single_group(tmp_path: Path) -> None:
    """/compact 无当前会话提示无内容；只有一组历史提示无需压缩且不调用 complete。"""
    scripts = [stream_script(texts=("唯一回答。",), usage=make_usage(5, 5))]
    with screen_harness(tmp_path, scripts=scripts, complete_script=[]) as h:
        tui = h.tui
        tui._init_screen_session(None)
        assert await type_and_submit(tui, "/compact") is None
        assert "当前没有可压缩的会话。" in snapshot(tui)
        assert h.model.complete_calls == []
        assert await type_and_submit(tui, "唯一问题") is None
        assert "唯一回答。" in snapshot(tui)
        assert await type_and_submit(tui, "/compact") is None
        assert "无需压缩：没有更早的消息。" in snapshot(tui)
        assert h.model.complete_calls == []
        assert await type_and_submit(tui, "/exit") == 0


@pytest.mark.parametrize(
    ("complete_script", "expected"),
    [
        ([], "生成摘要失败"),
        (["   "], "空摘要"),
    ],
    ids=["complete-exhausted", "empty-summary"],
)
async def test_screen_compact_model_error_keeps_loop(
    tmp_path: Path, complete_script: list[str], expected: str
) -> None:
    """/compact 遇到 ModelError：虚线错误块提示、存储不变、继续输入循环。"""
    session_id = "compact-error1"
    original = [
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "旧回答"},
        {"role": "user", "content": "最近问题"},
        {"role": "assistant", "content": "最近回答"},
    ]
    seed_session(tmp_path, session_id, original)
    with screen_harness(tmp_path, scripts=[], complete_script=complete_script) as h:
        tui = h.tui
        tui._init_screen_session(session_id)
        assert await type_and_submit(tui, "/compact") is None
        snap = snapshot(tui)
        assert "错误（model_error）：" in snap
        assert expected in snap
        assert h.store.load_messages(session_id) == original
        assert "● 就绪" in status_lines(snap)[0]
        assert await type_and_submit(tui, "/exit") == 0


async def test_screen_compacting_state_snapshot(tmp_path: Path) -> None:
    """压缩等待期间状态栏显示“◒ 压缩上下文…”，输入框显示压缩提示。"""
    session_id = "compact-state1"
    seed_session(
        tmp_path,
        session_id,
        [
            {"role": "user", "content": "旧问题"},
            {"role": "assistant", "content": "旧回答"},
            {"role": "user", "content": "最近问题"},
            {"role": "assistant", "content": "最近回答"},
        ],
    )
    tui_ref: list[TUI] = []
    model = CaptureCompleteModel("压缩后的摘要文本", tui_ref)
    with screen_harness(tmp_path, model=model) as h:
        tui_ref.append(h.tui)
        tui = h.tui
        tui._init_screen_session(session_id)
        assert await type_and_submit(tui, "/compact") is None
        assert len(model.snapshots) == 1
        waiting = model.snapshots[0]
        assert "◒ 压缩上下文…" in status_lines(waiting)[0]
        assert input_line(waiting) == SCREEN_COMPACT_INPUT_HINT
        after = snapshot(tui)
        assert "已把 2 条消息压缩为 8 字摘要" in after
        assert "● 就绪" in status_lines(after)[0]
        assert input_line(after) == "› ▌"


async def test_screen_clear_resets_view_session_and_tokens(tmp_path: Path) -> None:
    """/clear：清空视图回欢迎页、session_id=None、轮次/token 归零；不删 DB。"""
    scripts = [
        stream_script(texts=("第一次回答。",), usage=make_usage(5, 5)),
        stream_script(texts=("第二次回答。",), usage=make_usage(5, 5)),
    ]
    with screen_harness(tmp_path, scripts=scripts, keys=[]) as h:
        tui = h.tui
        tui._init_screen_session(None)
        assert await type_and_submit(tui, "第一问") is None
        before = snapshot(tui)
        assert "› 第一问" in before
        assert "第一次回答。" in before
        assert tui._session_id is not None
        first_session = tui._session_id
        assert "累计 token 10" in status_lines(before)[1]

        assert await type_and_submit(tui, "/clear") is None
        after_clear = snapshot(tui)
        assert CLEAR_HINT in after_clear
        assert "第一问" not in after_clear
        assert "第一次回答。" not in after_clear
        assert "█████" in after_clear
        assert "/tools" in after_clear
        assert tui._session_id is None
        assert tui._total_tokens == 0
        assert tui._turn == 0
        assert tui._scroll_offset == 0
        assert "● 就绪" in status_lines(after_clear)[0]
        assert "会话累计 token 0" in status_lines(after_clear)[1]
        assert len(h.store.list_conversations()) == 1

        assert await type_and_submit(tui, "第二问") is None
        second = snapshot(tui)
        assert "› 第二问" in second
        assert "第二次回答。" in second
        assert "第一次回答。" not in second
        assert tui._session_id is not None
        assert tui._session_id != first_session
        assert "会话累计 token 10" in status_lines(second)[1]
        assert len(h.store.list_conversations()) == 2
        assert all(
            "第一问" not in str(message.get("content", ""))
            for message in h.model.calls[1]
        )
        assert await type_and_submit(tui, "/exit") == 0


async def test_screen_unknown_command_only_hints_and_loop_continues(
    tmp_path: Path,
) -> None:
    """未知斜杠命令只在对话区提示（含 /compact），不调用模型并继续循环。"""
    with screen_harness(tmp_path, keys=[]) as h:
        tui = h.tui
        tui._init_screen_session(None)
        assert await type_and_submit(tui, "/unknown") is None
        snap = snapshot(tui)
        assert "未识别的命令：/unknown" in snap
        assert "/compact" in snap
        assert h.model.calls == []
        assert "● 就绪" in status_lines(snap)[0]
        assert await type_and_submit(tui, "/exit") == 0


# ---------------------------------------------------------------------------
# 滚动、自动跟随与历史恢复
# ---------------------------------------------------------------------------


async def test_screen_scroll_page_scroll_and_auto_follow(tmp_path: Path) -> None:
    """PgUp/PgDn 翻页；底部自动跟随新内容；上滚后新内容不抢焦点；提交回底。"""
    session_id = "scroll1234567"
    seed_long_history(tmp_path, session_id, pairs=30)
    scripts = [stream_script(texts=("新回答。",), usage=make_usage(5, 5))]
    with screen_harness(tmp_path, scripts=scripts) as h:
        tui = h.tui
        tui._init_screen_session(session_id)
        initial = snapshot(tui)
        assert "› 问题30" in initial
        assert "回答30" in initial
        assert "问题01" not in initial

        await press(tui, KEY_PAGE_UP)
        assert tui._scroll_offset == 24
        up = snapshot(tui)
        assert "回答30" not in up
        assert "问题19" in up
        await press(tui, KEY_PAGE_DOWN)
        assert tui._scroll_offset == 0
        assert "回答30" in snapshot(tui)

        # 位于底部：新事件到达时自动跟随，最新内容可见。
        tui._handle_event(make_event("message", {"delta": "新内容"}, turn=1, seq=1))
        assert "新内容" in snapshot(tui)
        # 上滚后：新事件不改变滚动偏移，新内容不在当前视口内。
        await press(tui, KEY_PAGE_UP)
        assert tui._scroll_offset == 24
        tui._handle_event(make_event("message", {"delta": "更多内容"}, turn=1, seq=2))
        assert tui._scroll_offset == 24
        scrolled = snapshot(tui)
        assert "新内容更多内容" not in scrolled
        assert "回答30" not in scrolled
        await press(tui, KEY_PAGE_DOWN)
        assert tui._scroll_offset == 0
        assert "新内容更多内容" in snapshot(tui)

        # 上滚状态下提交新输入：回到最底部并显示新回答。
        await press(tui, KEY_PAGE_UP)
        assert tui._scroll_offset == 24
        assert await type_and_submit(tui, "新问题") is None
        assert tui._scroll_offset == 0
        final = snapshot(tui)
        assert "› 新问题" in final
        assert "新回答。" in final
        assert "累计 token 10" in status_lines(final)[1]


async def test_screen_mouse_wheel_scrolls_context(tmp_path: Path) -> None:
    """滚轮上滚看更早上下文、下滚回底；与 PgUp/PgDn 共用 clamp（Windows 滚轮）。"""
    session_id = "wheel12345678"
    seed_long_history(tmp_path, session_id, pairs=30)
    with screen_harness(tmp_path, keys=[]) as h:
        tui = h.tui
        tui._init_screen_session(session_id)
        assert tui._scroll_offset == 0
        await press(tui, KEY_WHEEL_UP)
        assert tui._scroll_offset == 3
        assert "回答30" not in snapshot(tui)
        await press(tui, KEY_WHEEL_UP)
        assert tui._scroll_offset == 6
        await press(tui, KEY_WHEEL_DOWN)
        assert tui._scroll_offset == 3
        await press(tui, KEY_WHEEL_DOWN)
        await press(tui, KEY_WHEEL_DOWN)
        assert tui._scroll_offset == 0
        assert "回答30" in snapshot(tui)


async def test_screen_restore_history_skips_tool_system_and_reasoning(
    tmp_path: Path,
) -> None:
    """历史回放：用户与助手正文作为块；跳过工具/系统/推理，方括号原样显示。"""
    session_id = "restore12345"
    seed_session(
        tmp_path,
        session_id,
        [
            {"role": "system", "content": "系统摘要不应显示"},
            {"role": "user", "content": "旧问题一"},
            {
                "role": "assistant",
                "content": "**旧回答**一",
                "reasoning_content": "隐藏推理",
            },
            {"role": "tool", "tool_call_id": "c1", "content": "工具输出不应显示"},
            {"role": "user", "content": "带 [bold]方括号[/bold] 的问题"},
            {"role": "assistant", "content": "旧回答二"},
        ],
    )
    with screen_harness(tmp_path, keys=[]) as h:
        tui = h.tui
        tui._init_screen_session(session_id)
        snap = snapshot(tui)
        assert "› 旧问题一" in snap
        assert "旧回答一" in snap
        assert "**旧回答**" not in snap
        assert "› 带 [bold]方括号[/bold] 的问题" in snap
        assert "旧回答二" in snap
        assert "系统摘要不应显示" not in snap
        assert "工具输出不应显示" not in snap
        assert "隐藏推理" not in snap
        assert snap.index("› 旧问题一") < snap.index("旧回答一")
        assert snap.index("旧回答一") < snap.index("› 带 [bold]方括号[/bold] 的问题")


# ---------------------------------------------------------------------------
# 完整 run()：Live 备用屏幕、确认流程、退出与终端恢复
# ---------------------------------------------------------------------------


async def test_screen_run_direct_answer_streams_and_exits_zero(tmp_path: Path) -> None:
    """完整 run()：回车提交 → FakeModel 流式回答 → /exit 返回 0，备用屏幕恢复。"""
    scripts = [
        stream_script(
            reasoning=("先想一想",),
            texts=("你好，", "我是**助手**。"),
            usage=make_usage(10, 5),
        )
    ]
    full_keys = ["你好", KEY_ENTER, "/exit", KEY_ENTER]
    with screen_harness(tmp_path, scripts=scripts, keys=full_keys) as h:
        tui = h.tui
        snapshots: list[str] = []
        h.keys.on_read = lambda: snapshots.append(snapshot(tui))
        code = await asyncio.wait_for(tui.run(), timeout=10)
        out = h.output.getvalue()
        stored = h.store.load_messages(h.store.list_conversations()[0].id)
    assert code == 0
    assert tui._screen_live is None
    assert "\x1b[?1049h" in out
    assert "\x1b[?1049l" in out
    assert "\x1b[?25h" in out
    assert "TTG AGENT 0.1.0 │ 模型 fake-model" in out
    assert "先想一想" in out
    assert "你好，我是助手。" in out
    # 快照：初始就绪与欢迎页 → 输入框回显 → 回答与 token 状态。
    assert "● 就绪" in status_lines(snapshots[0])[0]
    assert "/compact" in snapshots[0]
    assert "› 你好▌" in input_line(snapshots[2])
    done_snap = snapshots[3]
    assert "● 就绪" in status_lines(done_snap)[0]
    assert "轮次 0" in status_lines(done_snap)[1]
    assert "会话累计 token 15" in status_lines(done_snap)[1]
    assert "你好，我是助手。" in done_snap
    assert "**助手**" not in done_snap
    assert "先想一想" in done_snap
    assert [message["role"] for message in stored] == ["user", "assistant"]


async def test_screen_run_tool_confirm_yes_and_exit(tmp_path: Path) -> None:
    """完整 run()：写工具确认 y → 落盘、等待确认画面、工具块与退出清理。"""
    call = ToolCall(
        id="c1",
        name="file_write",
        arguments='{"path": "notes.txt", "content": "你好"}',
    )
    scripts = [
        stream_script(
            texts=("准备写文件。",), tool_calls=(call,), usage=make_usage(10, 5)
        ),
        stream_script(texts=("写入完成。",), usage=make_usage(10, 5)),
    ]
    full_keys = ["写文件", KEY_ENTER, "y", "/exit", KEY_ENTER]
    with screen_harness(tmp_path, scripts=scripts, keys=full_keys) as h:
        tui = h.tui
        snapshots: list[str] = []
        h.keys.on_read = lambda: snapshots.append(snapshot(tui))
        code = await asyncio.wait_for(tui.run(), timeout=10)
        out = h.output.getvalue()
        written = (h.config.workspace / "notes.txt").read_text(encoding="utf-8")
        logs = h.store.get_tool_logs(h.store.list_conversations()[0].id)
    assert code == 0
    assert written == "你好"
    assert tui._screen_live is None
    assert "\x1b[?1049h" in out
    assert "\x1b[?1049l" in out
    assert "\x1b[?25h" in out
    assert "允许执行? [y/N]" in out
    assert "[确认] 工具 file_write 请求执行：" in out
    assert "⏺ file_write" in out
    assert "写入完成。" in out
    assert logs[0].status == "ok"
    waiting = [snap for snap in snapshots if "◒ 等待确认…" in status_lines(snap)[0]]
    assert len(waiting) >= 1
    assert "允许执行? [y/N]" in input_line(waiting[0])
    assert '{"path": "notes.txt", "content": "你好"}' in waiting[0]


async def test_screen_run_restores_history_and_scrolls(tmp_path: Path) -> None:
    """完整 run() 恢复 --session 历史并回放：PgUp/PgDn 滚动后 /exit 返回 0。"""
    session_id = "restorelong1"
    seed_long_history(tmp_path, session_id, pairs=30)
    full_keys = [KEY_PAGE_UP, KEY_PAGE_DOWN, "/exit", KEY_ENTER]
    with screen_harness(tmp_path, keys=full_keys) as h:
        tui = h.tui
        snapshots: list[str] = []
        h.keys.on_read = lambda: snapshots.append(snapshot(tui))
        code = await asyncio.wait_for(tui.run(session_id=session_id), timeout=10)
        out = h.output.getvalue()
    assert code == 0
    assert tui._screen_live is None
    assert "\x1b[?1049l" in out
    assert "› 问题30" in snapshots[0]
    assert "回答30" in snapshots[0]
    assert "问题01" not in snapshots[0]
    assert "回答30" not in snapshots[1]
    assert "问题19" in snapshots[1]
    assert "回答30" in snapshots[2]


async def test_screen_run_confirm_denied_with_escape_and_exit(tmp_path: Path) -> None:
    """完整 run()：确认 ESC 拒绝 → 文件不落盘、渲染失败块、最终回答与退出 0。"""
    call = ToolCall(
        id="c1",
        name="file_write",
        arguments='{"path": "notes.txt", "content": "你好"}',
    )
    scripts = [
        stream_script(tool_calls=(call,), usage=make_usage(10, 5)),
        stream_script(texts=("已取消写入。",), usage=make_usage(10, 5)),
    ]
    full_keys = ["写文件", KEY_ENTER, KEY_ESC, "/exit", KEY_ENTER]
    with screen_harness(tmp_path, scripts=scripts, keys=full_keys) as h:
        tui = h.tui
        code = await asyncio.wait_for(tui.run(), timeout=10)
        out = h.output.getvalue()
        written = (h.config.workspace / "notes.txt").exists()
        logs = h.store.get_tool_logs(h.store.list_conversations()[0].id)
    assert code == 0
    assert written is False
    assert tui._screen_live is None
    assert "✗ file_write" in out
    assert "status=denied" in out
    assert "已取消写入。" in out
    assert logs[0].status == "denied"


@pytest.mark.parametrize(
    "keys",
    [
        [KEY_CTRL_C],
        [KEY_CTRL_D],
        [],
        [KeyboardInterrupt()],
    ],
    ids=["ctrl-c", "ctrl-d", "eof", "keyboard-interrupt"],
)
async def test_screen_run_exit_triggers_clean_cleanup(
    tmp_path: Path, keys: list[str | BaseException]
) -> None:
    """Ctrl+C / Ctrl+D 空行 / EOF / 空闲 KeyboardInterrupt：返回 0 并恢复终端。"""
    with screen_harness(tmp_path, keys=keys) as h:
        tui = h.tui
        code = await asyncio.wait_for(tui.run(), timeout=10)
        out = h.output.getvalue()
    assert code == 0
    assert tui._screen_live is None
    assert "\x1b[?1049h" in out
    assert "\x1b[?1049l" in out
    assert "\x1b[?25h" in out
    assert h.model.calls == []


async def test_screen_idle_sigint_handler_exits_zero(tmp_path: Path) -> None:
    """空闲按键等待时触发 SIGINT 处理函数：抛 KeyboardInterrupt，run 返回 0 并清理。"""
    with screen_harness(tmp_path) as h:
        tui = h.tui

        def interrupt_reader() -> str:
            """模拟空闲阶段按下 Ctrl+C 时 SIGINT 处理器抛出 KeyboardInterrupt。"""
            tui._handle_sigint(signal.SIGINT, None)
            return ""

        tui._key_reader = interrupt_reader
        code = await asyncio.wait_for(tui.run(), timeout=10)
        out = h.output.getvalue()
    assert code == 0
    assert tui._screen_live is None
    assert "\x1b[?1049l" in out
    assert "\x1b[?25h" in out


async def test_screen_run_exception_restores_terminal(tmp_path: Path) -> None:
    """按键读取抛非预期异常：异常向上传播，但 Live 仍停止并恢复终端。"""
    with screen_harness(tmp_path, keys=[RuntimeError("键盘读取失败")]) as h:
        tui = h.tui
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(tui.run(), timeout=10)
        out = h.output.getvalue()
    assert tui._screen_live is None
    assert "\x1b[?1049h" in out
    assert "\x1b[?1049l" in out
    assert "\x1b[?25h" in out


async def test_screen_ctrl_d_ignored_when_input_not_empty(tmp_path: Path) -> None:
    """Ctrl+D 在输入非空时忽略；Ctrl+C 仍退出返回 0。"""
    with screen_harness(tmp_path, keys=["a", KEY_CTRL_D, KEY_CTRL_C]) as h:
        tui = h.tui
        snapshots: list[str] = []
        h.keys.on_read = lambda: snapshots.append(snapshot(tui))
        code = await asyncio.wait_for(tui.run(), timeout=10)
    assert code == 0
    assert "› a▌" in input_line(snapshots[1])


async def test_screen_run_quit_alias_returns_zero(tmp_path: Path) -> None:
    """/quit 与 /exit 等价：返回 0 并恢复终端。"""
    with screen_harness(tmp_path, keys=["/quit", KEY_ENTER]) as h:
        tui = h.tui
        code = await asyncio.wait_for(tui.run(), timeout=10)
        out = h.output.getvalue()
    assert code == 0
    assert tui._screen_live is None
    assert "\x1b[?1049l" in out
    assert "\x1b[?25h" in out


async def test_screen_missing_session_returns_one_without_alt_screen(
    tmp_path: Path,
) -> None:
    """恢复不存在的会话：打印错误并返回 1，不进入备用屏幕、不读取按键。"""
    with screen_harness(tmp_path, keys=[]) as h:
        code = await asyncio.wait_for(h.tui.run(session_id="missing-1"), timeout=10)
        out = h.output.getvalue()
    assert code == 1
    assert "错误：会话不存在：missing-1" in out
    assert "\x1b[?1049h" not in out
    assert h.tui._screen_live is None
    assert h.keys.reads == 0
    assert h.model.calls == []


async def test_screen_run_busy_input_hint_during_task(tmp_path: Path) -> None:
    """任务运行期间输入框显示禁用提示（不读取普通按键）。"""
    in_stream: list[str] = []
    holder: list[TUI] = []

    class CaptureBusyModel:
        """在流式响应中拍下运行中界面快照的假模型。"""

        def __init__(self) -> None:
            """初始化请求记录与思考档位。"""
            self.calls: list[list[dict[str, Any]]] = []
            self.thinking = "high"

        async def stream(
            self,
            messages: list[dict[str, Any]],
            tool_schemas: list[dict[str, Any]],
        ) -> AsyncIterator[StreamItem]:
            """记录请求并拍下运行中（输入框禁用）的画面快照。"""
            self.calls.append(messages)
            in_stream.append(holder[0].render_screen_text())
            yield StreamItem(kind="text", text="回答。")
            yield StreamItem(kind="end", usage=make_usage(5, 5), finish_reason="stop")

    model = CaptureBusyModel()
    full_keys = ["任务", KEY_ENTER, "/exit", KEY_ENTER]
    with screen_harness(tmp_path, model=model, keys=full_keys) as h:
        holder.append(h.tui)
        code = await asyncio.wait_for(h.tui.run(), timeout=10)
    assert code == 0
    assert len(in_stream) == 1
    busy = in_stream[0]
    assert SCREEN_BUSY_INPUT_HINT in input_line(busy)
    assert "◐ 思考中…" in status_lines(busy)[0]
    assert len(model.calls) == 1


def test_screen_full_mode_warning_visible_in_welcome_and_after_reset(
    tmp_path: Path,
) -> None:
    """Full 权限模式在备用屏幕内仍能看到警告块（欢迎页与 /clear 重置后）。"""
    config = make_config(tmp_path, mode="full")
    with screen_harness(tmp_path, config=config) as h:
        h.tui._init_screen_session(None)
        assert "权限模式 full" in h.tui.render_screen_text()
        h.tui._reset_view()
        assert "权限模式 full" in h.tui.render_screen_text()


# ---------------------------------------------------------------------------
# AALTO 双色视觉：底 coat、反转、虚线与整屏纪律
# ---------------------------------------------------------------------------


async def test_screen_field_coat_covers_blank_segments(tmp_path: Path) -> None:
    """全屏底 coat：空白/padding 段都带背景色（FIELD 或反转 INK），无终端默认底缝隙。"""
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)
        console, buffer = _truecolor_console()
        options = console.options.update_height(30)
        segments = list(console.render(tui._render_screen_coat(), options))
        blank = [
            s for s in segments if s.text and not s.text.strip() and "\n" not in s.text
        ]
        assert blank
        bgs: set[ColorTriplet] = set()
        for s in blank:
            # 无默认底缝隙：每个空白段都带背景色
            assert s.style is not None and s.style.bgcolor is not None
            bgs.add(s.style.bgcolor.get_truecolor())
        assert Color.parse(FIELD).get_truecolor() in bgs
        console.print(tui._render_screen_coat())
        assert "48;2;89;62;255" in buffer.getvalue()  # 整屏 ANSI 含 FIELD 底


async def test_screen_user_block_inverted_full_width(tmp_path: Path) -> None:
    """用户块整行反转：ink 底 field 字加粗，padding 也反转铺满整行宽。"""
    scripts = [stream_script(texts=("回答。",), usage=make_usage(5, 5))]
    with screen_harness(tmp_path, scripts=scripts) as h:
        tui = h.tui
        tui._init_screen_session(None)
        assert await type_and_submit(tui, "你好") is None
        user_blocks = [b for b in tui._blocks if b.kind == "user"]
        assert user_blocks
        lines = tui._block_lines(user_blocks[0], 100)
        ink = Color.parse(INK).get_truecolor()
        field = Color.parse(FIELD).get_truecolor()
        for line in lines:
            assert sum(cell_len(s.text) for s in line) == 100  # 铺满整行宽
            for s in line:
                assert s.style is not None
                assert s.style.bgcolor is not None
                assert s.style.bgcolor.get_truecolor() == ink
                assert s.style.color is not None
                assert s.style.color.get_truecolor() == field
        console, buffer = _truecolor_console()
        console.print(tui._render_screen_coat())
        assert "48;2;255;205;216" in buffer.getvalue()  # 整屏 ANSI 含反转 ink 底


async def test_screen_confirm_input_inverted_with_visible_border(
    tmp_path: Path,
) -> None:
    """确认输入框：内容反转 ink 底 field 字、内边距 ink 底，边框 INK 紫底可见。"""
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)
        tui._confirm_prompt = True
        console, buffer = _truecolor_console()
        console.print(tui._render_input())
        ansi = buffer.getvalue()
        # 边框 INK 紫底（不被 ink 底吞没）
        assert "38;2;255;205;216;48;2;89;62;255" in ansi
        # 内容反转 field 字 ink 底
        assert "38;2;89;62;255;48;2;255;205;216" in ansi
        assert "允许执行? [y/N]" in tui.render_screen_text()


async def test_screen_error_block_dashed_border(tmp_path: Path) -> None:
    """错误块虚线框：┄/┆ 虚线字符 + INK_40 边框 + INK 字。"""
    with screen_harness(tmp_path) as h:
        tui = h.tui
        tui._init_screen_session(None)
        tui._handle_event(
            make_event(
                "error",
                {"code": "model_error", "message": "模型请求失败"},
                turn=1,
                seq=1,
            )
        )
        snap = snapshot(tui)
        assert "┄" in snap and "┆" in snap
        assert "错误（model_error）：模型请求失败" in snap
        console, buffer = _truecolor_console()
        console.print(tui._render_screen_coat())
        assert "38;2;155;119;239" in buffer.getvalue()  # INK_40 边框


async def test_screen_two_color_discipline_full_frame(tmp_path: Path) -> None:
    """整屏双色纪律：用户块/工具块/Markdown/错误同帧，真彩只来自调色板，无 dim。"""
    # 对话块经 tui.console 预渲染，故须带 TTG_THEME（与生产一致）让 Markdown 走 ink 系。
    console, buffer = _truecolor_console()
    with screen_harness(tmp_path, console=console) as h:
        tui = h.tui
        tui._init_screen_session(None)
        tui._append_block(Text("› 用户问题", style=INVERTED), kind="user")
        tui._append_block(
            Group(
                *build_tool_block(
                    name="calculator",
                    arguments={"expression": "1+1"},
                    ok=True,
                    status="ok",
                    output="2",
                    elapsed_ms=3,
                )
            )
        )
        tui._append_block(_markdown("回答**粗体**与`代码`\n\n```python\nx = 1\n```"))
        tui._append_block(_error_panel("错误（model_error）：模型请求失败"))
        tui._screen_state = "thinking"
        console.print(tui._render_screen_coat())
        ansi = buffer.getvalue()
        assert _ansi_truecolors(ansi) <= _palette()
        attrs = _sgr_attributes(ansi)
        assert "2" not in attrs  # 无 dim 弱显
        standard = {
            str(n)
            for n in (*range(30, 38), *range(40, 48), *range(90, 98), *range(100, 108))
        }
        assert not (attrs & standard)  # 无标准 16 色状态色
