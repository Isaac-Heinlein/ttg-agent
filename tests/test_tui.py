"""P2b/P3 rich TUI 单测：字符画、状态栏、流式/Markdown 定稿、工具块、斜杠命令与取消。

全部测试使用假模型与注入的输入脚本；输出写入非终端 Console（固定宽度 100、
关闭颜色），不依赖真实终端、不访问网络、不读取真实 ``.env``。运行中 Ctrl+C
通过调用已安装的 SIGINT 处理函数（触发 ``agent.cancel()`` 与 ``done(cancelled)``）
来模拟，外部取消才用 ``task.cancel()``，不向 pytest 进程发送真实信号。
Live 区域在非终端 Console 下不输出内容，因此流式状态语义用事件处理与纯格式
函数单独断言，最终输出用 StringIO 断言。
"""

from __future__ import annotations

import asyncio
import io
import json
import re
import signal
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeModel, make_usage
from rich.cells import cell_len
from rich.color import Color
from rich.color_triplet import ColorTriplet
from rich.console import Console, Group
from rich.style import Style

from agent.config import Config
from agent.events import Event
from agent.executor import Executor
from agent.loop import Agent
from agent.model import StreamItem, ToolCall
from agent.registry import ToolRegistry, ToolSpec, discover_tools
from agent.storage import SQLiteStore
from agent.tui import (
    ARG_SUMMARY_LIMIT,
    BANNER,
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
    INPUT_PROMPT,
    INV_55,
    INV_70,
    INVERTED,
    TOOL_RESULT_LINES,
    TTG_THEME,
    TUI,
    VERSION_LINE,
    _markdown,
    banner_lines,
    build_tool_block,
    build_tools_table,
    build_welcome_lines,
    format_arguments_summary,
    format_confirm_message,
    format_error_message,
    format_status_bar,
    usage_total_tokens,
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


def make_console(width: int = 100) -> tuple[Console, io.StringIO]:
    """构造非终端 Console：固定宽度、关闭颜色，输出写入 StringIO。"""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        force_terminal=False,
        width=width,
        color_system=None,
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


class ScriptedReader:
    """按脚本返回输入行或抛出异常，并记录每次传入的提示符。"""

    def __init__(self, script: Sequence[str | BaseException]) -> None:
        """保存脚本并初始化提示符记录。"""
        self._script = list(script)
        self.prompts: list[str] = []

    def __call__(self, prompt: str) -> str:
        """记录提示符后返回下一项；脚本为空时抛出 EOFError。"""
        self.prompts.append(prompt)
        if not self._script:
            raise EOFError
        item = self._script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class BlockingModel:
    """一直挂起直到被外部取消的假模型，用于验证兜底的 CancelledError 处理。"""

    def __init__(self) -> None:
        """初始化“已开始请求”事件、请求记录与思考档位。"""
        self.started = asyncio.Event()
        self.calls: list[list[dict[str, Any]]] = []
        self.thinking = "high"

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> AsyncIterator[StreamItem]:
        """记录请求、发出开始信号后永久挂起，直到任务被取消。"""
        self.calls.append(messages)
        self.started.set()
        await asyncio.Event().wait()
        yield StreamItem(kind="end", finish_reason="stop")


class InterruptingModel:
    """首轮请求即抛出 KeyboardInterrupt 的假模型，模拟运行中注入的中断。"""

    def __init__(self) -> None:
        """初始化请求记录与思考档位。"""
        self.calls: list[list[dict[str, Any]]] = []
        self.thinking = "high"

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> AsyncIterator[StreamItem]:
        """记录请求后抛出 KeyboardInterrupt，保持异步生成器形态。"""
        self.calls.append(messages)
        raise KeyboardInterrupt
        yield StreamItem(kind="end", finish_reason="stop")


class SignallingModel:
    """在流式响应中触发一次回调的假模型，用于模拟同步阶段的 SIGINT 或外部取消。"""

    def __init__(self) -> None:
        """初始化请求记录、思考档位与流式回调。"""
        self.calls: list[list[dict[str, Any]]] = []
        self.thinking = "high"
        self.on_stream: Callable[[], None] | None = None

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> AsyncIterator[StreamItem]:
        """记录请求、调用回调（若设置）后产出一段正文与结束项。"""
        self.calls.append(messages)
        if self.on_stream is not None:
            self.on_stream()
        yield StreamItem(kind="text", text="完成了。")
        yield StreamItem(kind="end", usage=make_usage(1, 1), finish_reason="stop")


class ControlledModel:
    """先产出一段正文再等待测试放行的假模型，用于模拟运行中 SIGINT 与取消检查点。"""

    def __init__(self) -> None:
        """初始化请求记录、思考档位、已开始事件与放行事件。"""
        self.calls: list[list[dict[str, Any]]] = []
        self.thinking = "high"
        self.started = asyncio.Event()
        self.resume = asyncio.Event()

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> AsyncIterator[StreamItem]:
        """先产出一段正文并通知测试，放行后再产出不应显示的后续内容。"""
        self.calls.append(messages)
        yield StreamItem(kind="text", text="半截回答")
        self.started.set()
        await self.resume.wait()
        yield StreamItem(kind="text", text="不应显示")
        yield StreamItem(kind="end", usage=make_usage(10, 5), finish_reason="stop")


@dataclass
class Harness:
    """一套 TUI 测试装配：界面、假模型、存储、输出缓冲、输入脚本与配置。"""

    tui: TUI
    model: Any
    store: SQLiteStore
    output: io.StringIO
    reader: ScriptedReader
    config: Config


@contextmanager
def harness(
    tmp_path: Path,
    *,
    scripts: list[list[StreamItem]] | None = None,
    complete_script: list[str] | None = None,
    inputs: Sequence[str | BaseException] | None = None,
    model: Any = None,
    config: Config | None = None,
    registry: ToolRegistry | None = None,
    width: int = 100,
) -> Iterator[Harness]:
    """装配一套测试环境（真实 Agent/Executor/SQLiteStore + 假模型/注入输入）。

    退出时关闭 SQLite 连接；``model`` 与 ``scripts``/``complete_script`` 二选一。
    """
    resolved_config = make_config(tmp_path) if config is None else config
    resolved_registry = discover_tools() if registry is None else registry
    if model is None:
        resolved_model: Any = FakeModel(
            [] if scripts is None else scripts,
            complete_script=complete_script,
        )
        # 与生产环境一致：模型适配层的思考档位来自配置。
        resolved_model.thinking = resolved_config.thinking
    else:
        assert scripts is None and complete_script is None, (
            "model 与 scripts/complete_script 不能同时传入"
        )
        resolved_model = model
    console, buffer = make_console(width)
    reader = ScriptedReader([] if inputs is None else inputs)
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
        console=console,
        read_line=reader,
    )
    executor.confirm = tui.ask_confirm
    try:
        yield Harness(
            tui=tui,
            model=resolved_model,
            store=store,
            output=buffer,
            reader=reader,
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
    """构造一条事件，供直接驱动 TUI 事件渲染逻辑的测试使用。"""
    return Event(
        type=event_type,
        session_id=session_id,
        turn=turn,
        seq=seq,
        ts=1_000_000_000_000.0,
        data=data,
    )


def make_write_spec() -> ToolSpec:
    """构造一个写工具定义，供确认回调的单测使用。"""
    return ToolSpec(
        name="file_write",
        description="写入测试文件",
        parameters={"type": "object", "properties": {}},
        timeout=10.0,
        permission="write",
    )


def make_custom_registry() -> ToolRegistry:
    """构造只含两个短描述工具的注册表，便于断言 /tools 的完整描述。"""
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
    """把指定消息写入临时数据库中的某个会话，供恢复类测试使用。"""
    with SQLiteStore(tmp_path / "data" / "agent.db") as store:
        store.ensure_conversation(session_id, "fake-model")
        for message in messages:
            store.append_message(session_id, message)


def _as_style(style: object) -> Style:
    """把 span.style（str 或 Style）规范为 Style，便于断言颜色属性。"""
    return style if isinstance(style, Style) else Style.parse(str(style))


def _is_ink(style: object) -> bool:
    """判断样式前景是否为 INK 主墨（#FFCDD8）。"""
    color = _as_style(style).color
    return (
        color is not None and color.get_truecolor() == Color.parse(INK).get_truecolor()
    )


def _is_ink_bold(style: object) -> bool:
    """判断样式是否为 INK 加粗（失败标记）。"""
    return _is_ink(style) and bool(_as_style(style).bold)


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


def _ansi_fg_bg(ansi: str) -> tuple[set[ColorTriplet], set[ColorTriplet]]:
    """分别提取 ANSI 真彩前景（38）与背景（48）三元组集合。"""
    fg: set[ColorTriplet] = set()
    bg: set[ColorTriplet] = set()
    for match in re.finditer(r"\x1b\[([0-9;]*)m", ansi):
        params = match.group(1).split(";")
        for i, p in enumerate(params):
            if i + 4 < len(params) and params[i + 1] == "2":
                triplet = ColorTriplet(
                    int(params[i + 2]), int(params[i + 3]), int(params[i + 4])
                )
                if p == "38":
                    fg.add(triplet)
                elif p == "48":
                    bg.add(triplet)
    return fg, bg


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


def _truecolor_console(width: int = 100) -> tuple[Console, io.StringIO]:
    """构造真彩 Console（_environ={} 绕过 DSH 进程 NO_COLOR），供颜色断言。"""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        force_terminal=True,
        width=width,
        color_system="truecolor",
        legacy_windows=False,
        _environ={},
    )
    return console, buffer


# ---------------------------------------------------------------------------
# 纯格式函数：字符画、状态栏、参数摘要、工具块与提示文本
# ---------------------------------------------------------------------------


def test_banner_lines_within_60_columns_and_degrade_on_narrow_width() -> None:
    """BANNER 每行不超过 60 列；窄终端（宽度 < 40）降级为一行 TTG AGENT。"""
    lines = BANNER.splitlines()
    assert len(lines) == 6
    assert all(cell_len(line) <= 60 for line in lines)
    assert all(line.strip() for line in lines)
    assert banner_lines(100) == lines
    assert banner_lines(40) == lines
    assert banner_lines(39) == ["TTG AGENT"]
    assert banner_lines(30) == ["TTG AGENT"]


def test_version_line_mentions_exit_hint() -> None:
    """版本行包含 /exit 退出提示，且宽度不超过 60 列。"""
    assert "TTG AGENT" in VERSION_LINE
    assert "/exit" in VERSION_LINE
    assert cell_len(VERSION_LINE) <= 60


def test_format_status_bar_fields() -> None:
    """状态栏按顺序包含模型、权限、思考、轮次、本轮 token 与累计 token。"""
    initial = format_status_bar(
        model="fake-model", mode="workspace", thinking="high", turn=0, tokens=0
    )
    assert (
        initial
        == "模型 fake-model │ 权限 workspace │ 思考 high │ 轮次 0 │ 累计 token 0"
    )
    assert "本轮 token" not in initial

    running = format_status_bar(
        model="fake-model",
        mode="full",
        thinking="low",
        turn=2,
        tokens=123,
        turn_tokens=45,
    )
    assert running == (
        "模型 fake-model │ 权限 full │ 思考 low │ 轮次 2 │ "
        "本轮 token 45 │ 累计 token 123"
    )


def test_usage_total_tokens_reads_total_tokens_only() -> None:
    """只读取 usage 中的 total_tokens，缺失或类型非法时返回 None。"""
    assert usage_total_tokens(make_usage(10, 5)) == 15
    assert usage_total_tokens({"prompt_tokens": 3, "completion_tokens": 4}) is None
    assert usage_total_tokens({"total_tokens": True}) is None
    assert usage_total_tokens({"total_tokens": "15"}) is None
    assert usage_total_tokens(None) is None


def test_format_arguments_summary_truncates_and_flattens() -> None:
    """参数摘要为单行 JSON：保留中文，超过 80 字符截断并追加省略号。"""
    arguments = {"path": "notes.txt", "content": "x" * 200}
    full = json.dumps(arguments, ensure_ascii=False)
    summary = format_arguments_summary(arguments)
    assert len(full) > ARG_SUMMARY_LIMIT
    assert summary == full[:ARG_SUMMARY_LIMIT] + "…"
    assert len(summary) == ARG_SUMMARY_LIMIT + 1
    assert "\n" not in summary

    assert format_arguments_summary({"路径": "文档"}) == '{"路径": "文档"}'
    assert format_arguments_summary("bad\njson") == "bad json"
    assert format_arguments_summary(None) == "{}"
    assert format_arguments_summary({"a": 1}, limit=5) == '{"a":…'


def test_tool_block_limits_result_lines_and_truncates_arguments() -> None:
    """工具块首行截断长参数，结果只显示前四行，最后一行是耗时。"""
    output = "\n".join(f"第{i}行" for i in range(1, 9))
    rows = build_tool_block(
        name="file_read",
        arguments={"path": "notes.txt", "content": "x" * 200},
        ok=True,
        status="ok",
        output=output,
        elapsed_ms=12,
    )
    plain = [row.plain for row in rows]
    assert len(rows) == TOOL_RESULT_LINES + 2
    assert plain[0].startswith('  ⏺ file_read {"path": "notes.txt"')
    assert plain[0].endswith("…")
    assert "x" * 200 not in plain[0]
    assert plain[1:5] == [
        "    ├─ 第1行",
        "    ├─ 第2行",
        "    ├─ 第3行",
        "    ├─ 第4行",
    ]
    assert "第5行" not in "\n".join(plain)
    assert plain[5] == "    └─ 12 ms"

    empty = build_tool_block(
        name="shell",
        arguments={"command": "echo"},
        ok=True,
        status="ok",
        output="",
        elapsed_ms=3,
    )
    assert [row.plain for row in empty] == [
        '  ⏺ shell {"command": "echo"}',
        "    └─ 3 ms",
    ]


def test_tool_block_failure_marks_ink_bold_and_denied() -> None:
    """失败与确认拒绝显示为 INK 加粗 ✗ 块，结果与耗时行标 INK 并附 status。"""
    rows = build_tool_block(
        name="file_write",
        arguments={"path": "a.txt", "content": "x"},
        ok=False,
        status="denied",
        output="用户拒绝执行写工具：file_write",
        elapsed_ms=0,
    )
    plain = [row.plain for row in rows]
    assert plain[0] == '  ✗ file_write {"path": "a.txt", "content": "x"}'
    assert plain[1] == "    ├─ 用户拒绝执行写工具：file_write"
    assert plain[2] == "    └─ 0 ms（status=denied）"
    # 失败标记：首行 ✗ name 段 INK 加粗，结果/耗时行 INK（不再红）
    assert any(_is_ink_bold(span.style) for span in rows[0].spans)
    assert any(_is_ink(span.style) for span in rows[1].spans)
    assert any(_is_ink(span.style) for span in rows[2].spans)
    assert not any("red" in str(span.style) for row in rows for span in row.spans)


def test_tool_block_success_stamps_inverted() -> None:
    """成功工具块：⏺ name 反转盖章，args INK_70、树符 INK_25、耗时 INK_40。"""
    rows = build_tool_block(
        name="file_read",
        arguments={"path": "a.txt"},
        ok=True,
        status="ok",
        output="第一行",
        elapsed_ms=12,
    )
    assert rows[0].plain == '  ⏺ file_read {"path": "a.txt"}'
    # 首行 ⏺ name 段反转盖章：ink 底 field 字加粗
    assert _as_style(rows[0].spans[0].style) == INVERTED
    # 结果行树符 INK_25（Text 基样式）、内容 INK_70；耗时行内容 INK_40
    tree = _as_style(rows[1].style)
    assert tree.color is not None
    assert tree.color.get_truecolor() == Color.parse(INK_25).get_truecolor()
    content = _as_style(rows[1].spans[0].style)
    assert content.color is not None
    assert content.color.get_truecolor() == Color.parse(INK_70).get_truecolor()
    elapsed = _as_style(rows[2].spans[0].style)
    assert elapsed.color is not None
    assert elapsed.color.get_truecolor() == Color.parse(INK_40).get_truecolor()


def test_two_color_discipline_constructors() -> None:
    """双色纪律：构造器 span 不含状态色名，渲染真彩只来自调色板，无 dim/标准色。"""
    forbidden = ("green", "red", "yellow", "cyan", "blue", "magenta")
    ok_rows = build_tool_block(
        name="file_read",
        arguments={"path": "a.txt"},
        ok=True,
        status="ok",
        output="第一行",
        elapsed_ms=12,
    )
    fail_rows = build_tool_block(
        name="file_write",
        arguments={"path": "a.txt"},
        ok=False,
        status="denied",
        output="用户拒绝执行写工具：file_write",
        elapsed_ms=0,
    )
    welcome = build_welcome_lines(100)
    for row in [*ok_rows, *fail_rows, *welcome]:
        for span in row.spans:
            assert not any(name in str(span.style).lower() for name in forbidden)
    console, buffer = _truecolor_console()
    console.print(Group(*ok_rows))
    console.print(Group(*fail_rows))
    console.print(Group(*welcome))
    console.print(build_tools_table(make_custom_registry().specs()))
    ansi = buffer.getvalue()
    palette = {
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
    assert _ansi_truecolors(ansi) <= palette
    attrs = _sgr_attributes(ansi)
    assert "2" not in attrs  # 无 dim 弱显
    standard = {
        str(n)
        for n in (*range(30, 38), *range(40, 48), *range(90, 98), *range(100, 108))
    }
    assert not (attrs & standard)  # 无标准 16 色状态色


def test_markdown_code_block_monochrome_ink_on_field_deep() -> None:
    """代码块单色：前景只有 INK、背景只有 FIELD_DEEP，无语法彩虹色。"""
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        force_terminal=True,
        width=60,
        color_system="truecolor",
        legacy_windows=False,
        _environ={},
        theme=TTG_THEME,
    )
    console.print(_markdown("```python\ndef f(x):\n    return x + 1\n```"))
    fg, bg = _ansi_fg_bg(buffer.getvalue())
    assert fg == {Color.parse(INK).get_truecolor()}
    assert bg == {Color.parse(FIELD_DEEP).get_truecolor()}


def test_confirm_and_error_message_formats() -> None:
    """确认消息保留中文与完整参数 JSON；错误消息同时包含错误码与原因。"""
    args = {"path": "笔记.txt", "content": "你好\n世界"}
    message = format_confirm_message(make_write_spec(), args)
    assert message.startswith("[确认] 工具 file_write 请求执行：")
    assert json.dumps(args, ensure_ascii=False) in message
    assert "笔记.txt" in message
    assert "\\u" not in message
    assert format_error_message("model_error", "请求失败") == (
        "错误（model_error）：请求失败"
    )


# ---------------------------------------------------------------------------
# 启动画面与状态栏
# ---------------------------------------------------------------------------


async def test_startup_prints_banner_version_and_initial_status(tmp_path: Path) -> None:
    """启动时打印字符画、版本行与初始状态栏（模型/权限/思考/轮次 0/token 0）。"""
    config = make_config(tmp_path, model="deepseek-flash", mode="full", thinking="low")
    with harness(tmp_path, config=config, inputs=["/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    for line in BANNER.splitlines():
        assert line in out
    assert VERSION_LINE in out
    assert "/exit" in VERSION_LINE
    status = format_status_bar(
        model="deepseek-flash", mode="full", thinking="low", turn=0, tokens=0
    )
    assert status in out
    assert out.index(VERSION_LINE) < out.index(status)
    assert h.model.calls == []


async def test_narrow_console_degrades_banner(tmp_path: Path) -> None:
    """console.width < 40 时不打印字符画，降级为单行 TTG AGENT 文字并保留状态栏。"""
    with harness(tmp_path, inputs=["/exit"], width=39) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert "TTG AGENT" in out
    assert "█████" not in out
    assert "模型 fake-model" in out
    assert "权限 workspace" in out
    assert "累计 token 0" in out


# ---------------------------------------------------------------------------
# 回答流式渲染与状态栏事件语义
# ---------------------------------------------------------------------------


async def test_direct_answer_streams_and_renders_markdown(tmp_path: Path) -> None:
    """直接回答：思考弱色单独显示，正文按 Markdown 定稿，done.usage 计入累计 token。"""
    scripts = [
        stream_script(
            reasoning=("先想一想",),
            texts=("你好，", "我是**助手**。"),
            usage=make_usage(10, 5),
        )
    ]
    with harness(tmp_path, scripts=scripts, inputs=["你好", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        conversations = h.store.list_conversations()
    assert code == 0
    # 初始状态栏在前，定稿内容与最终状态栏在后
    assert "累计 token 0" in out
    assert "思考：先想一想" in out
    assert "我是助手。" in out
    assert "**助手**" not in out
    assert out.count("先想一想") == 1
    assert out.count("我是助手。") == 1
    assert (
        out.index("累计 token 0")
        < out.index("思考：先想一想")
        < out.index("我是助手。")
        < out.index("累计 token 15")
    )
    # done.usage 累加到累计 token 并清空轮次；回答结束后状态栏不再带“本轮 token”
    assert "轮次 0" in out[out.index("我是助手。") :]
    assert "本轮 token" not in out
    # 实时输入不回显 console，只通过提示符读取
    assert "› 你好" not in out
    assert h.reader.prompts == [INPUT_PROMPT, INPUT_PROMPT]
    assert len(h.model.calls) == 1
    assert h.model.calls[0][-1] == {"role": "user", "content": "你好"}
    assert len(conversations) == 1


async def test_thinking_end_updates_turn_tokens_and_done_updates_total(
    tmp_path: Path,
) -> None:
    """思考结束事件的 usage 更新“本轮 token”显示；done.usage 更新累计并清空轮次。"""
    with harness(tmp_path) as h:
        tui = h.tui
        tui._handle_event(make_event("thinking", {"phase": "start"}, turn=1, seq=1))
        assert tui._turn == 1
        assert tui._state.live is not None
        tui._handle_event(
            make_event("thinking", {"phase": "delta", "delta": "推理"}, turn=1, seq=2)
        )
        tui._handle_event(make_event("message", {"delta": "正文"}, turn=1, seq=3))
        tui._handle_event(
            make_event(
                "thinking",
                {"phase": "end", "usage": make_usage(20, 7)},
                turn=1,
                seq=4,
            )
        )
        assert tui._turn_tokens == 27
        assert tui._total_tokens == 0
        live_status = tui._status_text().plain
        assert "轮次 1" in live_status
        assert "本轮 token 27" in live_status
        assert "累计 token 0" in live_status

        tui._handle_event(
            make_event(
                "done",
                {"reason": "completed", "turns": 1, "usage": make_usage(30, 15)},
                turn=1,
                seq=5,
            )
        )
        assert tui._turn == 0
        assert tui._turn_tokens is None
        assert tui._total_tokens == 45
        assert tui._state.live is None
        final_status = tui._status_text().plain
        assert "轮次 0" in final_status
        assert "累计 token 45" in final_status
        assert "本轮 token" not in final_status
        out = h.output.getvalue()
        assert "思考：推理" in out
        assert "正文" in out
        assert "累计 token 45" in out
        assert "任务结束" not in out
        assert "已中断当前任务" not in out


async def test_done_cancelled_prints_interrupted_and_clears_turn(
    tmp_path: Path,
) -> None:
    """done(reason=cancelled)：先打印“已中断当前任务。”，再定稿、累加 token、清轮次。"""
    with harness(tmp_path) as h:
        tui = h.tui
        tui._handle_event(make_event("thinking", {"phase": "start"}, turn=2, seq=1))
        tui._handle_event(make_event("message", {"delta": "半截回答"}, turn=2, seq=2))
        assert tui._turn == 2
        assert tui._state.live is not None
        tui._handle_event(
            make_event(
                "done",
                {"reason": "cancelled", "turns": 2, "usage": make_usage(10, 5)},
                turn=2,
                seq=3,
            )
        )
        out = h.output.getvalue()
        assert tui._turn == 0
        assert tui._turn_tokens is None
        assert tui._total_tokens == 15
        assert tui._state.live is None
        assert tui._state.pending_calls == {}
    assert "已中断当前任务。" in out
    assert "任务结束" not in out
    assert (
        out.index("已中断当前任务。")
        < out.index("半截回答")
        < out.index("累计 token 15")
    )
    after_message = out[out.index("已中断当前任务。") :]
    assert "轮次 0" in after_message
    assert "累计 token 15" in after_message


@pytest.mark.parametrize(
    "reason",
    ["max_turns", "timeout", "loop_detected", "no_progress"],
)
async def test_done_non_completed_reason_prints_end_message(
    tmp_path: Path, reason: str
) -> None:
    """非 completed 的结束原因打印“任务结束：<reason>。”并清轮次。"""
    with harness(tmp_path) as h:
        tui = h.tui
        tui._handle_event(make_event("thinking", {"phase": "start"}, turn=3, seq=1))
        tui._handle_event(make_event("message", {"delta": "部分回答"}, turn=3, seq=2))
        tui._handle_event(
            make_event(
                "done",
                {"reason": reason, "turns": 3, "usage": make_usage(20, 10)},
                turn=3,
                seq=3,
            )
        )
        out = h.output.getvalue()
        assert tui._turn == 0
        assert tui._turn_tokens is None
        assert tui._total_tokens == 30
        assert tui._state.live is None
    assert f"任务结束：{reason}。" in out
    assert "已中断当前任务" not in out
    assert (
        out.index(f"任务结束：{reason}。")
        < out.index("部分回答")
        < out.index("累计 token 30")
    )


# ---------------------------------------------------------------------------
# 工具调用块与多轮事件
# ---------------------------------------------------------------------------


async def test_single_tool_call_renders_block_and_final_answer(tmp_path: Path) -> None:
    """一次 calculator 工具调用：定稿前置正文、整块打印工具块，再渲染最终回答。"""
    call = ToolCall(
        id="call-1",
        name="calculator",
        arguments='{"expression": "123*456"}',
    )
    scripts = [
        stream_script(
            texts=("我来算一下。",), tool_calls=(call,), usage=make_usage(20, 10)
        ),
        stream_script(texts=("123 × 456 = 56088。",), usage=make_usage(30, 10)),
    ]
    with harness(
        tmp_path, scripts=scripts, inputs=["用 calculator 计算 123*456", "/exit"]
    ) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        logs = h.store.get_tool_logs(h.store.list_conversations()[0].id)
    assert code == 0
    assert "我来算一下。" in out
    assert '  ⏺ calculator {"expression": "123*456"}' in out
    assert "    ├─ 56088" in out
    assert "    └─ " in out and " ms" in out
    assert "123 × 456 = 56088。" in out
    assert (
        out.index("我来算一下。")
        < out.index("⏺ calculator")
        < out.index("123 × 456 = 56088。")
        < out.index("累计 token 70")
    )
    # done.usage 是两轮用量之和：30 + 40 = 70
    assert "轮次 0" in out
    assert "本轮 token" not in out
    assert len(h.model.calls) == 2
    assert [log.tool_name for log in logs] == ["calculator"]
    assert logs[0].status == "ok"


async def test_multi_turn_tool_calls_render_blocks_in_order(tmp_path: Path) -> None:
    """多轮工具：同一轮两个调用、后续轮再调用，共三次工具块按顺序渲染。"""
    workspace = (tmp_path / "workspace").resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "notes.txt").write_text("第一行\n第二行", encoding="utf-8")
    now_call = ToolCall(id="c1", name="now", arguments="{}")
    calc_call = ToolCall(id="c2", name="calculator", arguments='{"expression": "1+2"}')
    read_call = ToolCall(id="c3", name="file_read", arguments='{"path": "notes.txt"}')
    scripts = [
        stream_script(tool_calls=(now_call, calc_call), usage=make_usage(10, 5)),
        stream_script(tool_calls=(read_call,), usage=make_usage(12, 8)),
        stream_script(texts=("读取完成，1+2=3。",), usage=make_usage(20, 10)),
    ]
    with harness(tmp_path, scripts=scripts, inputs=["查时间并计算", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        second_call = h.model.calls[1]
    assert code == 0
    assert out.count("  ⏺ ") == 3
    assert "  ⏺ now {}" in out
    assert '  ⏺ calculator {"expression": "1+2"}' in out
    assert '  ⏺ file_read {"path": "notes.txt"}' in out
    assert "    ├─ 第一行" in out
    assert "    ├─ 第二行" in out
    assert "读取完成，1+2=3。" in out
    assert (
        out.index("⏺ now")
        < out.index("⏺ calculator")
        < out.index("⏺ file_read")
        < out.index("读取完成")
    )
    assert "累计 token 65" in out
    assert len(h.model.calls) == 3
    tool_messages = [m for m in second_call if m.get("role") == "tool"]
    assert [m.get("tool_call_id") for m in tool_messages] == ["c1", "c2"]


async def test_failed_tool_call_renders_failure_block(tmp_path: Path) -> None:
    """工具失败（文件不存在）显示为 ✗ 失败块，结果摘要含错误原因与 status。"""
    call = ToolCall(id="bad-1", name="file_read", arguments='{"path": "missing.txt"}')
    scripts = [
        stream_script(tool_calls=(call,), usage=make_usage(10, 5)),
        stream_script(texts=("读取失败，文件不存在。",), usage=make_usage(10, 5)),
    ]
    with harness(tmp_path, scripts=scripts, inputs=["读文件", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        logs = h.store.get_tool_logs(h.store.list_conversations()[0].id)
    assert code == 0
    assert '  ✗ file_read {"path": "missing.txt"}' in out
    assert "    ├─ 文件不存在：missing.txt" in out
    assert "status=error" in out
    assert "读取失败，文件不存在。" in out
    assert "累计 token 30" in out
    assert logs[0].status == "error"


async def test_write_tool_denied_by_confirm_does_not_write(tmp_path: Path) -> None:
    """确认输入 n：写工具不执行，结果落库为 denied，界面渲染失败块并回填模型。"""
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
    with harness(tmp_path, scripts=scripts, inputs=["写文件", "n", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        written = (h.config.workspace / "notes.txt").exists()
        logs = h.store.get_tool_logs(h.store.list_conversations()[0].id)
        second_call = h.model.calls[1]
    assert code == 0
    assert written is False
    assert "[确认] 工具 file_write 请求执行：" in out
    assert '  ✗ file_write {"path": "notes.txt", "content": "你好"}' in out
    assert "    ├─ 用户拒绝执行写工具：file_write" in out
    assert "status=denied" in out
    assert "写入已取消。" in out
    assert "累计 token 30" in out
    assert logs[0].status == "denied"
    assert any(
        message.get("role") == "tool"
        and "用户拒绝执行写工具" in str(message.get("content", ""))
        for message in second_call
    )
    assert h.reader.prompts == [INPUT_PROMPT, CONFIRM_PROMPT, INPUT_PROMPT]


async def test_write_tool_confirmed_writes_file(tmp_path: Path) -> None:
    """确认输入 y：写工具执行并落盘，界面渲染成功块与最终回答。"""
    call = ToolCall(
        id="c1",
        name="file_write",
        arguments='{"path": "notes.txt", "content": "你好"}',
    )
    scripts = [
        stream_script(tool_calls=(call,), usage=make_usage(10, 5)),
        stream_script(texts=("写入完成。",), usage=make_usage(10, 5)),
    ]
    with harness(tmp_path, scripts=scripts, inputs=["写文件", "y", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        content = (h.config.workspace / "notes.txt").read_text(encoding="utf-8")
        logs = h.store.get_tool_logs(h.store.list_conversations()[0].id)
    assert code == 0
    assert content == "你好"
    assert '  ⏺ file_write {"path": "notes.txt", "content": "你好"}' in out
    # 结果行含临时目录长路径，可能被终端宽度折行；分段断言“已写入 2 个字符”
    assert "    ├─ 已写入" in out
    assert "个字符" in out
    assert "写入完成。" in out
    assert "累计 token 30" in out
    assert logs[0].status == "ok"
    assert h.reader.prompts == [INPUT_PROMPT, CONFIRM_PROMPT, INPUT_PROMPT]


# ---------------------------------------------------------------------------
# 斜杠命令
# ---------------------------------------------------------------------------


async def test_tools_command_lists_specs_with_table(tmp_path: Path) -> None:
    """/tools 用 rich 表格列出名称、描述、权限与超时，且不调用模型。"""
    with harness(
        tmp_path, registry=make_custom_registry(), inputs=["/tools", "/exit"]
    ) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert h.model.calls == []
    assert "可用工具" in out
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
        assert expected in out
    assert h.reader.prompts == [INPUT_PROMPT, INPUT_PROMPT]


async def test_tools_command_lists_real_registry(tmp_path: Path) -> None:
    """/tools 的数据来自 agent.registry.specs()：七个真实工具全部列出。"""
    with harness(tmp_path, inputs=["/tools", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert h.model.calls == []
    specs = discover_tools().specs()
    assert len(specs) == 7
    for spec in specs:
        assert spec.name in out
    assert "安全计算数学表达式" in out
    assert "返回当前本地时间" in out


async def test_tools_command_keeps_brackets_in_descriptions(tmp_path: Path) -> None:
    """工具描述里的方括号原样显示，不被当作 Rich 标记解析。"""
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="bracket_tool",
            description="读取 [bold]标签[/bold]",
            parameters={"type": "object"},
            permission="read",
        )
    )
    with harness(tmp_path, registry=registry, inputs=["/tools", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert "读取 [bold]标签[/bold]" in out


async def test_thinking_command_shows_and_switches_level(tmp_path: Path) -> None:
    """/thinking 无参显示当前档位；带参切换后续请求；不调用模型。"""
    inputs = ["/thinking", "/thinking low", "/thinking", "/exit"]
    with harness(tmp_path, inputs=inputs) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert h.model.calls == []
    assert "当前思考档位：high" in out
    assert "思考档位已切换为：low" in out
    assert "当前思考档位：low" in out
    assert (
        out.index("当前思考档位：high")
        < out.index("思考档位已切换为：low")
        < out.index("当前思考档位：low")
    )
    assert h.model.thinking == "low"
    assert h.tui.agent.thinking == "low"


async def test_thinking_switch_applies_to_next_task(tmp_path: Path) -> None:
    """切换思考档位后，下一次任务的状态栏显示新档位，模型也收到新档位。"""
    scripts = [stream_script(texts=("回答。",), usage=make_usage(5, 5))]
    with harness(
        tmp_path, scripts=scripts, inputs=["/thinking max", "任务", "/exit"]
    ) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert h.model.thinking == "max"
    assert "思考档位已切换为：max" in out
    assert "思考 high" in out
    assert "思考 max" in out[out.index("思考档位已切换为：max") :]
    assert len(h.model.calls) == 1
    assert "累计 token 10" in out


async def test_thinking_command_rejects_unknown_level(tmp_path: Path) -> None:
    """/thinking 非法档位提示可选 low/high/max，不改变档位也不调用模型。"""
    with harness(tmp_path, inputs=["/thinking turbo", "/thinking", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert "错误：" in out
    assert "turbo" in out
    assert "low/high/max" in out
    assert "当前思考档位：high" in out
    assert h.model.calls == []
    assert h.model.thinking == "high"
    assert h.tui.agent.thinking == "high"


async def test_clear_starts_new_session_and_resets_ui_tokens(tmp_path: Path) -> None:
    """/clear 丢弃会话编号与界面累计 token：下一条消息新建会话，旧会话仍保留。"""
    scripts = [
        stream_script(texts=("第一次回答。",), usage=make_usage(60, 40)),
        stream_script(texts=("第二次回答。",), usage=make_usage(20, 10)),
    ]
    inputs = ["第一问", "/clear", "第二问", "/exit"]
    with harness(tmp_path, scripts=scripts, inputs=inputs) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        conversations = h.store.list_conversations()
        user_maps = {
            row.id: [
                str(message.get("content", ""))
                for message in h.store.load_messages(row.id)
                if message.get("role") == "user"
            ]
            for row in conversations
        }
        second_call = h.model.calls[1]
    assert code == 0
    assert len(conversations) == 2
    first_ids = [sid for sid, users in user_maps.items() if "第一问" in users]
    second_ids = [sid for sid, users in user_maps.items() if "第二问" in users]
    assert len(first_ids) == 1
    assert len(second_ids) == 1
    assert first_ids[0] != second_ids[0]
    assert user_maps[first_ids[0]] == ["第一问"]
    assert user_maps[second_ids[0]] == ["第二问"]
    assert all(
        "第一问" not in str(message.get("content", "")) for message in second_call
    )
    assert second_call[-1] == {"role": "user", "content": "第二问"}
    assert "累计 token 100" in out
    assert "已清除当前会话" in out
    assert "下一条消息将新建会话" in out
    assert out.index("累计 token 100") < out.index("已清除当前会话")
    after_clear = out[out.index("已清除当前会话") :]
    assert "累计 token 0" in after_clear
    assert "累计 token 30" in after_clear
    assert after_clear.index("累计 token 0") < after_clear.index("第二次回答。")


async def test_exit_and_quit_return_zero_without_model_call(tmp_path: Path) -> None:
    """/exit 与 /quit 返回 0、打印退出提示，且不调用模型。"""
    for command in ("/exit", "/quit"):
        with harness(tmp_path, inputs=[command]) as h:
            code = await h.tui.run()
            out = h.output.getvalue()
        assert code == 0
        assert "已退出" in out
        assert h.model.calls == []
        assert h.reader.prompts == [INPUT_PROMPT]


async def test_done_usage_accumulates_across_tasks_in_same_session(
    tmp_path: Path,
) -> None:
    """同一会话连续两个任务：每次 done.usage 累加到会话累计 token（15 → 35）。"""
    scripts = [
        stream_script(texts=("第一次回答。",), usage=make_usage(10, 5)),
        stream_script(texts=("第二次回答。",), usage=make_usage(12, 8)),
    ]
    with harness(tmp_path, scripts=scripts, inputs=["第一问", "第二问", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        conversations = h.store.list_conversations()
        second_call = h.model.calls[1]
    assert code == 0
    assert len(conversations) == 1
    assert "累计 token 15" in out
    assert "累计 token 35" in out
    assert (
        out.index("第一次回答。")
        < out.index("累计 token 15")
        < out.index("第二次回答。")
        < out.index("累计 token 35")
    )
    assert len(h.model.calls) == 2
    # 第二个任务沿用同一会话：请求带上第一轮历史与新的用户消息
    assert {"role": "user", "content": "第一问"} in second_call
    assert {"role": "assistant", "content": "第一次回答。"} in second_call
    assert second_call[-1] == {"role": "user", "content": "第二问"}


async def test_compact_command_summarizes_and_continues_session(
    tmp_path: Path,
) -> None:
    """/compact：较早组压缩为 system 摘要、最近组保留；后续任务沿用压缩后的历史。"""
    session_id = "compact123456"
    summary_text = "较早对话的摘要"
    seed_session(
        tmp_path,
        session_id,
        [
            {"role": "user", "content": "问题一"},
            {"role": "assistant", "content": "回答一", "reasoning_content": "旧推理一"},
            {"role": "user", "content": "问题二"},
            {"role": "assistant", "content": "回答二"},
            {"role": "user", "content": "最近问题"},
            {"role": "assistant", "content": "最近回答"},
        ],
    )
    scripts = [stream_script(texts=("继续回答。",), usage=make_usage(5, 5))]
    with harness(
        tmp_path,
        scripts=scripts,
        complete_script=[summary_text],
        inputs=["/compact", "继续问", "/exit"],
    ) as h:
        code = await h.tui.run(session_id=session_id)
        out = h.output.getvalue()
        complete_calls = h.model.complete_calls
        stream_calls = h.model.calls
        stored = h.store.load_messages(session_id)
        conversations = h.store.list_conversations()
    assert code == 0
    # 较早 4 条消息（问题一/回答一/问题二/回答二）压成 7 字摘要
    assert "已把 4 条消息压缩为 7 字摘要" in out
    assert out.index("已把 4 条消息压缩为 7 字摘要") < out.index("继续回答。")
    assert "继续回答。" in out
    assert "累计 token 10" in out
    assert len(complete_calls) == 1
    request = complete_calls[0]
    assert [message["role"] for message in request] == ["system", "user"]
    transcript = request[1]["content"]
    for expected in ("问题一", "回答一", "问题二", "回答二"):
        assert expected in transcript
    assert "旧推理一" not in transcript
    assert "最近问题" not in transcript
    assert "最近回答" not in transcript
    # DB：system 摘要 + 最近一组；后续任务追加到同一会话
    assert stored == [
        {"role": "system", "content": summary_text},
        {"role": "user", "content": "最近问题"},
        {"role": "assistant", "content": "最近回答"},
        {"role": "user", "content": "继续问"},
        {"role": "assistant", "content": "继续回答。"},
    ]
    assert len(stream_calls) == 1
    assert [message["role"] for message in stream_calls[0]] == [
        "system",
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert stream_calls[0][1] == {"role": "system", "content": summary_text}
    assert stream_calls[0][2] == {"role": "user", "content": "最近问题"}
    assert stream_calls[0][-1] == {"role": "user", "content": "继续问"}
    assert len(conversations) == 1
    assert conversations[0].id == session_id


async def test_compact_with_single_group_reports_nothing_to_compress(
    tmp_path: Path,
) -> None:
    """只有一组历史（一个用户轮次）时 /compact 提示无需压缩，且不改动存储。"""
    scripts = [stream_script(texts=("唯一回答。",), usage=make_usage(5, 5))]
    with harness(
        tmp_path, scripts=scripts, inputs=["唯一问题", "/compact", "/exit"]
    ) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        stored = h.store.load_messages(h.store.list_conversations()[0].id)
        complete_calls = h.model.complete_calls
    assert code == 0
    assert "无需压缩：没有更早的消息。" in out
    assert complete_calls == []
    assert stored == [
        {"role": "user", "content": "唯一问题"},
        {"role": "assistant", "content": "唯一回答。"},
    ]
    assert "累计 token 10" in out
    assert "已退出" in out


async def test_compact_without_current_session_reports_nothing_to_compress(
    tmp_path: Path,
) -> None:
    """没有当前会话时 /compact 提示没有可压缩内容，不调用模型并继续输入循环。"""
    with harness(tmp_path, inputs=["/compact", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        conversations = h.store.list_conversations()
    assert code == 0
    assert "当前没有可压缩的会话。" in out
    assert "已退出" in out
    assert conversations == []
    assert h.model.complete_calls == []
    assert h.model.calls == []


async def test_compact_after_clear_reports_no_session(tmp_path: Path) -> None:
    """/clear 丢弃当前会话后 /compact 提示没有可压缩内容，数据库旧历史仍保留。"""
    scripts = [stream_script(texts=("回答。",), usage=make_usage(5, 5))]
    with harness(
        tmp_path,
        scripts=scripts,
        inputs=["问题", "/clear", "/compact", "/exit"],
    ) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        conversations = h.store.list_conversations()
        complete_calls = h.model.complete_calls
    assert code == 0
    assert "已清除当前会话" in out
    assert "当前没有可压缩的会话。" in out
    assert out.index("已清除当前会话") < out.index("当前没有可压缩的会话。")
    assert len(conversations) == 1
    assert complete_calls == []
    assert "已退出" in out


@pytest.mark.parametrize(
    ("complete_script", "expected_fragments"),
    [
        ([], ("生成摘要失败", "AssertionError")),
        (["   "], ("空摘要",)),
    ],
    ids=["complete-exhausted", "empty-summary"],
)
async def test_compact_model_error_prints_ink_error_and_keeps_loop(
    tmp_path: Path,
    complete_script: list[str],
    expected_fragments: tuple[str, ...],
) -> None:
    """压缩失败（ModelError）：INK 加粗打印错误、存储不变，继续输入循环并可 /exit。"""
    session_id = "compact-error1"
    original_messages = [
        {"role": "user", "content": "旧问题"},
        {"role": "assistant", "content": "旧回答"},
        {"role": "user", "content": "最近问题"},
        {"role": "assistant", "content": "最近回答"},
    ]
    seed_session(tmp_path, session_id, original_messages)
    with harness(
        tmp_path,
        scripts=[],
        complete_script=complete_script,
        inputs=["/compact", "/exit"],
    ) as h:
        code = await h.tui.run(session_id=session_id)
        out = h.output.getvalue()
        stored = h.store.load_messages(session_id)
        complete_calls = h.model.complete_calls
    assert code == 0
    assert "错误（model_error）：" in out
    for fragment in expected_fragments:
        assert fragment in out
    assert "已退出" in out
    assert stored == original_messages
    assert len(complete_calls) == 1
    assert h.model.calls == []


async def test_unknown_command_does_not_call_model(tmp_path: Path) -> None:
    """未知斜杠命令只打印未识别提示，不发给模型。"""
    with harness(tmp_path, inputs=["/unknown", "/", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert h.model.calls == []
    assert out.count("未识别的命令") == 2
    assert "/unknown" in out
    assert "/compact" in out
    assert "可选" in out or "可用" in out


async def test_empty_input_is_ignored(tmp_path: Path) -> None:
    """空行与纯空白行被忽略：继续读取下一行，不调用模型。"""
    with harness(tmp_path, inputs=["", "   ", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert h.model.calls == []
    assert h.reader.prompts == [INPUT_PROMPT, INPUT_PROMPT, INPUT_PROMPT]
    assert "未识别的命令" not in out


async def test_eof_exits_zero(tmp_path: Path) -> None:
    """输入流结束（EOFError）时打印退出提示并返回 0。"""
    with harness(tmp_path, inputs=[]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert "已退出" in out
    assert h.model.calls == []


# ---------------------------------------------------------------------------
# 会话恢复（--session）
# ---------------------------------------------------------------------------


async def test_session_restore_prints_user_and_assistant_history(
    tmp_path: Path,
) -> None:
    """恢复会话：打印用户消息（› 前缀）与助手 Markdown 正文，跳过工具与系统消息。"""
    session_id = "abc123def456"
    seed_session(
        tmp_path,
        session_id,
        [
            {"role": "system", "content": "系统摘要不应显示"},
            {"role": "user", "content": "历史问题一"},
            {
                "role": "assistant",
                "content": "**历史**回答一",
                "reasoning_content": "隐藏的推理",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "calculator", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "工具输出不应显示"},
            {"role": "user", "content": "历史问题二"},
            {"role": "assistant", "content": "历史回答二"},
        ],
    )
    with harness(tmp_path, inputs=["/exit"]) as h:
        code = await h.tui.run(session_id=session_id)
        out = h.output.getvalue()
    assert code == 0
    assert "› 历史问题一" in out
    assert "› 历史问题二" in out
    assert "历史回答一" in out
    assert "**历史**" not in out
    assert "历史回答二" in out
    assert (
        out.index("› 历史问题一")
        < out.index("历史回答一")
        < out.index("› 历史问题二")
        < out.index("历史回答二")
    )
    assert "系统摘要不应显示" not in out
    assert "工具输出不应显示" not in out
    assert "隐藏的推理" not in out
    assert out.index(VERSION_LINE) < out.index("› 历史问题一")
    assert h.model.calls == []
    assert h.reader.prompts == [INPUT_PROMPT]


async def test_session_restore_continues_context(tmp_path: Path) -> None:
    """恢复会话后继续提问：沿用同一会话编号与历史，新消息追加到该会话。"""
    session_id = "abcdef123456"
    seed_session(
        tmp_path,
        session_id,
        [
            {"role": "user", "content": "旧问题"},
            {"role": "assistant", "content": "旧回答"},
        ],
    )
    scripts = [stream_script(texts=("新回答。",), usage=make_usage(15, 5))]
    with harness(tmp_path, scripts=scripts, inputs=["新问题", "/exit"]) as h:
        code = await h.tui.run(session_id=session_id)
        out = h.output.getvalue()
        first_call = h.model.calls[0]
        conversations = h.store.list_conversations()
        stored = h.store.load_messages(session_id)
    assert code == 0
    assert first_call[0]["role"] == "system"
    assert {"role": "user", "content": "旧问题"} in first_call
    assert {"role": "assistant", "content": "旧回答"} in first_call
    assert first_call[-1] == {"role": "user", "content": "新问题"}
    assert len(h.model.calls) == 1
    assert len(conversations) == 1
    assert conversations[0].id == session_id
    assert [message["role"] for message in stored] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert stored[-1]["content"] == "新回答。"
    assert "新回答。" in out


async def test_session_can_be_restored_after_restart(tmp_path: Path) -> None:
    """第一次运行创建会话；新 TUI 实例（模拟重启）按编号恢复并继续上下文。"""
    first_scripts = [stream_script(texts=("第一次回答。",), usage=make_usage(10, 5))]
    second_scripts = [stream_script(texts=("第二次回答。",), usage=make_usage(10, 5))]
    with harness(tmp_path, scripts=first_scripts, inputs=["第一问", "/exit"]) as h1:
        assert await h1.tui.run() == 0
        first_out = h1.output.getvalue()
        session_id = h1.store.list_conversations()[0].id
    assert "› 第一问" not in first_out
    assert "第一次回答。" in first_out

    with harness(tmp_path, scripts=second_scripts, inputs=["第二问", "/exit"]) as h2:
        code = await h2.tui.run(session_id=session_id)
        out = h2.output.getvalue()
        call_messages = h2.model.calls[0]
        conversations = h2.store.list_conversations()
    assert code == 0
    assert "› 第一问" in out
    assert "第一次回答。" in out
    assert "第二次回答。" in out
    assert len(conversations) == 1
    assert conversations[0].id == session_id
    assert {"role": "user", "content": "第一问"} in call_messages
    assert {"role": "assistant", "content": "第一次回答。"} in call_messages
    assert call_messages[-1] == {"role": "user", "content": "第二问"}


async def test_restore_missing_session_returns_one(tmp_path: Path) -> None:
    """恢复不存在的会话：打印错误并返回 1，不打印字符画、不读输入、不调用模型。"""
    with harness(tmp_path, inputs=["/exit"]) as h:
        code = await h.tui.run(session_id="missing-session")
        out = h.output.getvalue()
        stored = h.store.get_conversation("missing-session")
    assert code == 1
    assert "错误：会话不存在：missing-session" in out
    assert "TTG AGENT" not in out
    assert "› " not in out
    assert stored is None
    assert h.model.calls == []
    assert h.reader.prompts == []


async def test_empty_session_id_starts_new_session(tmp_path: Path) -> None:
    """空字符串的 session_id 按新建会话处理，不报“会话不存在”。"""
    scripts = [stream_script(texts=("新会话回答。",), usage=make_usage(5, 5))]
    with harness(tmp_path, scripts=scripts, inputs=["你好", "/exit"]) as h:
        code = await h.tui.run(session_id="")
        out = h.output.getvalue()
    assert code == 0
    assert "错误：会话不存在" not in out
    assert "新会话回答。" in out
    assert len(h.model.calls) == 1


# ---------------------------------------------------------------------------
# 错误事件
# ---------------------------------------------------------------------------


async def test_error_event_prints_code_and_message(tmp_path: Path) -> None:
    """错误事件：INK 加粗输出错误码与原因（StringIO 只断言文本），不更新累计 token。"""
    config = replace(make_config(tmp_path), api_key="")
    with harness(tmp_path, config=config, inputs=["你好", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert "错误（config_error）：" in out
    assert "缺少必要配置" in out
    assert "API_KEY" in out
    assert "累计 token 0" in out
    assert h.model.calls == []


# ---------------------------------------------------------------------------
# 写前确认回调
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("y", True),
        ("Y", True),
        ("yes", True),
        ("  YES  ", True),
        ("n", False),
        ("no", False),
        ("", False),
        ("yeah", False),
        ("yep", False),
        ("是", False),
    ],
)
async def test_ask_confirm_only_y_or_yes_allows(
    tmp_path: Path, answer: str, expected: bool
) -> None:
    """仅 y/yes（去空白、忽略大小写）放行，其余输入一律拒绝。"""
    with harness(tmp_path, inputs=[answer]) as h:
        result = await h.tui.ask_confirm(
            make_write_spec(), {"path": "a.txt", "content": "x"}
        )
    assert result is expected
    assert h.reader.prompts == [CONFIRM_PROMPT]
    assert h.model.calls == []


async def test_ask_confirm_defaults_to_deny_on_eof_and_keyboard_interrupt(
    tmp_path: Path,
) -> None:
    """默认拒绝：EOFError 与 KeyboardInterrupt 都返回 False。"""
    scripts: tuple[list[str | BaseException], ...] = (
        [],
        [EOFError()],
        [KeyboardInterrupt()],
    )
    for script in scripts:
        with harness(tmp_path, inputs=script) as h:
            result = await h.tui.ask_confirm(
                make_write_spec(), {"path": "a.txt", "content": "x"}
            )
            prompts = list(h.reader.prompts)
        assert result is False
        assert prompts == [CONFIRM_PROMPT]


async def test_ask_confirm_prints_tool_name_and_full_json(tmp_path: Path) -> None:
    """确认提示打印工具名与完整参数 JSON（ensure_ascii=False，不截断、不转义中文）。"""
    args = {"path": "笔记/记录.txt", "content": "第一行\n第二行，中文"}
    with harness(tmp_path, inputs=["y"]) as h:
        result = await h.tui.ask_confirm(make_write_spec(), args)
        out = h.output.getvalue()
    assert result is True
    assert "[确认]" in out
    assert "file_write" in out
    assert json.dumps(args, ensure_ascii=False) in out
    assert "笔记/记录.txt" in out
    assert "\\u" not in out


async def test_ask_confirm_sigint_handler_denies(tmp_path: Path) -> None:
    """确认等待期间 SIGINT 处理函数抛 KeyboardInterrupt，ask_confirm 按拒绝处理。"""
    with harness(tmp_path, inputs=[]) as h:

        def interrupt_reader(prompt: str) -> str:
            h.tui._handle_sigint(signal.SIGINT, None)
            return "y"

        h.tui._read_line = interrupt_reader
        result = await h.tui.ask_confirm(
            make_write_spec(), {"path": "a.txt", "content": "x"}
        )
    assert result is False


async def test_ask_confirm_stops_running_live_before_prompt(tmp_path: Path) -> None:
    """若 Live 正在运行，ask_confirm 先停止它再打印确认提示。"""
    with harness(tmp_path, inputs=["y"]) as h:
        h.tui._refresh_live()
        assert h.tui._state.live is not None
        result = await h.tui.ask_confirm(
            make_write_spec(), {"path": "a.txt", "content": "x"}
        )
        live_after = h.tui._state.live
    assert result is True
    assert live_after is None


# ---------------------------------------------------------------------------
# Ctrl+C / 中断语义
# ---------------------------------------------------------------------------


async def test_idle_keyboard_interrupt_exits_zero(tmp_path: Path) -> None:
    """空闲读输入时注入 KeyboardInterrupt：打印退出提示并返回 0。"""
    with harness(tmp_path, inputs=[KeyboardInterrupt()]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert "已退出" in out
    assert h.model.calls == []
    assert h.reader.prompts == [INPUT_PROMPT]


async def test_idle_sigint_handler_exits_zero(tmp_path: Path) -> None:
    """空闲阶段 SIGINT 处理函数抛 KeyboardInterrupt，run 捕获后返回 0。"""
    with harness(tmp_path, inputs=[]) as h:

        def interrupt_reader(prompt: str) -> str:
            h.tui._handle_sigint(signal.SIGINT, None)
            return ""

        h.tui._read_line = interrupt_reader
        code = await h.tui.run()
        out = h.output.getvalue()
    assert code == 0
    assert "已退出" in out
    assert h.model.calls == []
    assert h.reader.prompts == []


async def test_run_installs_and_restores_sigint_handler(tmp_path: Path) -> None:
    """运行期间安装本实例的 SIGINT 处理函数，退出后恢复旧处理函数。"""
    before = signal.getsignal(signal.SIGINT)
    with harness(tmp_path, inputs=["/exit"]) as h:
        observed: list[Any] = []

        def recording_reader(prompt: str) -> str:
            observed.append(signal.getsignal(signal.SIGINT))
            return h.reader(prompt)

        h.tui._read_line = recording_reader
        code = await h.tui.run()
    assert code == 0
    assert observed == [h.tui._handle_sigint]
    assert signal.getsignal(signal.SIGINT) == before


async def test_running_sigint_handler_calls_agent_cancel_and_ends_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """运行中 SIGINT：handler 调 agent.cancel()，内核产出 done(cancelled)。"""
    model = ControlledModel()
    cancel_calls: list[int] = []
    with harness(tmp_path, model=model, inputs=["跑个长任务", "/exit"]) as h:
        original_cancel = h.tui.agent.cancel

        def spy_cancel() -> None:
            cancel_calls.append(1)
            original_cancel()

        monkeypatch.setattr(h.tui.agent, "cancel", spy_cancel)
        task = asyncio.create_task(h.tui.run())
        await asyncio.wait_for(model.started.wait(), timeout=5)
        assert not task.done()
        installed = signal.getsignal(signal.SIGINT)
        assert callable(installed)
        assert installed == h.tui._handle_sigint
        installed(signal.SIGINT, None)
        # handler 只调 agent.cancel()，不再 task.cancel()；任务继续运行到内核检查点
        assert cancel_calls == [1]
        assert not task.done()
        assert task.cancelling() == 0
        model.resume.set()
        code = await asyncio.wait_for(task, timeout=5)
        out = h.output.getvalue()
        live_after = h.tui._state.live
        cancelling = task.cancelling()
        stored = h.store.load_messages(h.store.list_conversations()[0].id)
    assert code == 0
    assert cancelling == 0
    assert live_after is None
    assert "已中断当前任务。" in out
    assert "半截回答" in out
    assert "不应显示" not in out
    assert "任务结束" not in out
    assert out.index("已中断当前任务。") < out.index("半截回答")
    after_interrupt = out[out.index("已中断当前任务。") :]
    assert after_interrupt.index("半截回答") < after_interrupt.index("累计 token 0")
    assert "已退出" in out
    assert h.reader.prompts == [INPUT_PROMPT, INPUT_PROMPT]
    assert len(model.calls) == 1
    # 未完成的助手消息不落库，已发送的用户消息仍保存
    assert stored == [{"role": "user", "content": "跑个长任务"}]


async def test_sigint_during_synchronous_stream_callback_yields_cancelled(
    tmp_path: Path,
) -> None:
    """模型流同步回调中触发 SIGINT：检查点产出 done(cancelled)。"""
    model = SignallingModel()
    with harness(tmp_path, model=model, inputs=["任务", "/exit"]) as h:
        model.on_stream = lambda: h.tui._handle_sigint(signal.SIGINT, None)
        code = await h.tui.run()
        out = h.output.getvalue()
        live_after = h.tui._state.live
    assert code == 0
    assert live_after is None
    assert "已中断当前任务。" in out
    assert "完成了。" not in out
    assert "任务结束" not in out
    assert "累计 token 0" in out
    assert "已退出" in out
    assert h.reader.prompts == [INPUT_PROMPT, INPUT_PROMPT]
    assert len(model.calls) == 1


async def test_external_task_cancel_returns_to_loop(tmp_path: Path) -> None:
    """兜底：外部 task.cancel() 取消运行中任务：停止 Live、打印中断提示并回循环。"""
    model = BlockingModel()
    with harness(tmp_path, model=model, inputs=["跑个长任务", "/exit"]) as h:
        task = asyncio.create_task(h.tui.run())
        await asyncio.wait_for(model.started.wait(), timeout=5)
        task.cancel()
        code = await asyncio.wait_for(task, timeout=5)
        out = h.output.getvalue()
        live_after = h.tui._state.live
    assert code == 0
    assert live_after is None
    assert "已中断当前任务。" in out
    assert "已退出" in out
    assert h.reader.prompts == [INPUT_PROMPT, INPUT_PROMPT]


async def test_running_keyboard_interrupt_returns_to_loop(tmp_path: Path) -> None:
    """兜底：运行中注入 KeyboardInterrupt：停止 Live、打印中断提示并回循环。"""
    model = InterruptingModel()
    with harness(tmp_path, model=model, inputs=["跑个任务", "/exit"]) as h:
        code = await h.tui.run()
        out = h.output.getvalue()
        live_after = h.tui._state.live
    assert code == 0
    assert live_after is None
    assert "已中断当前任务。" in out
    assert "已退出" in out
    assert h.reader.prompts == [INPUT_PROMPT, INPUT_PROMPT]
    assert len(model.calls) == 1


async def test_external_cancel_requested_during_sync_rendering_is_drained(
    tmp_path: Path,
) -> None:
    """兜底：外部 task.cancel() 落在同步渲染阶段时，收尾排空取消请求不泄漏。"""
    model = SignallingModel()
    with harness(tmp_path, model=model, inputs=["任务", "/exit"]) as h:
        task = asyncio.create_task(h.tui.run())

        def cancel_task() -> None:
            task.cancel()

        model.on_stream = cancel_task
        code = await asyncio.wait_for(task, timeout=5)
        out = h.output.getvalue()
        cancelling = task.cancelling()
    assert code == 0
    assert cancelling == 0
    assert "完成了。" in out
    assert "累计 token 2" in out
    assert "已中断当前任务" not in out
    assert "已退出" in out
    assert h.reader.prompts == [INPUT_PROMPT, INPUT_PROMPT]
    assert len(model.calls) == 1
