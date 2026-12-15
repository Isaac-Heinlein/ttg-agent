"""rich 终端界面（P2b/P3）：启动画面、状态栏、流式回答、工具块、斜杠命令与取消。

界面只消费 ``Agent.run`` 产出的事件流，不直接调用模型或统计 token：
状态栏中的轮次取自事件 ``turn``，``thinking``（``phase=end``）的用量显示为
“本轮 token”，``done.usage`` 累加到本次会话的“累计 token”。当前回答与状态栏由
``rich.live.Live`` 托管并约每秒刷新 8 次；回答结束或出现工具调用时停止
Live，用 ``rich.markdown.Markdown`` 把整段回答定稿一次；历史内容只在 Live
之外打印，不重绘。写工具执行前通过 :meth:`TUI.ask_confirm` 请求确认，默认
拒绝。Ctrl+C 在空闲时退出、确认时拒绝、任务运行中调用 ``Agent.cancel()``，
由内核在等待点产出 ``done(cancelled)``，打印“已中断当前任务。”后回到输入
循环；``/compact`` 调用 ``Agent.compact`` 把较早历史压缩为摘要。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import signal
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from types import FrameType
from typing import Any, Literal

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from agent.config import Config
from agent.events import Event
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
    "INPUT_PROMPT",
    "LIVE_REFRESH_PER_SECOND",
    "SUCCESS_SYMBOL",
    "TOOL_RESULT_LINES",
    "TUI",
    "VERSION_LINE",
    "banner_lines",
    "build_tool_block",
    "build_tools_table",
    "format_arguments_summary",
    "format_confirm_message",
    "format_error_message",
    "format_status_bar",
    "usage_total_tokens",
]

# 启动字符画（规格 9.2 的 AGENT 图案），每行显示宽度均不超过 60 列。
_BANNER_ART: tuple[str, ...] = (
    "   █████╗  ██████╗ ███████╗███╗   ██╗████████╗",
    "  ██╔══██╗██╔════╝ ██╔════╝████╗  ██║╚══██╔══╝",
    "  ███████║██║  ███╗█████╗  ██╔██╗ ██║   ██║",
    "  ██╔══██║██║   ██║██╔══╝  ██║╚██╗██║   ██║",
    "  ██║  ██║╚██████╔╝███████╗██║ ╚████║   ██║",
    "  ╚═╝  ╚═╝ ╚═════╝ ╚══════╝╚═╝  ╚═══╝   ╚═╝",
)

BANNER: str = "\n".join(_BANNER_ART)
BANNER_MIN_WIDTH = 60
VERSION_LINE: str = "AGENT 0.1.0 · 输入 /exit 或 /quit 退出 · /tools 查看工具"
INPUT_PROMPT = "› "
CONFIRM_PROMPT = "允许执行? [y/N] "
LIVE_REFRESH_PER_SECOND = 8.0
ARG_SUMMARY_LIMIT = 80
TOOL_RESULT_LINES = 4
TOOL_INDENT = "  "
RESULT_INDENT = "    "
SUCCESS_SYMBOL = "⏺"
FAILURE_SYMBOL = "✗"

_Phase = Literal["idle", "confirm", "running"]


@dataclass
class _TurnState:
    """一次任务运行中的流式渲染状态（内部使用，不属于公开接口）。"""

    live: Live | None = None
    reasoning: str = ""
    answer: str = ""
    reasoning_printed: bool = False
    answer_printed: bool = False
    pending_calls: dict[str, dict[str, Any]] = field(default_factory=dict)


def banner_lines(width: int) -> list[str]:
    """返回启动字符画行；终端宽度不足 60 列时降级为单行 ``AGENT`` 文字。"""
    if width < BANNER_MIN_WIDTH:
        return ["AGENT"]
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
    """构造 ``/tools`` 使用的工具表：名称、描述、权限与超时。"""
    table = Table(title="可用工具", header_style="bold", show_lines=False)
    table.add_column("名称", style="bold", no_wrap=True)
    table.add_column("描述", overflow="fold")
    table.add_column("权限", no_wrap=True)
    table.add_column("超时", justify="right", no_wrap=True)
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
    摘要（``├─`` 开头）与一行耗时（``└─`` 开头）。成功用绿色 ``⏺``；失败与
    确认拒绝（``status=denied``）用红色 ``✗``，结果文本与耗时行标红，并在
    耗时行附上 ``status`` 便于核对。
    """
    summary = format_arguments_summary(arguments)
    symbol = SUCCESS_SYMBOL if ok else FAILURE_SYMBOL
    symbol_style = "green" if ok else "bold red"
    first = Text(TOOL_INDENT)
    first.append(symbol, style=symbol_style)
    first.append(f" {name} ", style="bold")
    first.append(summary)
    rows: list[Text] = [first]

    result_style = "" if ok else "red"
    result_lines = [] if not output.strip() else output.splitlines()[:TOOL_RESULT_LINES]
    for line in result_lines:
        row = Text(f"{RESULT_INDENT}├─ ")
        row.append(line, style=result_style)
        rows.append(row)

    if ok:
        elapsed_text = f"{elapsed_ms} ms"
        elapsed_style = "dim"
    else:
        elapsed_text = f"{elapsed_ms} ms（status={status}）"
        elapsed_style = "red"
    last = Text(f"{RESULT_INDENT}└─ ")
    last.append(elapsed_text, style=elapsed_style)
    rows.append(last)
    return rows


def _coerce_elapsed_ms(value: Any) -> int:
    """把事件里的 ``elapsed_ms`` 规范为非负整数；缺失或非法值按 0 处理。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return max(0, int(value))


class TUI:
    """基于 rich 的终端交互界面：三段布局、流式渲染、工具块、斜杠命令与取消。

    依赖全部由构造方注入：``agent`` 提供事件流、工具注册表与取消/压缩接口，
    ``store`` 用于校验和恢复会话，``config`` 提供模型名与权限模式；``console``
    与 ``read_line`` 可注入以便测试。界面本身不调用模型统计 token，轮次与用量
    全部取自事件（``done.usage`` 只累加到本次会话累计，不推算分项）。
    输入读取直接同步调用 ``self._read_line``，这样 SIGINT
    处理函数与测试注入的输入脚本都能按预期工作。
    """

    def __init__(
        self,
        agent: Agent,
        *,
        store: SQLiteStore,
        config: Config,
        console: Console | None = None,
        read_line: Callable[[str], str] | None = None,
    ) -> None:
        """保存注入的依赖，并初始化界面状态与信号处理字段。"""
        self.agent = agent
        self.store = store
        self.config = config
        self.console: Console = Console() if console is None else console
        self._read_line: Callable[[str], str] = (
            input if read_line is None else read_line
        )
        self._session_id: str | None = None
        self._total_tokens = 0
        self._turn = 0
        self._turn_tokens: int | None = None
        self._state = _TurnState()
        self._phase: _Phase = "idle"
        self._previous_sigint: Any = None
        self._sigint_installed = False

    async def ask_confirm(self, spec: ToolSpec, args: dict[str, Any]) -> bool:
        """写工具执行前向用户确认：打印工具名与完整参数，仅 ``y``/``yes`` 放行。

        默认拒绝：空输入、其它文本、EOF 与 Ctrl+C 都返回 False。等待输入期间
        SIGINT 处理函数会抛出 KeyboardInterrupt，这里捕获并按拒绝处理；若 Live
        仍在运行会先停止它，避免确认提示与流式区域叠在一起。
        """
        self._stop_live()
        self.console.print(
            Text(format_confirm_message(spec, args), style="bold yellow")
        )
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
        """启动终端界面：校验并恢复会话，进入输入循环后返回退出码。

        传入的 ``session_id`` 非空但不存在时打印错误并返回 1；否则打印字符画、
        版本行与初始状态栏，恢复该会话已有的用户/助手消息，再循环读取输入。
        ``/exit``、``/quit``、输入结束或空闲时 Ctrl+C 返回 0；任务运行中按
        Ctrl+C 调用 ``Agent.cancel()``，内核产出 ``done(cancelled)`` 后打印
        中断提示并回到输入循环。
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
            self._print_startup()
            if restored is not None:
                self._restore_history(restored)
            return await self._input_loop()
        except KeyboardInterrupt:
            self._print("已退出。")
            return 0
        finally:
            self._phase = "idle"
            try:
                self._stop_live()
            finally:
                self._restore_sigint()

    async def _input_loop(self) -> int:
        """输入循环：空输入忽略，斜杠命令就地处理（含 /compact），其余作为任务运行。"""
        while True:
            self._phase = "idle"
            try:
                line = self._read_line(INPUT_PROMPT)
            except EOFError:
                self._print("已退出。")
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
        """兜底中断后的复位：清空缓冲与待配对调用，打印中断提示与状态栏。"""
        state = self._state
        state.reasoning = ""
        state.answer = ""
        state.reasoning_printed = True
        state.answer_printed = True
        state.pending_calls.clear()
        self._turn = 0
        self._turn_tokens = None
        self._print("已中断当前任务。")
        self._print_status()

    async def _handle_command(self, line: str) -> int | None:
        """处理斜杠命令（含异步的 /compact）；返回退出码表示退出，None 表示继续循环。"""
        parts = line.split(maxsplit=1)
        command = parts[0].lower()
        argument = parts[1].strip() if len(parts) > 1 else ""
        if command in ("/exit", "/quit"):
            self._print("已退出。")
            return 0
        if command == "/tools":
            self.console.print(build_tools_table(self.agent.registry.specs()))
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
        self._print(
            f"未识别的命令：{line}"
            "（可用：/tools、/thinking、/compact、/clear、/exit、/quit）"
        )
        return None

    def _handle_thinking_command(self, argument: str) -> None:
        """执行 ``/thinking``：无参数显示当前档位，带参数切换；非法档位提示可选值。"""
        if not argument:
            self._print(f"当前思考档位：{self.agent.thinking}")
            return
        try:
            self.agent.set_thinking(argument)
        except ValueError:
            self._print_error(f"思考档位无效：{argument}（可选：low/high/max）")
            return
        self._print(f"思考档位已切换为：{self.agent.thinking}")

    def _handle_clear_command(self) -> None:
        """执行 ``/clear``：丢弃当前会话编号与界面累计 token，不删除数据库历史。"""
        self._session_id = None
        self._total_tokens = 0
        self._turn = 0
        self._turn_tokens = None
        self._state.pending_calls.clear()
        self._print(
            "已清除当前会话：下一条消息将新建会话"
            "（新会话不带旧历史；数据库中的历史仍保留）。"
        )
        self._print_status()

    async def _handle_compact_command(self) -> None:
        """执行 ``/compact``：把较早历史压缩为摘要并保留最近一组，错误留在输入循环。"""
        if self._session_id is None:
            self._print("当前没有可压缩的会话。")
            return
        try:
            summary, replaced = await self.agent.compact(self._session_id)
        except ModelError as exc:
            error_text = format_error_message(exc.code, exc.message)
            self.console.print(Text(error_text, style="bold red"))
            return
        if replaced == 0:
            self._print("无需压缩：没有更早的消息。")
            return
        self._print(f"已把 {replaced} 条消息压缩为 {len(summary)} 字摘要")

    def _handle_event(self, event: Event) -> None:
        """按事件类型分发渲染：思考/正文增量、工具调用、完成与错误。"""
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

    def _render_tool_result(self, data: dict[str, Any]) -> None:
        """收到工具结果后打印完整工具块：状态符号、参数摘要、结果摘要与耗时。"""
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
        rows = build_tool_block(
            name=name,
            arguments=arguments,
            ok=ok,
            status=status,
            output=str(data.get("output", "")),
            elapsed_ms=_coerce_elapsed_ms(data.get("elapsed_ms")),
        )
        for row in rows:
            self.console.print(row)

    def _handle_done(self, data: dict[str, Any]) -> None:
        """处理 done：先按 reason 提示，再定稿、累加 token、清轮次并打印状态栏。"""
        raw_reason = data.get("reason")
        reason = raw_reason if isinstance(raw_reason, str) else ""
        if reason == "cancelled":
            self._stop_live()
            self._print("已中断当前任务。")
        elif reason and reason != "completed":
            self._stop_live()
            self._print(f"任务结束：{reason}。")
        self._finalize_content()
        total = usage_total_tokens(data.get("usage"))
        if total is not None:
            self._total_tokens += total
        self._turn = 0
        self._turn_tokens = None
        self._state.pending_calls.clear()
        self._print_status()

    def _handle_error(self, data: dict[str, Any]) -> None:
        """处理 error：停止 Live、丢弃未定稿内容，红色输出错误码与原因。"""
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
        self.console.print(Text(format_error_message(code, message), style="bold red"))
        self._print_status()

    def _finalize_content(self) -> None:
        """停止 Live 并把本轮思考与回答各定稿打印一次（历史内容只在 Live 外打印）。"""
        state = self._state
        self._stop_live()
        if not state.reasoning_printed:
            state.reasoning_printed = True
            if state.reasoning.strip():
                self.console.print(Text(f"思考：{state.reasoning}", style="dim"))
        if not state.answer_printed:
            state.answer_printed = True
            if state.answer.strip():
                self.console.print(Markdown(state.answer))

    def _build_live_renderable(self) -> Group:
        """构造 Live 区域内容：状态栏、暗色思考文本与流式回答正文。"""
        state = self._state
        items: list[RenderableType] = [self._status_text()]
        if state.reasoning:
            items.append(Text(f"思考：{state.reasoning}", style="dim"))
        if state.answer:
            items.append(Text(state.answer))
        elif not state.reasoning:
            items.append(Text("思考中…", style="dim"))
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
            self.console.print(Text(line, style="bold cyan"))
        self.console.print(Text(VERSION_LINE, style="dim"))
        self._print_status()

    def _restore_history(self, session_id: str) -> None:
        """回放会话历史：用户消息加 ``› `` 前缀，助手正文按 Markdown 渲染。

        工具消息、系统摘要与助手推理内容不显示；空正文的助手消息（例如只含
        工具调用的中间消息）跳过。
        """
        for message in self.store.load_messages(session_id):
            role = str(message.get("role", ""))
            content = str(message.get("content") or "")
            if role == "user":
                self._print(f"› {content}")
            elif role == "assistant" and content.strip():
                self.console.print(Markdown(content))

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
        """以红色打印带“错误：”前缀的错误信息。"""
        self.console.print(Text(f"错误：{message}", style="bold red"))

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
