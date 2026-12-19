"""命令行入口：P2a 单次任务/会话命令与 P2b 交互式 TUI。

用法：
    uv run python -m agent "任务" [--thinking low|high|max] [--mode ...] [--yes]
    uv run python -m agent --session <id> "任务"
    uv run python -m agent [--session <id>]
    uv run python -m agent "任务" --model qwen
    uv run python -m agent --list
    uv run python -m agent --show <id>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from agent import paths
from agent.config import (
    MODE_VALUES,
    Config,
    ConfigError,
    load_config,
)
from agent.executor import Executor
from agent.loop import Agent
from agent.model import ModelAdapter, ModelError
from agent.registry import ToolSpec, discover_tools
from agent.storage import (
    ConversationRow,
    MessageRow,
    SQLiteStore,
    ToolLogRow,
)
from agent.tui import TUI

THINKING_CHOICES: tuple[str, ...] = ("low", "high", "max")
ConfirmCallback = Callable[[ToolSpec, dict[str, Any]], Awaitable[bool] | bool]


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器（单次任务、交互式 TUI、会话查询与权限选项）。"""
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="TTG Agent：运行单次任务、进入交互式 TUI，或查询历史会话。",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="要交给智能体完成的任务文本；省略时进入交互式 TUI",
    )
    parser.add_argument(
        "--thinking",
        choices=THINKING_CHOICES,
        default=None,
        help="覆盖 .env 中的 THINKING 思考档位",
    )
    parser.add_argument(
        "--mode",
        choices=MODE_VALUES,
        default=None,
        help="覆盖 .env 中的 MODE 权限模式",
    )
    parser.add_argument(
        "--model",
        metavar="NAME",
        default=None,
        help=(
            "选择模型条目名称（默认 default 即 .env 的 MODEL；备用厂商如 "
            "qwen/kimi/minimax/zhipu，需配置对应环境变量 Key），"
            "未知名称时报错并列出可用名称"
        ),
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="跳过写前确认（仅建议测试/实验使用）",
    )
    parser.add_argument(
        "--web",
        action="store_true",
        help="启动单页 Web 界面（默认只监听本机）",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Web 界面监听地址，默认 127.0.0.1",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Web 界面端口，默认 8765",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="启动 Web 界面后不自动打开浏览器",
    )
    query = parser.add_mutually_exclusive_group()
    query.add_argument(
        "--list",
        dest="list_sessions",
        action="store_true",
        help="列出历史会话后退出（不需要 API_KEY）",
    )
    query.add_argument(
        "--show",
        metavar="ID",
        default=None,
        help="打印指定会话的消息与工具调用记录后退出（不需要 API_KEY）",
    )
    parser.add_argument(
        "--session",
        metavar="ID",
        default=None,
        help="恢复已有会话：带任务时单次续跑，不带任务时进入交互式 TUI",
    )
    return parser


def _print_error(code: str, message: str) -> None:
    """把错误事件打印到标准错误，便于脚本区分正常输出与失败信息。"""
    print(f"\n[错误] code={code}：{message}", file=sys.stderr, flush=True)


def _print_cli_error(message: str) -> int:
    """打印查询类命令的错误并返回失败退出码 1。"""
    print(f"错误：{message}", file=sys.stderr, flush=True)
    return 1


def _close_streams(*, reasoning_open: bool, message_open: bool) -> tuple[bool, bool]:
    """在切换事件块时补齐尚未结束的行，返回更新后的行状态。"""
    if reasoning_open:
        print(flush=True)
        reasoning_open = False
    if message_open:
        print(flush=True)
        message_open = False
    return reasoning_open, message_open


def _format_usage(usage: Any) -> str:
    """把 usage 字典格式化成一行便于核对的文本。"""
    if not isinstance(usage, dict):
        return "未返回"
    prompt = usage.get("prompt_tokens", 0)
    completion = usage.get("completion_tokens", 0)
    total = usage.get("total_tokens", 0)
    return f"prompt={prompt} completion={completion} total={total}"


async def _allow_all(spec: ToolSpec, args: dict[str, Any]) -> bool:
    """恒真确认回调：用于 --yes，跳过写前确认。"""
    return True


async def _stdin_confirm(spec: ToolSpec, args: dict[str, Any]) -> bool:
    """默认写前确认：在标准错误显示工具与完整参数，从标准输入读取 y/N。"""
    pretty = json.dumps(args, ensure_ascii=False)
    print(f"\n[确认] 工具 {spec.name} 请求执行：{pretty}", file=sys.stderr, flush=True)
    print("允许执行? [y/N] ", end="", file=sys.stderr, flush=True)
    try:
        answer = await asyncio.to_thread(input)
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def _persist_settings(store: SQLiteStore, config: Config, *, confirm: bool) -> None:
    """把非敏感配置写入 setting 表；绝不写入 API_KEY。"""
    settings = {
        "model": config.model,
        "base_url": config.base_url,
        "workspace": str(config.workspace),
        "mode": config.mode,
        "confirm": "true" if confirm else "false",
        "thinking": config.thinking,
        "max_turns": str(config.max_turns),
    }
    for key, value in settings.items():
        store.set_setting(key, value)


def _warn_full_mode(config: Config) -> None:
    """权限模式为 full 时向标准错误打印启动警告。"""
    if config.mode == "full":
        print(
            "[警告] 权限模式 full：已取消工作区路径与 Shell 白名单限制，"
            "模型可访问本机任意路径，请谨慎使用。",
            file=sys.stderr,
            flush=True,
        )


async def _consume(
    agent: Agent,
    prompt: str,
    *,
    session_id: str | None = None,
) -> int:
    """消费事件流：边打印过程，边收集最后一轮的正文作为最终回答。"""
    current_text = ""
    final_text = ""
    reasoning_open = False
    message_open = False
    session_printed = False
    finished_ok = False
    has_terminal = False

    async for event in agent.run(prompt, session_id=session_id):
        data = event.data
        if not session_printed and event.type != "error":
            print(f"会话：{event.session_id}", flush=True)
            session_printed = True
        if event.type == "thinking":
            phase = data.get("phase")
            if phase == "start":
                reasoning_open, message_open = _close_streams(
                    reasoning_open=reasoning_open, message_open=message_open
                )
                current_text = ""
                print(f"\n[第 {event.turn} 轮] 思考中……", flush=True)
            elif phase == "delta":
                if message_open:
                    print(flush=True)
                    message_open = False
                if not reasoning_open:
                    print("  思考：", end="", flush=True)
                    reasoning_open = True
                print(str(data.get("delta", "")), end="", flush=True)
            elif phase == "end":
                if reasoning_open or message_open:
                    print(flush=True)
                    reasoning_open = False
                    message_open = False
                print(f"  [用量] {_format_usage(data.get('usage'))}", flush=True)
        elif event.type == "message":
            if reasoning_open:
                print(flush=True)
                reasoning_open = False
            if not message_open:
                print(f"[第 {event.turn} 轮] 回答：", end="", flush=True)
                message_open = True
            delta = str(data.get("delta", ""))
            current_text += delta
            print(delta, end="", flush=True)
        elif event.type == "tool_call":
            reasoning_open, message_open = _close_streams(
                reasoning_open=reasoning_open, message_open=message_open
            )
            arguments = data.get("arguments")
            if isinstance(arguments, dict):
                arguments_text = json.dumps(arguments, ensure_ascii=False)
            else:
                arguments_text = str(arguments)
            print(
                f"  → 调用工具 {data.get('name')} {arguments_text}",
                flush=True,
            )
        elif event.type == "tool_result":
            reasoning_open, message_open = _close_streams(
                reasoning_open=reasoning_open, message_open=message_open
            )
            output = str(data.get("output", "")).replace("\n", "\n      ")
            elapsed = data.get("elapsed_ms", 0)
            if data.get("ok"):
                print(
                    f"  ✓ {data.get('name')} 成功（{elapsed} ms）：{output}",
                    flush=True,
                )
            else:
                print(
                    f"  ✗ {data.get('name')} 失败"
                    f"（status={data.get('status')}，{elapsed} ms）：{output}",
                    flush=True,
                )
        elif event.type == "done":
            reasoning_open, message_open = _close_streams(
                reasoning_open=reasoning_open, message_open=message_open
            )
            final_text = current_text
            usage_text = _format_usage(data.get("usage"))
            print(
                f"\n[完成] reason={data.get('reason')}，"
                f"轮次={data.get('turns')}，tokens: {usage_text}",
                flush=True,
            )
            finished_ok = True
            has_terminal = True
        elif event.type == "error":
            reasoning_open, message_open = _close_streams(
                reasoning_open=reasoning_open, message_open=message_open
            )
            _print_error(
                str(data.get("code", "internal_error")),
                str(data.get("message", "")),
            )
            has_terminal = True
        else:
            print(
                f"[{event.type}] {json.dumps(data, ensure_ascii=False)}",
                flush=True,
            )

    if not has_terminal:
        _print_error("internal_error", "事件流未以 done 或 error 结束")
        return 1
    if not finished_ok:
        return 1

    print("\n最终回答：", flush=True)
    print(final_text if final_text else "（模型未返回正文）", flush=True)
    return 0


async def _run_task(
    prompt: str,
    config: Config,
    *,
    session_id: str | None,
    yes: bool,
) -> int:
    """组装 P2a 组件并运行一次任务（SQLite 落盘、权限与确认）。"""
    _warn_full_mode(config)
    registry = discover_tools()
    confirm: ConfirmCallback = _allow_all if yes else _stdin_confirm
    executor = Executor(
        registry,
        workspace=config.workspace,
        confirm=confirm,
        demo_db=paths.demo_db_path(),
        timeout_overrides={"shell": config.shell_timeout},
    )
    model = ModelAdapter(config)
    if session_id is not None and not paths.db_path().exists():
        return _print_cli_error(f"会话不存在：{session_id}")
    paths.ensure_demo_db()
    with SQLiteStore(paths.db_path()) as store:
        if session_id is not None and store.get_conversation(session_id) is None:
            return _print_cli_error(f"会话不存在：{session_id}")
        config.workspace.mkdir(parents=True, exist_ok=True)
        _persist_settings(store, config, confirm=not yes)
        agent = Agent(
            model=model,
            registry=registry,
            executor=executor,
            store=store,
            config=config,
        )
        return await _consume(agent, prompt, session_id=session_id)


async def _run_interactive(
    config: Config,
    *,
    session_id: str | None,
    yes: bool,
) -> int:
    """组装组件并进入 P2b 交互式 TUI；会话不存在时报错退出且不建库。"""
    _warn_full_mode(config)
    db_path = paths.db_path()
    if session_id is not None:
        if not db_path.exists():
            return _print_cli_error(f"会话不存在：{session_id}")
        with SQLiteStore(db_path) as probe:
            if probe.get_conversation(session_id) is None:
                return _print_cli_error(f"会话不存在：{session_id}")
    registry = discover_tools()
    holder: dict[str, TUI] = {}
    paths.ensure_demo_db()

    async def _confirm(spec: ToolSpec, args: dict[str, Any]) -> bool:
        """把执行器的写前确认委托给当前 TUI；TUI 未就绪时默认拒绝。"""
        tui = holder.get("tui")
        if tui is None:
            return False
        return await tui.ask_confirm(spec, args)

    confirm: ConfirmCallback = _allow_all if yes else _confirm
    executor = Executor(
        registry,
        workspace=config.workspace,
        confirm=confirm,
        demo_db=paths.demo_db_path(),
        timeout_overrides={"shell": config.shell_timeout},
    )
    model = ModelAdapter(config)
    with SQLiteStore(db_path) as store:
        config.workspace.mkdir(parents=True, exist_ok=True)
        _persist_settings(store, config, confirm=not yes)
        agent = Agent(
            model=model,
            registry=registry,
            executor=executor,
            store=store,
            config=config,
        )
        tui = TUI(agent, store=store, config=config)
        holder["tui"] = tui
        return await tui.run(session_id)


def _print_conversations(rows: list[ConversationRow]) -> None:
    """按表格行打印会话列表。"""
    if not rows:
        print("（暂无会话）", flush=True)
        return
    print("会话编号\t标题\t模型\t更新时间", flush=True)
    for row in rows:
        title = row.title.replace("\t", " ")
        print(f"{row.id}\t{title}\t{row.model}\t{row.updated_at}", flush=True)


def _print_indented(text: str, prefix: str = "    ") -> None:
    """打印多行文本，每行加固定缩进。"""
    for line in text.splitlines() or [""]:
        print(f"{prefix}{line}", flush=True)


def _print_session_detail(
    session: ConversationRow,
    messages: list[MessageRow],
    logs: list[ToolLogRow],
) -> None:
    """打印一个会话的元数据、消息与工具调用记录（供 --show 使用）。"""
    print(f"会话：{session.id}", flush=True)
    print(f"标题：{session.title}", flush=True)
    print(f"模型：{session.model}", flush=True)
    print(f"创建：{session.created_at}", flush=True)
    print(f"更新：{session.updated_at}", flush=True)
    print("\n--- 消息 ---", flush=True)
    if not messages:
        print("（暂无消息）", flush=True)
    for message in messages:
        header = f"#{message.seq} [{message.role}]"
        if message.tool_call_id is not None:
            header += f" (call_id={message.tool_call_id})"
        print(header, flush=True)
        _print_indented(message.content if message.content else "（空）")
        if message.reasoning_content is not None:
            print("    reasoning_content:", flush=True)
            _print_indented(message.reasoning_content, prefix="      ")
        if message.tool_calls is not None:
            print("    tool_calls:", flush=True)
            _print_indented(message.tool_calls, prefix="      ")
    print("\n--- 工具调用记录 ---", flush=True)
    if not logs:
        print("（无工具调用记录）", flush=True)
    for index, log in enumerate(logs, start=1):
        print(
            f"#{index} turn={log.turn} {log.tool_name} "
            f"call_id={log.call_id} status={log.status} "
            f"elapsed_ms={log.elapsed_ms}",
            flush=True,
        )
        print(f"    参数：{log.arguments}", flush=True)
        print("    结果：", flush=True)
        _print_indented(log.result, prefix="      ")


def _handle_list() -> int:
    """处理 --list：列出历史会话；数据库不存在时输出空提示且不创建文件。"""
    db_path = paths.db_path()
    if not db_path.exists():
        print("（暂无会话）", flush=True)
        return 0
    try:
        with SQLiteStore(db_path) as store:
            rows = store.list_conversations()
    except sqlite3.Error as exc:
        return _print_cli_error(f"读取会话数据库失败：{exc}")
    _print_conversations(rows)
    return 0


def _handle_show(session_id: str) -> int:
    """处理 --show <id>：打印会话消息与工具记录；不存在时报错退出。"""
    db_path = paths.db_path()
    if not db_path.exists():
        return _print_cli_error(f"会话不存在：{session_id}")
    try:
        with SQLiteStore(db_path) as store:
            session = store.get_conversation(session_id)
            if session is None:
                return _print_cli_error(f"会话不存在：{session_id}")
            messages = store.get_message_rows(session_id)
            logs = store.get_tool_logs(session_id)
    except sqlite3.Error as exc:
        return _print_cli_error(f"读取会话数据库失败：{exc}")
    _print_session_detail(session, messages, logs)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """命令行主函数：成功返回 0，配置或运行错误返回非零。"""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_sessions or args.show is not None:
        if (
            args.prompt is not None
            or args.session is not None
            or args.thinking is not None
            or args.mode is not None
            or args.model is not None
            or args.yes
            or args.web
        ):
            parser.error(
                "--list / --show 不能与任务文本、--session、"
                "--thinking、--mode、--model、--yes、--web 同用"
            )
        if args.list_sessions:
            return _handle_list()
        assert args.show is not None
        return _handle_show(args.show)

    try:
        config = load_config(thinking=args.thinking, mode=args.mode)
        if args.model is not None:
            config = config.select_model(args.model)
    except ConfigError as exc:
        _print_error("config_error", str(exc))
        return 1
    if not config.api_key:
        print(
            "[提示] 尚未配置 API Key：可在 TTG Agent 图形界面「设置」中填写，"
            f"或编辑配置文件：{paths.env_file()}",
            file=sys.stderr,
            flush=True,
        )
    try:
        if args.web:
            if args.prompt is not None or args.session is not None:
                parser.error("--web 不能与任务文本、--session 同用")
            from agent.web import serve_web

            return serve_web(
                config,
                yes=args.yes,
                host=args.host,
                port=args.port,
                open_browser=not args.no_open,
            )
        if args.prompt is None:
            return asyncio.run(
                _run_interactive(config, session_id=args.session, yes=args.yes)
            )
        return asyncio.run(
            _run_task(args.prompt, config, session_id=args.session, yes=args.yes)
        )
    except ModelError as exc:
        _print_error(exc.code, exc.message)
        return 1
    except (sqlite3.Error, OSError) as exc:
        _print_error("internal_error", f"会话或工作区读写失败：{exc}")
        return 1
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
