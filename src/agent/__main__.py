"""单次任务命令行入口（P1）。

用法：`uv run python -m agent "任务" [--thinking low|high|max]`。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from typing import Any

from agent.config import Config, ConfigError, load_config
from agent.executor import Executor
from agent.loop import Agent
from agent.model import ModelAdapter, ModelError
from agent.registry import discover_tools
from agent.storage import MemoryStore

THINKING_CHOICES: tuple[str, ...] = ("low", "high", "max")


def build_parser() -> argparse.ArgumentParser:
    """构造 P1 单次任务命令行的参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="python -m agent",
        description="运行一次通用智能体任务并打印事件流与最终回答。",
    )
    parser.add_argument("prompt", help="要交给智能体完成的任务文本")
    parser.add_argument(
        "--thinking",
        choices=THINKING_CHOICES,
        default=None,
        help="覆盖 .env 中的 THINKING 思考档位",
    )
    return parser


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


def _print_error(code: str, message: str) -> None:
    """把错误事件打印到标准错误，便于脚本区分正常输出与失败信息。"""
    print(f"\n[错误] code={code}：{message}", file=sys.stderr, flush=True)


async def _consume(agent: Agent, prompt: str) -> int:
    """消费事件流：边打印过程，边收集最后一轮的正文作为最终回答。"""
    current_text = ""
    final_text = ""
    reasoning_open = False
    message_open = False
    finished_ok = False
    has_terminal = False

    async for event in agent.run(prompt):
        data = event.data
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


async def _run_once(prompt: str, config: Config) -> int:
    """组装 P1 各组件并运行一次任务。"""
    registry = discover_tools()
    executor = Executor(registry, workspace=config.workspace)
    store = MemoryStore()
    model = ModelAdapter(config)
    agent = Agent(
        model=model,
        registry=registry,
        executor=executor,
        store=store,
        config=config,
    )
    return await _consume(agent, prompt)


def main(argv: Sequence[str] | None = None) -> int:
    """命令行主函数：成功返回 0，配置或运行错误返回非零。"""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(thinking=args.thinking)
    except ConfigError as exc:
        _print_error("config_error", str(exc))
        return 1
    try:
        return asyncio.run(_run_once(args.prompt, config))
    except ModelError as exc:
        _print_error(exc.code, exc.message)
        return 1
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
