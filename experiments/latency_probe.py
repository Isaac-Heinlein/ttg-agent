r"""主模型首字延迟探测：10 个短提示 × 3 次真实请求，记录首个内容增量的到达时间。

用法（从项目根 ``E:\\Project\\agent-platform`` 运行）::

    uv run python experiments/latency_probe.py --dry-run
    uv run python experiments/latency_probe.py --budget-cny 0.5

设计要点：
- 走与 CLI / Web 相同的 ``Agent.run`` 事件流（系统提示、全部工具、SQLite 会话），
  每次运行使用独立的临时工作区（含 notes.txt）与数据库；提示中 5 个需要工具、
  5 个不需要，所有请求都提供工具集（与产品路径一致）。
- 首字延迟：从收到第一轮 ``thinking phase=start`` 事件（即首个模型请求即将发出）
  到收到第一条带内容的 ``thinking`` 增量或 ``message`` 增量事件，用
  ``time.perf_counter`` 计时；端到端耗时为同一起点到 ``done`` / ``error`` 事件。
- 费用按 DeepSeek Flash 口径估算（复用 ``run_experiments.estimate_cost_cny``）；
  预算闸在每次请求前检查估算累计费用，达到预算即不再运行并记 skipped。
- ``--dry-run`` 只打印计划，不调用任何 API。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import shutil
import statistics
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(ROOT), str(ROOT / "tests"), str(ROOT / "experiments")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import run_experiments as rx  # noqa: E402
from experiment_tasks import NOTES_TXT  # noqa: E402

from agent.config import Config, load_config  # noqa: E402

DEFAULT_REPEAT = 3
DEFAULT_BUDGET_CNY = 0.5
RUN_MAX_TURNS = 8
FINAL_ANSWER_LIMIT = 4000
ERROR_MESSAGE_LIMIT = 500


@dataclass(frozen=True)
class ProbePrompt:
    """一个延迟探测提示：编号、标签、文本与是否期望调用工具。"""

    id: str
    label: str
    prompt: str
    expects_tool: bool


PROMPTS: tuple[ProbePrompt, ...] = (
    ProbePrompt("L01", "当前时间", "用 now 工具告诉我现在几点", True),
    ProbePrompt("L02", "计算器", "用 calculator 计算 17*23", True),
    ProbePrompt("L03", "自我介绍", "用一句话介绍你自己", False),
    ProbePrompt("L04", "读文件首行", "读取 notes.txt 的第一行", True),
    ProbePrompt("L05", "状态码含义", "用一句话说明 HTTP 状态码 404 的含义", False),
    ProbePrompt(
        "L06", "心算", "不用工具，直接心算 128+256 等于多少？只回答数字", False
    ),
    ProbePrompt("L07", "文件行数", "读取 notes.txt，告诉我共有多少行", True),
    ProbePrompt("L08", "解释概念", "用一句话解释什么是工具调用", False),
    ProbePrompt(
        "L09",
        "学生总数",
        "只读查询 demo.db 的 students 表，告诉我一共有多少名学生",
        True,
    ),
    ProbePrompt("L10", "翻译", "把“工具调用”翻译成英文，只给出结果", False),
)


# ---------------------------------------------------------------------------
# 统计
# ---------------------------------------------------------------------------


def percentile(values: Sequence[float], pct: float) -> float | None:
    """最近秩百分位（nearest-rank）；空列表返回 None。"""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


def latency_stats(values: Sequence[float | None]) -> dict[str, Any]:
    """汇总一组毫秒数：样本数、最小值、中位数、平均值、P90 与最大值。"""
    present = [float(value) for value in values if value is not None]
    if not present:
        return {
            "n": len(values),
            "measured": 0,
            "min_ms": None,
            "median_ms": None,
            "mean_ms": None,
            "p90_ms": None,
            "max_ms": None,
        }
    return {
        "n": len(values),
        "measured": len(present),
        "min_ms": round(min(present), 1),
        "median_ms": round(statistics.median(present), 1),
        "mean_ms": round(statistics.fmean(present), 1),
        "p90_ms": round(percentile(present, 90) or 0.0, 1),
        "max_ms": round(max(present), 1),
    }


def build_plan(
    prompts: Sequence[ProbePrompt], repeat: int
) -> list[tuple[ProbePrompt, int]]:
    """轮转展开计划：每一轮覆盖全部提示，再进入下一轮，共 提示数 × repeat 次。"""
    return [(prompt, rep + 1) for rep in range(repeat) for prompt in prompts]


# ---------------------------------------------------------------------------
# 单次测量
# ---------------------------------------------------------------------------


def _empty_record(prompt: ProbePrompt, repeat_index: int) -> dict[str, Any]:
    """构造一次测量的默认记录（未测得时各字段为空）。"""
    return {
        "prompt_id": prompt.id,
        "label": prompt.label,
        "prompt": prompt.prompt,
        "expects_tool": prompt.expects_tool,
        "repeat": repeat_index,
        "request_to_first_content_ms": None,
        "first_content_kind": None,
        "end_to_end_ms": None,
        "tool_calls": 0,
        "tool_names": [],
        "turns": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "done_reason": "",
        "estimated_cost_cny": 0.0,
        "final_answer": "",
        "error": "",
        "started_at": None,
        "finished_at": None,
        "skipped": False,
        "skip_reason": None,
    }


async def measure_once(
    config: Config,
    registry: Any,
    workspace: Path,
    db_path: Path,
    prompt: ProbePrompt,
    repeat_index: int,
) -> dict[str, Any]:
    """运行一次提示并测量首字延迟与端到端耗时；单次异常只记录，不向调用方抛出。"""
    from agent.executor import Executor
    from agent.loop import Agent
    from agent.model import ModelAdapter
    from agent.storage import SQLiteStore

    record = _empty_record(prompt, repeat_index)
    started_at = datetime.now().astimezone()
    record["started_at"] = started_at.isoformat(timespec="seconds")
    run_config = replace_config(config, workspace)
    usage: dict[str, Any] | None = None
    request_at: float | None = None
    first_at: float | None = None
    done_at: float | None = None
    turn_texts: dict[int, str] = {}
    model: ModelAdapter | None = None
    try:
        rx._write_files(workspace, {"notes.txt": NOTES_TXT})
        executor = Executor(
            registry,
            workspace=workspace,
            confirm=rx._always_confirm,
            demo_db=ROOT / "data" / "demo.db",
            timeout_overrides={"shell": config.shell_timeout},
        )
        model = ModelAdapter(run_config)
        with SQLiteStore(db_path) as store:
            agent = Agent(
                model=model,
                registry=registry,
                executor=executor,
                store=store,
                config=run_config,
            )
            async for event in agent.run(prompt.prompt):
                now = perf_counter()
                data = event.data
                if (
                    request_at is None
                    and event.type == "thinking"
                    and data.get("phase") == "start"
                ):
                    request_at = now
                    continue
                if event.type == "thinking" and data.get("phase") == "delta":
                    if str(data.get("delta", "")) and first_at is None:
                        first_at = now
                        record["first_content_kind"] = "thinking"
                elif event.type == "message":
                    delta = str(data.get("delta", ""))
                    if delta:
                        turn_texts[event.turn] = turn_texts.get(event.turn, "") + delta
                        if first_at is None:
                            first_at = now
                            record["first_content_kind"] = "message"
                elif event.type == "tool_call":
                    record["tool_calls"] += 1
                    name = data.get("name")
                    if isinstance(name, str):
                        record["tool_names"].append(name)
                elif event.type == "done":
                    record["turns"] = max(record["turns"], event.turn)
                    record["done_reason"] = str(data.get("reason", ""))
                    usage = data.get("usage")
                    done_at = now
                elif event.type == "error":
                    record["turns"] = max(record["turns"], event.turn)
                    code = data.get("code")
                    record["done_reason"] = (
                        f"error:{code if isinstance(code, str) else 'unknown'}"
                    )
                    message = data.get("message")
                    if isinstance(message, str) and message.strip():
                        record["error"] = f"{code}: {message}"
                    done_at = now
    except Exception as exc:  # 单次测量异常不中断整个探测
        record["done_reason"] = "error:runner_exception"
        record["error"] = f"{type(exc).__name__}: {exc}"
        done_at = perf_counter()
    finally:
        if model is not None:
            client = getattr(model, "_client", None)
            close_client = getattr(client, "close", None)
            if callable(close_client):
                await close_client()

    if request_at is not None:
        if first_at is not None:
            record["request_to_first_content_ms"] = round(
                (first_at - request_at) * 1000, 1
            )
        if done_at is not None:
            record["end_to_end_ms"] = round((done_at - request_at) * 1000, 1)
    if isinstance(usage, dict):
        record["prompt_tokens"] = rx._as_int(usage.get("prompt_tokens"))
        record["completion_tokens"] = rx._as_int(usage.get("completion_tokens"))
        record["total_tokens"] = rx._as_int(usage.get("total_tokens"))
    if record["total_tokens"] <= 0:
        record["total_tokens"] = record["prompt_tokens"] + record["completion_tokens"]
    final_answer = ""
    for turn in sorted(turn_texts):
        if turn_texts[turn].strip():
            final_answer = turn_texts[turn]
    final_answer = rx._redact(final_answer, config.api_key)
    record["final_answer"] = final_answer[:FINAL_ANSWER_LIMIT] + (
        "…[已截断]" if len(final_answer) > FINAL_ANSWER_LIMIT else ""
    )
    record["error"] = rx._redact(record["error"], config.api_key)[:ERROR_MESSAGE_LIMIT]
    record["estimated_cost_cny"] = round(
        rx.estimate_cost_cny(
            record["prompt_tokens"], record["completion_tokens"], at=started_at
        ),
        6,
    )
    record["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    return record


def replace_config(config: Config, workspace: Path) -> Config:
    """返回本次测量使用的配置：独立工作区、workspace 权限、固定 max_turns。"""
    return replace(
        config, workspace=workspace, mode="workspace", max_turns=RUN_MAX_TURNS
    )


# ---------------------------------------------------------------------------
# 汇总与输出
# ---------------------------------------------------------------------------


def summarize_results(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """汇总首字延迟、端到端耗时、tokens 与费用：整体、按是否期望工具、按提示。"""
    executed = [entry for entry in results if not entry["skipped"]]

    def _group(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "runs": len(items),
            "request_to_first_content": latency_stats(
                [entry["request_to_first_content_ms"] for entry in items]
            ),
            "end_to_end": latency_stats([entry["end_to_end_ms"] for entry in items]),
            "total_tokens": sum(int(entry["total_tokens"]) for entry in items),
            "estimated_cost_cny": round(
                sum(float(entry["estimated_cost_cny"]) for entry in items), 6
            ),
        }

    by_tool = {
        "expects_tool": _group([e for e in executed if e["expects_tool"]]),
        "no_tool": _group([e for e in executed if not e["expects_tool"]]),
    }
    by_prompt = {
        prompt.id: _group([e for e in executed if e["prompt_id"] == prompt.id])
        for prompt in PROMPTS
    }
    first_kinds: dict[str, int] = {}
    for entry in executed:
        kind = str(entry["first_content_kind"] or "none")
        first_kinds[kind] = first_kinds.get(kind, 0) + 1
    overall = _group(executed)
    overall["model_requests"] = sum(int(entry["turns"]) for entry in executed)
    overall["first_content_kinds"] = first_kinds
    return {
        "overall": overall,
        "by_tool": by_tool,
        "by_prompt": by_prompt,
        "runs_planned": len(results),
        "runs_skipped": len(results) - len(executed),
    }


def _fmt_ms(value: Any) -> str:
    """把毫秒数格式化为定宽文本；未测得显示 -。"""
    return f"{value:.0f}" if isinstance(value, (int, float)) else "-"


def _print_summary(summary: dict[str, Any], budget: float) -> None:
    """打印整体、分组与按提示的延迟汇总与累计 tokens / 费用。"""
    overall = summary["overall"]
    first = overall["request_to_first_content"]
    end = overall["end_to_end"]
    print("\n===== 首字延迟汇总 =====", flush=True)
    print(
        f"样本 {first['measured']}/{first['n']}："
        f"中位数 {_fmt_ms(first['median_ms'])} ms，"
        f"平均 {_fmt_ms(first['mean_ms'])} ms，"
        f"P90 {_fmt_ms(first['p90_ms'])} ms，"
        f"最小 {_fmt_ms(first['min_ms'])} / 最大 {_fmt_ms(first['max_ms'])} ms；"
        f"首个内容类型 {overall['first_content_kinds']}",
        flush=True,
    )
    print(
        f"端到端：中位数 {_fmt_ms(end['median_ms'])} ms，"
        f"平均 {_fmt_ms(end['mean_ms'])} ms，P90 {_fmt_ms(end['p90_ms'])} ms",
        flush=True,
    )
    for key, label in (("expects_tool", "期望工具的提示"), ("no_tool", "纯文本提示")):
        group = summary["by_tool"][key]
        stats = group["request_to_first_content"]
        print(
            f"{label}（{stats['measured']} 次）："
            f"首字中位数 {_fmt_ms(stats['median_ms'])} ms，"
            f"平均 {_fmt_ms(stats['mean_ms'])} ms，P90 {_fmt_ms(stats['p90_ms'])} ms；"
            f"平均 tokens "
            f"{group['total_tokens'] / group['runs'] if group['runs'] else 0:.0f}",
            flush=True,
        )
    print("\n----- 按提示 -----", flush=True)
    for prompt in PROMPTS:
        group = summary["by_prompt"][prompt.id]
        stats = group["request_to_first_content"]
        print(
            f"{prompt.id} {prompt.label}（{stats['measured']} 次）："
            f"首字中位数 {_fmt_ms(stats['median_ms'])} ms，"
            f"P90 {_fmt_ms(stats['p90_ms'])} ms；"
            f"端到端中位数 {_fmt_ms(group['end_to_end']['median_ms'])} ms",
            flush=True,
        )
    print(
        f"\n累计：模型请求 {overall['model_requests']} 次，"
        f"tokens {overall['total_tokens']}，"
        f"费用估算 ¥{overall['estimated_cost_cny']:.4f} / "
        f"预算 ¥{rx._format_cny(budget)}",
        flush=True,
    )


def _print_run_line(
    position: int, total: int, entry: dict[str, Any], cumulative: float, budget: float
) -> None:
    """打印一次测量的状态行。"""
    if entry["skipped"]:
        print(
            f"[{position}/{total}] {entry['prompt_id']} 第{entry['repeat']}次 "
            f"跳过（{entry['skip_reason']}）",
            flush=True,
        )
        return
    kind = entry["first_content_kind"] or "-"
    print(
        f"[{position}/{total}] {entry['prompt_id']} 第{entry['repeat']}次 "
        f"首字={_fmt_ms(entry['request_to_first_content_ms'])} ms（{kind}）"
        f" 端到端={_fmt_ms(entry['end_to_end_ms'])} ms "
        f"tokens={entry['total_tokens']} 工具={entry['tool_calls']} "
        f"费用=¥{entry['estimated_cost_cny']:.4f} "
        f"累计=¥{cumulative:.4f}/¥{rx._format_cny(budget)} "
        f"done={entry['done_reason']}",
        flush=True,
    )
    if entry["error"]:
        print(f"    错误：{entry['error']}", flush=True)


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------


def _load_config() -> Config:
    """读取项目根 .env（环境变量 → 注册表回退），始终使用主模型条目。"""
    return load_config(ROOT / ".env")


def _resolve_out_path(raw: str | None, started_at: datetime) -> Path:
    """默认写到 experiments/results/latency_<时间戳>.json；显式路径相对当前目录。"""
    if raw is not None:
        out_path = Path(raw).expanduser()
        if not out_path.is_absolute():
            out_path = Path.cwd() / out_path
        return out_path.resolve()
    stamp = started_at.strftime("%Y%m%d_%H%M%S")
    return (ROOT / "experiments" / "results" / f"latency_{stamp}.json").resolve()


def _missing_settings(config: Config) -> list[str]:
    """返回缺失的必需配置项名称。"""
    return [
        name
        for name, value in (
            ("MODEL", config.model),
            ("BASE_URL", config.base_url),
            ("API_KEY", config.api_key),
        )
        if not value.strip()
    ]


def _print_plan(
    config: Config,
    plan: Sequence[tuple[ProbePrompt, int]],
    budget: float,
    *,
    dry_run: bool,
) -> None:
    """打印探测计划：模型、主机、提示数 × 重复次数与预算。"""
    print(
        "主模型首字延迟探测（"
        + ("--dry-run：不调用 API）" if dry_run else "真实调用）"),
        flush=True,
    )
    print(
        f"模型：{config.model}；"
        f"base_url 主机 {urlparse(config.base_url).netloc or config.base_url}；"
        f"思考档位：{config.thinking}；权限：workspace；"
        f"max_turns={RUN_MAX_TURNS}；写前确认：自动允许",
        flush=True,
    )
    prompt_count = len({prompt.id for prompt, _repeat in plan})
    repeat = max((repeat for _prompt, repeat in plan), default=0)
    print(
        f"提示 {prompt_count} 个 × {repeat} 次 = {len(plan)} 次"
        f"（期望工具 {sum(1 for p, _r in plan if p.expects_tool)} 次，纯文本 "
        f"{sum(1 for p, _r in plan if not p.expects_tool)} 次；轮转顺序）",
        flush=True,
    )
    print(f"预算上限：¥{rx._format_cny(budget)}", flush=True)


def _run_real(
    config: Config,
    plan: Sequence[tuple[ProbePrompt, int]],
    *,
    budget: float,
    out_path: Path,
) -> int:
    """逐次执行测量；预算闸与中断都记 skipped 并照常写结果。"""
    from agent.registry import discover_tools

    started_at = datetime.now().astimezone()
    _print_plan(config, plan, budget, dry_run=False)
    print(f"输出文件：{out_path}", flush=True)
    demo_db = ROOT / "data" / "demo.db"
    if not demo_db.is_file():
        print(f"错误：演示数据库不存在：{demo_db}", file=sys.stderr, flush=True)
        return 1
    registry = discover_tools()
    results: list[dict[str, Any]] = []
    total_cost = 0.0
    budget_reached = False
    interrupted = False
    temp_root = Path(tempfile.mkdtemp(prefix="latency_probe_"))
    try:
        for index, (prompt, repeat_index) in enumerate(plan, start=1):
            if total_cost >= budget:
                budget_reached = True
                skipped = _empty_record(prompt, repeat_index)
                skipped.update(
                    {
                        "skipped": True,
                        "skip_reason": "budget",
                        "done_reason": "skipped",
                        "error": (
                            f"估算累计费用 ¥{total_cost:.4f} 已达预算上限 "
                            f"¥{rx._format_cny(budget)}，未运行"
                        ),
                    }
                )
                results.append(skipped)
                _print_run_line(index, len(plan), skipped, total_cost, budget)
                continue
            run_dir = temp_root / f"run_{index:02d}_{prompt.id}"
            try:
                entry = asyncio.run(
                    measure_once(
                        config,
                        registry,
                        run_dir / "workspace",
                        run_dir / "agent.db",
                        prompt,
                        repeat_index,
                    )
                )
            except KeyboardInterrupt:
                interrupted = True
                skipped = _empty_record(prompt, repeat_index)
                skipped.update(
                    {
                        "skipped": True,
                        "skip_reason": "interrupted",
                        "done_reason": "skipped",
                        "error": "运行中被 Ctrl+C 中断，未完成",
                    }
                )
                results.append(skipped)
                break
            results.append(entry)
            total_cost = round(total_cost + float(entry["estimated_cost_cny"]), 6)
            _print_run_line(index, len(plan), entry, total_cost, budget)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)
    if interrupted:
        done = sum(1 for entry in results)
        for prompt, repeat_index in plan[done:]:
            skipped = _empty_record(prompt, repeat_index)
            skipped.update(
                {
                    "skipped": True,
                    "skip_reason": "interrupted",
                    "done_reason": "skipped",
                    "error": "收到 Ctrl+C，未运行",
                }
            )
            results.append(skipped)

    finished_at = datetime.now().astimezone()
    summary = summarize_results(results)
    summary["budget_reached"] = budget_reached
    summary["interrupted"] = interrupted
    meta = {
        "experiment": "latency_probe",
        "model": config.model,
        "base_url_host": urlparse(config.base_url).netloc or config.base_url,
        "thinking": config.thinking,
        "max_turns": RUN_MAX_TURNS,
        "mode": "workspace",
        "confirm": "auto_allow",
        "repeat": max((repeat for _prompt, repeat in plan), default=0),
        "prompts": [
            {
                "id": prompt.id,
                "label": prompt.label,
                "prompt": prompt.prompt,
                "expects_tool": prompt.expects_tool,
            }
            for prompt in PROMPTS
        ],
        "budget_cny": budget,
        "timing": (
            "request_to_first_content_ms：第一轮 thinking phase=start 事件"
            "到首条带内容的 "
            "thinking/message 增量事件；"
            "end_to_end_ms：同一起点到 done/error 事件"
        ),
        "pricing": {
            "basis": (
                "DeepSeek Flash：高峰 ¥2/¥8、空闲 ¥1/¥4 每百万 tokens"
                "（run_experiments.estimate_cost_cny）"
            )
        },
        "summary": summary,
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "elapsed_ms": round((finished_at - started_at).total_seconds() * 1000),
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"meta": meta, "results": results}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"\n结果已写入：{out_path}", flush=True)
    _print_summary(summary, budget)
    if budget_reached:
        print(
            f"预算闸已触发：累计估算费用 ¥{total_cost:.4f} ≥ 预算 "
            f"¥{rx._format_cny(budget)}，后续请求已记为 skipped。",
            flush=True,
        )
    if interrupted:
        print("收到 Ctrl+C：已保存已完成测量的结果，未运行项记为 skipped。", flush=True)
    return 130 if interrupted else 0


def _build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="python experiments/latency_probe.py",
        description=(
            "主模型首字延迟探测：10 个短提示 × 3 次真实请求，记录首字延迟、"
            "端到端耗时与 usage，结果写 experiments/results/latency_<时间>.json。"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印计划（模型、提示数、预算），不调用任何 API",
    )
    parser.add_argument(
        "--budget-cny",
        type=float,
        default=DEFAULT_BUDGET_CNY,
        metavar="FLOAT",
        help=(
            f"预算上限（元，默认 {DEFAULT_BUDGET_CNY:g}）；"
            "估算累计费用达到预算后不再运行"
        ),
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=DEFAULT_REPEAT,
        metavar="N",
        help=f"每个提示重复次数（默认 {DEFAULT_REPEAT}）",
    )
    parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help="结果 JSON 路径；默认 experiments/results/latency_<时间戳>.json",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：--dry-run 打印计划；否则真实测量并写结果。"""
    parser = _build_parser()
    args = parser.parse_args(argv)
    budget = float(args.budget_cny)
    if not math.isfinite(budget) or budget <= 0:
        print("错误：--budget-cny 必须为正数", file=sys.stderr, flush=True)
        return 2
    if args.repeat <= 0:
        print("错误：--repeat 必须为正整数", file=sys.stderr, flush=True)
        return 2
    try:
        config = _load_config()
    except Exception as exc:
        print(f"错误：配置无效：{exc}", file=sys.stderr, flush=True)
        return 1
    missing = _missing_settings(config)
    if missing:
        print(
            f"错误：缺少必要配置：{'、'.join(missing)}；请检查项目根 .env 或环境变量。",
            file=sys.stderr,
            flush=True,
        )
        return 1
    plan = build_plan(PROMPTS, args.repeat)
    out_path = _resolve_out_path(args.out, datetime.now().astimezone())
    if args.dry_run:
        _print_plan(config, plan, budget, dry_run=True)
        return 0
    try:
        return _run_real(config, plan, budget=budget, out_path=out_path)
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
