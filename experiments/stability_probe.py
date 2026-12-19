"""连续多轮稳定性探测：同一会话内连续执行多个短任务，统计完成率、耗时与用量。

用法：
    uv run python experiments/stability_probe.py --dry-run
    uv run python experiments/stability_probe.py --budget-cny 0.5
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _entry in (str(ROOT), str(ROOT / "tests"), str(ROOT / "experiments")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import run_experiments as rx  # noqa: E402
from experiment_tasks import NOTES_TXT  # noqa: E402

from agent.config import Config, load_config  # noqa: E402

DEFAULT_RUNS = 20
DEFAULT_BUDGET_CNY = 0.5
RUN_MAX_TURNS = 8
WORKSPACE_FILES: dict[str, str] = {
    "notes.txt": NOTES_TXT,
    "plan.txt": "本周计划：\n1. 完成实验\n2. 撰写论文\n3. 准备答辩\n",
    "team.txt": "项目：智能体平台\n成员：吴丰凯、李四\n",
}


@dataclass(frozen=True)
class TurnSpec:
    """稳定性探测的一轮：编号与提示词。"""

    id: str
    prompt: str


PROMPTS: tuple[TurnSpec, ...] = (
    TurnSpec("S01", "用 now 工具告诉我现在几点"),
    TurnSpec("S02", "用 calculator 计算 17*23，只给出结果"),
    TurnSpec("S03", "用一句话介绍你自己"),
    TurnSpec("S04", "用 calculator 计算 (56+44)*3，只给出结果"),
    TurnSpec("S05", "用一句话解释什么是工具调用"),
    TurnSpec("S06", "读取 notes.txt 的第一行"),
    TurnSpec("S07", "用一句话说明 HTTP 状态码 404 的含义"),
    TurnSpec("S08", "读取 plan.txt，告诉我共有多少行"),
    TurnSpec("S09", "把“工具调用”翻译成英文，只给出结果"),
    TurnSpec("S10", "用 calculator 计算 2 的 10 次方，只给出结果"),
    TurnSpec("S11", "用一句话说明什么是 API"),
    TurnSpec("S12", "用 calculator 计算 123+456，只给出结果"),
    TurnSpec("S13", "用一句话说明 Python 是什么"),
    TurnSpec("S14", "读取 team.txt，告诉我成员名单"),
    TurnSpec("S15", "用一句话说明什么是 JSON"),
    TurnSpec("S16", "用 calculator 计算 99*99，只给出结果"),
    TurnSpec("S17", "用一句话说明什么是 SQLite"),
    TurnSpec("S18", "用 calculator 计算 100/4，只给出结果"),
    TurnSpec("S19", "只读查询 demo.db 的 students 表，告诉我一共有多少名学生"),
    TurnSpec("S20", "用一句话总结你的能力"),
)


async def run_session(
    config: Config, workspace: Path, db_path: Path, runs: int, budget: float
) -> list[dict[str, Any]]:
    """在同一会话内顺序执行多轮任务，返回逐轮记录。"""
    from agent.executor import Executor
    from agent.loop import Agent
    from agent.model import ModelAdapter
    from agent.registry import discover_tools
    from agent.storage import SQLiteStore

    registry = discover_tools()
    executor = Executor(
        registry,
        workspace=workspace,
        confirm=rx._always_confirm,
        demo_db=ROOT / "data" / "demo.db",
        timeout_overrides={"shell": config.shell_timeout},
    )
    run_config = replace(
        config, workspace=workspace, mode="workspace", max_turns=RUN_MAX_TURNS
    )
    model = ModelAdapter(run_config)
    results: list[dict[str, Any]] = []
    total_cost = 0.0
    session_id = ""
    try:
        with SQLiteStore(db_path) as store:
            agent = Agent(
                model=model,
                registry=registry,
                executor=executor,
                store=store,
                config=run_config,
            )
            for index, spec in enumerate(PROMPTS[:runs], start=1):
                if total_cost >= budget:
                    results.append(
                        {
                            "index": index,
                            "id": spec.id,
                            "skipped": True,
                            "skip_reason": "budget",
                        }
                    )
                    continue
                started_at = datetime.now().astimezone()
                started = time.perf_counter()
                tool_calls = 0
                done_reason = ""
                error = ""
                usage: dict[str, Any] = {}
                async for event in agent.run(
                    spec.prompt, session_id=session_id or None
                ):
                    session_id = event.session_id or session_id
                    if event.type == "tool_call":
                        tool_calls += 1
                    elif event.type == "done":
                        done_reason = str(event.data.get("reason", ""))
                        raw_usage = event.data.get("usage")
                        if isinstance(raw_usage, dict):
                            usage = raw_usage
                    elif event.type == "error":
                        code = event.data.get("code")
                        done_reason = f"error:{code}"
                        error = str(event.data.get("message", ""))[:300]
                prompt_tokens = int(usage.get("prompt_tokens") or 0)
                completion_tokens = int(usage.get("completion_tokens") or 0)
                cost = rx.estimate_cost_cny(
                    prompt_tokens, completion_tokens, at=started_at
                )
                total_cost += cost
                results.append(
                    {
                        "index": index,
                        "id": spec.id,
                        "prompt": spec.prompt,
                        "skipped": False,
                        "done_reason": done_reason,
                        "tool_calls": tool_calls,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "total_tokens": prompt_tokens + completion_tokens,
                        "elapsed_ms": round((time.perf_counter() - started) * 1000),
                        "estimated_cost_cny": round(cost, 6),
                        "error": error,
                    }
                )
                print(
                    f"[{index}/{runs}] {spec.id} done={done_reason} "
                    f"tokens={prompt_tokens + completion_tokens} "
                    f"耗时={results[-1]['elapsed_ms']}ms 累计=¥{total_cost:.4f}",
                    flush=True,
                )
    finally:
        client = getattr(model, "_client", None)
        close = getattr(client, "close", None)
        if callable(close):
            await close()
    return results


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"median": None, "mean": None, "max": None}
    ordered = sorted(values)
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    return {
        "median": round(median, 1),
        "mean": round(sum(ordered) / len(ordered), 1),
        "max": round(ordered[-1], 1),
    }


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """汇总完成率、耗时与用量。"""
    executed = [item for item in results if not item.get("skipped")]
    completed = sum(1 for item in executed if item.get("done_reason") == "completed")
    elapsed = [float(item["elapsed_ms"]) for item in executed]
    return {
        "planned": len(results),
        "executed": len(executed),
        "skipped": len(results) - len(executed),
        "completed": completed,
        "completion_rate": round(completed / len(executed), 4) if executed else None,
        "elapsed_ms": _stats(elapsed),
        "total_tokens": sum(int(item["total_tokens"]) for item in executed),
        "total_estimated_cost_cny": round(
            sum(float(item["estimated_cost_cny"]) for item in executed), 6
        ),
        "tool_calls": sum(int(item["tool_calls"]) for item in executed),
    }


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数。"""
    parser = argparse.ArgumentParser(description="连续多轮稳定性探测")
    parser.add_argument(
        "--runs", type=int, default=DEFAULT_RUNS, help="轮数（默认 20）"
    )
    parser.add_argument(
        "--budget-cny",
        type=float,
        default=DEFAULT_BUDGET_CNY,
        help="预算上限（元，默认 0.5）",
    )
    parser.add_argument("--dry-run", action="store_true", help="只打印计划，不调用 API")
    parser.add_argument("--out", default="", help="结果 JSON 路径")
    return parser


def main(argv: list[str] | None = None) -> int:
    """入口。"""
    args = build_parser().parse_args(argv)
    runs = max(1, min(int(args.runs), len(PROMPTS)))
    if args.dry_run:
        print(f"计划：{runs} 轮（同一会话，max_turns={RUN_MAX_TURNS}，workspace）")
        for index, spec in enumerate(PROMPTS[:runs], start=1):
            print(f"  {index:2d}. {spec.id} {spec.prompt}")
        return 0
    config = load_config(ROOT / ".env")
    if not config.model or not config.api_key:
        print("缺少 MODEL / API_KEY 配置，无法运行")
        return 1
    started_at = datetime.now().astimezone()
    with tempfile.TemporaryDirectory(prefix="stability-") as td:
        workspace = Path(td) / "workspace"
        workspace.mkdir()
        for name, content in WORKSPACE_FILES.items():
            (workspace / name).write_text(content, encoding="utf-8")
        results = asyncio.run(
            run_session(
                config, workspace, Path(td) / "agent.db", runs, float(args.budget_cny)
            )
        )
    summary = summarize(results)
    payload = {
        "meta": {
            "experiment": "stability_probe",
            "model": config.model,
            "thinking": config.thinking,
            "mode": "workspace",
            "max_turns": RUN_MAX_TURNS,
            "runs": runs,
            "budget_cny": float(args.budget_cny),
            "started_at": started_at.isoformat(timespec="seconds"),
            "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "summary": summary,
        },
        "results": results,
    }
    out = (
        Path(args.out)
        if args.out
        else (
            ROOT
            / "experiments"
            / "results"
            / f"stability_{started_at:%Y%m%d_%H%M%S}.json"
        )
    )
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("汇总：", json.dumps(summary, ensure_ascii=False))
    print("结果已写入：", out)
    return 0 if summary["completed"] == summary["executed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
