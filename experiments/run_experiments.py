r"""P4 实验运行器：A/B/C 对照实验、预算闸、结果 JSON 与分组汇总。

用法（从项目根 ``E:\\Project\\agent-platform`` 运行）::

    uv run python experiments/run_experiments.py --list
    uv run python experiments/run_experiments.py --dry-run
    uv run python experiments/run_experiments.py --pre
    uv run python experiments/run_experiments.py --tasks T01,T08 --groups A,B,C

设计要点：
- 任务、夹具、本地 HTTP 页面与独立评分器来自 ``tests/experiment_tasks.py``；
  评分器不导入 ``src/agent``，运行器本身使用 ``src/agent`` 的 Agent/ModelAdapter/
  SQLiteStore/Executor（被测系统执行）。
- A/B/C 三组只改 ``max_turns``（0/1/8），模型、系统提示、工具集、任务与评分口径相同。
- 每次运行使用新的临时 workspace、新的临时 SQLiteStore 与新的会话；写工具由恒真
  确认回调自动放行；本地 HTTP 服务在整个实验期间复用。
- 预算闸：每次运行前检查估算累计费用，达到预算即不再开始下一次，未运行项记 skipped。
- ``--list`` 与 ``--dry-run`` 不读取 ``.env``、不创建项目数据库、不调用模型 API。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import re
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = ROOT / "tests"
for _entry in (str(ROOT), str(TESTS_DIR)):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from experiment_tasks import (  # noqa: E402
    BASE_URL_TASK_IDS,
    CATEGORIES,
    CATEGORY_COUNTS,
    PAGES,
    PRE_EXPERIMENT_IDS,
    TASKS,
    Task,
    build_reference,
    category_counts,
    get_task,
    grade,
    iter_tasks,
    render_prompt,
)

GROUPS: dict[str, int] = {"A": 0, "B": 1, "C": 8}
GROUP_LABELS: dict[str, str] = {
    "A": "无工具",
    "B": "一轮工具",
    "C": "完整循环",
}
DEFAULT_PRE_BUDGET_CNY = 0.5
PROJECT_BUDGET_CNY = 20.0
PEAK_INPUT_PER_MILLION = 2.0
PEAK_OUTPUT_PER_MILLION = 8.0
OFF_PEAK_INPUT_PER_MILLION = 1.0
OFF_PEAK_OUTPUT_PER_MILLION = 4.0
FINAL_ANSWER_LIMIT = 4000
ERROR_MESSAGE_LIMIT = 500
FAKE_BASE_URL = "http://127.0.0.1:9"


# ---------------------------------------------------------------------------
# 成本估算（DeepSeek Flash；缓存命中忽略，按输入未命中保守估算）
# ---------------------------------------------------------------------------


def _local_wall_time(at: datetime | None = None) -> datetime:
    """把时间转换为本机本地时区的 wall time（naive），用于计费时段判断。"""
    if at is None:
        return datetime.now().astimezone().replace(tzinfo=None)
    if at.tzinfo is None:
        return at
    return at.astimezone().replace(tzinfo=None)


def pricing_period(at: datetime | None = None) -> str:
    """返回 at 所在计费时段：``peak``（高峰）或 ``off_peak``（空闲）。

    以本机本地时区（实验机为 Asia/Hong_Kong/上海，UTC+8）的 wall time 判断：
    周一至周五 9:00–12:00、14:00–18:00 为高峰，其余时段与周末为空闲。
    传入 naive 时间时直接按本地 wall time 判断。
    """
    local = _local_wall_time(at)
    is_peak = local.weekday() < 5 and (9 <= local.hour < 12 or 14 <= local.hour < 18)
    return "peak" if is_peak else "off_peak"


def estimate_cost_cny(
    prompt_tokens: int,
    completion_tokens: int,
    at: datetime | None = None,
) -> float:
    """按 DeepSeek Flash 价格估算一次任务费用（元）。

    高峰 input ¥2/M、output ¥8/M；空闲 input ¥1/M、output ¥4/M；缓存命中忽略，
    按输入全部未命中保守估算。``at`` 为计费时刻（默认当前本地时间）。
    """
    prompt = max(0, int(prompt_tokens))
    completion = max(0, int(completion_tokens))
    peak = pricing_period(at) == "peak"
    input_price = PEAK_INPUT_PER_MILLION if peak else OFF_PEAK_INPUT_PER_MILLION
    output_price = PEAK_OUTPUT_PER_MILLION if peak else OFF_PEAK_OUTPUT_PER_MILLION
    return prompt * input_price / 1_000_000 + completion * output_price / 1_000_000


# ---------------------------------------------------------------------------
# 参数解析与运行计划
# ---------------------------------------------------------------------------


def parse_task_ids(raw: str) -> list[str]:
    """解析任务编号列表（逗号分隔，支持 ``all``）；未知、重复或空值抛 ValueError。"""
    text = raw.strip()
    if not text:
        raise ValueError("--tasks 不能为空")
    if text.lower() == "all":
        return [task.id for task in TASKS]
    known = {task.id for task in TASKS}
    selected: list[str] = []
    unknown: list[str] = []
    for part in text.split(","):
        item = part.strip().upper()
        if not item:
            raise ValueError("--tasks 中存在空的任务编号")
        if item in selected:
            raise ValueError(f"--tasks 中任务编号重复：{item}")
        if item not in known:
            unknown.append(item)
            continue
        selected.append(item)
    if unknown:
        raise ValueError(f"未知任务编号：{'、'.join(unknown)}")
    return selected


def parse_groups(raw: str) -> list[str]:
    """解析组别列表（逗号分隔的 A/B/C，保持输入顺序）；非法输入抛 ValueError。"""
    text = raw.strip()
    if not text:
        raise ValueError("--groups 不能为空")
    groups: list[str] = []
    for part in text.split(","):
        item = part.strip().upper()
        if not item:
            raise ValueError("--groups 中存在空的组名")
        if item not in GROUPS:
            raise ValueError(f"未知组别：{item}（可选：A/B/C）")
        if item in groups:
            raise ValueError(f"--groups 中组别重复：{item}")
        groups.append(item)
    return groups


def resolve_budget(explicit: float | None, *, is_pre: bool) -> float:
    """返回预算上限：显式值优先；预实验默认 0.5 元，其余默认项目硬上限 20 元。"""
    if explicit is not None:
        return float(explicit)
    return DEFAULT_PRE_BUDGET_CNY if is_pre else PROJECT_BUDGET_CNY


def _format_cny(amount: float) -> str:
    """格式化人民币金额：不小于 1 元保留两位小数，小于 1 元保留四位小数。"""
    return f"{amount:.2f}" if amount >= 1 else f"{amount:.4f}"


def effective_max_turns(group: str, override: int | None) -> int:
    """返回某组的 max_turns：默认 A/B/C=0/1/8；提供 override 时覆盖所有组。"""
    if override is not None:
        return override
    return GROUPS[group]


def build_plan(
    task_ids: Sequence[str], groups: Sequence[str]
) -> list[tuple[Task, str]]:
    """按“任务外层、组内层”展开运行计划，使预算截断尽量均衡覆盖各组。"""
    return [(get_task(task_id), group) for task_id in task_ids for group in groups]


# ---------------------------------------------------------------------------
# 文件、确认与 HTTP 服务辅助
# ---------------------------------------------------------------------------


def _safe_join(base_dir: Path, relative: str) -> Path:
    """把相对路径安全地拼到 base_dir 下；绝对路径、盘符或越界时抛 ValueError。"""
    candidate = Path(relative)
    if (
        not relative.strip()
        or candidate.is_absolute()
        or candidate.drive
        or ".." in candidate.parts
    ):
        raise ValueError(f"非法的相对路径：{relative!r}")
    root = base_dir.resolve()
    target = (root / candidate).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"路径越出目录：{relative!r}")
    return target


def _write_files(base_dir: Path, files: dict[str, str]) -> None:
    """把相对路径到文本的映射写入目录（UTF-8、保持换行），自动创建父目录。"""
    base_dir.mkdir(parents=True, exist_ok=True)
    for relative, content in files.items():
        target = _safe_join(base_dir, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="")


def _redact(text: str, secret: str) -> str:
    """把文本中可能出现的 API Key 替换为 ***，避免写入结果文件或打印。"""
    if not secret:
        return text
    return text.replace(secret, "***")


def _as_int(value: Any) -> int:
    """把 usage 字段安全转换为非负整数；非法值记为 0。"""
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float) and math.isfinite(value):
        return max(0, int(value))
    return 0


async def _always_confirm(*_args: object, **_kwargs: object) -> bool:
    """恒真确认回调：实验自动放行写工具，不进行交互式确认。"""
    return True


class _QuietHandler(SimpleHTTPRequestHandler):
    """静默静态文件处理器：从临时页面目录提供固定测试页，不输出访问日志。"""

    def log_message(self, format: str, *args: object) -> None:
        """覆盖默认访问日志输出，保持实验状态行整洁。"""
        return


def _start_http_server(pages_dir: Path) -> tuple[ThreadingHTTPServer, str]:
    """在 127.0.0.1 随机端口启动本地静态页面服务，返回 (server, base_url)。"""
    handler = partial(_QuietHandler, directory=str(pages_dir))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    port = int(server.server_port)
    thread = threading.Thread(target=server.serve_forever, name="p4-pages", daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def _stop_http_server(server: ThreadingHTTPServer | None) -> None:
    """关闭本地 HTTP 服务（未启动时忽略）。"""
    if server is None:
        return
    server.shutdown()
    server.server_close()


def _strip_hidden_html(html: str) -> str:
    """去掉 script/style 块与标签，返回页面可见正文（仅用于页面定义自检）。"""
    without_blocks = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1>", " ", html)
    return re.sub(r"(?s)<[^>]+>", " ", without_blocks)


# ---------------------------------------------------------------------------
# 单次运行：消费 Agent 事件流、评分与结果条目
# ---------------------------------------------------------------------------


async def _execute_run(
    *,
    task: Task,
    group: str,
    max_turns: int,
    config: Any,
    registry: Any,
    root: Path,
    base_url: str,
    workspace: Path,
    db_path: Path,
    cost_fn: Callable[[int, int, datetime], float] | None = None,
) -> dict[str, Any]:
    """执行一次任务并返回结果字典；单次失败或异常只记录，不向调用方抛出。

    每次运行使用独立的 workspace、SQLiteStore 与新会话；``Agent.run`` 不传
    ``session_id`` 自动新建会话。usage 取每轮 ``thinking end`` 累加值，若收到
    ``done`` 事件则用 ``done.usage``（两者一致时即同一份）；最终回答取最后一条
    有正文的 assistant 文本，评分调用独立评分器 ``grade``。
    ``cost_fn`` 可替换费用估算函数（默认按 DeepSeek Flash 估价），供多厂商
    实验传入各厂商单价。
    """
    from agent.executor import Executor
    from agent.loop import Agent
    from agent.model import ModelAdapter
    from agent.storage import SQLiteStore

    started_at = datetime.now().astimezone()
    started_mono = time.monotonic()
    run_config = replace(
        config, workspace=workspace, mode="workspace", max_turns=max_turns
    )

    session_id = ""
    tool_calls = 0
    tool_names: list[str] = []
    turns = 0
    usage_sum = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    done_usage: dict[str, int] | None = None
    done_reason = "unknown"
    error_text = ""
    turn_texts: dict[int, str] = {}
    usage_keys = ("prompt_tokens", "completion_tokens", "total_tokens")

    try:
        _write_files(workspace, task.workspace_files)
        prompt = render_prompt(task, base_url)
        executor = Executor(
            registry,
            workspace=workspace,
            confirm=_always_confirm,
            demo_db=root / "data" / "demo.db",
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
            async for event in agent.run(prompt):
                if not session_id and event.session_id:
                    session_id = event.session_id
                turns = max(turns, event.turn)
                data = event.data
                if event.type == "thinking":
                    phase = data.get("phase")
                    if phase == "start":
                        turn_texts.setdefault(event.turn, "")
                    elif phase == "end":
                        usage = data.get("usage")
                        if isinstance(usage, dict):
                            for key in usage_keys:
                                usage_sum[key] += _as_int(usage.get(key))
                elif event.type == "message":
                    delta = data.get("delta")
                    if isinstance(delta, str):
                        turn_texts[event.turn] = turn_texts.get(event.turn, "") + delta
                elif event.type == "tool_call":
                    tool_calls += 1
                    name = data.get("name")
                    if isinstance(name, str):
                        tool_names.append(name)
                elif event.type == "done":
                    reason = data.get("reason")
                    done_reason = str(reason) if reason is not None else "unknown"
                    usage = data.get("usage")
                    if isinstance(usage, dict):
                        done_usage = {
                            key: _as_int(usage.get(key)) for key in usage_keys
                        }
                elif event.type == "error":
                    code = data.get("code")
                    code_text = code if isinstance(code, str) else "unknown"
                    done_reason = f"error:{code_text}"
                    message = data.get("message")
                    if isinstance(message, str) and message.strip():
                        error_text = f"{code_text}: {message}"
            # 每次运行独立 asyncio.run；在事件循环关闭前显式关闭 SDK 客户端，
            # 避免 httpx 清理协程落到已关闭的事件循环，报出
            # “Task exception was never retrieved”。
            client = getattr(model, "_client", None)
            close_client = getattr(client, "close", None)
            if callable(close_client):
                await close_client()
    except Exception as exc:  # 单次运行异常不中断整个实验
        done_reason = "error:runner_exception"
        error_text = f"{type(exc).__name__}: {exc}"

    if done_usage is not None:
        usage = done_usage
        usage_source = "done"
        usage_mismatch = done_usage != usage_sum
    else:
        usage = usage_sum
        usage_source = "thinking_end"
        usage_mismatch = False
    prompt_tokens = usage["prompt_tokens"]
    completion_tokens = usage["completion_tokens"]
    total_tokens = usage["total_tokens"]
    if total_tokens <= 0:
        total_tokens = prompt_tokens + completion_tokens

    final_answer = ""
    for turn in sorted(turn_texts):
        text = turn_texts[turn]
        if text.strip():
            final_answer = text
    final_answer = _redact(final_answer, config.api_key)
    answer_truncated = len(final_answer) > FINAL_ANSWER_LIMIT
    stored_answer = (
        final_answer[:FINAL_ANSWER_LIMIT] + "…[已截断]"
        if answer_truncated
        else final_answer
    )

    finished_at = datetime.now().astimezone()
    elapsed_ms = round((time.monotonic() - started_mono) * 1000)
    try:
        passed, grade_detail = grade(task.id, final_answer, workspace, now=started_at)
    except Exception as exc:  # 评分异常记失败，不中断实验
        passed = False
        grade_detail = f"评分异常：{type(exc).__name__}: {exc}"
    grade_detail = _redact(grade_detail, config.api_key)
    error_text = _redact(error_text, config.api_key)[:ERROR_MESSAGE_LIMIT]
    estimate = cost_fn if cost_fn is not None else estimate_cost_cny
    cost = round(estimate(prompt_tokens, completion_tokens, started_at), 6)
    return {
        "task_id": task.id,
        "category": task.category,
        "group": group,
        "max_turns": max_turns,
        "success": passed,
        "grade_detail": grade_detail,
        "tool_calls": tool_calls,
        "tool_names": tool_names,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "elapsed_ms": elapsed_ms,
        "done_reason": done_reason,
        "estimated_cost_cny": cost,
        "cost_period": pricing_period(started_at),
        "model": run_config.model,
        "thinking": run_config.thinking,
        "mode": run_config.mode,
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "final_answer": stored_answer,
        "final_answer_truncated": answer_truncated,
        "session_id": session_id,
        "turns": turns,
        "usage_source": usage_source,
        "usage_mismatch": usage_mismatch,
        "error": error_text,
        "skipped": False,
        "skip_reason": None,
    }


def _skipped_result(
    task: Task,
    group: str,
    max_turns: int,
    *,
    reason: str,
    detail: str,
    model: str,
    thinking: str,
    mode: str = "workspace",
) -> dict[str, Any]:
    """构造跳过（预算闸或 Ctrl+C）的结果条目，字段与正常结果保持一致。"""
    return {
        "task_id": task.id,
        "category": task.category,
        "group": group,
        "max_turns": max_turns,
        "success": False,
        "grade_detail": detail,
        "tool_calls": 0,
        "tool_names": [],
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "elapsed_ms": 0,
        "done_reason": "skipped",
        "estimated_cost_cny": 0.0,
        "cost_period": "none",
        "model": model,
        "thinking": thinking,
        "mode": mode,
        "started_at": None,
        "finished_at": None,
        "final_answer": "",
        "final_answer_truncated": False,
        "session_id": "",
        "turns": 0,
        "usage_source": "none",
        "usage_mismatch": False,
        "error": "",
        "skipped": True,
        "skip_reason": reason,
    }


# ---------------------------------------------------------------------------
# 汇总与状态输出
# ---------------------------------------------------------------------------


def _group_stats(results: Sequence[dict[str, Any]], group: str) -> dict[str, Any]:
    """汇总某组的计划数、执行数、跳过数、成功率、平均工具调用/token/耗时与费用。"""
    planned = [entry for entry in results if entry["group"] == group]
    executed = [entry for entry in planned if not entry["skipped"]]
    count = len(executed)
    success = sum(1 for entry in executed if entry["success"])
    total_tool_calls = sum(int(entry["tool_calls"]) for entry in executed)
    total_tokens = sum(int(entry["total_tokens"]) for entry in executed)
    total_elapsed = sum(int(entry["elapsed_ms"]) for entry in executed)
    total_cost = sum(float(entry["estimated_cost_cny"]) for entry in executed)
    return {
        "planned": len(planned),
        "executed": count,
        "skipped": len(planned) - count,
        "success": success,
        "success_rate": round(success / count, 4) if count else 0.0,
        "avg_tool_calls": round(total_tool_calls / count, 4) if count else 0.0,
        "avg_total_tokens": round(total_tokens / count, 2) if count else 0.0,
        "avg_elapsed_ms": round(total_elapsed / count, 1) if count else 0.0,
        "total_estimated_cost_cny": round(total_cost, 6),
    }


def _summarize(
    results: Sequence[dict[str, Any]], groups: Sequence[str]
) -> dict[str, Any]:
    """按组与整体汇总结果，供 JSON meta 与终端输出共用。"""
    by_group = {group: _group_stats(results, group) for group in groups}
    executed = [entry for entry in results if not entry["skipped"]]
    count = len(executed)
    success = sum(1 for entry in executed if entry["success"])
    total_tool_calls = sum(int(entry["tool_calls"]) for entry in executed)
    total_tokens = sum(int(entry["total_tokens"]) for entry in executed)
    total_elapsed = sum(int(entry["elapsed_ms"]) for entry in executed)
    total_cost = sum(float(entry["estimated_cost_cny"]) for entry in executed)
    overall = {
        "planned": len(results),
        "executed": count,
        "skipped": len(results) - count,
        "success": success,
        "success_rate": round(success / count, 4) if count else 0.0,
        "avg_tool_calls": round(total_tool_calls / count, 4) if count else 0.0,
        "avg_total_tokens": round(total_tokens / count, 2) if count else 0.0,
        "avg_elapsed_ms": round(total_elapsed / count, 1) if count else 0.0,
        "total_estimated_cost_cny": round(total_cost, 6),
    }
    return {"by_group": by_group, "overall": overall}


def _print_run_line(
    position: int,
    total: int,
    entry: dict[str, Any],
    cumulative_cost: float,
    budget: float,
) -> None:
    """打印单次运行的一行状态：任务、组、成功、tokens、耗时、估算费用与累计费用。"""
    status = "成功" if entry["success"] else "失败"
    print(
        f"[{position}/{total}] {entry['task_id']} {entry['group']}组"
        f"(max_turns={entry['max_turns']}) {status} "
        f"tokens={entry['total_tokens']}"
        f"({entry['prompt_tokens']}+{entry['completion_tokens']}) "
        f"工具={entry['tool_calls']} 耗时={entry['elapsed_ms']}ms "
        f"费用=¥{entry['estimated_cost_cny']:.4f} "
        f"累计=¥{cumulative_cost:.4f}/¥{_format_cny(budget)} "
        f"done={entry['done_reason']}",
        flush=True,
    )
    if not entry["success"]:
        print(f"    评分详情：{entry['grade_detail']}", flush=True)
    if entry["error"]:
        print(f"    错误：{entry['error']}", flush=True)


def _print_summary(
    results: Sequence[dict[str, Any]],
    groups: Sequence[str],
    max_turns_override: int | None,
) -> dict[str, Any]:
    """打印分组与整体汇总，返回汇总字典（与 JSON meta.summary 一致）。"""
    summary = _summarize(results, groups)
    print("\n===== 分组汇总 =====", flush=True)
    for group in groups:
        stats = summary["by_group"][group]
        turns = effective_max_turns(group, max_turns_override)
        print(
            f"{group} 组（max_turns={turns}，{GROUP_LABELS[group]}）："
            f"计划 {stats['planned']} 次，运行 {stats['executed']} 次，"
            f"跳过 {stats['skipped']} 次；"
            f"成功 {stats['success']}/{stats['executed']}"
            f"（{stats['success_rate'] * 100:.1f}%）；"
            f"平均工具调用 {stats['avg_tool_calls']:.2f}；"
            f"平均 total tokens {stats['avg_total_tokens']:.1f}；"
            f"平均耗时 {stats['avg_elapsed_ms']:.0f} ms"
            f"（{stats['avg_elapsed_ms'] / 1000:.2f} s）；"
            f"组总费用 ¥{stats['total_estimated_cost_cny']:.4f}",
            flush=True,
        )
    overall = summary["overall"]
    print("\n===== 全部任务汇总 =====", flush=True)
    print(
        f"计划 {overall['planned']} 次，运行 {overall['executed']} 次，"
        f"跳过 {overall['skipped']} 次；"
        f"成功 {overall['success']}/{overall['executed']}"
        f"（{overall['success_rate'] * 100:.1f}%）；"
        f"平均工具调用 {overall['avg_tool_calls']:.2f}；"
        f"平均 total tokens {overall['avg_total_tokens']:.1f}；"
        f"平均耗时 {overall['avg_elapsed_ms']:.0f} ms"
        f"（{overall['avg_elapsed_ms'] / 1000:.2f} s）；"
        f"总费用 ¥{overall['total_estimated_cost_cny']:.4f}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# --list 与 --dry-run
# ---------------------------------------------------------------------------


def _print_task_list() -> None:
    """打印任务清单、分类统计、预实验任务与 A/B/C 分组定义（不读配置）。"""
    counts = category_counts()
    print(f"P4 实验任务清单（共 {len(TASKS)} 个）", flush=True)
    for task in iter_tasks():
        print(f"{task.id}  {task.category:<10}  {task.goal}", flush=True)
    counts_text = "，".join(f"{name}={counts.get(name, 0)}" for name in CATEGORIES)
    print(f"\n分类统计：{counts_text}", flush=True)
    pre_text = ", ".join(PRE_EXPERIMENT_IDS)
    print(
        f"预实验任务：{pre_text}（{len(PRE_EXPERIMENT_IDS)} 个 × "
        f"{len(GROUPS)} 组 = {len(PRE_EXPERIMENT_IDS) * len(GROUPS)} 次）",
        flush=True,
    )
    print(
        f"全量实验：{len(TASKS)} 个任务 × {len(GROUPS)} 组 = "
        f"{len(TASKS) * len(GROUPS)} 次",
        flush=True,
    )
    print("分组定义（A/B/C 只改 max_turns，其余参数与任务相同）：", flush=True)
    for group, turns in GROUPS.items():
        print(
            f"  {group} 组：max_turns={turns}（{GROUP_LABELS[group]}）",
            flush=True,
        )
    print(
        "运行方式：--pre 预实验（默认，预算 0.5 元）；"
        "--tasks T01,T08,... [--groups A,B,C] 自定义（默认预算 20 元）。",
        flush=True,
    )


def _run_dry_run() -> int:
    """离线自检：校验任务集、夹具、HTTP 页面、提示词、评分器与成本函数。"""
    print(
        "P4 实验基础设施离线自检（--dry-run：不读 .env、不调用 API）",
        flush=True,
    )
    errors: list[str] = []
    now = datetime.now().astimezone()

    task_ids = [task.id for task in TASKS]
    expected_ids = [f"T{index:02d}" for index in range(1, 31)]
    if task_ids != expected_ids:
        errors.append(f"任务编号应为 T01–T30 且唯一，实际：{task_ids}")
    actual_counts = category_counts()
    for category, expected_count in CATEGORY_COUNTS.items():
        actual_count = actual_counts.get(category)
        if actual_count != expected_count:
            errors.append(
                f"分类 {category} 数量应为 {expected_count}，实际 {actual_count}"
            )
    pre_ok = (
        len(PRE_EXPERIMENT_IDS) == 5
        and len(set(PRE_EXPERIMENT_IDS)) == 5
        and all(item in task_ids for item in PRE_EXPERIMENT_IDS)
    )
    if not pre_ok:
        errors.append(f"PRE_EXPERIMENT_IDS 应为 5 个且都存在：{PRE_EXPERIMENT_IDS}")
    print(
        f"[1/6] 任务清单：{len(TASKS)} 个，编号 T01–T30 唯一；"
        f"分类 {actual_counts}；预实验 {PRE_EXPERIMENT_IDS}",
        flush=True,
    )

    fake_base_url = FAKE_BASE_URL
    referenced_pages: set[str] = set()
    fixture_files = 0
    for task in TASKS:
        for field_name, value in (
            ("id", task.id),
            ("category", task.category),
            ("prompt", task.prompt),
            ("goal", task.goal),
        ):
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{task.id} 字段 {field_name} 为空")
        if task.category not in CATEGORY_COUNTS:
            errors.append(f"{task.id} 分类未知：{task.category}")
        for relative, content in task.workspace_files.items():
            try:
                _safe_join(Path("."), relative)
            except ValueError as exc:
                errors.append(f"{task.id} 夹具路径不安全：{exc}")
            if not isinstance(content, str):
                errors.append(f"{task.id} 夹具 {relative} 内容不是文本")
            fixture_files += 1
        try:
            rendered = render_prompt(task, fake_base_url)
        except (KeyError, IndexError, ValueError) as exc:
            errors.append(f"{task.id} 提示词无法格式化：{exc}")
            continue
        if "{" in rendered or "}" in rendered:
            errors.append(f"{task.id} 提示词渲染后仍残留花括号：{rendered}")
        has_placeholder = "{base_url}" in task.prompt
        if has_placeholder != (task.id in BASE_URL_TASK_IDS):
            errors.append(f"{task.id} 的 {{base_url}} 使用与 BASE_URL_TASK_IDS 不一致")
        for page_ref in re.findall(r"\{base_url\}/([A-Za-z0-9_./-]+)", task.prompt):
            referenced_pages.add(page_ref)
            if page_ref not in PAGES:
                errors.append(f"{task.id} 引用的页面不存在：{page_ref}")
        try:
            ref_answer, ref_files = build_reference(task, now)
        except Exception as exc:  # 自检失败也记录而不是崩溃
            errors.append(f"{task.id} 参考解答生成失败：{exc}")
            continue
        if not ref_answer.strip():
            errors.append(f"{task.id} 参考回答为空")
        for relative in ref_files:
            try:
                _safe_join(Path("."), relative)
            except ValueError as exc:
                errors.append(f"{task.id} 参考产物路径不安全：{exc}")
    if not referenced_pages:
        errors.append("没有任何任务引用本地 HTTP 页面")
    print(
        f"[2/6] 任务字段/夹具/提示词：夹具文件 {fixture_files} 个，"
        f"引用页面 {sorted(referenced_pages)}，提示词均可用假 base_url 渲染",
        flush=True,
    )

    for page_name, html in PAGES.items():
        try:
            _safe_join(Path("."), page_name)
        except ValueError as exc:
            errors.append(f"页面路径不安全：{exc}")
            continue
        if "<script" not in html.lower():
            errors.append(f"页面 {page_name} 缺少 <script> 干扰块")
        if "<style" not in html.lower():
            errors.append(f"页面 {page_name} 缺少 <style> 干扰块")
        if "WRONG-" not in html:
            errors.append(f"页面 {page_name} 缺少 WRONG-xxx 干扰值")
        if "WRONG-" in _strip_hidden_html(html):
            errors.append(f"页面 {page_name} 的干扰值出现在可见正文中")
    unreferenced = sorted(set(PAGES) - referenced_pages)
    if unreferenced:
        errors.append(f"以下页面未被任何任务引用：{unreferenced}")
    print(
        f"[3/6] HTTP 页面：{len(PAGES)} 个固定页，均含 script/style 干扰值"
        "且不进入可见正文",
        flush=True,
    )

    positive_passed = 0
    negative_failed = 0
    with tempfile.TemporaryDirectory(prefix="p4_dry_run_") as tmp:
        base = Path(tmp)
        for task in TASKS:
            positive_ws = base / f"{task.id}_positive"
            negative_ws = base / f"{task.id}_negative"
            _write_files(positive_ws, task.workspace_files)
            _write_files(negative_ws, task.workspace_files)
            answer, files = build_reference(task, now)
            _write_files(positive_ws, files)
            try:
                passed, detail = grade(task.id, answer, positive_ws, now=now)
            except Exception as exc:
                passed, detail = False, f"评分异常：{type(exc).__name__}: {exc}"
            if passed:
                positive_passed += 1
            else:
                errors.append(f"{task.id} 参考解答未通过评分：{detail}")
            try:
                neg_passed, neg_detail = grade(task.id, "", negative_ws, now=now)
            except Exception as exc:
                neg_passed = False
                neg_detail = f"评分异常：{type(exc).__name__}: {exc}"
            if neg_passed:
                errors.append(f"{task.id} 空答案反例不应通过：{neg_detail}")
            else:
                negative_failed += 1
    print(
        f"[4/6] 评分器：参考解正例 {positive_passed}/{len(TASKS)} 通过，"
        f"空答案反例 {negative_failed}/{len(TASKS)} 正确判负",
        flush=True,
    )

    peak_cost = estimate_cost_cny(
        1_000_000, 1_000_000, at=datetime(2026, 12, 15, 10, 0)
    )
    off_peak_cost = estimate_cost_cny(
        1_000_000, 1_000_000, at=datetime(2026, 12, 19, 10, 0)
    )
    if abs(peak_cost - 10.0) > 1e-9:
        errors.append(f"高峰成本自检失败：期望 10.0，实际 {peak_cost}")
    if abs(off_peak_cost - 5.0) > 1e-9:
        errors.append(f"空闲成本自检失败：期望 5.0，实际 {off_peak_cost}")
    if pricing_period(datetime(2026, 12, 15, 12, 0)) != "off_peak":
        errors.append("12:00 应为空闲时段")
    print(
        f"[5/6] 成本函数：高峰 1M+1M tokens 估算 ¥{peak_cost:.2f}，"
        f"周末同时段 ¥{off_peak_cost:.2f}",
        flush=True,
    )

    if errors:
        print("\ndry-run 失败：", flush=True)
        for item in errors:
            print(f"  - {item}", flush=True)
        return 1
    print(
        "\n[6/6] dry-run 完成：未读取 .env、未创建项目数据库、未调用 API；"
        "全部校验通过。",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# 真实运行
# ---------------------------------------------------------------------------


def _resolve_out_path(raw: str | None, started_at: datetime, *, is_pre: bool) -> Path:
    """解析输出 JSON 路径：默认写到 experiments/results 下，显式路径相对当前目录。"""
    if raw is not None:
        out_path = Path(raw).expanduser()
        if not out_path.is_absolute():
            out_path = Path.cwd() / out_path
        return out_path.resolve()
    prefix = "pre" if is_pre else "run"
    stamp = started_at.strftime("%Y%m%d_%H%M%S")
    return (ROOT / "experiments" / "results" / f"{prefix}_{stamp}.json").resolve()


def _run_real(args: argparse.Namespace) -> int:
    """执行真实实验：校验参数、读取 .env、启动本地 HTTP 服务并逐次运行任务。"""
    is_pre = bool(args.pre) or args.tasks is None
    task_ids = (
        parse_task_ids(args.tasks)
        if args.tasks is not None
        else list(PRE_EXPERIMENT_IDS)
    )
    groups = parse_groups(args.groups)
    max_turns_override = args.max_turns
    if max_turns_override is not None and max_turns_override < 0:
        raise ValueError("--max-turns 必须为非负整数")
    budget = resolve_budget(args.budget_cny, is_pre=is_pre)
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("--budget-cny 必须为正数")
    plan = build_plan(task_ids, groups)
    demo_db = ROOT / "data" / "demo.db"
    if not demo_db.is_file():
        print(f"错误：演示数据库不存在：{demo_db}", file=sys.stderr, flush=True)
        return 1

    started_at = datetime.now().astimezone()
    out_path = _resolve_out_path(args.out, started_at, is_pre=is_pre)

    from agent.config import ConfigError, load_config
    from agent.registry import discover_tools

    try:
        config = load_config(ROOT / ".env")
    except ConfigError as exc:
        print(f"错误：配置无效：{exc}", file=sys.stderr, flush=True)
        return 1
    missing = [
        name
        for name, value in (
            ("MODEL", config.model),
            ("BASE_URL", config.base_url),
            ("API_KEY", config.api_key),
        )
        if not value.strip()
    ]
    if missing:
        print(
            f"错误：缺少必要配置：{'、'.join(missing)}；请检查项目根 .env 或环境变量。",
            file=sys.stderr,
            flush=True,
        )
        return 1
    registry = discover_tools()

    mode_title = "预实验" if is_pre else "自定义实验"
    print(f"P4 实验运行（{mode_title}）", flush=True)
    print(
        f"模型：{config.model}；思考档位：{config.thinking}；"
        "权限模式：workspace（固定）；写前确认：自动允许（恒真）",
        flush=True,
    )
    print(f"任务（{len(task_ids)} 个）：{', '.join(task_ids)}", flush=True)
    group_text = "，".join(
        f"{group}={effective_max_turns(group, max_turns_override)}"
        f"（{GROUP_LABELS[group]}）"
        for group in groups
    )
    print(f"分组：{group_text}", flush=True)
    pair_text = "、".join(f"{task_id}×{{{','.join(groups)}}}" for task_id in task_ids)
    print(f"运行组合：{pair_text}", flush=True)
    if max_turns_override is not None and len(groups) > 1:
        print(
            f"注意：--max-turns {max_turns_override} 覆盖组映射，"
            "所有选中组均使用同一个 max_turns。",
            flush=True,
        )
    print(
        f"计划运行：{len(plan)} 次（任务外层 × 组内层，预算截断尽量均衡覆盖各组）",
        flush=True,
    )
    print(f"预算上限：¥{_format_cny(budget)}", flush=True)
    print(
        f"开始时间：{started_at.isoformat(timespec='seconds')}；输出文件：{out_path}",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    total_cost = 0.0
    budget_reached = False
    interrupted = False
    server: ThreadingHTTPServer | None = None
    temp_root: Path | None = None
    index = 0
    try:
        temp_root = Path(tempfile.mkdtemp(prefix="p4_experiment_"))
        pages_dir = temp_root / "pages"
        _write_files(pages_dir, PAGES)
        server, base_url = _start_http_server(pages_dir)
        print(
            f"本地 HTTP 固定页面：{base_url}（{len(PAGES)} 个页面）",
            flush=True,
        )
        while index < len(plan):
            task, group = plan[index]
            run_max_turns = effective_max_turns(group, max_turns_override)
            if total_cost >= budget:
                budget_reached = True
                break
            run_dir = temp_root / f"run_{index + 1:02d}_{task.id}_{group}"
            try:
                entry = asyncio.run(
                    _execute_run(
                        task=task,
                        group=group,
                        max_turns=run_max_turns,
                        config=config,
                        registry=registry,
                        root=ROOT,
                        base_url=base_url,
                        workspace=run_dir / "workspace",
                        db_path=run_dir / "agent.db",
                    )
                )
            except KeyboardInterrupt:
                interrupted = True
                skipped = _skipped_result(
                    task,
                    group,
                    run_max_turns,
                    reason="interrupted",
                    detail="运行中被 Ctrl+C 中断，未完成",
                    model=config.model,
                    thinking=config.thinking,
                )
                results.append(skipped)
                print(
                    f"[{index + 1}/{len(plan)}] {task.id} {group}组 "
                    "跳过（interrupted）：运行中被 Ctrl+C 中断",
                    flush=True,
                )
                index += 1
                break
            results.append(entry)
            total_cost = round(total_cost + float(entry["estimated_cost_cny"]), 6)
            index += 1
            _print_run_line(index, len(plan), entry, total_cost, budget)
    except KeyboardInterrupt:
        interrupted = True
    except OSError as exc:
        print(
            f"错误：本地 HTTP 服务或临时目录初始化失败：{exc}",
            file=sys.stderr,
            flush=True,
        )
        return 1
    finally:
        _stop_http_server(server)
        if temp_root is not None and not args.keep_workspaces:
            shutil.rmtree(temp_root, ignore_errors=True)

    if budget_reached:
        for offset, (task, group) in enumerate(plan[index:], start=index):
            run_max_turns = effective_max_turns(group, max_turns_override)
            skipped = _skipped_result(
                task,
                group,
                run_max_turns,
                reason="budget",
                detail=(
                    f"估算累计费用 ¥{total_cost:.4f} 已达预算上限 "
                    f"¥{_format_cny(budget)}，未运行"
                ),
                model=config.model,
                thinking=config.thinking,
            )
            results.append(skipped)
            print(
                f"[{offset + 1}/{len(plan)}] {task.id} {group}组 跳过（budget）",
                flush=True,
            )
    elif interrupted:
        for offset, (task, group) in enumerate(plan[index:], start=index):
            run_max_turns = effective_max_turns(group, max_turns_override)
            skipped = _skipped_result(
                task,
                group,
                run_max_turns,
                reason="interrupted",
                detail="收到 Ctrl+C，未运行",
                model=config.model,
                thinking=config.thinking,
            )
            results.append(skipped)
            print(
                f"[{offset + 1}/{len(plan)}] {task.id} {group}组 跳过（interrupted）",
                flush=True,
            )

    finished_at = datetime.now().astimezone()
    summary = _summarize(results, groups)
    meta: dict[str, Any] = {
        "experiment": "pre" if is_pre else "custom",
        "model": config.model,
        "thinking": config.thinking,
        "mode": "workspace",
        "budget_cny": budget,
        "budget_reached": budget_reached,
        "interrupted": interrupted,
        "task_ids": list(task_ids),
        "groups": list(groups),
        "group_max_turns": {
            group: effective_max_turns(group, max_turns_override) for group in groups
        },
        "runs_planned": len(plan),
        "runs_executed": summary["overall"]["executed"],
        "runs_skipped": summary["overall"]["skipped"],
        "total_estimated_cost_cny": summary["overall"]["total_estimated_cost_cny"],
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "elapsed_ms": round((finished_at - started_at).total_seconds() * 1000),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pricing": {
            "currency": "CNY",
            "unit": "per_million_tokens",
            "peak_input": PEAK_INPUT_PER_MILLION,
            "peak_output": PEAK_OUTPUT_PER_MILLION,
            "off_peak_input": OFF_PEAK_INPUT_PER_MILLION,
            "off_peak_output": OFF_PEAK_OUTPUT_PER_MILLION,
            "peak_hours": "周一至周五 09:00–12:00、14:00–18:00（本机本地时区）",
            "cache_hit": "ignored（按输入未命中保守估算）",
        },
        "summary": summary,
        "workspaces_dir": str(temp_root) if args.keep_workspaces else None,
    }
    payload = {"meta": meta, "results": results}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\n结果已写入：{out_path}", flush=True)
    _print_summary(results, groups, max_turns_override)
    if budget_reached:
        print(
            f"预算闸已触发：累计估算费用 ¥{total_cost:.4f} ≥ 预算 "
            f"¥{_format_cny(budget)}，后续运行已记为 skipped。",
            flush=True,
        )
    if interrupted:
        print(
            "收到 Ctrl+C：已保存已完成运行的结果，未运行项记为 skipped。",
            flush=True,
        )
    if args.keep_workspaces and temp_root is not None:
        print(f"临时 workspace 已保留：{temp_root}", flush=True)
    print(f"输出文件绝对路径：{out_path}", flush=True)
    return 130 if interrupted else 0


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器（--list、--dry-run、--pre、--tasks/--groups 等）。"""
    parser = argparse.ArgumentParser(
        prog="python experiments/run_experiments.py",
        description=(
            "P4 A/B/C 对照实验运行器：--pre 预实验（5 任务 × 3 组）、"
            "--tasks/--groups 自定义、--list 与 --dry-run 离线检查。"
        ),
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--list",
        dest="list_tasks",
        action="store_true",
        help="列出 30 个任务、预实验任务与 A/B/C 分组定义后退出（不读配置）",
    )
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="离线自检任务集、夹具、页面、提示词与评分器后退出（不读 .env、不调 API）",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--pre",
        action="store_true",
        help="预实验模式：任务为 PRE_EXPERIMENT_IDS，组默认 A/B/C（共 15 次）",
    )
    selection.add_argument(
        "--tasks",
        metavar="IDS",
        default=None,
        help="逗号分隔的任务编号（如 T01,T08），或 all 表示全部 30 个任务",
    )
    parser.add_argument(
        "--groups",
        default="A,B,C",
        metavar="GROUPS",
        help="逗号分隔的组别（A=0/B=1/C=8；默认 A,B,C）",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        metavar="N",
        help="可选：覆盖组映射，所有选中组都使用 max_turns=N（非负整数）",
    )
    parser.add_argument(
        "--budget-cny",
        type=float,
        default=None,
        metavar="FLOAT",
        help=(
            "预算上限（元）；默认预实验 0.5、自定义/全量 20（项目硬上限）；"
            "估算累计费用达到预算后不再开始下一次并记 skipped"
        ),
    )
    parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help=(
            "结果 JSON 路径；默认 experiments/results/pre_<时间>.json "
            "或 run_<时间>.json"
        ),
    )
    parser.add_argument(
        "--keep-workspaces",
        action="store_true",
        help="保留每次运行的临时 workspace 与 agent.db（默认结束后清理）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：--list、--dry-run 或真实实验；返回进程退出码。"""
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.list_tasks:
        _print_task_list()
        return 0
    if args.dry_run:
        return _run_dry_run()
    try:
        return _run_real(args)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
