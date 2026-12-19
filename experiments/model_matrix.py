r"""多厂商模型矩阵实验：备用厂商（通义 / Kimi / MiniMax / 智谱）各跑 5 个预实验任务。

用法（从项目根 ``E:\\Project\\agent-platform`` 运行）::

    uv run python experiments/model_matrix.py --dry-run
    uv run python experiments/model_matrix.py --budget-cny 1
    uv run python experiments/model_matrix.py --model qwen=qwen-plus-latest --only qwen

设计要点：
- 厂商与 Key 的发现复用 ``agent.config``（环境变量 → Windows 注册表回退）；结果
  只记录厂商名、模型 id 与 base_url 的主机名，绝不写入、打印密钥。
- 模型名探测：先 ``GET {base_url}/models`` 列出模型 id，列表命中的候选排到最前；
  再对候选逐个发 ``max_tokens=1`` 的最小对话请求做验证（列表可能过时），取第一个
  返回 200 的；列表接口不可用时直接进入验证；都不行则标记该厂商不可用，并记录
  错误类别（HTTP 状态 / 异常类型，不含响应体）。
- 任务、独立评分器、单次运行器（``_execute_run``）与本地 HTTP 页面复用
  ``run_experiments.py``；C 组配置：``max_turns=8``、``mode=workspace``、写前确认
  自动允许，每次运行使用独立的临时工作区与 SQLite 会话。
- 费用按各厂商公开价估算（元 / 百万 tokens）；查不到公开价的模型按 DeepSeek Flash
  同口径估算并在结果中标注「估算口径」。预算闸：每次运行前检查估算累计费用，
  达到预算即不再开始下一次，未运行项记 skipped。
- ``--dry-run`` 只读取配置并打印计划与各厂商解析到的模型名，不调用任何 API。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import platform
import shutil
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse

from openai.types.chat import ChatCompletionMessageParam

ROOT = Path(__file__).resolve().parents[1]
for _entry in (str(ROOT), str(ROOT / "tests"), str(ROOT / "experiments")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

import run_experiments as rx  # noqa: E402

from agent.config import PROVIDERS, ModelEntry, load_config  # noqa: E402

TASK_IDS: list[str] = list(rx.PRE_EXPERIMENT_IDS)
GROUP = "C"
GROUP_MAX_TURNS = rx.GROUPS[GROUP]
DEFAULT_BUDGET_CNY = 1.0
PROBE_TIMEOUT_SECONDS = 30.0
MINIMAL_PROBE_MESSAGES: list[dict[str, Any]] = [{"role": "user", "content": "ping"}]

CostFn = Callable[[int, int, datetime], float]


# ---------------------------------------------------------------------------
# 费用估算：各厂商公开价（元 / 百万 tokens）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pricing:
    """一个模型的公开单价；单价未知时两项为 None，按 DeepSeek 同口径估算。"""

    input_per_million: float | None
    output_per_million: float | None
    basis: str


DEEPSEEK_BASIS = (
    "估算口径：未查到该模型的公开价，按 DeepSeek Flash 同口径估算"
    "（高峰 ¥2/¥8、空闲 ¥1/¥4 每百万 tokens，缓存命中忽略）"
)

PUBLIC_PRICING: dict[str, Pricing] = {
    "qwen-plus": Pricing(
        0.8,
        2.0,
        "阿里云百炼 qwen-plus 公开价：输入 ¥0.8、输出 ¥2 每百万 tokens"
        "（输入 ≤128K；若触发思考模式输出 ¥8，本估算按非思考口径）",
    ),
    "kimi-k2-0905-preview": Pricing(
        4.0,
        16.0,
        "Kimi 开放平台公开价：输入 ¥4（缓存未命中）、输出 ¥16 每百万 tokens",
    ),
    "minimax-m2": Pricing(
        2.1,
        8.4,
        "MiniMax 开放平台公开价：输入 ¥2.1、输出 ¥8.4 每百万 tokens",
    ),
    "glm-4.6": Pricing(
        1.0,
        5.0,
        "智谱 GLM-4.6 公开价：输入 ¥1、输出 ¥5 每百万 tokens"
        "（官方价目表已下架 4.x 文本模型，取自公开汇总）",
    ),
    "glm-4.5": Pricing(
        2.0,
        8.0,
        "智谱 GLM-4.5 公开价：输入 ¥2、输出 ¥8 每百万 tokens"
        "（官方价目表已下架 4.x 文本模型，取自公开汇总）",
    ),
    "glm-4.5-flash": Pricing(0.0, 0.0, "智谱 GLM-4.5-Flash 为免费模型"),
}


def resolve_pricing(model: str) -> Pricing:
    """按模型 id（不区分大小写）查公开价；查不到时返回 DeepSeek 同口径说明。"""
    return PUBLIC_PRICING.get(
        model.strip().lower(), Pricing(None, None, DEEPSEEK_BASIS)
    )


def make_cost_fn(model: str) -> tuple[CostFn, dict[str, Any]]:
    """返回某模型的费用估算函数与计价口径字典。"""
    pricing = resolve_pricing(model)

    def cost(prompt_tokens: int, completion_tokens: int, at: datetime) -> float:
        if pricing.input_per_million is None or pricing.output_per_million is None:
            return rx.estimate_cost_cny(prompt_tokens, completion_tokens, at=at)
        return (
            max(0, prompt_tokens) * pricing.input_per_million / 1_000_000
            + max(0, completion_tokens) * pricing.output_per_million / 1_000_000
        )

    return cost, asdict(pricing)


# ---------------------------------------------------------------------------
# 模型名探测
# ---------------------------------------------------------------------------


def pick_from_listing(candidates: Sequence[str], listed: Sequence[str]) -> str | None:
    """从 /models 列出的 id 中按候选顺序挑选：先精确匹配，再不区分大小写匹配。"""
    lowered = {item.lower() for item in listed}
    for candidate in candidates:
        if candidate in listed:
            return candidate
    for candidate in candidates:
        if candidate.lower() in lowered:
            return candidate
    return None


def error_category(exc: BaseException) -> str:
    """把探测异常归类为 HTTP 状态或异常类型；绝不包含响应体或密钥。"""
    from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError

    if isinstance(exc, APIStatusError):
        hints = {
            401: "鉴权失败",
            403: "无权限",
            404: "模型或接口不存在",
            429: "限流或额度不足",
        }
        hint = hints.get(int(exc.status_code))
        return f"HTTP {exc.status_code}" + (f"（{hint}）" if hint else "")
    if isinstance(exc, APITimeoutError):
        return "timeout"
    if isinstance(exc, APIConnectionError):
        return "connection_error"
    if isinstance(exc, APIError):
        return f"APIError:{type(exc).__name__}"
    return type(exc).__name__


@dataclass
class ProbeOutcome:
    """一次厂商探测的结果：选用的模型、探测方式、请求次数与错误类别。"""

    method: str = "pending"
    model: str | None = None
    listed_count: int | None = None
    list_error: str | None = None
    attempts: list[dict[str, Any]] = field(default_factory=list)
    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


async def probe_model(
    entry: ModelEntry,
    candidates: Sequence[str],
    *,
    timeout: float = PROBE_TIMEOUT_SECONDS,
) -> ProbeOutcome:
    """探测某厂商可用的模型 id；任何异常都只记录类别，不向调用方抛出。

    先 ``GET /models``：列表命中的候选排到最前（列表可能过时，命中只说明
    「被列出来过」）；随后对候选逐个发 ``max_tokens=1`` 的最小对话请求做验证，
    取第一个返回 200 的作为该厂商的模型；全部失败则标记不可用。
    """
    from openai import AsyncOpenAI

    outcome = ProbeOutcome()
    client = AsyncOpenAI(
        base_url=entry.base_url,
        api_key=entry.api_key,
        timeout=timeout,
        max_retries=0,
    )
    try:
        listed: list[str] | None = None
        promoted: str | None = None
        try:
            outcome.requests += 1
            page = await client.models.list()
            listed = [str(item.id) for item in page.data if getattr(item, "id", None)]
            outcome.listed_count = len(listed)
            promoted = pick_from_listing(candidates, listed)
            if promoted is None:
                outcome.list_error = "候选模型均不在 /models 列表中"
        except Exception as exc:  # 列表接口不可用：记录类别后改用最小对话请求
            outcome.list_error = error_category(exc)
        ordered = list(candidates)
        if promoted is not None:
            ordered = [promoted, *[item for item in candidates if item != promoted]]
        for candidate in ordered:
            outcome.requests += 1
            try:
                completion = await client.chat.completions.create(
                    model=candidate,
                    messages=cast(
                        list[ChatCompletionMessageParam], MINIMAL_PROBE_MESSAGES
                    ),
                    max_tokens=1,
                )
            except Exception as exc:
                outcome.attempts.append(
                    {"model": candidate, "ok": False, "error": error_category(exc)}
                )
                continue
            usage = completion.usage
            if usage is not None:
                outcome.prompt_tokens += rx._as_int(usage.prompt_tokens)
                outcome.completion_tokens += rx._as_int(usage.completion_tokens)
            outcome.attempts.append({"model": candidate, "ok": True, "error": None})
            outcome.method = (
                "models_list"
                if promoted is not None and candidate == promoted
                else "chat_probe"
            )
            outcome.model = candidate
            return outcome
        outcome.method = "unavailable"
        return outcome
    finally:
        await client.close()


def _run_probe(
    entry: ModelEntry,
    candidates: Sequence[str],
    *,
    timeout: float = PROBE_TIMEOUT_SECONDS,
) -> ProbeOutcome:
    """在独立事件循环中执行探测（与运行器一致，每次 asyncio.run 后关闭客户端）。"""
    return asyncio.run(probe_model(entry, candidates, timeout=timeout))


def host_of(base_url: str) -> str:
    """只保留 base_url 的主机名（含端口），避免把路径或查询串写进结果。"""
    parsed = urlparse(base_url)
    return parsed.netloc or base_url


# ---------------------------------------------------------------------------
# 运行计划
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProviderPlan:
    """一个备用厂商的运行计划：条目、候选模型与覆盖值。"""

    entry: ModelEntry
    display_name: str
    env_var: str
    base_url_host: str
    candidates: tuple[str, ...]
    override: str | None

    @property
    def name(self) -> str:
        """厂商名（qwen / kimi / minimax / zhipu）。"""
        return self.entry.provider


def parse_model_overrides(raw_values: Sequence[str] | None) -> dict[str, str]:
    """解析 ``--model 厂商=模型id`` 列表；格式错误、未知厂商或重复时抛 ValueError。"""
    overrides: dict[str, str] = {}
    known = {provider.name for provider in PROVIDERS}
    for raw in raw_values or []:
        if "=" not in raw:
            raise ValueError(f"--model 格式应为 厂商=模型id，实际：{raw!r}")
        name, model_id = raw.split("=", 1)
        name = name.strip().lower()
        model_id = model_id.strip()
        if not name or not model_id:
            raise ValueError(f"--model 格式应为 厂商=模型id，实际：{raw!r}")
        if name not in known:
            raise ValueError(
                f"未知厂商：{name}（可选：{'、'.join(p.name for p in PROVIDERS)}）"
            )
        if name in overrides:
            raise ValueError(f"--model 中厂商重复：{name}")
        overrides[name] = model_id
    return overrides


def parse_provider_filter(raw: str | None) -> list[str] | None:
    """解析 ``--only qwen,kimi``；非法或重复的厂商名抛 ValueError，未提供返回 None。"""
    if raw is None or not raw.strip():
        return None
    known = [provider.name for provider in PROVIDERS]
    selected: list[str] = []
    for part in raw.split(","):
        item = part.strip().lower()
        if not item:
            raise ValueError("--only 中存在空的厂商名")
        if item not in known:
            raise ValueError(f"未知厂商：{item}（可选：{'、'.join(known)}）")
        if item in selected:
            raise ValueError(f"--only 中厂商重复：{item}")
        selected.append(item)
    return selected


def build_plan(
    config: Any,
    overrides: dict[str, str] | None = None,
    only: Sequence[str] | None = None,
) -> list[ProviderPlan]:
    """按配置里的备用厂商条目生成运行计划：覆盖值优先，否则配置模型 + 注册表候选。"""
    by_name = {provider.name: provider for provider in PROVIDERS}
    overrides = overrides or {}
    plans: list[ProviderPlan] = []
    for entry in config.models:
        provider = by_name.get(entry.provider)
        if provider is None or (only is not None and provider.name not in only):
            continue
        override = overrides.get(provider.name)
        if override is not None:
            candidates: tuple[str, ...] = (override,)
        else:
            merged = list(dict.fromkeys((entry.model, *provider.candidate_models)))
            candidates = tuple(item for item in merged if item)
        plans.append(
            ProviderPlan(
                entry=entry,
                display_name=provider.display_name,
                env_var=provider.env_var,
                base_url_host=host_of(entry.base_url),
                candidates=candidates,
                override=override,
            )
        )
    return plans


# ---------------------------------------------------------------------------
# 结果与汇总
# ---------------------------------------------------------------------------


def _skipped_entry(
    plan: ProviderPlan, task_id: str, category: str, *, reason: str, detail: str
) -> dict[str, Any]:
    """构造未运行（厂商不可用 / 预算 / 中断）的结果条目，字段与运行结果一致。"""
    return {
        "provider": plan.name,
        "display_name": plan.display_name,
        "model": plan.override or (plan.candidates[0] if plan.candidates else ""),
        "base_url_host": plan.base_url_host,
        "task_id": task_id,
        "category": category,
        "max_turns": GROUP_MAX_TURNS,
        "success": False,
        "grade_detail": detail,
        "tool_calls": 0,
        "tool_names": [],
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "elapsed_ms": 0,
        "done_reason": "skipped",
        "turns": 0,
        "estimated_cost_cny": 0.0,
        "cost_basis": None,
        "final_answer": "",
        "error": "",
        "skipped": True,
        "skip_reason": reason,
    }


def _provider_stats(results: Sequence[dict[str, Any]], provider: str) -> dict[str, Any]:
    """汇总某厂商的计划数、运行数、通过数、平均 token / 耗时与费用。"""
    planned = [entry for entry in results if entry["provider"] == provider]
    executed = [entry for entry in planned if not entry["skipped"]]
    count = len(executed)
    passed = sum(1 for entry in executed if entry["success"])
    total_tokens = sum(int(entry["total_tokens"]) for entry in executed)
    total_elapsed = sum(int(entry["elapsed_ms"]) for entry in executed)
    total_cost = sum(float(entry["estimated_cost_cny"]) for entry in executed)
    requests = sum(int(entry["turns"]) for entry in executed)
    return {
        "planned": len(planned),
        "executed": count,
        "skipped": len(planned) - count,
        "passed": passed,
        "model_requests": requests,
        "prompt_tokens": sum(int(entry["prompt_tokens"]) for entry in executed),
        "completion_tokens": sum(int(entry["completion_tokens"]) for entry in executed),
        "total_tokens": total_tokens,
        "avg_total_tokens": round(total_tokens / count, 2) if count else 0.0,
        "avg_elapsed_ms": round(total_elapsed / count, 1) if count else 0.0,
        "total_estimated_cost_cny": round(total_cost, 6),
    }


def summarize(
    results: Sequence[dict[str, Any]],
    plans: Sequence[ProviderPlan],
    *,
    probe_requests: int = 0,
    probe_prompt_tokens: int = 0,
    probe_completion_tokens: int = 0,
    probe_cost_cny: float = 0.0,
) -> dict[str, Any]:
    """按厂商与整体汇总；请求数 = 运行轮次之和 + 探测请求数。"""
    by_provider = {plan.name: _provider_stats(results, plan.name) for plan in plans}
    executed = [entry for entry in results if not entry["skipped"]]
    count = len(executed)
    total_tokens = sum(int(entry["total_tokens"]) for entry in executed)
    total_elapsed = sum(int(entry["elapsed_ms"]) for entry in executed)
    total_cost = (
        sum(float(entry["estimated_cost_cny"]) for entry in executed) + probe_cost_cny
    )
    model_requests = sum(int(entry["turns"]) for entry in executed)
    return {
        "by_provider": by_provider,
        "overall": {
            "runs_planned": len(results),
            "runs_executed": count,
            "runs_skipped": len(results) - count,
            "passed": sum(1 for entry in executed if entry["success"]),
            "model_requests": model_requests,
            "probe_requests": probe_requests,
            "requests": model_requests + probe_requests,
            "prompt_tokens": sum(int(entry["prompt_tokens"]) for entry in executed)
            + probe_prompt_tokens,
            "completion_tokens": sum(
                int(entry["completion_tokens"]) for entry in executed
            )
            + probe_completion_tokens,
            "total_tokens": total_tokens
            + probe_prompt_tokens
            + probe_completion_tokens,
            "avg_total_tokens": round(total_tokens / count, 2) if count else 0.0,
            "avg_elapsed_ms": round(total_elapsed / count, 1) if count else 0.0,
            "total_estimated_cost_cny": round(total_cost, 6),
        },
    }


def _print_summary(
    summary: dict[str, Any], plans: Sequence[ProviderPlan], budget: float
) -> None:
    """打印厂商汇总表与整体合计。"""
    print("\n===== 厂商汇总 =====", flush=True)
    print(
        f"{'厂商':<8}{'模型':<26}{'通过':<8}{'平均tokens':<12}"
        f"{'平均耗时':<12}{'费用估算'}",
        flush=True,
    )
    for plan in plans:
        stats = summary["by_provider"][plan.name]
        model = plan.override or (plan.candidates[0] if plan.candidates else "")
        print(
            f"{plan.name:<8}{model:<26}{stats['passed']}/{stats['planned']:<6}"
            f"{stats['avg_total_tokens']:<12}{stats['avg_elapsed_ms']:<12}"
            f"¥{stats['total_estimated_cost_cny']:.4f}",
            flush=True,
        )
    overall = summary["overall"]
    print("\n===== 合计 =====", flush=True)
    print(
        f"运行次数 {overall['runs_executed']}/{overall['runs_planned']}"
        f"（跳过 {overall['runs_skipped']}）；"
        f"模型请求 {overall['model_requests']} 次，"
        f"探测请求 {overall['probe_requests']} 次，"
        f"合计 {overall['requests']} 次；"
        f"tokens {overall['total_tokens']}"
        f"（prompt {overall['prompt_tokens']} + "
        f"completion {overall['completion_tokens']}）；"
        f"费用估算 ¥{overall['total_estimated_cost_cny']:.4f} / "
        f"预算 ¥{rx._format_cny(budget)}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 命令行入口
# ---------------------------------------------------------------------------


def _load_config() -> Any:
    """读取项目根 .env（环境变量 → 注册表回退），供 main 使用且便于测试替换。"""
    return load_config(ROOT / ".env")


def _resolve_out_path(raw: str | None, started_at: datetime) -> Path:
    """默认写到 experiments/results/matrix_<时间戳>.json；显式路径相对当前目录。"""
    if raw is not None:
        out_path = Path(raw).expanduser()
        if not out_path.is_absolute():
            out_path = Path.cwd() / out_path
        return out_path.resolve()
    stamp = started_at.strftime("%Y%m%d_%H%M%S")
    return (ROOT / "experiments" / "results" / f"matrix_{stamp}.json").resolve()


def _print_plan(
    plans: Sequence[ProviderPlan], *, dry_run: bool
) -> list[dict[str, Any]]:
    """打印运行计划；返回写入 meta 的厂商记录骨架（探测字段先为 pending）。"""
    records: list[dict[str, Any]] = []
    print(
        "多厂商模型矩阵实验（"
        + ("--dry-run：不调用 API）" if dry_run else "真实调用）"),
        flush=True,
    )
    print(
        f"任务：{', '.join(TASK_IDS)}（{len(TASK_IDS)} 个）；{GROUP} 组配置："
        f"max_turns={GROUP_MAX_TURNS}，mode=workspace，写前确认自动允许",
        flush=True,
    )
    if not plans:
        print(
            "没有发现任何备用厂商的 Key（需设置 DASHSCOPE_API_KEY / MOONSHOT_API_KEY / "
            "MINIMAX_API_KEY / ZHIPUAI_API_KEY，或在 .env 中写 API_KEY_<厂商>）。",
            flush=True,
        )
    for plan in plans:
        model_text = plan.override or " / ".join(plan.candidates)
        print(
            f"- {plan.name}（{plan.display_name}）：Key 已发现（{plan.env_var}）；"
            f"base_url 主机 {plan.base_url_host}；"
            f"{'覆盖模型' if plan.override else '候选模型'} {model_text}",
            flush=True,
        )
        records.append(
            {
                "name": plan.name,
                "display_name": plan.display_name,
                "env_var": plan.env_var,
                "key_found": True,
                "base_url_host": plan.base_url_host,
                "candidates": list(plan.candidates),
                "override": plan.override,
                "probe": {
                    "method": "dry_run" if dry_run else "pending",
                    "model": None,
                    "listed_count": None,
                    "list_error": None,
                    "attempts": [],
                    "requests": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                },
                "pricing": None,
            }
        )
    runs = len(plans) * len(TASK_IDS)
    print(
        f"计划运行：{runs} 次（{len(plans)} 厂商 × {len(TASK_IDS)} 任务）", flush=True
    )
    return records


def _run_real(
    plans: Sequence[ProviderPlan],
    config: Any,
    *,
    budget: float,
    out_path: Path,
) -> int:
    """探测模型名后逐厂商、逐任务运行；预算闸与中断都记 skipped 并照常写结果。"""
    from agent.registry import discover_tools

    started_at = datetime.now().astimezone()
    provider_records = _print_plan(plans, dry_run=False)
    print(f"预算上限：¥{rx._format_cny(budget)}；输出文件：{out_path}", flush=True)
    demo_db = ROOT / "data" / "demo.db"
    if not demo_db.is_file():
        print(f"错误：演示数据库不存在：{demo_db}", file=sys.stderr, flush=True)
        return 1

    # 1) 模型名探测
    available: list[tuple[ProviderPlan, str, dict[str, Any]]] = []
    probe_requests = 0
    probe_prompt = 0
    probe_completion = 0
    probe_cost = 0.0
    for plan, record in zip(plans, provider_records, strict=True):
        outcome = _run_probe(plan.entry, plan.candidates)
        probe_requests += outcome.requests
        probe_prompt += outcome.prompt_tokens
        probe_completion += outcome.completion_tokens
        record["probe"] = asdict(outcome)
        print(
            f"[探测] {plan.name}：{outcome.method}"
            + (f" → {outcome.model}" if outcome.model else "")
            + (
                f"；/models 列出 {outcome.listed_count} 个 id"
                if outcome.listed_count is not None
                else ""
            )
            + (f"；列表接口错误 {outcome.list_error}" if outcome.list_error else ""),
            flush=True,
        )
        if outcome.model is None:
            errors = "；".join(
                f"{item['model']}: {item['error']}"
                for item in outcome.attempts
                if not item["ok"]
            )
            print(
                f"    不可用：{errors or outcome.list_error or '未知错误'}", flush=True
            )
            continue
        cost_fn, pricing = make_cost_fn(outcome.model)
        record["pricing"] = pricing
        record["model"] = outcome.model
        probe_cost += cost_fn(
            outcome.prompt_tokens, outcome.completion_tokens, started_at
        )
        available.append((plan, outcome.model, record))

    # 2) 逐厂商运行
    results: list[dict[str, Any]] = []
    total_cost = round(probe_cost, 6)
    budget_reached = False
    interrupted = False
    server: ThreadingHTTPServer | None = None
    temp_root: Path | None = None
    registry = discover_tools()
    try:
        temp_root = Path(tempfile.mkdtemp(prefix="matrix_experiment_"))
        pages_dir = temp_root / "pages"
        rx._write_files(pages_dir, rx.PAGES)
        server, base_url = rx._start_http_server(pages_dir)
        print(f"本地 HTTP 固定页面：{base_url}", flush=True)
        for plan, model_id, _record in available:
            cost_fn, _pricing = make_cost_fn(model_id)
            # 运行配置绑定到该厂商条目（地址、密钥、思考参数能力），模型名用探测结果
            run_config = replace(config.select_model(plan.name), model=model_id)
            for task_id in TASK_IDS:
                task = rx.get_task(task_id)
                if budget_reached or total_cost >= budget:
                    budget_reached = True
                    results.append(
                        _skipped_entry(
                            plan,
                            task_id,
                            task.category,
                            reason="budget",
                            detail=(
                                f"估算累计费用 ¥{total_cost:.4f} 已达预算上限 "
                                f"¥{rx._format_cny(budget)}，未运行"
                            ),
                        )
                    )
                    print(f"[{plan.name}] {task_id} 跳过（budget）", flush=True)
                    continue
                run_dir = temp_root / f"{plan.name}_{task_id}"
                try:
                    entry = asyncio.run(
                        rx._execute_run(
                            task=task,
                            group=GROUP,
                            max_turns=GROUP_MAX_TURNS,
                            config=run_config,
                            registry=registry,
                            root=ROOT,
                            base_url=base_url,
                            workspace=run_dir / "workspace",
                            db_path=run_dir / "agent.db",
                            cost_fn=cost_fn,
                        )
                    )
                except KeyboardInterrupt:
                    interrupted = True
                    results.append(
                        _skipped_entry(
                            plan,
                            task_id,
                            task.category,
                            reason="interrupted",
                            detail="运行中被 Ctrl+C 中断，未完成",
                        )
                    )
                    break
                entry.update(
                    {
                        "provider": plan.name,
                        "display_name": plan.display_name,
                        "base_url_host": plan.base_url_host,
                        "cost_basis": _pricing["basis"],
                        "cost_period": (
                            "deepseek_peak_off_peak"
                            if _pricing["input_per_million"] is None
                            else "flat"
                        ),
                    }
                )
                results.append(entry)
                total_cost = round(total_cost + float(entry["estimated_cost_cny"]), 6)
                rx._print_run_line(
                    len(results), len(plans) * len(TASK_IDS), entry, total_cost, budget
                )
            if interrupted:
                break
    except KeyboardInterrupt:
        interrupted = True
    finally:
        rx._stop_http_server(server)
        if temp_root is not None:
            shutil.rmtree(temp_root, ignore_errors=True)

    # 3) 不可用厂商与中断后的剩余项记 skipped
    for plan, record in zip(plans, provider_records, strict=True):
        if record["probe"]["model"] is None:
            detail = (
                f"厂商不可用：{record['probe'].get('list_error') or '候选模型均不可用'}"
            )
            for task_id in TASK_IDS:
                task = rx.get_task(task_id)
                results.append(
                    _skipped_entry(
                        plan,
                        task_id,
                        task.category,
                        reason="provider_unavailable",
                        detail=detail,
                    )
                )
    if interrupted:
        done = {(entry["provider"], entry["task_id"]) for entry in results}
        for plan, _model_id, _record in available:
            for task_id in TASK_IDS:
                if (plan.name, task_id) in done:
                    continue
                task = rx.get_task(task_id)
                results.append(
                    _skipped_entry(
                        plan,
                        task_id,
                        task.category,
                        reason="interrupted",
                        detail="收到 Ctrl+C，未运行",
                    )
                )

    # 4) 汇总与写文件
    finished_at = datetime.now().astimezone()
    order = {plan.name: index for index, plan in enumerate(plans)}
    results.sort(key=lambda item: (order.get(item["provider"], 99), item["task_id"]))
    summary = summarize(
        results,
        plans,
        probe_requests=probe_requests,
        probe_prompt_tokens=probe_prompt,
        probe_completion_tokens=probe_completion,
        probe_cost_cny=probe_cost,
    )
    meta = {
        "experiment": "model_matrix",
        "group": GROUP,
        "max_turns": GROUP_MAX_TURNS,
        "mode": "workspace",
        "confirm": "auto_allow",
        "task_ids": list(TASK_IDS),
        "budget_cny": budget,
        "budget_reached": budget_reached,
        "interrupted": interrupted,
        "providers": provider_records,
        "summary": summary,
        "pricing_note": (
            "费用按各厂商公开价估算（元/百万 tokens，见 providers[].pricing）；"
            "查不到公开价的模型按 DeepSeek Flash 同口径估算并标注。"
        ),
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
    _print_summary(summary, plans, budget)
    if budget_reached:
        print(
            f"预算闸已触发：累计估算费用 ¥{total_cost:.4f} ≥ 预算 "
            f"¥{rx._format_cny(budget)}，后续运行已记为 skipped。",
            flush=True,
        )
    if interrupted:
        print("收到 Ctrl+C：已保存已完成运行的结果，未运行项记为 skipped。", flush=True)
    return 130 if interrupted else 0


def _build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="python experiments/model_matrix.py",
        description=(
            "多厂商模型矩阵实验：对每个有 Key 的备用厂商跑 T01/T08/T14/T17/T24"
            "（C 组配置），自动探测模型名，"
            "结果写 experiments/results/matrix_<时间>.json。"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印计划与每个厂商解析到的模型名，不调用任何 API",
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
        "--model",
        action="append",
        metavar="厂商=模型id",
        help="覆盖某厂商的模型 id（可重复，如 --model qwen=qwen-plus-latest）",
    )
    parser.add_argument(
        "--only",
        metavar="PROVIDERS",
        help="只运行列出的厂商（逗号分隔，如 qwen,kimi）",
    )
    parser.add_argument(
        "--out",
        default=None,
        metavar="PATH",
        help="结果 JSON 路径；默认 experiments/results/matrix_<时间戳>.json",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：--dry-run 打印计划；否则探测模型名并真实运行。"""
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        overrides = parse_model_overrides(args.model)
        only = parse_provider_filter(args.only)
        budget = float(args.budget_cny)
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError("--budget-cny 必须为正数")
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr, flush=True)
        return 2
    try:
        config = _load_config()
    except Exception as exc:
        print(f"错误：配置无效：{exc}", file=sys.stderr, flush=True)
        return 1
    plans = build_plan(config, overrides, only)
    started_at = datetime.now().astimezone()
    out_path = _resolve_out_path(args.out, started_at)
    if args.dry_run:
        _print_plan(plans, dry_run=True)
        return 0
    try:
        return _run_real(plans, config, budget=budget, out_path=out_path)
    except KeyboardInterrupt:
        print("\n已中断。", file=sys.stderr, flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
