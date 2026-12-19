"""多厂商矩阵与首字延迟脚本的离线测试：假客户端与假运行器，不调用任何 API。"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import AsyncIterator
from datetime import datetime
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, ClassVar, cast

import pytest
from conftest import FakeModel, StreamItem, make_usage
from openai import APIConnectionError

from agent.config import Config, ModelEntry
from agent.registry import discover_tools

EXPERIMENTS_DIR = Path(__file__).resolve().parents[1] / "experiments"


def _load(name: str) -> ModuleType:
    """动态加载 experiments/<name>.py（不执行 main，不读 .env）。"""
    path = EXPERIMENTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"exp_{name}", path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"无法加载脚本：{path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def matrix() -> ModuleType:
    """加载 model_matrix.py。"""
    return _load("model_matrix")


@pytest.fixture(scope="module")
def latency() -> ModuleType:
    """加载 latency_probe.py。"""
    return _load("latency_probe")


QWEN_KEY = "qwen-matrix-key"
ZHIPU_KEY = "zhipu-matrix-key"


def _config() -> Config:
    """含两个备用厂商条目的配置。"""
    return Config(
        model="deepseek-flash",
        base_url="https://api.deepseek.com",
        api_key="main-matrix-key",
        models=(
            ModelEntry(
                "default", "主模型", "deepseek-flash", "https://api.deepseek.com", "m"
            ),
            ModelEntry(
                "qwen",
                "通义千问",
                "qwen-plus",
                "https://dashscope.aliyuncs.com/compatible-mode/v1",
                QWEN_KEY,
                provider="qwen",
                supports_reasoning_effort=False,
            ),
            ModelEntry(
                "zhipu",
                "智谱 GLM",
                "glm-4.6",
                "https://open.bigmodel.cn/api/paas/v4",
                ZHIPU_KEY,
                provider="zhipu",
                supports_reasoning_effort=False,
            ),
        ),
    )


# ---------------------------------------------------------------- 参数解析


def test_parse_model_overrides(matrix: ModuleType) -> None:
    """--model 厂商=模型id：支持重复与大小写；格式错误、未知厂商、重复均报错。"""
    assert matrix.parse_model_overrides(None) == {}
    assert matrix.parse_model_overrides([]) == {}
    assert matrix.parse_model_overrides(["qwen=qwen-x", "Kimi=kimi-y"]) == {
        "qwen": "qwen-x",
        "kimi": "kimi-y",
    }
    for bad in (["qwen"], ["=x"], ["qwen="], ["nope=x"], ["qwen=a", "qwen=b"]):
        with pytest.raises(ValueError):
            matrix.parse_model_overrides(bad)


def test_parse_provider_filter(matrix: ModuleType) -> None:
    """--only：空值表示全部；大小写不敏感；未知、重复、空项报错。"""
    assert matrix.parse_provider_filter(None) is None
    assert matrix.parse_provider_filter("  ") is None
    assert matrix.parse_provider_filter("qwen, MiniMax") == ["qwen", "minimax"]
    for bad in ("nope", "qwen,,kimi", "qwen,qwen", ","):
        with pytest.raises(ValueError):
            matrix.parse_provider_filter(bad)


# ---------------------------------------------------------------- 费用估算


def test_pricing_known_model_uses_public_price(
    matrix: ModuleType, latency: ModuleType
) -> None:
    """已知模型按公开价：qwen-plus 1000+1000 tokens = 0.0008 + 0.002 元。"""
    cost, pricing = matrix.make_cost_fn("qwen-plus")
    assert cost(1000, 1000, datetime(2026, 12, 19, 10, 0)) == pytest.approx(0.0028)
    assert pricing["input_per_million"] == 0.8
    assert pricing["output_per_million"] == 2.0
    assert "阿里云" in pricing["basis"]


def test_pricing_unknown_model_falls_back_to_deepseek(matrix: ModuleType) -> None:
    """查不到公开价的模型按 DeepSeek 同口径估算并标注估算口径。"""
    cost, pricing = matrix.make_cost_fn("some-unknown-model")
    assert pricing["input_per_million"] is None
    assert "估算口径" in pricing["basis"]
    at = datetime(2026, 12, 19, 10, 0)  # 周六：空闲时段
    expected = matrix.rx.estimate_cost_cny(1000, 1000, at=at)
    assert cost(1000, 1000, at) == pytest.approx(expected)
    assert matrix.resolve_pricing("GLM-4.6").output_per_million == 5.0
    assert matrix.resolve_pricing("glm-4.5-flash").input_per_million == 0.0


def test_host_of_keeps_only_host(matrix: ModuleType) -> None:
    """base_url 只保留主机名（含端口），不带路径与查询串。"""
    assert matrix.host_of("https://dashscope.aliyuncs.com/compatible-mode/v1?x=1") == (
        "dashscope.aliyuncs.com"
    )
    assert matrix.host_of("http://127.0.0.1:9/v1") == "127.0.0.1:9"
    assert matrix.host_of("not-a-url") == "not-a-url"


# ---------------------------------------------------------------- 模型名探测


def test_pick_from_listing(matrix: ModuleType) -> None:
    """按候选顺序挑选：先精确匹配，再不区分大小写；都不在则返回 None。"""
    assert matrix.pick_from_listing(["a", "b"], ["b", "a"]) == "a"
    assert matrix.pick_from_listing(["A", "b"], ["a"]) == "A"
    assert matrix.pick_from_listing(["a"], ["c"]) is None


def test_error_category_never_leaks_body(matrix: ModuleType) -> None:
    """错误类别只含 HTTP 状态或异常类型，不含响应体/密钥。"""
    from openai import AuthenticationError, RateLimitError

    def status_error(cls: type, code: int, message: str) -> Any:
        request = SimpleNamespace(headers={})
        response = SimpleNamespace(
            status_code=code, request=request, headers={}, history=[], next_request=None
        )
        return cls(message, response=response, body=None)

    auth = status_error(AuthenticationError, 401, f"bad key {QWEN_KEY}")
    category = matrix.error_category(auth)
    assert category == "HTTP 401（鉴权失败）"
    assert QWEN_KEY not in category
    assert matrix.error_category(status_error(RateLimitError, 429, "slow down")) == (
        "HTTP 429（限流或额度不足）"
    )
    request = SimpleNamespace(headers={})
    connection = APIConnectionError(message="x", request=cast(Any, request))
    assert matrix.error_category(connection) == "connection_error"
    assert matrix.error_category(RuntimeError("boom")) == "RuntimeError"


class _FakeModels:
    """假的 client.models：返回预置 id 列表或抛出异常。"""

    def __init__(self, ids: list[str] | None, error: Exception | None) -> None:
        self.ids = ids
        self.error = error

    async def list(self) -> SimpleNamespace:
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            data=[SimpleNamespace(id=item) for item in self.ids or []]
        )


class _FakeCompletions:
    """假的 chat.completions：按模型名决定成功或抛出异常。"""

    def __init__(self, ok_models: set[str], error_factory: Any) -> None:
        self.ok_models = ok_models
        self.error_factory = error_factory
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        if kwargs["model"] not in self.ok_models:
            raise self.error_factory(kwargs["model"])
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=7, completion_tokens=1, total_tokens=8)
        )


class _FakeProbeClient:
    """假的 AsyncOpenAI：记录构造参数，暴露 models 与 chat.completions。"""

    created: ClassVar[list[dict[str, Any]]] = []

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float,
        max_retries: int,
        listing: list[str] | None = None,
        list_error: Exception | None = None,
        ok_models: set[str] | None = None,
        error_factory: Any = None,
    ) -> None:
        _FakeProbeClient.created.append(
            {
                "base_url": base_url,
                "api_key": api_key,
                "timeout": timeout,
                "max_retries": max_retries,
            }
        )
        self.models = _FakeModels(listing, list_error)
        self.completions = _FakeCompletions(ok_models or set(), error_factory)
        self.chat = SimpleNamespace(completions=self.completions)
        self.closed = False

    async def close(self) -> None:
        self.closed = True


def _install_fake_client(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> None:
    """替换 openai.AsyncOpenAI 为返回固定假客户端的工厂。"""
    import openai

    def factory(*_args: Any, **kw: Any) -> _FakeProbeClient:
        return _FakeProbeClient(
            base_url=kw.get("base_url", ""),
            api_key=kw.get("api_key", ""),
            timeout=kw.get("timeout", 0.0),
            max_retries=kw.get("max_retries", 0),
            **kwargs,
        )

    monkeypatch.setattr(openai, "AsyncOpenAI", factory)


def test_probe_uses_models_listing_when_candidate_present(
    matrix: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """/models 列表含候选时把它排到最前，再用 max_tokens=1 请求验证一次。"""
    _install_fake_client(
        monkeypatch,
        listing=["other", "qwen-plus", "qwen3-max"],
        ok_models={"qwen-plus"},
    )
    entry = _config().models[1]
    outcome = matrix._run_probe(entry, ("qwen-plus", "qwen3-max"))
    assert outcome.method == "models_list"
    assert outcome.model == "qwen-plus"
    assert outcome.listed_count == 3
    assert outcome.requests == 2  # 1 次列表 + 1 次验证
    assert outcome.attempts == [{"model": "qwen-plus", "ok": True, "error": None}]
    assert outcome.prompt_tokens == 7
    assert QWEN_KEY not in json.dumps(matrix.asdict(outcome))


def test_probe_listing_hit_rejected_falls_through_to_next_candidate(
    matrix: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """列表里有但对话接口 404（模型已下线）时，按候选顺序继续验证下一个候选。"""
    from openai import NotFoundError

    def error_factory(model: str) -> Exception:
        request = SimpleNamespace(headers={})
        response = SimpleNamespace(
            status_code=404, request=request, headers={}, history=[], next_request=None
        )
        return NotFoundError(
            f"model {model} no longer available",
            response=cast(Any, response),
            body=None,
        )

    _install_fake_client(
        monkeypatch,
        listing=["MiniMax-M2", "other"],
        ok_models={"MiniMax-M1"},
        error_factory=error_factory,
    )
    entry = _config().models[1]
    outcome = matrix._run_probe(entry, ("MiniMax-M2", "MiniMax-M1", "MiniMax-Text-01"))
    assert outcome.method == "chat_probe"
    assert outcome.model == "MiniMax-M1"
    assert outcome.listed_count == 2
    assert outcome.requests == 3
    assert [item["ok"] for item in outcome.attempts] == [False, True]
    assert outcome.attempts[0]["error"] == "HTTP 404（模型或接口不存在）"


def test_probe_falls_back_to_minimal_chat_when_listing_fails(
    matrix: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """列表接口 404 时对候选逐个发 max_tokens=1 请求，取第一个成功的并累计 usage。"""
    from openai import NotFoundError

    def error_factory(model: str) -> Exception:
        request = SimpleNamespace(headers={})
        response = SimpleNamespace(
            status_code=404, request=request, headers={}, history=[], next_request=None
        )
        return NotFoundError(
            f"model {model} not found", response=cast(Any, response), body=None
        )

    _install_fake_client(
        monkeypatch,
        list_error=error_factory("x"),
        ok_models={"qwen3-max"},
        error_factory=error_factory,
    )
    entry = _config().models[1]
    outcome = matrix._run_probe(entry, ("qwen-plus", "qwen3-max"))
    assert outcome.method == "chat_probe"
    assert outcome.model == "qwen3-max"
    assert outcome.list_error == "HTTP 404（模型或接口不存在）"
    assert outcome.requests == 3  # 1 次列表 + 2 次对话探测
    assert outcome.prompt_tokens == 7
    assert outcome.completion_tokens == 1
    assert [item["ok"] for item in outcome.attempts] == [False, True]


def test_probe_marks_unavailable_with_error_categories(
    matrix: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """列表与全部候选都失败时标记不可用，并记录每个候选的错误类别。"""
    from openai import AuthenticationError

    def error_factory(model: str) -> Exception:
        request = SimpleNamespace(headers={})
        response = SimpleNamespace(
            status_code=401, request=request, headers={}, history=[], next_request=None
        )
        return AuthenticationError(
            f"key {QWEN_KEY} rejected", response=cast(Any, response), body=None
        )

    _install_fake_client(
        monkeypatch, list_error=error_factory("x"), error_factory=error_factory
    )
    outcome = matrix._run_probe(_config().models[1], ("qwen-plus",))
    assert outcome.method == "unavailable"
    assert outcome.model is None
    assert outcome.list_error == "HTTP 401（鉴权失败）"
    assert outcome.attempts == [
        {"model": "qwen-plus", "ok": False, "error": "HTTP 401（鉴权失败）"}
    ]
    dumped = json.dumps(matrix.asdict(outcome), ensure_ascii=False)
    assert QWEN_KEY not in dumped


def test_probe_uses_entry_credentials_without_logging_them(
    matrix: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """探测客户端使用条目的 base_url / api_key，max_retries=0；密钥只存在于内存。"""
    _install_fake_client(monkeypatch, listing=["glm-4.6"], ok_models={"glm-4.6"})
    entry = _config().models[2]
    outcome = matrix._run_probe(entry, ("glm-4.6",))
    assert outcome.model == "glm-4.6"
    assert _FakeProbeClient.created[-1] == {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "api_key": ZHIPU_KEY,
        "timeout": matrix.PROBE_TIMEOUT_SECONDS,
        "max_retries": 0,
    }


# ---------------------------------------------------------------- 运行计划与汇总


def test_build_plan_merges_config_model_and_candidates(matrix: ModuleType) -> None:
    """计划按配置条目顺序生成；配置的模型名排在候选首位，覆盖值则只保留覆盖。"""
    plans = matrix.build_plan(_config())
    assert [plan.name for plan in plans] == ["qwen", "zhipu"]
    assert plans[0].candidates == ("qwen-plus", "qwen3-max")
    assert plans[0].base_url_host == "dashscope.aliyuncs.com"
    assert plans[0].env_var == "DASHSCOPE_API_KEY"
    plans = matrix.build_plan(_config(), {"qwen": "qwen-override"}, ["qwen"])
    assert [plan.name for plan in plans] == ["qwen"]
    assert plans[0].candidates == ("qwen-override",)
    assert plans[0].override == "qwen-override"
    assert matrix.build_plan(_config(), None, ["kimi"]) == []


def test_summarize_counts_runs_requests_and_cost(matrix: ModuleType) -> None:
    """汇总按厂商统计通过数、平均 token / 耗时与费用；请求数含探测请求。"""
    plans = matrix.build_plan(_config())
    results = [
        {
            "provider": "qwen",
            "task_id": "T01",
            "skipped": False,
            "success": True,
            "total_tokens": 100,
            "prompt_tokens": 60,
            "completion_tokens": 40,
            "elapsed_ms": 1000,
            "estimated_cost_cny": 0.001,
            "turns": 2,
        },
        {
            "provider": "qwen",
            "task_id": "T08",
            "skipped": False,
            "success": False,
            "total_tokens": 300,
            "prompt_tokens": 200,
            "completion_tokens": 100,
            "elapsed_ms": 3000,
            "estimated_cost_cny": 0.003,
            "turns": 3,
        },
        {
            "provider": "zhipu",
            "task_id": "T01",
            "skipped": True,
            "success": False,
            "total_tokens": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "elapsed_ms": 0,
            "estimated_cost_cny": 0.0,
            "turns": 0,
        },
    ]
    summary = matrix.summarize(
        results, plans, probe_requests=2, probe_prompt_tokens=10, probe_cost_cny=0.0001
    )
    qwen = summary["by_provider"]["qwen"]
    assert qwen["planned"] == 2 and qwen["executed"] == 2 and qwen["passed"] == 1
    assert qwen["avg_total_tokens"] == 200.0
    assert qwen["avg_elapsed_ms"] == 2000.0
    assert qwen["model_requests"] == 5
    zhipu = summary["by_provider"]["zhipu"]
    assert zhipu["executed"] == 0 and zhipu["skipped"] == 1
    overall = summary["overall"]
    assert overall["runs_executed"] == 2 and overall["runs_skipped"] == 1
    assert overall["model_requests"] == 5 and overall["probe_requests"] == 2
    assert overall["requests"] == 7
    assert overall["total_tokens"] == 410
    assert overall["total_estimated_cost_cny"] == pytest.approx(0.0041)


def test_main_dry_run_prints_plan_without_api(
    matrix: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--dry-run 只打印计划与解析到的模型名，不探测、不调用 API、不输出密钥。"""
    monkeypatch.setattr(matrix, "_load_config", _config)
    import openai

    def forbidden(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("dry-run 不应创建 API 客户端")

    monkeypatch.setattr(openai, "AsyncOpenAI", forbidden)
    assert matrix.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "--dry-run" in out
    assert "qwen" in out and "qwen-plus" in out
    assert "glm-4.6" in out
    assert "Key 已发现" in out
    assert "dashscope.aliyuncs.com" in out
    assert QWEN_KEY not in out and ZHIPU_KEY not in out


def test_main_rejects_bad_arguments(matrix: ModuleType) -> None:
    """非法 --model / --budget-cny 返回退出码 2，且不读取配置。"""
    assert matrix.main(["--model", "nope=x"]) == 2
    assert matrix.main(["--model", "qwen"]) == 2
    assert matrix.main(["--budget-cny", "0"]) == 2
    assert matrix.main(["--only", "nope"]) == 2


def test_run_real_skips_unavailable_and_applies_budget(
    matrix: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """不可用厂商全部记 skipped；可用厂商按预算闸截断；结果 JSON 不含密钥。"""
    monkeypatch.setattr(
        matrix,
        "_run_probe",
        lambda entry, candidates, **kw: (
            matrix.ProbeOutcome(
                method="unavailable", list_error="HTTP 401（鉴权失败）", requests=1
            )
            if entry.provider == "zhipu"
            else matrix.ProbeOutcome(
                method="chat_probe", model="qwen-probed", requests=2
            )
        ),
    )
    executed: list[dict[str, Any]] = []

    async def fake_execute_run(**kwargs: Any) -> dict[str, Any]:
        executed.append(kwargs)
        return {
            "task_id": kwargs["task"].id,
            "category": kwargs["task"].category,
            "group": "C",
            "max_turns": 8,
            "success": True,
            "grade_detail": "ok",
            "tool_calls": 1,
            "tool_names": ["calculator"],
            "prompt_tokens": 50,
            "completion_tokens": 10,
            "total_tokens": 60,
            "elapsed_ms": 123,
            "done_reason": "completed",
            "estimated_cost_cny": 0.01,
            "cost_period": "peak",
            "model": kwargs["config"].model,
            "thinking": kwargs["config"].thinking,
            "mode": kwargs["config"].mode,
            "started_at": None,
            "finished_at": None,
            "final_answer": "45162",
            "final_answer_truncated": False,
            "session_id": "abc",
            "turns": 2,
            "usage_source": "done",
            "usage_mismatch": False,
            "error": "",
            "skipped": False,
            "skip_reason": None,
        }

    monkeypatch.setattr(matrix.rx, "_execute_run", fake_execute_run)
    out_path = tmp_path / "matrix_test.json"
    plans = matrix.build_plan(_config())
    code = matrix._run_real(plans, _config(), budget=0.015, out_path=out_path)
    assert code == 0
    assert len(executed) == 2  # 第一次 0.01 后累计 ≥ 0.015，其余按预算跳过
    # 运行配置绑定厂商条目（地址、密钥、不发 reasoning_effort），模型名用探测结果
    assert executed[0]["config"].model == "qwen-probed"
    assert executed[0]["config"].api_key == QWEN_KEY
    assert (
        executed[0]["config"].base_url
        == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )
    assert executed[0]["config"].supports_reasoning_effort is False
    at = datetime(2026, 12, 19, 10, 0)
    assert executed[0]["cost_fn"](1000, 1000, at) == pytest.approx(
        matrix.rx.estimate_cost_cny(1000, 1000, at=at)
    )
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(payload["results"]) == 10
    reasons = {
        (r["provider"], r["task_id"]): r["skip_reason"] for r in payload["results"]
    }
    assert reasons[("qwen", "T01")] is None
    assert reasons[("qwen", "T17")] == "budget"
    assert reasons[("zhipu", "T24")] == "provider_unavailable"
    assert payload["meta"]["budget_reached"] is True
    assert payload["meta"]["providers"][1]["probe"]["method"] == "unavailable"
    assert payload["meta"]["providers"][0]["pricing"]["input_per_million"] is None
    assert payload["meta"]["providers"][0]["model"] == "qwen-probed"
    overall = payload["meta"]["summary"]["overall"]
    assert overall["runs_executed"] == 2 and overall["passed"] == 2
    assert overall["requests"] == 2 * 2 + 3  # 运行轮次 4 + 探测（2 + 1）
    dumped = out_path.read_text(encoding="utf-8")
    assert QWEN_KEY not in dumped and ZHIPU_KEY not in dumped
    assert "compatible-mode" not in dumped
    out = capsys.readouterr().out
    assert "qwen" in out and "0.0028" not in out


# ---------------------------------------------------------------- 首字延迟脚本


def test_latency_prompt_set(latency: ModuleType) -> None:
    """10 个提示：5 个期望工具、5 个纯文本，编号唯一。"""
    assert len(latency.PROMPTS) == 10
    assert sum(1 for p in latency.PROMPTS if p.expects_tool) == 5
    assert len({p.id for p in latency.PROMPTS}) == 10
    assert latency.build_plan(latency.PROMPTS, 3)[0][1] == 1
    plan = latency.build_plan(latency.PROMPTS, 3)
    assert len(plan) == 30
    assert [p.id for p, _ in plan[:10]] == [p.id for p in latency.PROMPTS]
    assert plan[10][1] == 2 and plan[20][1] == 3


def test_latency_percentile_and_stats(latency: ModuleType) -> None:
    """最近秩百分位与统计：忽略 None，空样本各字段为 None。"""
    values = [float(v) for v in range(1, 31)]  # 1..30
    assert latency.percentile(values, 90) == 27.0
    assert latency.percentile(values, 50) == 15.0
    assert latency.percentile([], 90) is None
    stats = latency.latency_stats([None, 100.0, 300.0, 200.0])
    assert stats["n"] == 4 and stats["measured"] == 3
    assert stats["median_ms"] == 200.0
    assert stats["mean_ms"] == 200.0
    assert stats["p90_ms"] == 300.0
    assert stats["min_ms"] == 100.0 and stats["max_ms"] == 300.0
    empty = latency.latency_stats([None])
    assert empty["measured"] == 0 and empty["median_ms"] is None


def test_latency_measure_once_with_fake_model(
    latency: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """用假模型走完 Agent 事件流：记录首字延迟类型、端到端耗时、usage 与费用。"""
    import agent.model as model_module

    script = [
        [
            StreamItem(kind="reasoning", text="想一下"),
            StreamItem(kind="reasoning", text="继续"),
            StreamItem(kind="text", text="17*23=391"),
            StreamItem(kind="end", usage=make_usage(20, 10), finish_reason="stop"),
        ]
    ]
    fake = FakeModel(script)
    monkeypatch.setattr(model_module, "ModelAdapter", lambda config: fake)
    prompt = latency.PROMPTS[0]
    record = asyncio_run(
        latency.measure_once(
            _config(),
            discover_tools(),
            tmp_path / "ws",
            tmp_path / "agent.db",
            prompt,
            1,
        )
    )
    assert record["first_content_kind"] == "thinking"
    assert record["request_to_first_content_ms"] is not None
    assert record["request_to_first_content_ms"] >= 0
    assert record["end_to_end_ms"] >= record["request_to_first_content_ms"]
    assert record["done_reason"] == "completed"
    assert record["turns"] == 1
    assert record["total_tokens"] == 30
    assert record["estimated_cost_cny"] > 0
    assert record["final_answer"] == "17*23=391"
    assert record["error"] == ""
    assert (tmp_path / "ws" / "notes.txt").exists()
    assert QWEN_KEY not in json.dumps(record)


def test_latency_measure_once_records_error_event(
    latency: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """模型层抛错时记录 error 原因与脱敏后的错误文本，不抛出异常。"""
    import agent.model as model_module
    from agent.model import ModelError

    class _Failing:
        """stream 立即抛出 ModelError 的假模型。"""

        thinking = "high"

        def set_thinking(self, level: str) -> None:
            return None

        async def stream(
            self, messages: list[dict[str, Any]], tool_schemas: list[dict[str, Any]]
        ) -> AsyncIterator[StreamItem]:
            raise ModelError("config_error", "bad key main-matrix-key")
            yield StreamItem(kind="end")  # pragma: no cover

    monkeypatch.setattr(model_module, "ModelAdapter", lambda config: _Failing())
    record = asyncio_run(
        latency.measure_once(
            _config(),
            discover_tools(),
            tmp_path / "ws",
            tmp_path / "agent.db",
            latency.PROMPTS[2],
            1,
        )
    )
    assert record["done_reason"] == "error:config_error"
    assert "main-matrix-key" not in record["error"]
    assert "***" in record["error"]
    assert record["first_content_kind"] is None
    assert record["estimated_cost_cny"] == 0.0


def test_latency_summarize_results(latency: ModuleType) -> None:
    """汇总按整体 / 是否期望工具 / 提示分组，并统计首个内容类型。"""
    base = latency._empty_record(latency.PROMPTS[0], 1)
    records = []
    for index, prompt in enumerate(latency.PROMPTS):
        for rep in (1, 2):
            record = dict(base)
            record.update(
                {
                    "prompt_id": prompt.id,
                    "expects_tool": prompt.expects_tool,
                    "repeat": rep,
                    "request_to_first_content_ms": 100.0 + index,
                    "end_to_end_ms": 900.0 + index,
                    "first_content_kind": "thinking"
                    if prompt.expects_tool
                    else "message",
                    "total_tokens": 10,
                    "turns": 1,
                    "estimated_cost_cny": 0.001,
                }
            )
            records.append(record)
    skipped = latency._empty_record(latency.PROMPTS[0], 3)
    skipped.update({"skipped": True, "skip_reason": "budget"})
    records.append(skipped)
    summary = latency.summarize_results(records)
    assert summary["runs_planned"] == 21 and summary["runs_skipped"] == 1
    overall = summary["overall"]
    assert overall["runs"] == 20 and overall["model_requests"] == 20
    assert overall["first_content_kinds"] == {"thinking": 10, "message": 10}
    assert overall["request_to_first_content"]["measured"] == 20
    assert overall["request_to_first_content"]["min_ms"] == 100.0
    assert overall["request_to_first_content"]["max_ms"] == 109.0
    assert overall["total_tokens"] == 200
    assert summary["by_tool"]["expects_tool"]["runs"] == 10
    assert summary["by_tool"]["no_tool"]["runs"] == 10
    assert summary["by_prompt"]["L01"]["runs"] == 2


def test_latency_main_dry_run_and_validation(
    latency: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--dry-run 打印 10 × 3 = 30 次计划；非法参数退出 2；缺少配置退出 1。"""
    monkeypatch.setattr(latency, "_load_config", _config)
    assert latency.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "deepseek-flash" in out
    assert "30 次" in out
    assert "api.deepseek.com" in out
    assert "main-matrix-key" not in out
    assert latency.main(["--budget-cny", "-1"]) == 2
    assert latency.main(["--repeat", "0"]) == 2
    incomplete = Config(model="", base_url="", api_key="")
    monkeypatch.setattr(latency, "_load_config", lambda: incomplete)
    assert latency.main(["--dry-run"]) == 1


def test_latency_run_real_applies_budget_gate(
    latency: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """预算闸：每次请求前检查累计费用，达到预算后的请求记 skipped 并写入 JSON。"""
    calls: list[int] = []

    async def fake_measure(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(1)
        record: dict[str, Any] = latency._empty_record(args[4], args[5])
        record.update(
            {
                "request_to_first_content_ms": 120.5,
                "first_content_kind": "thinking",
                "end_to_end_ms": 2000.0,
                "total_tokens": 100,
                "prompt_tokens": 80,
                "completion_tokens": 20,
                "turns": 1,
                "done_reason": "completed",
                "estimated_cost_cny": 0.01,
            }
        )
        return record

    monkeypatch.setattr(latency, "measure_once", fake_measure)
    plan = latency.build_plan(latency.PROMPTS[:3], 1)
    out_path = tmp_path / "latency_test.json"
    code = latency._run_real(_config(), plan, budget=0.015, out_path=out_path)
    assert code == 0
    assert len(calls) == 2  # 第二次请求前累计 0.01 < 0.015；第三次前 0.02 ≥ 0.015
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["meta"]["summary"]["budget_reached"] is True
    assert payload["meta"]["summary"]["runs_skipped"] == 1
    assert [r["skip_reason"] for r in payload["results"]] == [None, None, "budget"]
    assert payload["meta"]["base_url_host"] == "api.deepseek.com"
    assert "main-matrix-key" not in out_path.read_text(encoding="utf-8")


def asyncio_run(coro: Any) -> Any:
    """在独立事件循环中执行协程（与脚本每次 asyncio.run 的用法一致）。"""
    import asyncio

    return asyncio.run(coro)
