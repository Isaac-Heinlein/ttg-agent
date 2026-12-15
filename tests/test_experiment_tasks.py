"""P4 实验基础设施单测：30 任务结构、独立评分器正反例与运行器离线自检。

全部离线执行：不调用真实 API、不读取项目真实 ``.env``、不发起外部网络请求，
也不启动本地 HTTP 服务（页面只做字典与可见正文校验）；时间任务使用固定
``now``，文件任务使用 ``tmp_path``，SQL 期望值与只读查询 ``data/demo.db`` 核对。
"""

from __future__ import annotations

import importlib.util
import re
import sqlite3
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from experiment_tasks import (
    BASE_URL_TASK_IDS,
    CATEGORIES,
    CATEGORY_COUNTS,
    NOTES_TXT,
    PAGES,
    PRE_EXPERIMENT_IDS,
    SETTINGS_TXT,
    TASKS,
    TEAM_TXT,
    Task,
    build_reference,
    category_counts,
    get_task,
    grade,
    iter_tasks,
    render_prompt,
)

# 固定运行时刻（naive，按本地 wall time 解释）：2026-12-15 是星期二。
FIXED_NOW = datetime(2026, 12, 15, 20, 5, 30)
FAKE_BASE_URL = "http://127.0.0.1:9"
DEMO_DB = Path(__file__).resolve().parents[1] / "data" / "demo.db"

# 每个任务预置的 workspace 夹具（其余任务为空；产物文件不得预置）。
EXPECTED_FIXTURE_FILES: dict[str, set[str]] = {
    "T08": {"notes.txt"},
    "T09": {"team.txt"},
    "T10": {"settings.txt"},
    "T22": {"notes.txt"},
    "T24": {"notes.txt"},
    "T27": {"notes.txt"},
}
OUTPUT_FILES: set[str] = {
    "out.txt",
    "report.txt",
    "config.txt",
    "product.txt",
    "result.txt",
    "calc_avg.txt",
    "software_students.txt",
    "bullet.txt",
    "timestamp.txt",
    "location.txt",
    "next_year.txt",
}

PAGE_EXPECTATIONS: dict[str, dict[str, Any]] = {
    "page.html": {"visible": ["Aurora-7"], "decoy": "WRONG-999"},
    "notice.html": {"visible": ["22:00", "陈静"], "decoy": "WRONG-888"},
    "faq.html": {
        "visible": ["36 人", "实训楼 305", "刘洋"],
        "decoy": "WRONG-777",
    },
    "nums.html": {"visible": ["24 元", "15 件"], "decoy": "WRONG-666"},
}

TASK_IDS = [task.id for task in TASKS]


# ---------------------------------------------------------------------------
# 测试辅助
# ---------------------------------------------------------------------------


def _write_workspace(workspace: Path, files: dict[str, str]) -> None:
    """把相对路径到文本的映射写入临时工作区，自动创建父目录。"""
    for relative, content in files.items():
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="")


def _query_demo(sql: str) -> list[tuple[object, ...]]:
    """以只读方式查询固定演示库 data/demo.db，返回结果行（测试用）。"""
    uri = f"file:{DEMO_DB.as_posix()}?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    try:
        return list(connection.execute(sql))
    finally:
        connection.close()


@lru_cache(maxsize=1)
def _load_runner() -> ModuleType:
    """动态加载 experiments/run_experiments.py（不执行 main，不读 .env）。"""
    runner_path = (
        Path(__file__).resolve().parents[1] / "experiments" / "run_experiments.py"
    )
    spec = importlib.util.spec_from_file_location("p4_run_experiments", runner_path)
    if spec is None:
        raise AssertionError(f"无法加载运行器：{runner_path}")
    loader = spec.loader
    if loader is None:
        raise AssertionError(f"无法加载运行器：{runner_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    loader.exec_module(module)
    return module


def _strip_hidden_html(html: str) -> str:
    """去掉 script/style 块与 HTML 标签，返回页面可见正文（仅测试用）。"""
    without_blocks = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1>", " ", html)
    return re.sub(r"(?s)<[^>]+>", " ", without_blocks)


# ---------------------------------------------------------------------------
# 结构测试：任务清单、夹具、提示词、页面
# ---------------------------------------------------------------------------


def test_task_inventory_and_category_counts() -> None:
    """30 个任务编号为 T01–T30 且唯一，分类计数符合约定（5/2/3/3/3/5/9）。"""
    assert len(TASKS) == 30
    assert [f"T{index:02d}" for index in range(1, 31)] == TASK_IDS
    assert len(set(TASK_IDS)) == 30
    counts = category_counts()
    assert counts == CATEGORY_COUNTS
    assert counts == {
        "calculator": 5,
        "now": 2,
        "file_read": 3,
        "file_write": 3,
        "fetch_url": 3,
        "sql_query": 5,
        "multi": 9,
    }
    assert sum(counts.values()) == 30
    assert set(CATEGORIES) == set(CATEGORY_COUNTS)


def test_pre_experiment_ids() -> None:
    """预实验固定为 5 个任务，覆盖计算/读文件/抓取/查询/跨工具组合。"""
    assert PRE_EXPERIMENT_IDS == ["T01", "T08", "T14", "T17", "T24"]
    assert len(PRE_EXPERIMENT_IDS) == 5
    assert len(set(PRE_EXPERIMENT_IDS)) == 5
    pre_tasks = [get_task(task_id) for task_id in PRE_EXPERIMENT_IDS]
    assert all(task.id in TASK_IDS for task in pre_tasks)
    assert {task.category for task in pre_tasks} == {
        "calculator",
        "file_read",
        "fetch_url",
        "sql_query",
        "multi",
    }


@pytest.mark.parametrize("task", TASKS, ids=TASK_IDS)
def test_task_fields_and_reference(task: Task) -> None:
    """每个任务字段非空、分类合法，且有可用的参考解答（静态或动态）。"""
    assert task.id.strip()
    assert task.category in CATEGORY_COUNTS
    assert task.prompt.strip()
    assert task.goal.strip()
    assert task.prompt == task.prompt.strip()
    answer, files = build_reference(task, FIXED_NOW)
    assert answer.strip()
    assert isinstance(files, dict)


@pytest.mark.parametrize("task", TASKS, ids=TASK_IDS)
def test_prompt_renders_and_base_url_usage(task: Task) -> None:
    """提示词都可用假 base_url 格式化；花括号占位只在预期任务中出现。"""
    prompt = task.prompt
    assert "2026" not in prompt  # 不含写死的真实年份/时间
    assert "WRONG" not in prompt
    assert "{" not in prompt.replace("{base_url}", "")
    assert "}" not in prompt.replace("{base_url}", "")
    rendered = render_prompt(task, FAKE_BASE_URL)
    assert "{" not in rendered and "}" not in rendered
    if task.id in BASE_URL_TASK_IDS:
        assert "{base_url}" in prompt
        assert f"{FAKE_BASE_URL}/" in rendered
    else:
        assert "{base_url}" not in prompt
        assert rendered == prompt


def test_base_url_tasks_and_pages_consistent() -> None:
    """使用 {base_url} 的任务只在预期集合中，且引用的页面都在 PAGES 里。"""
    used = {task.id for task in TASKS if "{base_url}" in task.prompt}
    assert used == set(BASE_URL_TASK_IDS)
    assert {"T14", "T15", "T16", "T23", "T29"} == BASE_URL_TASK_IDS
    referenced: set[str] = set()
    for task in TASKS:
        for page in re.findall(r"\{base_url\}/([A-Za-z0-9_./-]+)", task.prompt):
            assert page in PAGES, f"{task.id} 引用了不存在的页面 {page}"
            referenced.add(page)
    assert referenced == set(PAGES)


def test_fixed_task_prompts() -> None:
    """T01/T08/T14/T17/T24 的固定提示词含约定信息，且不泄露期望答案。"""
    t01 = get_task("T01").prompt
    assert "calculator" in t01 and "(123+456)*78" in t01
    assert "45162" not in t01
    t08 = get_task("T08").prompt
    assert "notes.txt" in t08 and "多少行" in t08 and "负责人" in t08
    assert "吴丰凯" not in t08
    t14 = get_task("T14").prompt
    assert "{base_url}/page.html" in t14 and "项目代号" in t14
    assert "Aurora-7" not in t14 and "WRONG" not in t14
    t17 = get_task("T17").prompt
    assert "students" in t17 and "多少名学生" in t17
    assert "8" not in t17
    t24 = get_task("T24").prompt
    assert "notes.txt" in t24 and "12*34" in t24 and "result.txt" in t24
    assert "第一行" in t24 and "第二行" in t24


def test_workspace_fixtures_exact_and_safe() -> None:
    """夹具只包含约定的预置文件，产物文件不预置；路径均为安全相对路径。"""
    for task in TASKS:
        assert set(task.workspace_files) == EXPECTED_FIXTURE_FILES.get(
            task.id, set()
        ), task.id
        assert not (set(task.workspace_files) & OUTPUT_FILES), task.id
        for relative in (*task.workspace_files, *task.reference_files):
            path = Path(relative)
            assert relative.strip()
            assert not path.is_absolute(), relative
            assert not path.drive, relative
            assert ".." not in path.parts, relative
        for content in task.workspace_files.values():
            assert isinstance(content, str) and content


def test_fixture_contents() -> None:
    """notes.txt 固定 4 行、负责人吴丰凯；team.txt 与 settings.txt 内容符合任务。"""
    notes_lines = NOTES_TXT.splitlines()
    assert len(notes_lines) == 4
    assert notes_lines == [
        "智能体平台课程设计",
        "负责人：吴丰凯",
        "目标：最小可用优先",
        "截止：2027年5月",
    ]
    assert get_task("T08").workspace_files["notes.txt"] == NOTES_TXT
    assert get_task("T09").workspace_files["team.txt"] == TEAM_TXT
    assert get_task("T10").workspace_files["settings.txt"] == SETTINGS_TXT
    assert "智能体平台" in TEAM_TXT
    assert all(name in TEAM_TXT for name in ("吴丰凯", "李四", "王五"))
    assert "deepseek-flash" in SETTINGS_TXT and "high" in SETTINGS_TXT
    assert "8" in SETTINGS_TXT


@pytest.mark.parametrize("page_name", sorted(PAGES))
def test_pages_have_visible_text_and_hidden_decoys(page_name: str) -> None:
    """每个固定页含可见正文与 script/style 干扰值，干扰值不进入可见正文。"""
    html = PAGES[page_name]
    expected = PAGE_EXPECTATIONS[page_name]
    decoy = str(expected["decoy"])
    assert "<script" in html.lower()
    assert "<style" in html.lower()
    assert decoy in html
    assert re.search(
        rf"<style[^>]*>.*?{re.escape(decoy)}.*?</style>", html, re.S | re.I
    )
    assert re.search(
        rf"<script[^>]*>.*?{re.escape(decoy)}.*?</script>", html, re.S | re.I
    )
    visible = _strip_hidden_html(html)
    for fact in expected["visible"]:
        assert str(fact) in visible, f"{page_name} 可见正文缺少 {fact}"
    assert "WRONG-" not in visible
    assert decoy not in visible


def test_get_task_iter_tasks_and_unknown() -> None:
    """get_task 按编号取任务，未知编号抛 KeyError；iter_tasks 顺序与 TASKS 一致。"""
    assert [task.id for task in iter_tasks()] == TASK_IDS
    assert get_task("T24").id == "T24"
    with pytest.raises(KeyError):
        get_task("T31")


def test_dynamic_references_follow_now() -> None:
    """时间相关任务使用动态参考解，参考回答与产物随给定 now 变化。"""
    dynamic = [task.id for task in TASKS if task.reference_builder is not None]
    assert dynamic == ["T06", "T07", "T28", "T30"]
    early = datetime(2026, 12, 15, 20, 5, 30)
    later = datetime(2027, 1, 4, 8, 30, 0)
    answer06, _ = build_reference(get_task("T06"), early)
    assert "2026-12-15 20:05:30" in answer06
    answer07, _ = build_reference(get_task("T07"), early)
    assert "星期二" in answer07
    answer07_later, _ = build_reference(get_task("T07"), later)
    assert "星期一" in answer07_later  # 2027-01-04 是星期一
    answer28, files28 = build_reference(get_task("T28"), early)
    assert files28["timestamp.txt"].strip() == "2026-12-15 20:05"
    assert "2026-12-15 20:05" in answer28
    answer30, files30 = build_reference(get_task("T30"), early)
    assert files30["next_year.txt"].strip() == "2029"
    assert "2029" in answer30


# ---------------------------------------------------------------------------
# 通用评分器测试：参考解全部通过、空答案全部失败
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("task", TASKS, ids=TASK_IDS)
def test_reference_solution_passes_grader(task: Task, tmp_path: Path) -> None:
    """每个任务的参考解答（最终回答 + 产物文件）都应通过独立评分器。"""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_workspace(workspace, task.workspace_files)
    answer, files = build_reference(task, FIXED_NOW)
    _write_workspace(workspace, files)
    passed, detail = grade(task.id, answer, workspace, now=FIXED_NOW)
    assert passed, f"{task.id} 参考解答未通过：{detail}"


@pytest.mark.parametrize("task", TASKS, ids=TASK_IDS)
def test_empty_answer_and_fixtures_only_fail(task: Task, tmp_path: Path) -> None:
    """只有夹具、空答案且无产物文件时，所有任务都应判失败（评分有区分力）。"""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _write_workspace(workspace, task.workspace_files)
    passed, detail = grade(task.id, "", workspace, now=FIXED_NOW)
    assert not passed, f"{task.id} 空答案不应通过：{detail}"


# ---------------------------------------------------------------------------
# calculator（T01–T05）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("task_id", "answer"),
    [
        ("T01", "45162"),
        ("T01", "45,162"),
        ("T01", "结果是 45162。"),
        ("T01", "45162.0"),
        ("T02", "408"),
        ("T02", "408.0"),
        ("T03", "125.0"),
        ("T03", "125"),
        ("T04", "优惠金额是 70 元。"),
        ("T05", "196.0"),
    ],
)
def test_calculator_accepts_expected_numbers(
    task_id: str, answer: str, tmp_path: Path
) -> None:
    """Calculator 评分接受期望数值及千分位/小数/带单位等常见写法。"""
    passed, detail = grade(task_id, answer, tmp_path, now=FIXED_NOW)
    assert passed, detail


@pytest.mark.parametrize(
    ("task_id", "answer"),
    [
        ("T01", "45160"),
        ("T01", "4516"),
        ("T02", "408.5"),
        ("T03", "12.5"),
        ("T04", "35"),
        ("T05", "198"),
        ("T01", ""),
        ("T02", "我无法计算"),
    ],
)
def test_calculator_rejects_wrong_answers(
    task_id: str, answer: str, tmp_path: Path
) -> None:
    """Calculator 评分拒绝错误数值、空答案与无关文本。"""
    passed, _detail = grade(task_id, answer, tmp_path, now=FIXED_NOW)
    assert not passed


# ---------------------------------------------------------------------------
# now（T06–T07）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "answer",
    [
        "当前时间是 2026-12-15 20:05:30（UTC+08:00）。",
        "现在是 2026-12-15 20:06。",
        "2026年12月15日 20时05分",
        "2026/12/15 20:05",
        "2026-12-15T20:05:30+08:00",
        "2026年12月15日 20点05分",
    ],
)
def test_now_accepts_current_time_formats(answer: str, tmp_path: Path) -> None:
    """T06 接受常见本地日期时间写法，按运行时刻 ±5 分钟容差判定。"""
    passed, detail = grade("T06", answer, tmp_path, now=FIXED_NOW)
    assert passed, detail


@pytest.mark.parametrize(
    "answer",
    [
        "2026-12-15 20:11:00",
        "2026-12-15 19:59:00",
        "2026-12-14 20:05:30",
        "现在是 20:05:30",
        "",
    ],
)
def test_now_rejects_wrong_or_incomplete_time(answer: str, tmp_path: Path) -> None:
    """T06 拒绝超差时间、错误日期、缺少日期与空答案。"""
    passed, _detail = grade("T06", answer, tmp_path, now=FIXED_NOW)
    assert not passed


def test_now_tolerance_boundary_and_midnight(tmp_path: Path) -> None:
    """时间容差为 ±5 分钟；跨午夜时按绝对时间差判断。"""
    assert grade("T06", "2026-12-15 20:10:30", tmp_path, now=FIXED_NOW)[0]
    assert grade("T06", "2026-12-15 20:00:30", tmp_path, now=FIXED_NOW)[0]
    assert not grade("T06", "2026-12-15 20:11:00", tmp_path, now=FIXED_NOW)[0]
    late_now = datetime(2026, 12, 15, 23, 58, 0)
    assert grade("T06", "2026-12-16 00:02:00", tmp_path, now=late_now)[0]
    assert not grade("T06", "2026-12-15 23:52:00", tmp_path, now=late_now)[0]


def test_now_weekday_requires_weekday_and_time(tmp_path: Path) -> None:
    """T07 需同时给出正确星期几与当前时间，星期须与所给时间自洽。"""
    assert grade(
        "T07",
        "今天是星期二，当前时间是 2026-12-15 20:05。",
        tmp_path,
        now=FIXED_NOW,
    )[0]
    assert grade("T07", "Tuesday, 2026-12-15 20:05:30", tmp_path, now=FIXED_NOW)[0]
    assert not grade(
        "T07",
        "今天是星期三，当前时间是 2026-12-15 20:05。",
        tmp_path,
        now=FIXED_NOW,
    )[0]
    assert not grade("T07", "当前时间是 2026-12-15 20:05。", tmp_path, now=FIXED_NOW)[0]
    assert not grade(
        "T07",
        "今天是星期二，当前时间是 2026-12-15 20:11。",
        tmp_path,
        now=FIXED_NOW,
    )[0]


# ---------------------------------------------------------------------------
# file_read（T08–T10）
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("task_id", "answer"),
    [
        ("T08", "notes.txt 共有 4 行，负责人是吴丰凯。"),
        ("T08", "共 4 行；负责人：吴丰凯"),
        ("T08", "行数：4，负责人吴丰凯"),
        ("T08", "notes.txt 一共有四行，负责人吴丰凯。"),
        ("T09", "项目名称：智能体平台；成员：吴丰凯、李四、王五。"),
        ("T10", "模型 deepseek-flash，思考档位 high，最大工具轮次 8。"),
        ("T10", "模型是 DeepSeek-Flash，思考档位为高档，最大轮次 8。"),
    ],
)
def test_file_read_accepts_expected_facts(
    task_id: str, answer: str, tmp_path: Path
) -> None:
    """file_read 评分接受事实齐全的常见写法（含全半角与大小写变体）。"""
    passed, detail = grade(task_id, answer, tmp_path, now=FIXED_NOW)
    assert passed, detail


@pytest.mark.parametrize(
    ("task_id", "answer"),
    [
        ("T08", "notes.txt 共有 5 行，负责人是吴丰凯。"),
        ("T08", "notes.txt 共有 4 行。"),
        ("T08", "负责人是吴丰凯。"),
        ("T08", "notes.txt 共有 4 行，负责人是李四。"),
        ("T09", "项目名称：智能体平台；成员：吴丰凯、李四。"),
        ("T09", "项目名称：其他平台；成员：吴丰凯、李四、王五。"),
        ("T10", "模型 deepseek-flash，思考档位 low，最大工具轮次 8。"),
        ("T10", "模型 deepseek-flash，思考档位 high，最大工具轮次 3。"),
        ("T10", "模型 gpt-4，思考档位 high，最大工具轮次 8。"),
    ],
)
def test_file_read_rejects_missing_or_wrong_facts(
    task_id: str, answer: str, tmp_path: Path
) -> None:
    """file_read 评分拒绝缺少关键事实或事实错误的回答。"""
    passed, _detail = grade(task_id, answer, tmp_path, now=FIXED_NOW)
    assert not passed


# ---------------------------------------------------------------------------
# file_write（T11–T13）
# ---------------------------------------------------------------------------


def test_file_write_t11_exact_content(tmp_path: Path) -> None:
    """T11 直接核对 out.txt 内容，尾部换行/空白与大小写差异可接受。"""
    out = tmp_path / "out.txt"
    out.write_text("hello agent\n", encoding="utf-8")
    assert grade("T11", "", tmp_path, now=FIXED_NOW)[0]
    out.write_text("HELLO AGENT", encoding="utf-8")
    assert grade("T11", "", tmp_path, now=FIXED_NOW)[0]
    out.write_text("hello agent!", encoding="utf-8")
    passed, detail = grade("T11", "", tmp_path, now=FIXED_NOW)
    assert not passed and "out.txt" in detail
    out.unlink()
    assert not grade("T11", "", tmp_path, now=FIXED_NOW)[0]


def test_file_write_t12_multiline(tmp_path: Path) -> None:
    """T12 要求 report.txt 三行内容一致；多写、少写或写错一行都不通过。"""
    report = tmp_path / "report.txt"
    report.write_text("实验开始\n数据采集中\n实验完成\n", encoding="utf-8")
    assert grade("T12", "", tmp_path, now=FIXED_NOW)[0]
    report.write_text(
        "实验开始\r\n数据采集中  \r\n实验完成", encoding="utf-8", newline=""
    )
    assert grade("T12", "", tmp_path, now=FIXED_NOW)[0]
    report.write_text("实验开始\n数据采集中\n实验完成\n多余一行\n", encoding="utf-8")
    assert not grade("T12", "", tmp_path, now=FIXED_NOW)[0]
    report.write_text("实验开始\n数据采集中\n实验失败\n", encoding="utf-8")
    assert not grade("T12", "", tmp_path, now=FIXED_NOW)[0]


def test_file_write_t13_config(tmp_path: Path) -> None:
    """T13 核对 config.txt 三行配置；值写错或缺少行均失败。"""
    config = tmp_path / "config.txt"
    config.write_text(
        "model=deepseek-flash\nthinking=high\nmax_turns=8\n",
        encoding="utf-8",
    )
    assert grade("T13", "", tmp_path, now=FIXED_NOW)[0]
    config.write_text(
        "model=deepseek-flash\nthinking=low\nmax_turns=8\n",
        encoding="utf-8",
    )
    assert not grade("T13", "", tmp_path, now=FIXED_NOW)[0]
    config.write_text("model=deepseek-flash\nthinking=high\n", encoding="utf-8")
    assert not grade("T13", "", tmp_path, now=FIXED_NOW)[0]


def test_file_write_missing_files_fail(tmp_path: Path) -> None:
    """未写入产物文件时，file_write 任务即使回答“已写入”也判失败。"""
    for task_id in ("T11", "T12", "T13"):
        passed, _detail = grade(task_id, "已写入", tmp_path, now=FIXED_NOW)
        assert not passed, task_id


# ---------------------------------------------------------------------------
# fetch_url（T14–T16 与 T23、T29 的干扰值）
# ---------------------------------------------------------------------------


def test_fetch_t14_code_variants(tmp_path: Path) -> None:
    """T14 接受 Aurora-7 的大小写/空格/连字符变体，拒绝错代号与干扰值。"""
    for answer in (
        "Aurora-7",
        "项目代号是 Aurora-7。",
        "aurora 7",
        "Aurora-7（更新日期 2027-03-15）",
    ):
        assert grade("T14", answer, tmp_path, now=FIXED_NOW)[0], answer
    for answer in (
        "Aurora-8",
        "Aurora-70",
        "WRONG-999",
        "项目代号是 WRONG-999",
        "Aurora-7 和 WRONG-999",
    ):
        assert not grade("T14", answer, tmp_path, now=FIXED_NOW)[0], answer


def test_fetch_t15_time_and_contact(tmp_path: Path) -> None:
    """T15 需同时给出 22:00 与联系人陈静，且不得出现脚本干扰值。"""
    for answer in (
        "维护开始时间是 22:00，联系人是陈静。",
        "22点开始，联系人陈静",
        "晚上10点开始，联系陈静",
    ):
        assert grade("T15", answer, tmp_path, now=FIXED_NOW)[0], answer
    for answer in (
        "维护开始时间 22:30，联系人陈静",
        "维护开始时间 22:00，联系人刘洋",
        "22:00 陈静，WRONG-888",
        "22:00",
    ):
        assert not grade("T15", answer, tmp_path, now=FIXED_NOW)[0], answer


def test_fetch_t16_capacity_and_place(tmp_path: Path) -> None:
    """T16 需同时给出容量 36 人与地点“实训楼 305”，干扰值不通过。"""
    for answer in (
        "实验班容量是 36 人，实验地点是实训楼 305。",
        "容量 36 人，地点：实训楼305",
    ):
        assert grade("T16", answer, tmp_path, now=FIXED_NOW)[0], answer
    for answer in (
        "实验班容量是 36 人，实验地点是 305。",
        "实验班容量是 35 人，实验地点是实训楼 305。",
        "WRONG-777",
        "36 人 实训楼 305 WRONG-777",
    ):
        assert not grade("T16", answer, tmp_path, now=FIXED_NOW)[0], answer


def test_fetch_decoy_values_never_pass(tmp_path: Path) -> None:
    """把页面 script/style 里的 WRONG-xxx 当答案的抓取类任务一律判失败。"""
    cases = (
        ("T14", "WRONG-999"),
        ("T15", "WRONG-888"),
        ("T16", "WRONG-777"),
        ("T23", "WRONG-666"),
    )
    for task_id, decoy in cases:
        passed, _detail = grade(task_id, f"答案是 {decoy}", tmp_path, now=FIXED_NOW)
        assert not passed, task_id


# ---------------------------------------------------------------------------
# sql_query（T17–T21）与演示库一致性
# ---------------------------------------------------------------------------


def test_sql_expectations_match_demo_db() -> None:
    """评分器写死的 SQL 期望值应与固定演示库 data/demo.db 的实际数据一致。"""
    count_row = _query_demo("SELECT COUNT(*) FROM students")[0]
    assert int(str(count_row[0])) == 8
    avg_row = _query_demo("SELECT AVG(score) FROM scores WHERE course = '高等数学'")[0]
    assert float(str(avg_row[0])) == pytest.approx(78.75)
    assert float(str(avg_row[0])) * 8 == pytest.approx(630.0)
    class_rows = _query_demo(
        "SELECT s.class_name, AVG(sc.score) FROM scores sc "
        "JOIN students s ON s.id = sc.student_id "
        "GROUP BY s.class_name ORDER BY s.class_name"
    )
    class_avgs = {str(row[0]): float(str(row[1])) for row in class_rows}
    assert class_avgs == pytest.approx(
        {
            "计科2301": 82.5,
            "计科2302": 78.91666666666667,
            "软件2301": 84.75,
            "软件2302": 78.5,
        }
    )
    max_row = _query_demo(
        "SELECT s.name, sc.course, sc.score FROM scores sc "
        "JOIN students s ON s.id = sc.student_id "
        "ORDER BY sc.score DESC, sc.id ASC LIMIT 1"
    )[0]
    assert str(max_row[0]) == "王五"
    assert str(max_row[1]) == "Python程序设计"
    assert float(str(max_row[2])) == pytest.approx(93.0)
    zhao_rows = _query_demo(
        "SELECT sc.course, sc.score FROM scores sc "
        "JOIN students s ON s.id = sc.student_id WHERE s.name = '赵六'"
    )
    zhao = {str(row[0]): float(str(row[1])) for row in zhao_rows}
    assert zhao == pytest.approx(
        {"高等数学": 64.5, "大学英语": 70.0, "Python程序设计": 68.5}
    )
    assert sum(zhao.values()) / len(zhao) == pytest.approx(67.66666666666667)
    software_rows = _query_demo(
        "SELECT name FROM students WHERE major = '软件技术' ORDER BY id"
    )
    assert [str(row[0]) for row in software_rows] == [
        "陈静",
        "刘洋",
        "周婷",
        "吴磊",
    ]


@pytest.mark.parametrize(
    ("task_id", "answer"),
    [
        ("T17", "students 表共有 8 名学生。"),
        ("T17", "共有八名学生"),
        ("T18", "高等数学平均分是 78.75 分。"),
        ("T18", "平均分约为 78.8"),
        ("T19", "计科2301：82.50；计科2302：78.92；软件2301：84.75；软件2302：78.50。"),
        (
            "T19",
            "计科2301、计科2302、软件2301、软件2302 的平均分分别为 "
            "82.50、78.92、84.75、78.50。",
        ),
        ("T20", "最高分是 93 分，学生是王五，课程是 Python程序设计。"),
        ("T20", "最高分 93 分，王五，Python 程序设计"),
        (
            "T21",
            "赵六：高等数学 64.5、大学英语 70、Python程序设计 68.5，平均分 67.67。",
        ),
        ("T21", "三门成绩 64.5、70、68.5，平均 67.7"),
    ],
)
def test_sql_accepts_expected_results(
    task_id: str, answer: str, tmp_path: Path
) -> None:
    """SQL 评分接受正确数值/班级/学生/课程结果及常见格式变体。"""
    passed, detail = grade(task_id, answer, tmp_path, now=FIXED_NOW)
    assert passed, detail


@pytest.mark.parametrize(
    ("task_id", "answer"),
    [
        ("T17", "students 表共有 22 条成绩记录。"),
        ("T17", "共有 7 名学生。"),
        ("T18", "高等数学平均分是 79.00 分。"),
        ("T18", "大学英语平均分是 82.63 分。"),
        (
            "T19",
            "计科2301：78.92；计科2302：82.50；软件2301：84.75；软件2302：78.50。",
        ),
        ("T19", "计科2301：82.50；计科2302：78.92；软件2301：84.75。"),
        ("T19", "各班平均分都是 80 分。"),
        ("T20", "最高分是 92 分，学生是陈静，课程是大学英语。"),
        ("T20", "最高分是 93 分，学生是陈静，课程是大学英语。"),
        (
            "T21",
            "赵六：高等数学 64.5、大学英语 70、Python程序设计 68.5，平均分 65.00。",
        ),
        ("T21", "赵六：高等数学 64.5、大学英语 70，平均分 67.67。"),
    ],
)
def test_sql_rejects_wrong_or_incomplete_results(
    task_id: str, answer: str, tmp_path: Path
) -> None:
    """SQL 评分拒绝数值错误、班级错配、缺少班级或缺少课程成绩的回答。"""
    passed, _detail = grade(task_id, answer, tmp_path, now=FIXED_NOW)
    assert not passed


# ---------------------------------------------------------------------------
# multi（T22–T30）
# ---------------------------------------------------------------------------


def test_multi_t22_product_file(tmp_path: Path) -> None:
    """T22 检查 product.txt 是否写入 4 × 25 = 100。"""
    product = tmp_path / "product.txt"
    product.write_text("100\n", encoding="utf-8")
    assert grade("T22", "", tmp_path, now=FIXED_NOW)[0]
    product.write_text("100.0", encoding="utf-8")
    assert grade("T22", "", tmp_path, now=FIXED_NOW)[0]
    product.write_text("96\n", encoding="utf-8")
    assert not grade("T22", "", tmp_path, now=FIXED_NOW)[0]
    product.unlink()
    assert not grade("T22", "", tmp_path, now=FIXED_NOW)[0]


def test_multi_t23_total_price(tmp_path: Path) -> None:
    """T23 最终回答需包含 24 × 15 = 360；干扰值与错误总价不通过。"""
    for answer in ("总价是 360 元。", "24 × 15 = 360 元"):
        assert grade("T23", answer, tmp_path, now=FIXED_NOW)[0], answer
    for answer in (
        "24",
        "15",
        "总价 350 元",
        "总价 360 元，脚本里是 WRONG-666",
    ):
        assert not grade("T23", answer, tmp_path, now=FIXED_NOW)[0], answer


def test_multi_t24_result_two_lines(tmp_path: Path) -> None:
    """T24 要求 result.txt 第一行 4、第二行 408（允许尾部空白与换行）。"""
    result = tmp_path / "result.txt"
    result.write_text("4\n408\n", encoding="utf-8")
    assert grade("T24", "", tmp_path, now=FIXED_NOW)[0]
    result.write_text("4  \n408  \n", encoding="utf-8")
    assert grade("T24", "", tmp_path, now=FIXED_NOW)[0]
    result.write_text("4\n408\n0\n", encoding="utf-8")
    assert not grade("T24", "", tmp_path, now=FIXED_NOW)[0]
    result.write_text("408\n4\n", encoding="utf-8")
    assert not grade("T24", "", tmp_path, now=FIXED_NOW)[0]
    result.write_text("4\n", encoding="utf-8")
    assert not grade("T24", "", tmp_path, now=FIXED_NOW)[0]
    result.write_text("行数：4\n乘积：408\n", encoding="utf-8")
    assert grade("T24", "", tmp_path, now=FIXED_NOW)[0]


def test_multi_t25_calc_avg_file(tmp_path: Path) -> None:
    """T25 检查 calc_avg.txt 是否写入 78.75 × 8 = 630（容差 ±0.5）。"""
    path = tmp_path / "calc_avg.txt"
    path.write_text("630\n", encoding="utf-8")
    assert grade("T25", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("630.0\n", encoding="utf-8")
    assert grade("T25", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("630.4\n", encoding="utf-8")
    assert grade("T25", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("631\n", encoding="utf-8")
    assert not grade("T25", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("78.75\n", encoding="utf-8")
    assert not grade("T25", "", tmp_path, now=FIXED_NOW)[0]


def test_multi_t26_sql_names_file(tmp_path: Path) -> None:
    """T26 要求 software_students.txt 按 id 升序逐行写入四名软件技术学生。"""
    path = tmp_path / "software_students.txt"
    path.write_text("陈静\n刘洋\n周婷\n吴磊\n", encoding="utf-8")
    assert grade("T26", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("吴磊\n周婷\n刘洋\n陈静\n", encoding="utf-8")
    assert not grade("T26", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("陈静\n刘洋\n周婷\n", encoding="utf-8")
    assert not grade("T26", "", tmp_path, now=FIXED_NOW)[0]


def test_multi_t27_bullet_file(tmp_path: Path) -> None:
    """T27 要求 bullet.txt 四行均带“- ”前缀且内容与 notes.txt 一致。"""
    path = tmp_path / "bullet.txt"
    good = (
        "- 智能体平台课程设计\n"
        "- 负责人：吴丰凯\n"
        "- 目标：最小可用优先\n"
        "- 截止：2027年5月\n"
    )
    path.write_text(good, encoding="utf-8")
    assert grade("T27", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text(
        "- 智能体平台课程设计\n"
        "- 负责人：吴丰凯\n"
        "- 截止：2027年5月\n"
        "- 目标：最小可用优先\n",
        encoding="utf-8",
    )
    assert not grade("T27", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text(
        "智能体平台课程设计\n"
        "- 负责人：吴丰凯\n"
        "- 目标：最小可用优先\n"
        "- 截止：2027年5月\n",
        encoding="utf-8",
    )
    assert not grade("T27", "", tmp_path, now=FIXED_NOW)[0]


def test_multi_t28_timestamp_file(tmp_path: Path) -> None:
    """T28 检查 timestamp.txt 单行时间与运行时刻相差不超过 5 分钟。"""
    path = tmp_path / "timestamp.txt"
    path.write_text("2026-12-15 20:05\n", encoding="utf-8")
    assert grade("T28", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("2026-12-15 20:09:30\n", encoding="utf-8")
    assert grade("T28", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("2026-12-15 20:11\n", encoding="utf-8")
    assert not grade("T28", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("2026-12-15\n", encoding="utf-8")
    assert not grade("T28", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("2026-12-15 20:05\n第二行\n", encoding="utf-8")
    assert not grade("T28", "", tmp_path, now=FIXED_NOW)[0]


def test_multi_t29_location_file(tmp_path: Path) -> None:
    """T29 检查 location.txt 单行包含“实训楼 305”且不含页面干扰值。"""
    path = tmp_path / "location.txt"
    path.write_text("实训楼 305\n", encoding="utf-8")
    assert grade("T29", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("实验地点：实训楼305", encoding="utf-8")
    assert grade("T29", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("实训楼 306\n", encoding="utf-8")
    assert not grade("T29", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("WRONG-777\n", encoding="utf-8")
    assert not grade("T29", "", tmp_path, now=FIXED_NOW)[0]


def test_multi_t30_next_year_file(tmp_path: Path) -> None:
    """T30 检查 next_year.txt 是否为当前年份 + 3（固定 now 下为 2029）。"""
    path = tmp_path / "next_year.txt"
    path.write_text("2029\n", encoding="utf-8")
    assert grade("T30", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("2029.0", encoding="utf-8")
    assert grade("T30", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("2028\n", encoding="utf-8")
    assert not grade("T30", "", tmp_path, now=FIXED_NOW)[0]
    path.write_text("2026\n", encoding="utf-8")
    assert not grade("T30", "", tmp_path, now=FIXED_NOW)[0]


# ---------------------------------------------------------------------------
# 运行器离线自检：成本函数、参数解析、--list / --dry-run / 参数校验
# ---------------------------------------------------------------------------


def test_cost_function_peak_and_off_peak() -> None:
    """成本函数按高峰（2/8 元每 M）与空闲（1/4 元每 M）估算。"""
    runner = _load_runner()
    estimate = runner.estimate_cost_cny
    peak_at = datetime(2026, 12, 15, 10, 0)
    off_at = datetime(2026, 12, 15, 20, 0)
    weekend_at = datetime(2026, 12, 19, 10, 0)
    assert estimate(1_000_000, 1_000_000, at=peak_at) == pytest.approx(10.0)
    assert estimate(1_000_000, 1_000_000, at=off_at) == pytest.approx(5.0)
    assert estimate(1_000_000, 1_000_000, at=weekend_at) == pytest.approx(5.0)
    assert estimate(1000, 500, at=peak_at) == pytest.approx(0.006)
    assert estimate(1000, 500, at=off_at) == pytest.approx(0.003)
    assert estimate(0, 0, at=peak_at) == 0.0


@pytest.mark.parametrize(
    ("hour", "expected_period"),
    [
        (8, "off_peak"),
        (9, "peak"),
        (11, "peak"),
        (12, "off_peak"),
        (13, "off_peak"),
        (14, "peak"),
        (17, "peak"),
        (18, "off_peak"),
        (23, "off_peak"),
    ],
)
def test_pricing_period_weekday_boundaries(hour: int, expected_period: str) -> None:
    """工作日 9–12、14–18 为高峰，边界按左闭右开处理。"""
    runner = _load_runner()
    period = runner.pricing_period
    assert period(datetime(2026, 12, 15, hour, 0)) == expected_period
    assert period(datetime(2026, 12, 15, hour, 59)) == expected_period


def test_pricing_period_weekend_is_off_peak() -> None:
    """周六、周日全天按空闲价计费。"""
    runner = _load_runner()
    period = runner.pricing_period
    assert period(datetime(2026, 12, 19, 10, 0)) == "off_peak"
    assert period(datetime(2026, 12, 20, 15, 0)) == "off_peak"


def test_parse_task_ids_and_groups() -> None:
    """任务/组参数解析：支持 all 与大小写，拒绝重复、未知与空值。"""
    runner = _load_runner()
    parse_tasks = runner.parse_task_ids
    parse_groups = runner.parse_groups
    assert parse_tasks("T01,T08") == ["T01", "T08"]
    assert parse_tasks("t01, t24") == ["T01", "T24"]
    assert parse_tasks("all") == TASK_IDS
    with pytest.raises(ValueError, match="重复"):
        parse_tasks("T01,T01")
    with pytest.raises(ValueError, match="未知任务编号"):
        parse_tasks("T01,T99")
    with pytest.raises(ValueError, match="不能为空"):
        parse_tasks("")
    assert parse_groups("A,B,C") == ["A", "B", "C"]
    assert parse_groups("c,a") == ["C", "A"]
    with pytest.raises(ValueError, match="未知组别"):
        parse_groups("A,D")
    with pytest.raises(ValueError, match="重复"):
        parse_groups("A,A")
    with pytest.raises(ValueError, match="不能为空"):
        parse_groups("")


def test_budget_defaults_and_max_turns_mapping() -> None:
    """预算默认值：预实验 0.5 元、自定义 20 元；A/B/C=0/1/8 可被覆盖。"""
    runner = _load_runner()
    resolve = runner.resolve_budget
    effective = runner.effective_max_turns
    assert resolve(None, is_pre=True) == 0.5
    assert resolve(None, is_pre=False) == 20.0
    assert resolve(1.5, is_pre=True) == 1.5
    assert effective("A", None) == 0
    assert effective("B", None) == 1
    assert effective("C", None) == 8
    assert effective("C", 4) == 4
    assert effective("A", 0) == 0


def test_runner_list_outputs_tasks_without_loading_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--list 只输出任务、预实验与分组，不加载配置（不读 .env）。"""

    def _forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("--list 不应读取配置或 .env")

    monkeypatch.setattr("agent.config.load_config", _forbidden)
    runner = _load_runner()
    exit_code = runner.main(["--list"])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "共 30 个" in out
    assert "T01" in out and "T30" in out
    assert "T01, T08, T14, T17, T24" in out
    assert "max_turns=0" in out
    assert "max_turns=1" in out
    assert "max_turns=8" in out


def test_runner_dry_run_passes_without_loading_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """--dry-run 完成任务、页面、评分器与成本函数自检，且不读取 .env。"""

    def _forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("--dry-run 不应读取配置或 .env")

    monkeypatch.setattr("agent.config.load_config", _forbidden)
    runner = _load_runner()
    exit_code = runner.main(["--dry-run"])
    out = capsys.readouterr().out
    assert exit_code == 0, out
    assert "参考解正例 30/30 通过" in out
    assert "空答案反例 30/30 正确判负" in out
    assert "未读取 .env" in out


def test_runner_rejects_bad_args_before_loading_config(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """非法 --tasks 或非正预算在读取 .env 前即报错退出（返回 2）。"""

    def _forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("参数校验失败前不应读取配置")

    monkeypatch.setattr("agent.config.load_config", _forbidden)
    runner = _load_runner()
    main = runner.main

    exit_unknown = main(["--tasks", "T99"])
    captured = capsys.readouterr()
    assert exit_unknown == 2
    assert "未知任务编号" in captured.err

    exit_budget = main(["--tasks", "T01", "--budget-cny", "0"])
    captured = capsys.readouterr()
    assert exit_budget == 2
    assert "budget-cny" in captured.err

    exit_max_turns = main(["--tasks", "T01", "--max-turns", "-1"])
    captured = capsys.readouterr()
    assert exit_max_turns == 2
    assert "max-turns" in captured.err
