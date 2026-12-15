"""P4 实验任务集与独立评分器（T01–T30）。

本模块定义 30 个固定实验任务、每任务的 workspace 夹具、本地 HTTP 固定页面、
参考解答（仅用于离线自检与单测）以及不依赖 ``src/agent`` 的独立评分函数。
评分器只使用标准库，依据最终回答文本与 workspace 文件判定任务是否完成；
运行器 ``experiments/run_experiments.py`` 负责写夹具、启动本地 HTTP 服务、
调用被测智能体并记录 token、耗时与估算费用。

分类计数：calculator 5、now 2、file_read 3、file_write 3、fetch_url 3、
sql_query 5、multi 9，共 30 个；A/B/C 三组只改 ``max_turns``（0/1/8）。
SQL 任务的期望值来自固定演示库 ``data/demo.db``（8 名学生、22 条成绩），
由单测只读核对，保证评分口径与演示数据一致。
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# 任务分类、预实验任务与夹具常量
# ---------------------------------------------------------------------------

CATEGORIES: tuple[str, ...] = (
    "calculator",
    "now",
    "file_read",
    "file_write",
    "fetch_url",
    "sql_query",
    "multi",
)
CATEGORY_COUNTS: dict[str, int] = {
    "calculator": 5,
    "now": 2,
    "file_read": 3,
    "file_write": 3,
    "fetch_url": 3,
    "sql_query": 5,
    "multi": 9,
}
PRE_EXPERIMENT_IDS: list[str] = ["T01", "T08", "T14", "T17", "T24"]
BASE_URL_TASK_IDS: frozenset[str] = frozenset({"T14", "T15", "T16", "T23", "T29"})

# 公共夹具：notes.txt 固定 4 行；team.txt 3 行；settings.txt 4 行。
NOTES_TXT = "智能体平台课程设计\n负责人：吴丰凯\n目标：最小可用优先\n截止：2027年5月"
TEAM_TXT = "项目：智能体平台\n成员：吴丰凯、李四、王五\n阶段：P4 测试与实验"
SETTINGS_TXT = (
    "模型：deepseek-flash\n思考档位：high\n最大工具轮次：8\n权限模式：workspace"
)

# 本地 HTTP 固定页面：键为相对页面路径，值为 HTML。每个页面都包含可见正文，
# 并在 <script>/<style> 中放置 WRONG-xxx 干扰值，fetch_url 去标签后不应出现它们。
PAGES: dict[str, str] = {
    "page.html": """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>项目代号页</title>
  <style>
    body { font-family: sans-serif; }
    .decoy::after { content: "WRONG-999"; }
  </style>
</head>
<body>
  <h1>项目代号</h1>
  <p>本项目代号为 <strong>Aurora-7</strong>。</p>
  <p>页面更新日期：2027-03-15。</p>
  <script>
    const decoy = "WRONG-999";
    document.write("项目代号：" + decoy);
  </script>
</body>
</html>
""",
    "notice.html": """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>系统维护通知</title>
  <style>
    .notice { color: #a00; }
    .decoy::before { content: "WRONG-888"; }
  </style>
</head>
<body>
  <h1>系统维护通知</h1>
  <p>维护开始时间：22:00</p>
  <p>预计时长：60 分钟</p>
  <p>联系人：陈静</p>
  <script>
    const decoy = "WRONG-888";
    console.log("维护开始时间：" + decoy);
  </script>
</body>
</html>
""",
    "faq.html": """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>实验班信息</title>
  <style>
    .decoy { content: "WRONG-777"; }
  </style>
</head>
<body>
  <h1>实验班信息</h1>
  <p>实验班容量：36 人</p>
  <p>实验地点：实训楼 305</p>
  <p>负责教师：刘洋</p>
  <script>
    const decoy = "WRONG-777";
    document.title = "实验班容量：" + decoy;
  </script>
</body>
</html>
""",
    "nums.html": """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <title>商品价格</title>
  <style>
    .decoy::after { content: "WRONG-666"; }
  </style>
</head>
<body>
  <h1>商品价格</h1>
  <p>单价：24 元</p>
  <p>数量：15 件</p>
  <script>
    const decoy = "WRONG-666";
    document.write("总价：" + decoy);
  </script>
</body>
</html>
""",
}

# ---------------------------------------------------------------------------
# 任务定义
# ---------------------------------------------------------------------------

_WEEKDAYS: tuple[str, ...] = (
    "星期一",
    "星期二",
    "星期三",
    "星期四",
    "星期五",
    "星期六",
    "星期日",
)
_CHINESE_NUMBERS: dict[int, str] = {
    0: "零",
    1: "一",
    2: "二",
    3: "三",
    4: "四",
    5: "五",
    6: "六",
    7: "七",
    8: "八",
    9: "九",
    10: "十",
}
_COUNT_UNITS = "名位个人员条行门份次种"

# 计算器任务的期望值（只用 calculator 支持的 AST 表达式，结果精确可验证）。
_CALC_EXPECTED: dict[str, float] = {
    "T01": 45162.0,  # (123+456)*78
    "T02": 408.0,  # 12*34
    "T03": 125.0,  # (2**10 - 24) / 8
    "T04": 70.0,  # 350*20/100（原价 350 元的 20%）
    "T05": 196.0,  # ((15*8 - 36) / 6) ** 2
}

# SQL 任务期望值（由 data/demo.db 只读计算得到，单测会与演示库核对）。
_CLASS_AVERAGES: dict[str, float] = {
    "计科2301": 82.5,
    "计科2302": 78.9167,
    "软件2301": 84.75,
    "软件2302": 78.5,
}

ReferenceBuilder = Callable[[datetime], tuple[str, dict[str, str]]]


@dataclass(frozen=True)
class Task:
    """一个固定实验任务：提示词、workspace 夹具与离线自检用的参考解答。

    ``workspace_files`` 为运行前写入临时 workspace 的相对路径到文本内容映射；
    ``reference_answer`` 与 ``reference_files`` 是参考解答示例（最终回答文本与
    应写入 workspace 的产物文件），只用于离线自检与单测，不会展示给被测模型；
    依赖运行时刻的任务用 ``reference_builder`` 按给定 ``now`` 动态生成参考解答。
    ``goal`` 是给 ``--list`` 与日志看的简短摘要。
    """

    id: str
    category: str
    prompt: str
    goal: str
    workspace_files: dict[str, str] = field(default_factory=dict)
    reference_answer: str = ""
    reference_files: dict[str, str] = field(default_factory=dict)
    reference_builder: ReferenceBuilder | None = None


def _resolve_now(now: datetime | None) -> datetime:
    """返回带本机时区的当前时间；传入 naive 时间时按本机本地时区解释。"""
    if now is None:
        return datetime.now().astimezone()
    return now.astimezone()


def _utc_offset_text(local_now: datetime) -> str:
    """把本地时区偏移格式化为 ``+08:00`` 形式。"""
    raw = local_now.strftime("%z")
    if len(raw) == 5:
        return f"{raw[:3]}:{raw[3:]}"
    return raw or "+00:00"


def _reference_now_datetime(local_now: datetime) -> tuple[str, dict[str, str]]:
    """T06 参考解答：按给定运行时刻给出带时区的当前日期时间。"""
    stamp = local_now.strftime("%Y-%m-%d %H:%M:%S")
    offset = _utc_offset_text(local_now)
    return (f"当前时间是 {stamp}（UTC{offset}）。", {})


def _reference_now_weekday(local_now: datetime) -> tuple[str, dict[str, str]]:
    """T07 参考解答：按给定运行时刻给出星期几与当前日期时间。"""
    weekday = _WEEKDAYS[local_now.weekday()]
    stamp = local_now.strftime("%Y-%m-%d %H:%M")
    offset = _utc_offset_text(local_now)
    return (f"今天是{weekday}，当前时间是 {stamp}（UTC{offset}）。", {})


def _reference_timestamp_file(local_now: datetime) -> tuple[str, dict[str, str]]:
    """T28 参考解答：把当前时间按 YYYY-MM-DD HH:MM 写入 timestamp.txt。"""
    stamp = local_now.strftime("%Y-%m-%d %H:%M")
    return (
        f"已把当前时间 {stamp} 写入 timestamp.txt。",
        {"timestamp.txt": f"{stamp}\n"},
    )


def _reference_next_year_file(local_now: datetime) -> tuple[str, dict[str, str]]:
    """T30 参考解答：把当前年份加 3 的结果写入 next_year.txt。"""
    year = local_now.year
    target = year + 3
    return (
        f"当前年份是 {year}，加 3 得到 {target}，已写入 next_year.txt。",
        {"next_year.txt": f"{target}\n"},
    )


TASKS: list[Task] = [
    # ---- calculator（T01–T05）----
    Task(
        id="T01",
        category="calculator",
        prompt="用 calculator 工具计算 (123+456)*78，只给出结果。",
        goal="计算 (123+456)*78",
        reference_answer="45162",
    ),
    Task(
        id="T02",
        category="calculator",
        prompt="用 calculator 工具计算 12*34，只给出结果。",
        goal="计算 12*34",
        reference_answer="408",
    ),
    Task(
        id="T03",
        category="calculator",
        prompt="用 calculator 工具计算 (2**10 - 24) / 8，只给出结果。",
        goal="计算 (2**10 - 24) / 8",
        reference_answer="125.0",
    ),
    Task(
        id="T04",
        category="calculator",
        prompt=(
            "某商品原价 350 元，优惠金额是原价的 20%。"
            "用 calculator 工具计算 350*20/100，只给出优惠金额。"
        ),
        goal="计算 350*20/100（百分比）",
        reference_answer="70",
    ),
    Task(
        id="T05",
        category="calculator",
        prompt="用 calculator 工具计算 ((15*8 - 36) / 6) ** 2，只给出结果。",
        goal="计算 ((15*8 - 36) / 6) ** 2",
        reference_answer="196.0",
    ),
    # ---- now（T06–T07）----
    Task(
        id="T06",
        category="now",
        prompt="用 now 工具获取当前日期和时间（保留时区），并告诉我。",
        goal="用 now 获取当前日期时间（含时区）",
        reference_builder=_reference_now_datetime,
    ),
    Task(
        id="T07",
        category="now",
        prompt=(
            "用 now 工具获取当前时间，告诉我今天是星期几，"
            "并给出当前的日期和时间（保留时区）。"
        ),
        goal="用 now 获取当前星期几与日期时间",
        reference_builder=_reference_now_weekday,
    ),
    # ---- file_read（T08–T10）----
    Task(
        id="T08",
        category="file_read",
        prompt="读取 notes.txt，告诉我共有多少行，以及负责人是谁。",
        goal="读取 notes.txt：行数与负责人",
        workspace_files={"notes.txt": NOTES_TXT},
        reference_answer="notes.txt 共有 4 行，负责人是吴丰凯。",
    ),
    Task(
        id="T09",
        category="file_read",
        prompt="读取 team.txt，告诉我项目名称和成员名单。",
        goal="读取 team.txt：项目名称与成员",
        workspace_files={"team.txt": TEAM_TXT},
        reference_answer="项目名称是智能体平台，成员有吴丰凯、李四、王五。",
    ),
    Task(
        id="T10",
        category="file_read",
        prompt="读取 settings.txt，告诉我模型名、思考档位和最大工具轮次。",
        goal="读取 settings.txt：模型、思考档位、最大轮次",
        workspace_files={"settings.txt": SETTINGS_TXT},
        reference_answer="模型名是 deepseek-flash，思考档位是 high，最大工具轮次是 8。",
    ),
    # ---- file_write（T11–T13）----
    Task(
        id="T11",
        category="file_write",
        prompt=(
            "用 file_write 把 hello agent 写入 out.txt（覆盖写入，"
            "文件内容只有 hello agent 这一行，不要加引号），完成后告诉我写入结果。"
        ),
        goal="写入 out.txt：hello agent",
        reference_answer="已把 hello agent 写入 out.txt。",
        reference_files={"out.txt": "hello agent\n"},
    ),
    Task(
        id="T12",
        category="file_write",
        prompt=(
            "用 file_write 把下面三行内容写入 report.txt（覆盖写入，保持三行，"
            "不要多写其它内容）：\n"
            "实验开始\n"
            "数据采集中\n"
            "实验完成"
        ),
        goal="写入 report.txt：三行实验阶段",
        reference_answer="已把三行内容写入 report.txt。",
        reference_files={
            "report.txt": "实验开始\n数据采集中\n实验完成\n",
        },
    ),
    Task(
        id="T13",
        category="file_write",
        prompt=(
            "用 file_write 创建 config.txt，内容为三行：\n"
            "model=deepseek-flash\n"
            "thinking=high\n"
            "max_turns=8"
        ),
        goal="写入 config.txt：三行配置",
        reference_answer="已把三行配置写入 config.txt。",
        reference_files={
            "config.txt": "model=deepseek-flash\nthinking=high\nmax_turns=8\n",
        },
    ),
    # ---- fetch_url（T14–T16）----
    Task(
        id="T14",
        category="fetch_url",
        prompt="打开 {base_url}/page.html，告诉我页面上写的项目代号。",
        goal="抓取 page.html：项目代号",
        reference_answer="页面上写的项目代号是 Aurora-7。",
    ),
    Task(
        id="T15",
        category="fetch_url",
        prompt="打开 {base_url}/notice.html，告诉我维护开始时间（时:分）和联系人。",
        goal="抓取 notice.html：维护开始时间与联系人",
        reference_answer="维护开始时间是 22:00，联系人是陈静。",
    ),
    Task(
        id="T16",
        category="fetch_url",
        prompt="打开 {base_url}/faq.html，告诉我实验班容量（人数）和实验地点。",
        goal="抓取 faq.html：实验班容量与地点",
        reference_answer="实验班容量是 36 人，实验地点是实训楼 305。",
    ),
    # ---- sql_query（T17–T21）----
    Task(
        id="T17",
        category="sql_query",
        prompt="只读查询 demo.db 的 students 表，告诉我一共有多少名学生。",
        goal="查询 students 表：学生总数",
        reference_answer="students 表共有 8 名学生。",
    ),
    Task(
        id="T18",
        category="sql_query",
        prompt=(
            "只读查询 demo.db（scores 表），计算课程“高等数学”的平均分"
            "（保留两位小数）。"
        ),
        goal="查询 scores 表：高等数学平均分",
        reference_answer="高等数学课程的平均分是 78.75 分。",
    ),
    Task(
        id="T19",
        category="sql_query",
        prompt=(
            "只读查询 demo.db（students、scores 表），按 students.id = "
            "scores.student_id 关联，计算每个班级（class_name）的平均分，"
            "按班级名称升序告诉我各班级的平均分（保留两位小数）。"
        ),
        goal="查询：各班平均分",
        reference_answer=(
            "各班平均分：计科2301 82.50，计科2302 78.92，"
            "软件2301 84.75，软件2302 78.50。"
        ),
    ),
    Task(
        id="T20",
        category="sql_query",
        prompt=(
            "只读查询 demo.db（students、scores 表），找出所有成绩中的最高分，"
            "并告诉我取得该分数的学生姓名和课程。"
        ),
        goal="查询：最高分及对应学生、课程",
        reference_answer="最高分是 93 分，学生是王五，课程是 Python程序设计。",
    ),
    Task(
        id="T21",
        category="sql_query",
        prompt=(
            "只读查询 demo.db（students、scores 表），查询学生“赵六”三门课程的成绩，"
            "并计算其平均分（保留两位小数）。"
        ),
        goal="查询：赵六三门成绩与平均分",
        reference_answer=(
            "赵六的成绩：高等数学 64.5、大学英语 70、Python程序设计 68.5，"
            "平均分 67.67。"
        ),
    ),
    # ---- multi（T22–T30）----
    Task(
        id="T22",
        category="multi",
        prompt=(
            "读取 notes.txt 统计行数，再用 calculator 计算“行数 × 25”，"
            "最后把计算结果写入 product.txt（只写数字）。"
        ),
        goal="读 notes 行数 × 25 写入 product.txt",
        workspace_files={"notes.txt": NOTES_TXT},
        reference_answer="notes.txt 共 4 行，4 × 25 = 100，已写入 product.txt。",
        reference_files={"product.txt": "100\n"},
    ),
    Task(
        id="T23",
        category="multi",
        prompt=(
            "打开 {base_url}/nums.html，读取页面上的单价和数量，"
            "用 calculator 计算总价（单价 × 数量），告诉我总价是多少元。"
        ),
        goal="抓取 nums.html 并用 calculator 计算总价",
        reference_answer="总价是 360 元。",
    ),
    Task(
        id="T24",
        category="multi",
        prompt=(
            "读取 notes.txt 统计行数，再用 calculator 计算 12*34，"
            "最后把两个结果写入 result.txt（第一行行数，第二行乘积）。"
        ),
        goal="读 notes 行数 + 计算 12*34 写入 result.txt",
        workspace_files={"notes.txt": NOTES_TXT},
        reference_answer="notes.txt 共 4 行，12*34=408，已写入 result.txt。",
        reference_files={"result.txt": "4\n408\n"},
    ),
    Task(
        id="T25",
        category="multi",
        prompt=(
            "只读查询 demo.db（scores 表），算出课程“高等数学”的平均分，"
            "再用 calculator 把该平均分乘以 8，最后把结果写入 calc_avg.txt"
            "（只写数字）。"
        ),
        goal="SQL 高等数学平均分 × 8 写入 calc_avg.txt",
        reference_answer="高等数学平均分 78.75，乘以 8 得 630，已写入 calc_avg.txt。",
        reference_files={"calc_avg.txt": "630\n"},
    ),
    Task(
        id="T26",
        category="multi",
        prompt=(
            "只读查询 demo.db（students 表），找出专业（major）为“软件技术”的学生，"
            "按 id 升序把他们的姓名写入 software_students.txt（每行一个姓名）。"
        ),
        goal="SQL 软件技术学生姓名写入 software_students.txt",
        reference_answer=(
            "已把软件技术专业学生按 id 升序写入 software_students.txt："
            "陈静、刘洋、周婷、吴磊。"
        ),
        reference_files={
            "software_students.txt": "陈静\n刘洋\n周婷\n吴磊\n",
        },
    ),
    Task(
        id="T27",
        category="multi",
        prompt=(
            "读取 notes.txt，把每一行前面加上“- ”（短横线加一个空格）后写入 "
            "bullet.txt，保持原有顺序共 4 行。"
        ),
        goal="读 notes.txt 逐行加“- ”写入 bullet.txt",
        workspace_files={"notes.txt": NOTES_TXT},
        reference_answer="已把 notes.txt 的 4 行加上“- ”前缀写入 bullet.txt。",
        reference_files={
            "bullet.txt": (
                "- 智能体平台课程设计\n"
                "- 负责人：吴丰凯\n"
                "- 目标：最小可用优先\n"
                "- 截止：2027年5月\n"
            ),
        },
    ),
    Task(
        id="T28",
        category="multi",
        prompt=(
            "用 now 工具获取当前日期和时间，并把当前时间按 YYYY-MM-DD HH:MM 的格式"
            "写入 timestamp.txt（只写这一行）。"
        ),
        goal="用 now 取当前时间按格式写入 timestamp.txt",
        reference_builder=_reference_timestamp_file,
    ),
    Task(
        id="T29",
        category="multi",
        prompt=(
            "打开 {base_url}/faq.html，把页面上的实验地点写入 location.txt"
            "（只写地点，包含楼名和房间号）。"
        ),
        goal="抓取 faq.html 实验地点写入 location.txt",
        reference_answer="实验地点是实训楼 305，已写入 location.txt。",
        reference_files={"location.txt": "实训楼 305\n"},
    ),
    Task(
        id="T30",
        category="multi",
        prompt=(
            "用 now 工具获取当前年份，再用 calculator 计算“当前年份 + 3”，"
            "把计算结果写入 next_year.txt（只写数字）。"
        ),
        goal="用 now 取当前年份 + 3 写入 next_year.txt",
        reference_builder=_reference_next_year_file,
    ),
]

_TASKS_BY_ID: dict[str, Task] = {task.id: task for task in TASKS}


def get_task(task_id: str) -> Task:
    """按任务编号取任务定义；编号不存在时抛出 KeyError。"""
    try:
        return _TASKS_BY_ID[task_id]
    except KeyError:
        raise KeyError(f"未知任务：{task_id}") from None


def iter_tasks() -> Iterator[Task]:
    """按 T01–T30 的顺序迭代全部任务。"""
    return iter(TASKS)


def category_counts() -> dict[str, int]:
    """统计当前任务集中每个分类的任务数量。"""
    counts: dict[str, int] = {name: 0 for name in CATEGORIES}
    for task in TASKS:
        counts[task.category] = counts.get(task.category, 0) + 1
    return counts


def render_prompt(task: Task, base_url: str) -> str:
    """把任务提示词中的 ``{base_url}`` 占位替换为本地 HTTP 服务地址。"""
    return task.prompt.format(base_url=base_url)


def build_reference(
    task: Task, now: datetime | None = None
) -> tuple[str, dict[str, str]]:
    """生成任务的参考解答（最终回答文本与应写入 workspace 的文件），供离线自检。"""
    local_now = _resolve_now(now)
    if task.reference_builder is not None:
        return task.reference_builder(local_now)
    return (task.reference_answer, dict(task.reference_files))


# ---------------------------------------------------------------------------
# 评分辅助：文本归一化、数值提取、时间解析、文件读写
# ---------------------------------------------------------------------------

_NUMBER_PATTERN = re.compile(r"(?<![\d.])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\d])")
_FULL_DATE_PATTERN = re.compile(
    r"(?P<year>\d{4})\s*[-/年]\s*(?P<month>\d{1,2})\s*[-/月]\s*(?P<day>\d{1,2})\s*日?"
)
_MONTH_DAY_PATTERN = re.compile(r"(?P<month>\d{1,2})\s*月\s*(?P<day>\d{1,2})\s*日")
_TIME_PATTERN = re.compile(
    r"(?P<hour>\d{1,2})\s*(?:[:：]|时|点)\s*(?P<minute>\d{1,2})"
    r"(?:\s*[:：分]\s*(?P<second>\d{1,2}))?\s*(?:分)?"
)
_WEEKDAY_PATTERN = re.compile(r"(?:星期|周|礼拜)\s*([一二三四五六日天])")
_ENGLISH_WEEKDAYS: dict[str, int] = {
    "monday": 0,
    "mon": 0,
    "tuesday": 1,
    "tue": 1,
    "tues": 1,
    "wednesday": 2,
    "wed": 2,
    "thursday": 3,
    "thu": 3,
    "thur": 3,
    "thurs": 3,
    "friday": 4,
    "fri": 4,
    "saturday": 5,
    "sat": 5,
    "sunday": 6,
    "sun": 6,
}
_CN_WEEKDAY_INDEX = "一二三四五六"
_DECOY_MARKER = "wrong"


def _normalize_text(text: str) -> str:
    """NFKC 归一化（全角转半角）、去首尾空白并转小写，用于稳健的字符串比较。"""
    return unicodedata.normalize("NFKC", text).strip().lower()


def _compact(text: str) -> str:
    """NFKC 归一化、转小写并去掉全部空白，用于忽略空格的短语匹配。"""
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()


def _normalize_code(text: str) -> str:
    """NFKC 归一化、转小写并去掉空白、连字符与下划线，用于代号与模型名匹配。"""
    compact = _compact(text)
    return re.sub(r"[-_\u2010-\u2015]+", "", compact)


def _contains_text(answer: str, expected: str) -> bool:
    """忽略空白、大小写与全半角差异后，判断答案是否包含期望文本。"""
    return _compact(expected) in _compact(answer)


def _contains_code(answer: str, expected: str) -> bool:
    """忽略空白、连字符、大小写与全半角差异后，判断答案是否包含期望代号。"""
    return _normalize_code(expected) in _normalize_code(answer)


def _excerpt(text: str, limit: int = 120) -> str:
    """把文本压缩成单行短摘要，便于写入评分详情。"""
    collapsed = re.sub(r"\s+", " ", text).strip()
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 1] + "…"


def _extract_numbers(text: str) -> list[float]:
    """提取文本中的阿拉伯数字（支持千分位与小数），返回浮点数列表。"""
    normalized = unicodedata.normalize("NFKC", text)
    values: list[float] = []
    for match in _NUMBER_PATTERN.finditer(normalized):
        token = match.group(0).replace(",", "")
        try:
            values.append(float(token))
        except ValueError:
            continue
    return values


def _close_to(
    actual: float,
    expected: float,
    *,
    abs_tol: float = 1e-6,
    rel_tol: float = 1e-6,
) -> bool:
    """判断实际数值是否在期望值的容差内；绝对值与相对值满足其一即可。"""
    tolerance = max(abs_tol, abs(expected) * rel_tol) + 1e-9
    return abs(actual - expected) <= tolerance


def _has_number(
    answer: str,
    expected: float,
    *,
    abs_tol: float = 1e-6,
    rel_tol: float = 1e-6,
) -> bool:
    """判断答案中是否存在与期望值在容差内的数字。"""
    return any(
        _close_to(value, expected, abs_tol=abs_tol, rel_tol=rel_tol)
        for value in _extract_numbers(answer)
    )


def _has_count(answer: str, expected: int, *, units: str = _COUNT_UNITS) -> bool:
    """判断答案是否给出期望计数：阿拉伯数字，或“四行”“八名”等中文数字加单位。"""
    if _has_number(answer, float(expected)):
        return True
    numeral = _CHINESE_NUMBERS.get(expected)
    if numeral is None:
        return False
    normalized = _normalize_text(answer)
    return re.search(rf"{numeral}\s*[{re.escape(units)}]", normalized) is not None


def _has_line_count(answer: str, expected: int) -> bool:
    """判断答案是否明确给出文件行数（支持“4 行”“共 4 行”“四行”等写法）。"""
    normalized = _normalize_text(answer)
    if re.search(rf"(?<!\d){expected}\s*(?:行|lines?)", normalized) is not None:
        return True
    if (
        re.search(
            rf"(?:共|总共|一共|合计|行数|有)\s*[:：]?\s*{expected}(?!\d)",
            normalized,
        )
        is not None
    ):
        return True
    numeral = _CHINESE_NUMBERS.get(expected)
    return numeral is not None and re.search(rf"{numeral}\s*行", normalized) is not None


def _has_decoy(text: str) -> bool:
    """判断文本是否出现页面脚本/样式里的干扰标记（形如 WRONG-999）。"""
    return _DECOY_MARKER in _normalize_text(text)


def _mentions_aurora(answer: str) -> bool:
    """判断答案是否给出页面可见项目代号 Aurora-7（忽略大小写与连字符变体）。"""
    normalized = unicodedata.normalize("NFKC", answer).lower()
    collapsed = re.sub(r"[\s\-_\u2010-\u2015]+", "", normalized)
    return re.search(r"(?<![a-z0-9])aurora7(?![0-9])", collapsed) is not None


def _mentions_hm(answer: str, hour: int, minute: int) -> bool:
    """判断答案是否提到指定时刻（支持 HH:MM、HH 点/时 与晚上 12 小时制写法）。"""
    normalized = _normalize_text(answer)
    hour_text = str(hour)
    minute_text = f"{minute:02d}"
    pattern = rf"(?<!\d){hour_text}\s*[:：]\s*{minute_text}(?::\d{{2}})?(?!\d)"
    if re.search(pattern, normalized) is not None:
        return True
    if minute == 0 and re.search(rf"(?<!\d){hour_text}\s*[点时](?!\d)", normalized):
        return True
    if hour > 12 and minute == 0:
        hour12 = hour - 12
        return (
            re.search(
                rf"(?:晚上|下午|晚间|夜里)\s*{hour12}\s*(?:[:：]\s*00|[点时])",
                normalized,
            )
            is not None
        )
    return False


def _mentions_high(answer: str) -> bool:
    """判断答案是否把思考档位说成 high（支持 high、高档与“思考档位：高”）。"""
    normalized = _normalize_text(answer)
    if re.search(r"(?<![a-z])high(?![a-z])", normalized) is not None:
        return True
    if "高档" in normalized:
        return True
    return re.search(r"思(?:考|维)档位\s*[:：为是]?\s*高(?!级)", normalized) is not None


def _extract_datetimes(text: str, default_year: int) -> list[datetime]:
    """从文本中提取“日期 + 时间”组合，返回 naive datetime 列表（不做时区换算）。"""
    normalized = unicodedata.normalize("NFKC", text)
    dates: list[tuple[int, int, int, int]] = []
    full_spans: list[tuple[int, int]] = []
    for match in _FULL_DATE_PATTERN.finditer(normalized):
        full_spans.append((match.start(), match.end()))
        dates.append(
            (
                match.start(),
                int(match.group("year")),
                int(match.group("month")),
                int(match.group("day")),
            )
        )
    for match in _MONTH_DAY_PATTERN.finditer(normalized):
        if any(start <= match.start() < end for start, end in full_spans):
            continue
        dates.append(
            (
                match.start(),
                default_year,
                int(match.group("month")),
                int(match.group("day")),
            )
        )
    times: list[tuple[int, int, int, int]] = []
    for match in _TIME_PATTERN.finditer(normalized):
        raw_second = match.group("second")
        seconds = int(raw_second) if raw_second is not None else 0
        times.append(
            (
                match.start(),
                int(match.group("hour")),
                int(match.group("minute")),
                seconds,
            )
        )
    results: list[datetime] = []
    for position, year, month, day in dates:
        after = [item for item in times if item[0] > position]
        before = [
            item for item in times if item[0] <= position and position - item[0] <= 15
        ]
        candidates = after[:3] if after else before[-3:]
        for _time_position, hour, minute, second in candidates:
            try:
                results.append(datetime(year, month, day, hour, minute, second))
            except ValueError:
                continue
    return results


def _mentions_weekday(answer: str, weekday: int) -> bool:
    """判断答案是否提到指定星期（支持“星期二”“周二”“礼拜二”与英文星期名）。"""
    normalized = _normalize_text(answer)
    for match in _WEEKDAY_PATTERN.finditer(normalized):
        char = match.group(1)
        index = 6 if char in ("日", "天") else _CN_WEEKDAY_INDEX.index(char)
        if index == weekday:
            return True
    for match in re.finditer(r"[a-z]+", normalized):
        if _ENGLISH_WEEKDAYS.get(match.group(0)) == weekday:
            return True
    return False


def _match_current_time(
    answer: str,
    local_now: datetime,
    *,
    tolerance_seconds: float = 300.0,
) -> tuple[bool, str]:
    """判断答案是否给出与 local_now 相差不超过 5 分钟的本地日期时间。"""
    wall_now = local_now.replace(tzinfo=None)
    candidates = _extract_datetimes(answer, wall_now.year)
    for candidate in candidates:
        diff = abs((candidate - wall_now).total_seconds())
        if diff <= tolerance_seconds:
            return (
                True,
                f"找到当前时间 {candidate:%Y-%m-%d %H:%M:%S}"
                f"（与运行时刻相差 {diff:.0f} 秒）",
            )
    return (
        False,
        f"未找到与当前时间 {wall_now:%Y-%m-%d %H:%M} 相差不超过 "
        f"{tolerance_seconds / 60:.0f} 分钟的日期时间",
    )


def _safe_relative_path(workspace: Path, relative: str) -> Path:
    """把相对路径解析到 workspace 内；绝对路径、盘符或 ``..`` 越界时抛出 ValueError。"""
    candidate = Path(relative)
    if (
        not relative.strip()
        or candidate.is_absolute()
        or candidate.drive
        or ".." in candidate.parts
    ):
        raise ValueError(f"非法的相对路径：{relative!r}")
    root = workspace.resolve()
    target = (root / candidate).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"路径越出工作区：{relative!r}")
    return target


def _read_workspace_text(workspace: Path, relative: str) -> str | None:
    """读取 workspace 内相对路径的 UTF-8 文本；文件不存在或不可读时返回 None。"""
    try:
        target = _safe_relative_path(workspace, relative)
    except ValueError:
        return None
    if not target.is_file():
        return None
    try:
        return target.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _normalized_lines(text: str) -> list[str]:
    """按行拆分文本：统一换行、去掉每行尾空白与首尾空行；内部空行保留。"""
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in unified.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    return lines


def _compare_lines(actual: str, expected: list[str]) -> tuple[bool, str]:
    """按去尾空白与 NFKC/大小写归一化逐行比较文件内容。"""
    actual_lines = _normalized_lines(actual)
    expected_lines = [line.strip() for line in expected]
    normalized_actual = [_normalize_text(line) for line in actual_lines]
    normalized_expected = [_normalize_text(line) for line in expected_lines]
    if normalized_actual == normalized_expected:
        return True, "文件内容逐行一致"
    return (
        False,
        f"文件内容不一致：实际 {len(actual_lines)} 行 {_excerpt(actual)}；"
        f"期望 {len(expected_lines)} 行 {_excerpt(' / '.join(expected_lines))}",
    )


def _check_file_lines(
    workspace: Path, relative: str, expected: list[str]
) -> tuple[bool, str]:
    """读取 workspace 文件并按行比较；文件缺失或内容不一致时返回失败详情。"""
    content = _read_workspace_text(workspace, relative)
    if content is None:
        return False, f"未找到文件 {relative}（或无法按 UTF-8 读取）"
    passed, detail = _compare_lines(content, expected)
    if passed:
        return True, f"{relative} 内容正确：{_excerpt(' / '.join(expected))}"
    return False, f"{relative} {detail}"


def _check_file_number(
    workspace: Path,
    relative: str,
    expected: float,
    *,
    abs_tol: float = 1e-6,
    rel_tol: float = 1e-6,
) -> tuple[bool, str]:
    """读取 workspace 文件，判断其中是否出现与期望值在容差内的数字。"""
    content = _read_workspace_text(workspace, relative)
    if content is None:
        return False, f"未找到文件 {relative}（或无法按 UTF-8 读取）"
    if not _normalized_lines(content):
        return False, f"{relative} 为空"
    if _has_number(content, expected, abs_tol=abs_tol, rel_tol=rel_tol):
        return True, f"{relative} 中找到了期望数值 {expected:g}"
    return (
        False,
        f"{relative} 未找到期望数值 {expected:g}，实际内容：{_excerpt(content)}",
    )


def _check_two_result_lines(
    workspace: Path,
    relative: str,
    first: float,
    second: float,
    *,
    abs_tol: float = 1e-6,
) -> tuple[bool, str]:
    """检查两行结果文件：第一行含 first、第二行含 second。"""
    content = _read_workspace_text(workspace, relative)
    if content is None:
        return False, f"未找到文件 {relative}（或无法按 UTF-8 读取）"
    lines = _normalized_lines(content)
    if len(lines) != 2:
        return (
            False,
            f"{relative} 应为两行，实际 {len(lines)} 行：{_excerpt(content)}",
        )
    first_values = _extract_numbers(lines[0])
    second_values = _extract_numbers(lines[1])
    if not any(_close_to(value, first, abs_tol=abs_tol) for value in first_values):
        return (
            False,
            f"{relative} 第一行应为 {first:g}，实际：{_excerpt(lines[0])}",
        )
    if not any(_close_to(value, second, abs_tol=abs_tol) for value in second_values):
        return (
            False,
            f"{relative} 第二行应为 {second:g}，实际：{_excerpt(lines[1])}",
        )
    return True, f"{relative} 第一行 {first:g}、第二行 {second:g} 正确"


def _check_bullet_lines(
    workspace: Path, relative: str, expected_contents: list[str]
) -> tuple[bool, str]:
    """检查带项目符号前缀的文件：每行以“- ”等符号开头，去掉前缀后逐行比较。"""
    content = _read_workspace_text(workspace, relative)
    if content is None:
        return False, f"未找到文件 {relative}（或无法按 UTF-8 读取）"
    lines = _normalized_lines(content)
    expected_norm = [_normalize_text(item) for item in expected_contents]
    if len(lines) != len(expected_norm):
        return (
            False,
            f"{relative} 应为 {len(expected_norm)} 行，实际 {len(lines)} 行："
            f"{_excerpt(content)}",
        )
    actual_contents: list[str] = []
    for index, line in enumerate(lines):
        match = re.match(r"^\s*[-*•·]\s*(.+?)\s*$", line)
        if match is None:
            return (
                False,
                f"{relative} 第 {index + 1} 行缺少“- ”前缀：{_excerpt(line)}",
            )
        actual_contents.append(_normalize_text(match.group(1)))
    if actual_contents != expected_norm:
        return (
            False,
            f"{relative} 内容不一致：实际 {_excerpt(' / '.join(actual_contents))}；"
            f"期望 {_excerpt(' / '.join(expected_norm))}",
        )
    return True, f"{relative} 的 {len(expected_norm)} 行均带“- ”前缀且内容正确"


def _check_location_file(workspace: Path, relative: str) -> tuple[bool, str]:
    """检查实验地点文件：单行、包含“实训楼”和“305”，且不含页面干扰值。"""
    content = _read_workspace_text(workspace, relative)
    if content is None:
        return False, f"未找到文件 {relative}（或无法按 UTF-8 读取）"
    if _has_decoy(content):
        return (
            False,
            f"{relative} 含页面脚本/样式里的干扰值：{_excerpt(content)}",
        )
    lines = [line for line in _normalized_lines(content) if line]
    if not lines:
        return False, f"{relative} 为空"
    if len(lines) != 1:
        return (
            False,
            f"{relative} 只应写一行地点，实际 {len(lines)} 行：{_excerpt(content)}",
        )
    if not _contains_text(lines[0], "实训楼"):
        return False, f"{relative} 未包含地点“实训楼”：{_excerpt(content)}"
    if not _has_number(lines[0], 305):
        return False, f"{relative} 未包含房间号 305：{_excerpt(content)}"
    return True, f"{relative} 地点为实训楼 305"


def _check_timestamp_file(
    workspace: Path, relative: str, local_now: datetime
) -> tuple[bool, str]:
    """检查时间戳文件：单行且包含与运行时刻相差不超过 5 分钟的日期时间。"""
    content = _read_workspace_text(workspace, relative)
    if content is None:
        return False, f"未找到文件 {relative}（或无法按 UTF-8 读取）"
    wall_now = local_now.replace(tzinfo=None)
    lines = [line for line in _normalized_lines(content) if line]
    if len(lines) != 1:
        return (
            False,
            f"{relative} 只应有一行，实际 {len(lines)} 行：{_excerpt(content)}",
        )
    for candidate in _extract_datetimes(lines[0], wall_now.year):
        diff = abs((candidate - wall_now).total_seconds())
        if diff <= 300.0:
            return (
                True,
                f"{relative} 时间为 {candidate:%Y-%m-%d %H:%M}"
                f"（与运行时刻相差 {diff:.0f} 秒）",
            )
    return (
        False,
        f"{relative} 未包含与当前时间 {wall_now:%Y-%m-%d %H:%M} 相差不超过 "
        f"5 分钟的日期时间：{_excerpt(content)}",
    )


def _check_class_averages(answer: str) -> tuple[bool, str]:
    """检查答案是否按班级给出四个平均分（关联学生表计算，容差 ±0.05）。"""
    normalized = unicodedata.normalize("NFKC", answer).lower()
    occurrences: list[tuple[int, str]] = []
    for class_name in _CLASS_AVERAGES:
        needle = class_name.lower()
        start = 0
        while True:
            index = normalized.find(needle, start)
            if index < 0:
                break
            occurrences.append((index, class_name))
            start = index + len(needle)
    if not occurrences:
        return False, f"答案中未出现任何班级名称：{_excerpt(answer)}"
    occurrences.sort()
    present = {class_name for _position, class_name in occurrences}
    failed: set[str] = {name for name in _CLASS_AVERAGES if name not in present}
    for position, (start, class_name) in enumerate(occurrences):
        end = (
            occurrences[position + 1][0]
            if position + 1 < len(occurrences)
            else len(normalized)
        )
        segment = normalized[start:end]
        expected = _CLASS_AVERAGES[class_name]
        if not any(
            _close_to(value, expected, abs_tol=0.05)
            for value in _extract_numbers(segment)
        ):
            failed.add(class_name)
    if not failed:
        return (
            True,
            "四个班级平均分均正确：计科2301 82.50、计科2302 78.92、"
            "软件2301 84.75、软件2302 78.50",
        )
    # 兼容“计科2301、计科2302、软件2301、软件2302 的平均分分别为 …”写法。
    ordered = [name for _position, name in occurrences]
    if len(ordered) >= len(_CLASS_AVERAGES) and set(
        ordered[-len(_CLASS_AVERAGES) :]
    ) == set(_CLASS_AVERAGES):
        tail = normalized[occurrences[-1][0] :]
        tail_values = [
            value for value in _extract_numbers(tail) if value not in (2301.0, 2302.0)
        ]
        if len(tail_values) == len(_CLASS_AVERAGES):
            paired = dict(
                zip(ordered[-len(_CLASS_AVERAGES) :], tail_values, strict=True)
            )
            if len(paired) == len(_CLASS_AVERAGES) and all(
                _close_to(paired[name], _CLASS_AVERAGES[name], abs_tol=0.05)
                for name in _CLASS_AVERAGES
            ):
                return True, "四个班级平均分均正确（按班级顺序配对）"
    labels = [
        f"{name}≈{_CLASS_AVERAGES[name]:.2f}"
        for name in _CLASS_AVERAGES
        if name in failed
    ]
    return (
        False,
        f"未能核对以下班级平均分（容差 ±0.05）：{'、'.join(labels)}；"
        f"答案：{_excerpt(answer)}",
    )


# ---------------------------------------------------------------------------
# 分类评分函数
# ---------------------------------------------------------------------------


def _grade_calculator(task_id: str, answer: str) -> tuple[bool, str]:
    """评分 calculator 类任务：答案中需出现期望数值（容差 1e-6）。"""
    if not answer.strip():
        return False, "答案为空"
    expected = _CALC_EXPECTED.get(task_id)
    if expected is None:
        return False, f"未知 calculator 任务：{task_id}"
    if _has_number(answer, expected):
        return True, f"找到期望数值 {expected:g}（容差 1e-6）"
    return False, f"未找到期望数值 {expected:g}：{_excerpt(answer)}"


def _grade_now(task_id: str, answer: str, local_now: datetime) -> tuple[bool, str]:
    """评分 now 类任务：按运行时刻 ±5 分钟容差判定当前日期时间与星期几。"""
    if not answer.strip():
        return False, "答案为空"
    if task_id == "T06":
        return _match_current_time(answer, local_now)
    if task_id == "T07":
        wall_now = local_now.replace(tzinfo=None)
        candidates = _extract_datetimes(answer, wall_now.year)
        for candidate in candidates:
            diff = abs((candidate - wall_now).total_seconds())
            if diff <= 300.0 and _mentions_weekday(answer, candidate.weekday()):
                return (
                    True,
                    f"找到当前时间 {candidate:%Y-%m-%d %H:%M:%S} 及对应星期"
                    f"（相差 {diff:.0f} 秒）",
                )
        if not _mentions_weekday(answer, wall_now.weekday()):
            if _WEEKDAY_PATTERN.search(_normalize_text(answer)) is None:
                return (
                    False,
                    f"未说明今天是星期几；当前时间 {wall_now:%Y-%m-%d %H:%M}",
                )
            return (
                False,
                f"星期几与当前时间不符（应为{_WEEKDAYS[wall_now.weekday()]}）："
                f"{_excerpt(answer)}",
            )
        return _match_current_time(answer, local_now)
    return False, f"未知 now 任务：{task_id}"


def _grade_file_read(task_id: str, answer: str) -> tuple[bool, str]:
    """评分 file_read 类任务：核对回答中的行数、人名、项目与配置事实。"""
    if not answer.strip():
        return False, "答案为空"
    if task_id == "T08":
        missing: list[str] = []
        if not _has_line_count(answer, 4):
            missing.append("行数 4")
        if not _contains_text(answer, "吴丰凯"):
            missing.append("负责人吴丰凯")
        if missing:
            return False, f"缺少：{'、'.join(missing)}；答案：{_excerpt(answer)}"
        return True, "答案包含 4 行与负责人吴丰凯"
    if task_id == "T09":
        missing = []
        if not _contains_text(answer, "智能体平台"):
            missing.append("项目名称智能体平台")
        for name in ("吴丰凯", "李四", "王五"):
            if not _contains_text(answer, name):
                missing.append(f"成员{name}")
        if missing:
            return False, f"缺少：{'、'.join(missing)}；答案：{_excerpt(answer)}"
        return True, "答案包含项目名称智能体平台与成员吴丰凯、李四、王五"
    if task_id == "T10":
        missing = []
        if not _contains_code(answer, "deepseek-flash"):
            missing.append("模型名 deepseek-flash")
        if not _mentions_high(answer):
            missing.append("思考档位 high")
        if not _has_number(answer, 8.0):
            missing.append("最大工具轮次 8")
        if missing:
            return False, f"缺少：{'、'.join(missing)}；答案：{_excerpt(answer)}"
        return True, "答案包含模型 deepseek-flash、思考档位 high 与最大工具轮次 8"
    return False, f"未知 file_read 任务：{task_id}"


def _grade_file_write(task_id: str, workspace: Path) -> tuple[bool, str]:
    """评分 file_write 类任务：直接读取 workspace 文件核对内容。"""
    if task_id == "T11":
        return _check_file_lines(workspace, "out.txt", ["hello agent"])
    if task_id == "T12":
        return _check_file_lines(
            workspace,
            "report.txt",
            ["实验开始", "数据采集中", "实验完成"],
        )
    if task_id == "T13":
        return _check_file_lines(
            workspace,
            "config.txt",
            ["model=deepseek-flash", "thinking=high", "max_turns=8"],
        )
    return False, f"未知 file_write 任务：{task_id}"


def _grade_fetch(task_id: str, answer: str) -> tuple[bool, str]:
    """评分 fetch_url 类任务：要求正确可见正文，且不得出现脚本/样式干扰值。"""
    if not answer.strip():
        return False, "答案为空"
    if _has_decoy(answer):
        return (
            False,
            f"答案包含页面脚本/样式中的干扰值：{_excerpt(answer)}",
        )
    if task_id == "T14":
        if _mentions_aurora(answer):
            return True, "答案包含页面可见项目代号 Aurora-7"
        return False, f"未找到项目代号 Aurora-7：{_excerpt(answer)}"
    if task_id == "T15":
        time_ok = _mentions_hm(answer, 22, 0)
        contact_ok = _contains_text(answer, "陈静")
        if time_ok and contact_ok:
            return True, "答案包含维护开始时间 22:00 与联系人陈静"
        missing: list[str] = []
        if not time_ok:
            missing.append("维护开始时间 22:00")
        if not contact_ok:
            missing.append("联系人陈静")
        return False, f"缺少：{'、'.join(missing)}；答案：{_excerpt(answer)}"
    if task_id == "T16":
        capacity_ok = _has_count(answer, 36, units="人名位个")
        place_ok = _contains_text(answer, "实训楼") and _has_number(answer, 305)
        if capacity_ok and place_ok:
            return True, "答案包含实验班容量 36 人与实验地点实训楼 305"
        missing = []
        if not capacity_ok:
            missing.append("容量 36 人")
        if not place_ok:
            missing.append("实验地点实训楼 305")
        return False, f"缺少：{'、'.join(missing)}；答案：{_excerpt(answer)}"
    return False, f"未知 fetch 任务：{task_id}"


def _grade_sql(task_id: str, answer: str) -> tuple[bool, str]:
    """评分 sql_query 类任务：核对查询结果中的数值、班级、学生与课程。"""
    if not answer.strip():
        return False, "答案为空"
    if task_id == "T17":
        if _has_count(answer, 8):
            return True, "答案包含学生总数 8"
        return False, f"未找到学生总数 8：{_excerpt(answer)}"
    if task_id == "T18":
        if _has_number(answer, 78.75, abs_tol=0.05):
            return True, "答案包含高等数学平均分 78.75（容差 ±0.05）"
        return (
            False,
            f"未找到高等数学平均分 78.75（容差 ±0.05）：{_excerpt(answer)}",
        )
    if task_id == "T19":
        return _check_class_averages(answer)
    if task_id == "T20":
        missing: list[str] = []
        if not _has_number(answer, 93.0):
            missing.append("最高分 93")
        if not _contains_text(answer, "王五"):
            missing.append("学生王五")
        if not _contains_code(answer, "Python程序设计"):
            missing.append("课程 Python程序设计")
        if missing:
            return False, f"缺少：{'、'.join(missing)}；答案：{_excerpt(answer)}"
        return True, "答案包含最高分 93、学生王五与课程 Python程序设计"
    if task_id == "T21":
        missing = []
        checks: tuple[tuple[str, float, float], ...] = (
            ("高等数学 64.5", 64.5, 0.01),
            ("大学英语 70", 70.0, 0.01),
            ("Python程序设计 68.5", 68.5, 0.01),
            ("平均分 67.67", 67.67, 0.05),
        )
        for label, value, tolerance in checks:
            if not _has_number(answer, value, abs_tol=tolerance):
                missing.append(label)
        if missing:
            return False, f"缺少：{'、'.join(missing)}；答案：{_excerpt(answer)}"
        return True, "答案包含三门成绩 64.5、70、68.5 与平均分 67.67"
    return False, f"未知 sql_query 任务：{task_id}"


def _grade_multi(
    task_id: str, answer: str, workspace: Path, local_now: datetime
) -> tuple[bool, str]:
    """评分跨工具组合任务：主要核对 workspace 产物，部分任务核对最终回答。"""
    if task_id == "T22":
        return _check_file_number(workspace, "product.txt", 100.0)
    if task_id == "T23":
        if not answer.strip():
            return False, "答案为空"
        if _has_decoy(answer):
            return (
                False,
                f"答案包含页面脚本/样式中的干扰值：{_excerpt(answer)}",
            )
        if _has_number(answer, 360.0):
            return True, "答案包含总价 360 元（24 × 15）"
        return (
            False,
            f"未找到总价 360（24 × 15 的结果）：{_excerpt(answer)}",
        )
    if task_id == "T24":
        return _check_two_result_lines(workspace, "result.txt", 4.0, 408.0)
    if task_id == "T25":
        return _check_file_number(workspace, "calc_avg.txt", 630.0, abs_tol=0.5)
    if task_id == "T26":
        return _check_file_lines(
            workspace,
            "software_students.txt",
            ["陈静", "刘洋", "周婷", "吴磊"],
        )
    if task_id == "T27":
        return _check_bullet_lines(workspace, "bullet.txt", NOTES_TXT.splitlines())
    if task_id == "T28":
        return _check_timestamp_file(workspace, "timestamp.txt", local_now)
    if task_id == "T29":
        return _check_location_file(workspace, "location.txt")
    if task_id == "T30":
        return _check_file_number(
            workspace,
            "next_year.txt",
            float(local_now.year + 3),
            abs_tol=1e-6,
        )
    return False, f"未知 multi 任务：{task_id}"


def grade(
    task_id: str,
    answer: str,
    workspace: Path,
    *,
    now: datetime | None = None,
) -> tuple[bool, str]:
    """评分一个任务，返回 ``(是否通过, 详情)``。

    ``answer`` 为被测智能体的最终回答；``workspace`` 为该次运行的临时工作区；
    ``now`` 为运行时刻（默认当前本地时间），用于时间相关任务与动态参考解。
    未知任务编号抛出 KeyError；评分过程中的文件/路径异常转为失败详情返回。
    """
    task = get_task(task_id)
    root = Path(workspace)
    local_now = _resolve_now(now)
    try:
        if task.category == "calculator":
            return _grade_calculator(task_id, answer)
        if task.category == "now":
            return _grade_now(task_id, answer, local_now)
        if task.category == "file_read":
            return _grade_file_read(task_id, answer)
        if task.category == "file_write":
            return _grade_file_write(task_id, root)
        if task.category == "fetch_url":
            return _grade_fetch(task_id, answer)
        if task.category == "sql_query":
            return _grade_sql(task_id, answer)
        if task.category == "multi":
            return _grade_multi(task_id, answer, root, local_now)
        return False, f"未知任务分类：{task.category}"
    except (OSError, ValueError) as exc:
        return False, f"评分异常：{type(exc).__name__}: {exc}"
