# agent-platform

基于大语言模型与工具调用机制的通用智能体平台（2027 届毕业设计项目）。

## 当前状态

- **P1 已完成（2026-12-15）**：工程底座（uv、Python 3.13.18、Ruff、mypy strict、pytest、pre-commit、GitHub Actions CI）、配置与事件、模型流式适配（思考档位与 `reasoning_content` 回传）、工具注册表与执行器（`now`、`calculator`）、`MemoryStore`、`Agent` 单循环、单次任务 CLI。
- **P2a 已完成（2026-12-15）**：`SQLiteStore` 四表与 `--list`/`--session`/`--show`、其余五个工具（`file_read`/`file_write`/`fetch_url`/`sql_query`/`shell`）与 `sandbox.py`、三档权限（`read-only`/`workspace`/`full`，`full` 启动时明确提示）与写前确认、`--yes`、8000 字符结果截断、`data/demo.db`（8 名学生/22 条成绩固定数据）、配置落盘（`setting`，不含 API Key）；`fetch_url` 不自动跟随重定向。
- **P2b 已完成（2026-12-15，commit `0d7804d`）**：`src/agent/tui.py` rich TUI（字符画、状态栏含本轮/累计 token、Live 8 次/秒流式与 Markdown 定稿、工具调用块、确认提示、`/tools`/`/thinking`/`/clear`/`/exit`、`--session` 交互恢复、Ctrl+C 处理）；`Agent.set_thinking`/`Agent.thinking`；无任务文本与 `--session <id>` 无任务文本进入 TUI。
- **P3 已完成（2026-12-15，commit `14f2eaa`）**：`max_turns`（0/1/8 语义）、空响应重试、重复调用（第 3 次拒绝/第 4 次 `loop_detected`）、无进展、120 秒总时长、`Agent.cancel()` 与收尾配对、历史窗口 24000 字符裁剪、`/compact`（`Agent.compact`/`ModelAdapter.complete`/`replace_messages`）、`MAX_TURNS` 配置、setting 七项；未提供工具不执行；`length` 截断的工具调用一律拦截；底层 SDK 流显式关闭。
- 测试 **690 项通过**；`ruff check`、`ruff format --check`、`mypy`、`pytest`、`pre-commit` 门禁全过。真实 API 累计 5 次运行/11 请求（P1 冒烟、P2b TUI calculator、P3 多工具任务），费用上界 ≤ ¥0.04；P4（F01–F20、性能、A/B/C 实验）尚未运行。
- 下一步 **P4**：先跑 5 个任务 × 3 组预实验，记录平均 token 与估算费用，汇报后再决定 90 次全量；补第六章表6/表7实测、摘要、附录 A 与 Word 排版。
- P1 验收记录：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P1-验收记录.md`
- P1 独立评审报告：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P1-评审报告.md`（PASS WITH ISSUES：0 blocker / 0 major / 3 minor，已处理）
- P2a 验收记录：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P2a-验收记录.md`
- P2a 独立评审报告：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P2a-评审报告.md`（PASS WITH ISSUES：0 blocker / 2 major / 3 minor，已处理）
- P2b 验收记录：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P2b-验收记录.md`；评审报告：`P2b-评审报告.md`（PASS WITH ISSUES：0 blocker / 0 major / 9 minor，已记录）
- P3 验收记录：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P3-验收记录.md`；评审报告：`P3-评审报告.md`（PASS WITH ISSUES：0 blocker / 0 major / 7 minor；M1/M5 已修复，其余记录边界）
- 会话交接（新会话必读）：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\会话交接.md`
- 设计文档（唯一工作稿）：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\设计文档.md`
- 详细规格：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\设计文档-详细规格.md`
- 启动交接：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\开发启动.md`
- 工程规范：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\开发规范.md`

## 环境

- Windows 11
- Python 3.13.18（由 uv 管理）
- uv 0.13.15
- 运行时依赖：`openai`、`rich`
- 开发工具：Ruff、mypy（strict）、pytest、pytest-asyncio、pre-commit、GitHub Actions CI

## 配置与安全

- 配置写在项目根 `.env`，该文件已加入 `.gitignore`，禁止提交、打印或写入日志。
- 主要字段：`MODEL`、`BASE_URL`、`API_KEY`、`THINKING`、`MODE`；可选 `WORKSPACE`、`SHELL_TIMEOUT`、`MAX_TURNS`（默认 8，0 表示不给工具）。
- 模型：DeepSeek `deepseek-flash`；思考档位 `low` / `high` / `max`，默认 `high`；保留思考模式并回传 `reasoning_content`。
- **API Key 约定**：当前 `.env` 中的 Key 保留供本次全部开发使用，等所有开发/实验结束后再由用户删除并吊销；开发期间不打印、不提交、不写入文档/日志/数据库。
- 开发与实验费用硬上限：¥20。真实调用累计 5 次运行/11 请求（P1 冒烟、P2b TUI calculator、P3 多工具任务），上界约 ¥0.04；P2a 无真实调用。
- 权限边界：`full` 取消工作区路径与 Shell 白名单限制，启动时会向 stderr 打印警告；`workspace` 模式的 Shell 不是完整沙箱（白名单只查首 token，不解析参数路径，可能经参数读到项目根 `.env`），不要在 `--yes` 下运行不可信任务；需要严格隔离请用 `read-only`。

## 开发

- P1、P2a、P2b、P3 已完成，下一步为 P4 测试与实验（见详细规格第 10 节与 `会话交接.md`）。
- 必须使用智能体团队协作，文件分工与流程见详细规格第 17 节。
- 常用命令：

```powershell
cd E:\Project\agent-platform
uv sync
uv run python -m agent "用 calculator 计算 123*456，然后告诉我结果"
uv run python -m agent "用 calculator 计算 123*456，然后告诉我结果" --thinking low
uv run python -m agent "读取 workspace 下的 notes.txt 并总结" --mode workspace --yes
uv run python -m agent "继续分析上一步的结果" --session <会话编号>
uv run python -m agent                      # 进入交互式 TUI
uv run python -m agent --session <会话编号>  # 恢复会话进入 TUI
uv run python -m agent --list
uv run python -m agent --show <会话编号>
uv run python -m agent --mode read-only "列出当前目录文件"
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
uv run pre-commit run --all-files
```

说明：无任务文本或 `--session <id>` 无任务文本时进入交互式 TUI；TUI 支持 `/tools`、`/thinking [low|high|max]`、`/compact`、`/clear`、`/exit`（`/quit`）。`--session <id> "任务"` 仍为单次续跑；`--list`/`--show` 不需要 API Key，也不创建数据库。非 UTF-8 重定向输出时请设 `PYTHONUTF8=1`（`⏺`/`✗`/`›` 等符号）。真实 API 调用请继续遵守 ¥20 预算，不在单元测试中使用。

## 论文

P1、P2a、P2b、P3 相关论文内容已同步（2026-12-15，见 `会话交接.md` 与详细规格 12.2）；第六章表6/表7仍待 P4 实测，不编造。
