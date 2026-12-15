# agent-platform

基于大语言模型与工具调用机制的通用智能体平台（2027 届毕业设计项目）。

## 当前状态

- **P1 已完成（2026-12-15）**：工程底座（uv、Python 3.13.18、Ruff、mypy strict、pytest、pre-commit、GitHub Actions CI）、配置与事件、模型流式适配（思考档位与 `reasoning_content` 回传）、工具注册表与执行器（`now`、`calculator`）、`MemoryStore`、`Agent` 单循环、单次任务 CLI。
- P1 假模型测试 230 项通过；`ruff check`、`ruff format --check`、`mypy`、`pytest`、`pre-commit` 门禁全过；真实 API 冒烟（默认 high 与 `--thinking low` 各一次）通过。
- 下一步 **P2a**（SQLite、7 个工具、三档权限、`--list`/`--session`/`--show`）；等待用户确认后再开始，尚未实现。
- P1 验收记录：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P1-验收记录.md`
- P1 独立评审报告：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P1-评审报告.md`（PASS WITH ISSUES：0 blocker / 0 major / 3 minor，已处理）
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
- 主要字段：`MODEL`、`BASE_URL`、`API_KEY`、`THINKING`。
- 模型：DeepSeek `deepseek-flash`；思考档位 `low` / `high` / `max`，默认 `high`；保留思考模式并回传 `reasoning_content`。
- 开发与实验费用硬上限：¥20。

## 开发

- P1 已完成，后续阶段步骤见详细规格第 10 节；当前停在 P2a 阶段门前，启动提示见 `开发启动.md`。
- 必须使用智能体团队协作，文件分工与流程见详细规格第 17 节。
- 常用命令：

```powershell
cd E:\Project\agent-platform
uv sync
uv run python -m agent "用 calculator 计算 123*456，然后告诉我结果"
uv run python -m agent "用 calculator 计算 123*456，然后告诉我结果" --thinking low
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
uv run pre-commit run --all-files
```

说明：P1 的 `python -m agent` 只支持单次任务；交互式 TUI 与其余命令在 P2 阶段加入。真实 API 调用请继续遵守 ¥20 预算，不在单元测试中使用。

## 论文

论文第四、五章暂不作为开发依据；开发和测试稳定后再同步回填论文。
