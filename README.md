# TTG Agent

TTG Agent —— 基于大语言模型与工具调用机制的通用智能体平台（2027 届毕业设计项目）。

## 当前状态

- **P1 已完成（2026-12-15）**：工程底座（uv、Python 3.13.18、Ruff、mypy strict、pytest、pre-commit、GitHub Actions CI）、配置与事件、模型流式适配（思考档位与 `reasoning_content` 回传）、工具注册表与执行器（`now`、`calculator`）、`MemoryStore`、`Agent` 单循环、单次任务 CLI。
- **P2a 已完成（2026-12-15）**：`SQLiteStore` 四表与 `--list`/`--session`/`--show`、其余五个工具（`file_read`/`file_write`/`fetch_url`/`sql_query`/`shell`）与 `sandbox.py`、三档权限（`read-only`/`workspace`/`full`，`full` 启动时明确提示）与写前确认、`--yes`、8000 字符结果截断、`data/demo.db`（8 名学生/22 条成绩固定数据）、配置落盘（`setting`，不含 API Key）；`fetch_url` 不自动跟随重定向。
- **P2b 已完成（2026-12-15，commit `0d7804d`）**：`src/agent/tui.py` rich TUI（字符画、状态栏含本轮/累计 token、Live 8 次/秒流式与 Markdown 定稿、工具调用块、确认提示、`/tools`/`/thinking`/`/clear`/`/exit`、`--session` 交互恢复、Ctrl+C 处理）；`Agent.set_thinking`/`Agent.thinking`；无任务文本与 `--session <id>` 无任务文本进入 TUI。
- **P3 已完成（2026-12-15，commit `14f2eaa`）**：`max_turns`（0/1/8 语义）、空响应重试、重复调用（第 3 次拒绝/第 4 次 `loop_detected`）、无进展、120 秒总时长、`Agent.cancel()` 与收尾配对、历史窗口 24000 字符裁剪、`/compact`（`Agent.compact`/`ModelAdapter.complete`/`replace_messages`）、`MAX_TURNS` 配置、setting 七项；未提供工具不执行；`length` 截断的工具调用一律拦截；底层 SDK 流显式关闭。
- **P4 预实验已完成（2026-12-15）**：新增 30 个固定任务与独立评分器（`tests/experiment_tasks.py`）、运行器（`experiments/run_experiments.py`，支持 `--list`/`--dry-run`/`--pre`/`--tasks`/`--groups`/`--budget-cny`/`--out`）；5 任务×3 组真实预实验 15 次：A 1/5、B 4/5、C 5/5，平均 total token 1926.4，费用估算 **¥0.0355**，结果见 `experiments/results/pre_20261215_201704.json`。F01–F20、性能测试、90 次全量**未运行**（用户明确要求不跑满 90 次，费用敏感）。
- **TUI 全屏客户端化修订已完成（2026-12-15，commit `270609e`）**：真实终端自动进入全屏模式（`Live(screen=True)`）：顶部标题、中间可滚动对话区、底部固定圆角输入框、输入框下两行状态栏（就绪/思考中/生成回答/调用工具/等待确认/压缩上下文 + 权限/思考/模型 + 轮次/本轮与累计 token）；支持输入编辑、提交历史、PageUp/PageDown 滚动、单键确认 y/n、Ctrl+C 取消/退出、`/tools` `/thinking` `/compact` `/clear` `/exit`；新增 `src/agent/keys.py`（Windows `msvcrt` / POSIX termios 原始按键）。非 TTY/重定向/注入 `read_line` 自动回退原行模式；full 权限警告在全屏欢迎页也显示。
- **单页 Web 界面已完成（2026-12-15）**：`src/agent/web.py` 用标准库 `ThreadingHTTPServer` 提供静态页、会话接口、`/api/chat` SSE 与写前确认；`web/` 下为不引框架的 HTML/CSS/JS，含会话列表、流式思考、工具卡片、确认弹窗与斜杠命令。**2026-12-16 视觉定稿 AALTO 主题**：电紫 `#593EFF` × 粉 `#FFCDD8` 双色、Anton/Space Mono/Inter 三声部、反转归属、直角纪律（规格见 workspace `毕业设计/AI交接资料/Web-AALTO-设计规格.md`）。`uv run python -m agent --web` 启动，默认 `127.0.0.1:8765`；不暴露 API Key，`--yes` 可跳过确认。
- **智能体更名 TTG Agent + TUI AALTO 主题定稿（2026-12-16）**：用户可见品牌统一 TTG Agent（Web 词标/T logo/T 水印/kicker/favicon、TUI 字符画/标题/版本行、CLI 描述、系统提示身份、`fetch_url` UA、`server_version`）；内部标识（模块 `agent`、发行名 `agent-platform`、localStorage 键、实验 fixture）按约定保留。TUI 按 AALTO DNA「翻译而非硬套」：全屏铺电紫底、反转=归属（标题/用户/确认/工具盖章/表头）、直角框、错误虚线框、代码单色 ink 落深紫、状态去绿红黄；行模式不硬铺底。交互逻辑逐字保留、测试只增不减（规格见 workspace `毕业设计/AI交接资料/TUI-AALTO-设计规格.md`，独立评审 PASS）。
- **两个交互修复（2026-12-16，commit `6c3acec`）**：Web 新增删除会话（`DELETE /api/sessions/<id>` + 会话项 × 按钮，一键直删无确认）；TUI 全屏支持鼠标滚轮/触摸板翻页（Windows `ReadConsoleInputW`、清 QuickEdit，保留 PgUp/PgDn 与 Ctrl+C 语义）；独立评审 major/minor 已整改。
- **多厂商模型配置与切换已完成（2026-12-19）**：`agent.config.PROVIDERS` 注册表（通义千问 / Kimi / MiniMax / 智谱 GLM），Key 按环境变量 → Windows 注册表（HKLM → HKCU）自动发现，`.env` 可用 `MODEL_<厂商>`/`BASE_URL_<厂商>`/`API_KEY_<厂商>` 覆盖；`Config.models` 以主模型 `default` 为第一项。CLI `--model <名称>`、Web `GET /api/models` + 顶栏模型弹窗（localStorage 记住选择，`/api/chat` 携带 `model`）。模型适配层只对声明支持的模型发送顶层 `reasoning_effort`（备用厂商不发送），`reasoning_content` 仍按可空处理。新增 `experiments/model_matrix.py`（备用厂商 5 任务矩阵，自动探测模型名）与 `experiments/latency_probe.py`（主模型首字延迟 10 提示 × 3 次）。
- 测试 **1100 项通过**（含多厂商配置/CLI/Web/适配层/实验脚本 66 项）；`ruff check`、`ruff format --check`、`mypy`、`pytest`、`pre-commit` 门禁全过。真实 API 累计 20 次运行/39 请求（P1 冒烟、P2b TUI calculator、P3 多工具任务、P4 预实验 15 次/28 请求），估算累计费用约 ¥0.06–0.07（上界 ≤ ¥0.08）；多厂商矩阵与首字延迟的实测记录见「多厂商配置与切换」一节与 `experiments/results/`。
- 下一步：补齐附录核心代码、Word 排版；真实 API 测试（F01–F20/性能/90 次全量）未经用户同意不运行。
- P1 验收记录：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P1-验收记录.md`
- P1 独立评审报告：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P1-评审报告.md`（PASS WITH ISSUES：0 blocker / 0 major / 3 minor，已处理）
- P2a 验收记录：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P2a-验收记录.md`
- P2a 独立评审报告：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P2a-评审报告.md`（PASS WITH ISSUES：0 blocker / 2 major / 3 minor，已处理）
- P2b 验收记录：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P2b-验收记录.md`；评审报告：`P2b-评审报告.md`（PASS WITH ISSUES：0 blocker / 0 major / 9 minor，已记录）
- P3 验收记录：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P3-验收记录.md`；评审报告：`P3-评审报告.md`（PASS WITH ISSUES：0 blocker / 0 major / 7 minor；M1/M5 已修复，其余记录边界）
- P4 预实验记录：`C:\Users\15659\Documents\deepseek-harness\default-workspace\毕业设计\P4-预实验记录.md`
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
- 备用厂商（通义千问 / Kimi / MiniMax / 智谱 GLM）的 Key 来自环境变量 `DASHSCOPE_API_KEY` / `MOONSHOT_API_KEY` / `MINIMAX_API_KEY` / `ZHIPUAI_API_KEY`；当前进程没有继承时回退读取 Windows 注册表（HKLM → HKCU）。只判断是否非空，绝不打印值；没有 Key 的厂商不出现、不报错。详见下方「多厂商配置与切换」。
- **API Key 约定**：当前 `.env` 中的 Key 保留供本次全部开发使用，等所有开发/实验结束后再由用户删除并吊销；开发期间不打印、不提交、不写入文档/日志/数据库。
- 开发与实验费用硬上限：¥20。真实调用累计 20 次运行/39 请求（含 P4 预实验 15 次/28 请求），估算约 ¥0.06–0.07（上界 ≤ ¥0.08）；预实验单次估算 ¥0.0355；未跑 90 次全量。实验运行器默认预实验预算 0.5 元，可显式 `--budget-cny` 限制；不要无故运行全量。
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
uv run python -m agent "用 calculator 计算 123*456" --model qwen    # 切换到备用厂商（名称见下）
uv run python -m agent "继续分析上一步的结果" --session <会话编号>
uv run python -m agent                      # 进入交互式 TUI
uv run python -m agent --web                # 启动单页 Web 界面（默认 127.0.0.1:8765）
uv run python -m agent --web --port 9000 --no-open
uv run python -m agent --session <会话编号>  # 恢复会话进入 TUI
uv run python -m agent --list
uv run python -m agent --show <会话编号>
uv run python -m agent --mode read-only "列出当前目录文件"
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
uv run pre-commit run --all-files

# P4 实验（先 --list/--dry-run，不调用 API）
uv run python experiments/run_experiments.py --list
uv run python experiments/run_experiments.py --dry-run
uv run python experiments/run_experiments.py --pre --budget-cny 0.5

# 多厂商矩阵（备用厂商各跑 5 个预实验任务）与主模型首字延迟（10 提示 × 3 次）
uv run python experiments/model_matrix.py --dry-run
uv run python experiments/model_matrix.py --budget-cny 1
uv run python experiments/latency_probe.py --dry-run
uv run python experiments/latency_probe.py --budget-cny 0.5
```

说明：无任务文本或 `--session <id>` 无任务文本时进入交互式 TUI；TUI 支持 `/tools`、`/thinking [low|high|max]`、`/compact`、`/clear`、`/exit`（`/quit`）。`--session <id> "任务"` 仍为单次续跑；`--list`/`--show` 不需要 API Key，也不创建数据库。非 UTF-8 重定向输出时请设 `PYTHONUTF8=1`（`⏺`/`✗`/`›` 等符号）。真实 API 调用请继续遵守 ¥20 预算，不在单元测试中使用。

## 多厂商配置与切换

- **厂商注册表**：`src/agent/config.py` 的 `PROVIDERS` 固定四个备用厂商，均为 OpenAI 兼容接口：

  | 名称 | 显示名 | Key 的环境变量 | base_url | 候选模型（按优先级） |
  | --- | --- | --- | --- | --- |
  | `qwen` | 通义千问 | `DASHSCOPE_API_KEY` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus`、`qwen3-max` |
  | `kimi` | Kimi | `MOONSHOT_API_KEY` | `https://api.moonshot.cn/v1` | `kimi-k3.1-pro`、`kimi-k3`、`kimi-k2.6`、`kimi-k2.7-code` |
  | `minimax` | MiniMax | `MINIMAX_API_KEY` | `https://api.minimaxi.com/v1` | `MiniMax-M4`、`MiniMax-M3`、`MiniMax-M3.1-Flash`、`MiniMax-M2.7` |
  | `zhipu` | 智谱 GLM | `ZHIPUAI_API_KEY` | `https://open.bigmodel.cn/api/paas/v4` | `glm-4.6`、`glm-4.5`、`glm-4.5-flash` |

- **Key 的读取顺序**：`os.environ` → Windows 注册表（先 `HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Environment`，再 `HKCU\Environment`；非 Windows 跳过注册表）。只判断非空，值不进日志、数据库、接口与结果文件。
- **`.env` 覆盖**：可按厂商写 `MODEL_QWEN` / `BASE_URL_QWEN` / `API_KEY_QWEN`（其它厂商同理，后缀为厂商名大写），用于固定模型 id、改地址或把 Key 放进 `.env`；主模型仍由 `MODEL` / `BASE_URL` / `API_KEY` 决定，并始终是第一项 `default`。
- **模型条目**：`load_config()` 产出 `Config.models`（`name/display_name/model/base_url/api_key/provider/supports_reasoning_effort`），主模型固定第一项且为默认；没有 Key 的厂商不出现。
- **切换方式**：
  - CLI：`uv run python -m agent "任务" --model qwen`（名称不区分大小写；未知名称报 `config_error` 并列出可用名称）。
  - Web：`GET /api/models` 返回 `[{name, display_name, model, provider}]`；顶栏「模型」弹窗列出这些条目，选择后记入 localStorage 并在后续 `/api/chat` 的 `model` 字段携带；缺省用默认条目。弹窗里的自定义名称只替换模型名，地址与密钥仍取自 `.env`。
- **思考档位的发送范围**：只有主模型条目（`supports_reasoning_effort=True`，DeepSeek）在请求里发送顶层 `reasoning_effort`；通义千问 / Kimi / MiniMax / 智谱 GLM 四个备用厂商都不发送该参数（其兼容接口会拒绝），各厂商返回的 `reasoning_content` 仍按可空字段解析并回传。`/thinking` 命令对备用厂商只更新本地档位显示。
- **实验脚本**：
  - `experiments/model_matrix.py`：对每个有 Key 的备用厂商先用 `GET {base_url}/models` 按候选列表探测模型 id（列表不可用则逐个发 `max_tokens=1` 的最小对话请求），再跑 T01/T08/T14/T17/T24（C 组：`max_turns=8`、`mode=workspace`、写前确认自动允许），评分器与运行器复用 `run_experiments.py`；结果写 `experiments/results/matrix_<时间戳>.json`（只含 base_url 主机名，不含密钥），费用按各厂商公开价估算，查不到的按 DeepSeek 同口径并标注。`--dry-run` 不调用 API，`--budget-cny` 默认 1 元硬闸，`--model qwen=<模型id>` 可覆盖单厂商模型。
  - `experiments/latency_probe.py`：主模型 10 个短提示（5 个需要工具、5 个纯文本）各跑 3 次，记录从第一轮 `thinking phase=start` 事件到首条带内容的 `thinking`/`message` 增量的毫秒数与端到端耗时，输出中位数 / 平均 / P90；结果写 `experiments/results/latency_<时间戳>.json`，`--budget-cny` 默认 0.5 元。

## 打包与分发（Windows 安装程序，2026-12-16）

- 一键构建：`& packaging/build.ps1`。PyInstaller 产出 `dist/TTG-Agent/`（`ttg.exe` 控制台 TUI + `TTG Agent.exe` 原生窗口 GUI + `_internal`），Inno Setup 6 编译 `dist/installer/TTG-Agent-Setup-0.1.0.exe`。
- 安装程序：按用户安装（免管理员）、中文界面、安装路径选择、桌面/开始菜单快捷方式两个复选（开始菜单名 `TTG Agent`，「全部」按 T 索引）；安装目录写入用户 PATH 并广播环境变化，新开 PowerShell 输入 `ttg` 即唤出 TUI；卸载移除快捷方式与 PATH，保留用户数据。
- GUI：pywebview 原生窗口（系统 WebView2）渲染进程内单页 Web 服务；首跑未配置弹配置浮层（模型名/服务地址/API Key/思考档位/权限模式），顶栏「设置」可重开；配置写用户 `.env`，Key 不进安装包。
- 用户数据目录：`TTG_HOME` 环境变量优先；安装后默认 `%LOCALAPPDATA%\TTG Agent`（`.env`/`data/`/`workspace/`）；开发模式保持当前目录，零回归。
- 图标：按参考图几何重绘 TTG（底 `#593EFF`、字 `#FFCDD8`），`packaging/icon/ttg.ico` 多尺寸。
- 依赖：pywebview 入可选组 `gui` 与 dev 组，PyInstaller 入 dev 组；主运行时依赖仍仅 `openai`/`rich`。

## 论文

论文已按学校模板整理，内容提要、关键词、附表1已写，第六章按实际测试与预实验数据填写；学校模板没有附录 A/B，附录合并为单个“附录”（核心代码待写、部署说明已写）。详见 `会话交接.md`。
