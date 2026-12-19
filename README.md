# TTG Agent

基于大语言模型与工具调用机制的通用智能体平台。

> 本项目是 2027 届计算机应用技术专业的毕业设计作品。

TTG Agent 是一个面向本机的小型、可理解、可扩展的单智能体平台：**一个 Agent 主循环、七个内置工具、一套事件协议、SQLite 会话存储、终端（TUI）与单页 Web 两种界面，以及 Windows 安装包**。模型通过 OpenAI 兼容接口调用，由模型自主决定是否调用工具、调用哪个工具、连续调用几轮；工具执行结果写回对话后继续推理，直到完成或触发受控的终止条件。

运行核心只依赖 `openai` 与 `rich`，其余使用 Python 标准库；`src/agent/` 约 7 千行，自动化测试 **1101 项**。

![TUI 启动界面](docs/screenshots/tui-start.png)

![Web 界面首页](docs/screenshots/web-home.png)

## 特性

- **最小内核**：请求模型 → 解析 tool_calls → 执行工具 → 回填结果 → 再次请求，全部收敛在一个循环里；界面、存储、配置都在核外。
- **七个内置工具**：`shell`、`file_read`、`file_write`、`fetch_url`、`calculator`、`now`、`sql_query`。装饰器 + 目录扫描注册，新增工具只需在 `src/agent/tools/` 增加一个文件，循环与注册表不改。
- **权限与确认**：`read-only` / `workspace` / `full` 三档权限，写工具默认需确认，`--yes` 可关闭；路径解析符号链接、Shell 白名单、只读 SQL 与超时。
- **事件协议**：`thinking`、`message`、`tool_call`、`tool_result`、`done`、`error` 六类事件，TUI 与 Web 只消费同一事件流。
- **持久化**：SQLite 四张表（`conversation` / `message` / `tool_call_log` / `setting`）；会话恢复、`--list` / `--show` 回看、`/compact` 上下文压缩。
- **循环约束**：轮次上限（用尽后关闭工具再请求最终回答）、120 秒总时长、重复调用与无进展检测、取消与配对补齐、上下文窗口裁剪。
- **双界面**：rich 全屏 TUI（底部输入框、状态栏、工具块、写前确认）与零框架单页 Web（标准库 HTTP + SSE）。
- **多模型**：DeepSeek 为主力（`reasoning_effort` 三档）；自动发现通义千问、Kimi、MiniMax、智谱 GLM 的 Key 并在 CLI / Web 中切换。
- **Windows 安装包**：PyInstaller 双可执行文件（`ttg.exe` 控制台 TUI + `TTG Agent.exe` 原生窗口 GUI）+ Inno Setup 安装程序。

## 快速开始

### 方式一：源码运行

需要 [uv](https://docs.astral.sh/uv/) 与一份模型 API Key（默认 DeepSeek）。

```powershell
# 安装 uv（Windows PowerShell）
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

cd agent-platform
uv sync                       # 自动下载 Python 3.13.18 与依赖

copy .env.example .env        # 编辑 .env，填入模型地址与密钥
uv run python -m agent        # 进入 TUI
```

也可以直接带任务运行：

```powershell
uv run python -m agent "用 calculator 计算 123*456，然后告诉我结果"
uv run python -m agent "读取 workspace 下的 notes.txt 并总结" --mode workspace --yes
uv run python -m agent --web                              # 单页 Web，默认 127.0.0.1:8765
uv run python -m agent --web --port 9000 --no-open
```

### 方式二：Windows 安装程序

运行 `dist/installer/TTG-Agent-Setup-0.1.0.exe`（或 Releases 中的附件），按向导安装后：

- 从开始菜单 / 桌面启动 **TTG Agent**（原生窗口），首次运行在配置窗口填写模型名、服务地址与 API Key；
- 在新开的终端输入 `ttg` 进入控制台 TUI；
- 用户数据位于 `%LOCALAPPDATA%\TTG Agent`（`.env`、`data/`、`workspace/`），卸载时默认保留。

## 配置

配置写在项目根 `.env`（安装版在用户数据目录），该文件已被 `.gitignore` 忽略；密钥不会进入日志、数据库或安装包。

| 字段 | 说明 |
| --- | --- |
| `MODEL` | 模型名，默认 `deepseek-flash` |
| `BASE_URL` | OpenAI 兼容接口地址，默认 `https://api.deepseek.com` |
| `API_KEY` | 模型 API Key |
| `THINKING` | 思考档位：`low` / `high` / `max`，默认 `high` |
| `MODE` | 权限模式：`read-only` / `workspace`（默认）/ `full` |
| `WORKSPACE` | 工作区目录（可选，默认当前目录） |
| `SHELL_TIMEOUT` | Shell 超时秒数（可选，默认 10，上限 60） |
| `MAX_TURNS` | 工具使用轮次上限（可选，默认 8；0 表示不提供工具） |

### 多模型切换

`src/agent/config.py` 的 `PROVIDERS` 注册了四个备用厂商（均为 OpenAI 兼容接口）。只要在环境变量中提供对应 Key，启动时就会自动登记为可选模型（当前进程没继承时回退读取 Windows 注册表）：

| 名称 | 显示名 | Key 的环境变量 | 接口地址 | 候选模型 |
| --- | --- | --- | --- | --- |
| `qwen` | 通义千问 | `DASHSCOPE_API_KEY` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | `qwen-plus` 等 |
| `kimi` | Kimi | `MOONSHOT_API_KEY` | `https://api.moonshot.cn/v1` | `kimi-k3.1-pro` 等 |
| `minimax` | MiniMax | `MINIMAX_API_KEY` | `https://api.minimaxi.com/v1` | `MiniMax-M4` 等 |
| `zhipu` | 智谱 GLM | `ZHIPUAI_API_KEY` | `https://open.bigmodel.cn/api/paas/v4` | `glm-4.6` 等 |

- `.env` 可用 `MODEL_<厂商>` / `BASE_URL_<厂商>` / `API_KEY_<厂商>`（如 `MODEL_QWEN`）覆盖某个厂商的默认值，也可以接入任意 OpenAI 兼容的代理/聚合地址。
- CLI：`uv run python -m agent "任务" --model qwen`；Web：顶栏模型弹窗，选择后记在浏览器本地。
- 只有主模型（`default`）发送顶层 `reasoning_effort`；备用厂商不发送该参数。

![切换模型](docs/screenshots/model-switch.png)

## 使用

```powershell
uv run python -m agent                      # 交互式 TUI
uv run python -m agent --list               # 列出历史会话（不需要 API Key）
uv run python -m agent --show <会话编号>    # 打印消息与工具轨迹
uv run python -m agent --session <会话编号> # 恢复会话进入 TUI
uv run python -m agent "任务" --thinking low --mode read-only
uv run python -m agent "任务" --yes         # 跳过写前确认（仅测试时使用）
```

TUI 斜杠命令：`/tools`、`/thinking [low|high|max]`、`/compact`、`/clear`、`/exit`（`/quit`）。Web 界面提供同样的会话列表、流式思考、工具卡片与写前确认弹窗。非 UTF-8 重定向输出时设置 `PYTHONUTF8=1`。

## 测试与实验

- **自动化测试 1101 项**（`FakeModel` 或本地夹具驱动，不调用真实 API）：`uv run pytest`。另有 `ruff check`、`ruff format --check`、`mypy`（strict）、`pre-commit`。
- **对比预实验**（5 个任务 × A/B/C 三组，只改 `max_turns`=0/1/8）：A 1/5、B 4/5、C 5/5；15 次运行、28 次模型请求、28896 tokens，估算费用约 ¥0.0355。
- **备用模型矩阵**（同 5 个任务，C 组配置）：`qwen-plus` 3/5、`glm-4.6` 5/5、`kimi-k3` 5/5、`minimax-m4` 5/5（后两家经 OFOXAI 聚合接口实测）。
- **首字延迟**（主模型，10 个短提示 × 3 次）：中位数 434 ms、平均 539 ms、P90 970 ms；全部低于 3 秒目标。
- **全量对比实验**（30 个任务 × A/B/C 三组，共 90 次，2026-12-19）：A 组 5/30（16.7%）、B 组 20/30（66.7%）、C 组 30/30（100%）；平均 token 387.4 / 1717.1 / 3798.5，平均耗时 1.52 / 1.54 / 1.85 s，估算费用约 ¥0.2274。
- **连续 20 轮稳定性**（同一会话连续 20 个短任务）：20/20 以 `completed` 结束，耗时中位数 809 ms、平均 847 ms、最大 1514 ms，共 63560 tokens（约 ¥0.0665）。
- **真实 API 功能复测**：Web `/api/chat` 完整 SSE 事件序列（session → thinking → tool_call → tool_result → message → done）、只读与工作区两种权限下的写文件行为、重开数据库后的同会话续跑、`/compact` 摘要替换——均已通过（2026-12-19）。

结果 JSON 在 `experiments/results/`（不含任何密钥）：

```powershell
uv run python experiments/run_experiments.py --list
uv run python experiments/run_experiments.py --pre --budget-cny 0.5
uv run python experiments/model_matrix.py --dry-run
uv run python experiments/latency_probe.py --dry-run
uv run python experiments/stability_probe.py --dry-run
```

## 项目结构

```
src/agent/
  __main__.py      命令行入口（TUI / 单次任务 / Web）
  loop.py          Agent 主循环与终止条件
  model.py         OpenAI 兼容流式适配层
  config.py        配置与多厂商发现
  events.py        六类事件
  registry.py      工具描述与装饰器注册
  executor.py      参数校验、权限、确认、超时与结果回填
  storage.py       SQLite 存储
  tui.py / keys.py 全屏 TUI 与原始按键
  web.py           单页 Web 后端（HTTP + SSE）
  gui.py           原生窗口（pywebview）
  paths.py         用户数据目录解析
  tools/           shell、file_read、file_write、fetch_url、calculator、now、sql_query、sandbox
web/               单页前端（index.html / style.css / app.js，无框架）
tests/             1101 项测试（含 30 个实验任务与评分器）
experiments/       对比实验、备用模型矩阵、首字延迟脚本与结果
packaging/         PyInstaller / Inno Setup 构建脚本与图标
data/demo.db       只读演示数据库
docs/screenshots/  界面截图
```

## 限制

- 工具调用按顺序串行执行；没有并行工具调用、没有 MCP 客户端、没有长期记忆与 RAG、没有多智能体、没有可视化工作流。
- `workspace` 模式的 Shell 白名单不是完整沙箱；需要严格隔离请使用 `read-only`，不要在 `--yes` 下运行不可信任务。
- `full` 模式取消路径与命令白名单限制，启动时会给出警告。
- 多模态输入不支持，消息与工具结果均为纯文本。

## 许可

[MIT](LICENSE)
