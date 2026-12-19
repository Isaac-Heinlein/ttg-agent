"""单页 Web 界面：标准库 HTTP 服务、SSE 事件流与会话接口。

界面只是 Agent 内核的另一层外壳：聊天同样调用 ``Agent.run``，订阅与 TUI
相同的六类事件；写前确认通过 SSE 的 ``confirm`` 事件暂停，等待浏览器提交
允许或拒绝。服务默认只监听本机回环地址，不向页面暴露 API Key。
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import os
import secrets
import sqlite3
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from agent import paths
from agent.config import (
    DEFAULT_MODEL_DISPLAY_NAME,
    DEFAULT_MODEL_NAME,
    MODE_VALUES,
    THINKING_LEVELS,
    Config,
    ModelEntry,
    parse_dotenv,
)
from agent.executor import Executor
from agent.loop import Agent, ModelProtocol, new_session_id
from agent.model import ModelAdapter, ModelError
from agent.registry import ToolSpec, discover_tools
from agent.storage import DEFAULT_DB_PATH, SQLiteStore


def _default_web_root() -> Path:
    """Web 资源目录：冻结取解包资源，开发取项目 web/。"""
    if getattr(sys, "frozen", False):
        return Path(str(getattr(sys, "_MEIPASS", ""))) / "web"
    return Path(__file__).resolve().parents[2] / "web"


WEB_ROOT = _default_web_root()
CONFIRM_TIMEOUT = 300.0
MAX_REQUEST_BYTES = 2 * 1024 * 1024
DEFAULT_MODEL_CHOICES = ("deepseek-flash", "deepseek-chat", "deepseek-reasoner")


@dataclass
class PendingConfirm:
    """一次等待浏览器答复的写前确认。"""

    event: threading.Event
    allow: bool = False


def _default_model_factory(config: Config) -> ModelProtocol:
    """默认模型工厂：构造真实 API 适配层。"""
    return ModelAdapter(config)


class WebApp:
    """Web 服务共享状态：配置、数据库、工具注册表与活动任务。"""

    def __init__(
        self,
        config: Config,
        *,
        db_path: Path = DEFAULT_DB_PATH,
        web_root: Path = WEB_ROOT,
        auto_confirm: bool = False,
        model_factory: Callable[[Config], ModelProtocol] | None = None,
    ) -> None:
        """保存配置与依赖，初始化活动代理与待确认表。"""
        self.config = config
        self.db_path = Path(db_path)
        self.web_root = Path(web_root)
        self.auto_confirm = auto_confirm
        self.model_factory = model_factory or _default_model_factory
        self.registry = discover_tools()
        self._active: dict[str, Agent] = {}
        self._pending: dict[str, PendingConfirm] = {}
        self._lock = threading.Lock()

    def persist_settings(self, store: SQLiteStore, config: Config) -> None:
        """把非敏感配置写入 setting 表；API Key 不落库。"""
        settings = {
            "model": config.model,
            "base_url": config.base_url,
            "workspace": str(config.workspace),
            "mode": config.mode,
            "confirm": "true" if not self.auto_confirm else "false",
            "thinking": config.thinking,
            "max_turns": str(config.max_turns),
        }
        for key, value in settings.items():
            store.set_setting(key, value)

    def build_agent(
        self,
        config: Config,
        session_id: str,
        emit: Callable[[dict[str, Any]], bool],
        store: SQLiteStore,
    ) -> Agent:
        """为一次请求组装 Agent；写前确认通过回调转成 SSE 事件。"""

        async def confirm(spec: ToolSpec, args: dict[str, Any]) -> bool:
            """向浏览器请求确认；连接断开或超时时按拒绝处理。"""
            if self.auto_confirm:
                return True
            confirm_id = secrets.token_hex(4)
            pending = PendingConfirm(threading.Event())
            with self._lock:
                self._pending[confirm_id] = pending
            try:
                sent = emit(
                    {
                        "type": "confirm",
                        "session_id": session_id,
                        "turn": 0,
                        "seq": 0,
                        "ts": time.time(),
                        "data": {
                            "id": confirm_id,
                            "name": spec.name,
                            "arguments": args,
                        },
                    }
                )
                if not sent:
                    return False
                resolved = await asyncio.to_thread(pending.event.wait, CONFIRM_TIMEOUT)
                return bool(resolved and pending.allow)
            finally:
                with self._lock:
                    self._pending.pop(confirm_id, None)

        executor = Executor(
            self.registry,
            workspace=config.workspace,
            confirm=confirm,
            demo_db=paths.demo_db_path(),
            timeout_overrides={"shell": config.shell_timeout},
        )
        return Agent(
            model=self.model_factory(config),
            registry=self.registry,
            executor=executor,
            store=store,
            config=config,
        )

    def register_active(self, session_id: str, agent: Agent) -> None:
        """登记正在运行的代理，供停止按钮调用 cancel。"""
        with self._lock:
            self._active[session_id] = agent

    def unregister_active(self, session_id: str, agent: Agent) -> None:
        """任务结束后只移除当前 agent，避免误删后来启动的同编号任务。"""
        with self._lock:
            if self._active.get(session_id) is agent:
                self._active.pop(session_id, None)

    def cancel(self, session_id: str) -> bool:
        """请求取消指定会话的当前任务；没有活动任务时返回 False。"""
        with self._lock:
            agent = self._active.get(session_id)
        if agent is None:
            return False
        agent.cancel()
        return True

    def resolve_confirm(self, confirm_id: str, allow: bool) -> bool:
        """答复一条等待中的确认；未知编号返回 False。"""
        with self._lock:
            pending = self._pending.get(confirm_id)
        if pending is None:
            return False
        pending.allow = allow
        pending.event.set()
        return True

    def list_sessions(self) -> list[dict[str, Any]]:
        """读取会话列表；数据库尚未创建时返回空列表。"""
        if not self.db_path.exists():
            return []
        with SQLiteStore(self.db_path) as store:
            return [asdict(row) for row in store.list_conversations()]

    def conversation(self, session_id: str) -> dict[str, Any] | None:
        """读取单个会话的消息与工具日志，供前端恢复历史。"""
        if not self.db_path.exists():
            return None
        with SQLiteStore(self.db_path) as store:
            conversation = store.get_conversation(session_id)
            if conversation is None:
                return None
            messages = [asdict(row) for row in store.get_message_rows(session_id)]
            tool_logs = [asdict(row) for row in store.get_tool_logs(session_id)]
            return {
                "conversation": asdict(conversation),
                "messages": messages,
                "tool_logs": tool_logs,
            }

    def delete_session(self, session_id: str) -> bool:
        """删除会话；若正在运行先取消并注销活动代理，再删库；不存在返回 False。

        竞态边界：cancel 仅置标志，删后仍在写的任务会被外键拒绝而表现为 SSE error，
        不产生孤儿数据；注销后新到的同编号任务会经 ensure_conversation 重建会话。
        前端已禁止在流式运行时删除当前会话，本地单用户场景可接受。
        """
        with self._lock:
            agent = self._active.pop(session_id, None)
        if agent is not None:
            agent.cancel()
        if not self.db_path.exists():
            return False
        with SQLiteStore(self.db_path) as store:
            return store.delete_conversation(session_id)

    def config_payload(self) -> dict[str, Any]:
        """返回页面需要的非敏感配置与工具清单。"""
        config = self.config
        models = [config.model, *DEFAULT_MODEL_CHOICES]
        for extra in os.environ.get("MODELS", "").split(","):
            name = extra.strip()
            if name:
                models.append(name)
        models = list(dict.fromkeys(models))
        return {
            "model": config.model,
            "models": models,
            "mode": config.mode,
            "thinking": config.thinking,
            "max_turns": config.max_turns,
            "workspace": str(config.workspace),
            "has_key": bool(config.api_key),
            "base_url": config.base_url,
            "env_path": str(paths.env_file()),
            "configured": bool(config.model and config.base_url and config.api_key),
            "tools": [
                {
                    "name": spec.name,
                    "description": spec.description,
                    "timeout": spec.timeout,
                }
                for spec in self.registry.specs()
            ],
        }

    def models_payload(self) -> list[dict[str, Any]]:
        """返回可选模型清单（名称、显示名、模型名、厂商），不含地址与密钥。

        主模型固定为第一项；配置里没有任何条目时按当前配置合成主模型条目。
        """
        entries = self.config.models or (
            ModelEntry(
                name=DEFAULT_MODEL_NAME,
                display_name=DEFAULT_MODEL_DISPLAY_NAME,
                model=self.config.model,
                base_url=self.config.base_url,
                api_key=self.config.api_key,
            ),
        )
        return [
            {
                "name": entry.name,
                "display_name": entry.display_name,
                "model": entry.model,
                "provider": entry.provider,
            }
            for entry in entries
        ]

    def resolve_model(self, config: Config, name: str) -> Config:
        """解析请求里的 model 字段并返回生效配置。

        名称命中可选模型条目时切换整条条目（模型名、地址、密钥与思考参数
        能力）；否则按自定义模型名覆盖主模型，地址与密钥沿用默认配置。
        """
        key = name.strip()
        if not key:
            return config
        if config.find_model(key) is not None:
            return config.select_model(key)
        return replace(config, model=key)

    def update_setup(self, body: dict[str, Any]) -> dict[str, Any]:
        """把首跑/重设配置写入 .env 并更新内存配置；非法取值抛 ValueError。

        api_key 为空字符串表示保留原有 Key；Key 只落 .env，不落库。
        值统一加双引号防行内注释截断；含双引号的值替换为单引号（解析器
        不支持转义）；重写会丢失原注释（配置文件由机器管理）。
        """
        model = str(body.get("model", "")).strip()
        base_url = str(body.get("base_url", "")).strip()
        api_key = str(body.get("api_key", "")).strip()
        thinking = str(body.get("thinking", self.config.thinking)).strip()
        mode = str(body.get("mode", self.config.mode)).strip()
        if not model or not base_url:
            raise ValueError("模型名与服务地址不能为空")
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("服务地址须以 http:// 或 https:// 开头")
        if thinking not in THINKING_LEVELS:
            raise ValueError("思考档位无效（可选 low/high/max）")
        if mode not in MODE_VALUES:
            raise ValueError("权限模式无效（可选 read-only/workspace/full）")
        if not api_key and not self.config.api_key:
            raise ValueError("API Key 不能为空")
        env_path = paths.env_file()
        values: dict[str, str] = {}
        if env_path.is_file():
            values = parse_dotenv(env_path.read_text(encoding="utf-8"))
        values["MODEL"] = model
        values["BASE_URL"] = base_url
        if api_key:
            values["API_KEY"] = api_key
        values["THINKING"] = thinking
        values["MODE"] = mode
        env_path.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        for key, value in values.items():
            safe = value.replace('"', "'")
            lines.append(f'{key}="{safe}"\n')
        env_path.write_text("".join(lines), encoding="utf-8")
        self.config = replace(
            self.config,
            model=model,
            base_url=base_url,
            api_key=api_key or self.config.api_key,
            thinking=thinking,
            mode=mode,
        ).rebind_primary()
        return self.config_payload()


class WebHTTPServer(ThreadingHTTPServer):
    """持有 WebApp 的多线程 HTTP 服务。"""

    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], app: WebApp) -> None:
        """保存 WebApp 并绑定请求处理类。"""
        self.app = app
        super().__init__(server_address, _Handler)


class _Handler(BaseHTTPRequestHandler):
    """处理静态页面与 /api/* 接口。"""

    server_version = "TTGWeb/0.1"

    @property
    def app(self) -> WebApp:
        """取当前服务共享的 WebApp。"""
        server = self.server
        if not isinstance(server, WebHTTPServer):
            raise RuntimeError("HTTP 服务类型异常")
        return server.app

    def log_message(self, format: str, *args: Any) -> None:
        """静默访问日志，避免长会话刷屏；错误仍由接口响应体现。"""

    def do_GET(self) -> None:
        """处理 GET：配置、会话、会话详情与静态文件。"""
        path = urlparse(self.path).path
        if path == "/api/config":
            self._send_json(self.app.config_payload())
            return
        if path == "/api/models":
            self._send_json(self.app.models_payload())
            return
        if path == "/api/sessions":
            self._send_json({"sessions": self.app.list_sessions()})
            return
        prefix = "/api/sessions/"
        if path.startswith(prefix):
            session_id = unquote(path[len(prefix) :])
            data = self.app.conversation(session_id)
            if data is None:
                self._send_json({"error": "会话不存在"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json(data)
            return
        self._serve_static(path)

    def do_POST(self) -> None:
        """处理 POST：聊天流、停止、确认与压缩。"""
        path = urlparse(self.path).path
        if path == "/api/setup":
            body = self._read_json()
            if body is None:
                return
            try:
                payload = self.app.update_setup(body)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True, "config": payload})
            return
        if path == "/api/chat":
            self._handle_chat()
            return
        if path == "/api/cancel":
            body = self._read_json()
            if body is None:
                return
            session_id = body.get("session_id")
            if not isinstance(session_id, str) or not session_id:
                self._send_json({"ok": False}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": self.app.cancel(session_id)})
            return
        if path == "/api/confirm":
            body = self._read_json()
            if body is None:
                return
            confirm_id = body.get("id")
            if not isinstance(confirm_id, str) or not confirm_id:
                self._send_json({"ok": False}, status=HTTPStatus.BAD_REQUEST)
                return
            ok = self.app.resolve_confirm(confirm_id, bool(body.get("allow")))
            status = HTTPStatus.OK if ok else HTTPStatus.NOT_FOUND
            self._send_json({"ok": ok}, status=status)
            return
        if path == "/api/compact":
            self._handle_compact()
            return
        self._send_json({"error": "接口不存在"}, status=HTTPStatus.NOT_FOUND)

    def do_DELETE(self) -> None:
        """处理 DELETE：删除指定会话（/api/sessions/<id>）。"""
        path = urlparse(self.path).path
        prefix = "/api/sessions/"
        if path.startswith(prefix):
            session_id = unquote(path[len(prefix) :])
            if not session_id:
                self._send_json(
                    {"error": "会话编号不能为空"}, status=HTTPStatus.BAD_REQUEST
                )
                return
            if not self.app.delete_session(session_id):
                self._send_json({"error": "会话不存在"}, status=HTTPStatus.NOT_FOUND)
                return
            self._send_json({"ok": True, "deleted": session_id})
            return
        self._send_json({"error": "接口不存在"}, status=HTTPStatus.NOT_FOUND)

    def _handle_chat(self) -> None:
        """把一次聊天请求转成 SSE 事件流。"""
        body = self._read_json()
        if body is None:
            return
        prompt = body.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            self._send_json({"error": "prompt 不能为空"}, status=HTTPStatus.BAD_REQUEST)
            return
        raw_session = body.get("session_id")
        if isinstance(raw_session, str) and raw_session:
            session_id = raw_session
        else:
            session_id = new_session_id()
        thinking = body.get("thinking")
        config = self.app.config
        if isinstance(thinking, str) and thinking in THINKING_LEVELS:
            config = replace(config, thinking=thinking)
        model = body.get("model")
        if isinstance(model, str) and model.strip():
            config = self.app.resolve_model(config, model)
        self._start_sse()
        if not self._emit(
            {
                "type": "session",
                "session_id": session_id,
                "turn": 0,
                "seq": 0,
                "ts": time.time(),
                "data": {},
            }
        ):
            return
        try:
            config.workspace.mkdir(parents=True, exist_ok=True)
            with SQLiteStore(self.app.db_path) as store:
                self.app.persist_settings(store, config)
                agent = self.app.build_agent(config, session_id, self._emit, store)
                self.app.register_active(session_id, agent)
                try:

                    async def consume() -> None:
                        """消费 Agent 事件并逐条写入 SSE。"""
                        async for event in agent.run(prompt, session_id=session_id):
                            if not self._emit(event.to_dict()):
                                agent.cancel()
                                break
                            if event.type in ("done", "error"):
                                break

                    asyncio.run(consume())
                finally:
                    self.app.unregister_active(session_id, agent)
        except ModelError as exc:
            self._emit_error(exc.code, exc.message)
            return
        except (sqlite3.Error, OSError, ValueError) as exc:
            self._emit_error("internal_error", f"会话或工作区读写失败：{exc}")
            return

    def _handle_compact(self) -> None:
        """压缩指定会话的较早消息，返回摘要字数与被替换条数。"""
        body = self._read_json()
        if body is None:
            return
        session_id = body.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            self._send_json({"ok": False}, status=HTTPStatus.BAD_REQUEST)
            return
        self._start_sse()
        if not self._emit(
            {
                "type": "session",
                "session_id": session_id,
                "turn": 0,
                "seq": 0,
                "ts": time.time(),
                "data": {},
            }
        ):
            return
        try:
            config = self.app.config
            model = body.get("model")
            if isinstance(model, str) and model.strip():
                config = self.app.resolve_model(config, model)
            with SQLiteStore(self.app.db_path) as store:
                agent = self.app.build_agent(config, session_id, self._emit, store)
                summary, replaced = asyncio.run(agent.compact(session_id))
            self._emit(
                {
                    "type": "compact",
                    "session_id": session_id,
                    "turn": 0,
                    "seq": 0,
                    "ts": time.time(),
                    "data": {
                        "ok": True,
                        "summary_chars": len(summary),
                        "replaced": replaced,
                    },
                }
            )
        except ModelError as exc:
            self._emit_error(exc.code, exc.message)
        except (sqlite3.Error, OSError, ValueError) as exc:
            self._emit_error("internal_error", f"上下文压缩失败：{exc}")

    def _start_sse(self) -> None:
        """写出 SSE 响应头。"""
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.wfile.flush()

    def _emit(self, payload: dict[str, Any]) -> bool:
        """写出一条 SSE 事件；客户端断开时返回 False。"""
        try:
            chunk = f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            self.wfile.write(chunk.encode("utf-8"))
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _emit_error(self, code: str, message: str) -> None:
        """向 SSE 流写入一条错误事件并结束连接。"""
        self._emit(
            {
                "type": "error",
                "session_id": "",
                "turn": 0,
                "seq": 0,
                "ts": time.time(),
                "data": {"code": code, "message": message},
            }
        )

    def _read_json(self) -> dict[str, Any] | None:
        """读取并校验 JSON 请求体；失败时自动响应错误。"""
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self._send_json(
                {"error": "请求体为空或过大"}, status=HTTPStatus.BAD_REQUEST
            )
            return None
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(
                {"error": "请求体不是合法 JSON"}, status=HTTPStatus.BAD_REQUEST
            )
            return None
        if not isinstance(data, dict):
            self._send_json(
                {"error": "请求体必须是 JSON 对象"}, status=HTTPStatus.BAD_REQUEST
            )
            return None
        return data

    def _send_json(
        self,
        data: dict[str, Any] | list[dict[str, Any]],
        *,
        status: HTTPStatus = HTTPStatus.OK,
    ) -> None:
        """发送 UTF-8 JSON 响应。"""
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _serve_static(self, path: str) -> None:
        """从 web 目录安全地读取静态文件。"""
        if path == "/":
            path = "/index.html"
        root = self.app.web_root.resolve()
        candidate = (root / unquote(path.lstrip("/"))).resolve()
        if candidate != root and root not in candidate.parents:
            self._send_json({"error": "路径不允许"}, status=HTTPStatus.FORBIDDEN)
            return
        if not candidate.is_file():
            self._send_json({"error": "文件不存在"}, status=HTTPStatus.NOT_FOUND)
            return
        content_type = (
            mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
        )
        raw = candidate.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(raw)


def create_server(
    config: Config,
    *,
    yes: bool = False,
    host: str = "127.0.0.1",
    port: int = 8765,
    web_root: Path = WEB_ROOT,
    db_path: Path | None = None,
) -> WebHTTPServer:
    """组装并绑定 Web 服务（不启动循环）；调用方决定阻塞或线程运行。"""
    paths.ensure_demo_db()
    return WebHTTPServer(
        (host, port),
        WebApp(
            config,
            db_path=paths.db_path() if db_path is None else db_path,
            web_root=web_root,
            auto_confirm=yes,
        ),
    )


def serve_web(
    config: Config,
    *,
    yes: bool = False,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    web_root: Path = WEB_ROOT,
    db_path: Path | None = None,
) -> int:
    """启动 Web 服务并阻塞到 Ctrl+C；返回进程退出码。"""
    server = create_server(
        config, yes=yes, host=host, port=port, web_root=web_root, db_path=db_path
    )
    bound_port = server.server_address[1]
    url = f"http://{host}:{bound_port}/"
    print(f"Web 界面：{url}", flush=True)
    if config.mode == "full":
        print(
            "[警告] 权限模式 full：已取消工作区路径与 Shell 白名单限制，"
            "模型可访问本机任意路径，请谨慎使用。",
            flush=True,
        )
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止 Web 服务。", flush=True)
    finally:
        server.server_close()
    return 0
