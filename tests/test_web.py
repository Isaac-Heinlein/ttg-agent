"""Web 界面后端测试：静态页、配置、SSE 聊天、工具调用与写前确认。"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from conftest import FakeModel, StreamItem, make_usage

from agent.config import Config
from agent.loop import ModelProtocol
from agent.model import ToolCall
from agent.web import WebApp, WebHTTPServer


class _Server:
    """在后台线程启动测试服务器，退出时关闭并回收线程。"""

    def __init__(self, app: WebApp) -> None:
        """保存 WebApp 并创建绑定随机端口的服务。"""
        self.app = app
        self.server = WebHTTPServer(("127.0.0.1", 0), app)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self) -> _Server:
        """启动服务并返回自身。"""
        self.thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        """停止服务并回收后台线程。"""
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @property
    def base_url(self) -> str:
        """返回测试服务的根地址。"""
        return f"http://127.0.0.1:{self.server.server_address[1]}"


def _config(tmp_path: Path, *, thinking: str = "high") -> Config:
    """构造不读取真实 .env 的测试配置。"""
    return Config(
        model="fake-model",
        base_url="http://127.0.0.1/v1",
        api_key="test-key",
        thinking=thinking,
        workspace=tmp_path / "workspace",
    )


def _request_json(url: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """发送 GET 或 POST 请求并解析 JSON 响应。"""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        parsed = json.loads(response.read().decode("utf-8"))
    assert isinstance(parsed, dict)
    return parsed


def _chat(base_url: str, payload: dict[str, Any]) -> list[dict[str, Any]]:
    """提交聊天请求并收集全部 SSE 事件。"""
    request = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events: list[dict[str, Any]] = []
    with urllib.request.urlopen(request, timeout=15) as response:
        while True:
            raw = response.readline()
            if not raw:
                break
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            parsed = json.loads(line[5:].strip())
            if isinstance(parsed, dict):
                events.append(parsed)
    return events


def _chat_with_confirm(
    base_url: str, payload: dict[str, Any], *, allow: bool
) -> list[dict[str, Any]]:
    """读到 confirm 事件后提交确认，再继续收集后续事件。"""
    request = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    events: list[dict[str, Any]] = []
    with urllib.request.urlopen(request, timeout=20) as response:
        while True:
            raw = response.readline()
            if not raw:
                break
            line = raw.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            parsed = json.loads(line[5:].strip())
            if not isinstance(parsed, dict):
                continue
            events.append(parsed)
            if parsed.get("type") != "confirm":
                continue
            confirm_id = parsed["data"]["id"]
            answer = _request_json(
                f"{base_url}/api/confirm", {"id": confirm_id, "allow": allow}
            )
            assert answer["ok"] is True
    return events


def _make_app(
    tmp_path: Path,
    model: FakeModel,
    *,
    auto_confirm: bool = True,
) -> WebApp:
    """使用假模型与临时数据库构造 WebApp。"""

    def factory(_config: Config) -> ModelProtocol:
        """每次请求返回同一个假模型实例。"""
        return model

    factory_callback: Callable[[Config], ModelProtocol] = factory
    return WebApp(
        _config(tmp_path),
        db_path=tmp_path / "agent.db",
        auto_confirm=auto_confirm,
        model_factory=factory_callback,
    )


def test_index_and_config(tmp_path: Path) -> None:
    """首页可访问，配置接口返回模型与七个工具，且不含 API Key。"""
    app = WebApp(_config(tmp_path), db_path=tmp_path / "agent.db")
    with _Server(app) as server:
        with urllib.request.urlopen(f"{server.base_url}/", timeout=10) as response:
            html = response.read().decode("utf-8")
        assert "今天想让智能体" in html
        config = _request_json(f"{server.base_url}/api/config")
        assert config["model"] == "fake-model"
        assert config["has_key"] is True
        assert "fake-model" in config["models"]
        assert "deepseek-flash" in config["models"]
        assert len(config["tools"]) == 7
        assert "api_key" not in config


def test_chat_streams_message_and_persists_session(tmp_path: Path) -> None:
    """简单回答以 SSE 流式返回，会话和消息写入 SQLite 并可读取。"""
    model = FakeModel(
        [
            [
                StreamItem(kind="text", text="你好，"),
                StreamItem(kind="text", text="我是测试助手。"),
                StreamItem(
                    kind="end",
                    usage=make_usage(12, 8),
                    finish_reason="stop",
                ),
            ]
        ]
    )
    app = _make_app(tmp_path, model)
    with _Server(app) as server:
        events = _chat(
            server.base_url,
            {
                "prompt": "你好",
                "session_id": "web-test",
                "model": "fake-model-2",
            },
        )
        types = [event["type"] for event in events]
        assert "session" in types
        assert "message" in types
        assert "done" in types
        text = "".join(
            str(event["data"].get("delta", ""))
            for event in events
            if event["type"] == "message"
        )
        assert text == "你好，我是测试助手。"
        done = next(event for event in events if event["type"] == "done")
        assert done["data"]["reason"] == "completed"

        sessions = _request_json(f"{server.base_url}/api/sessions")["sessions"]
        assert sessions[0]["id"] == "web-test"
        assert sessions[0]["model"] == "fake-model-2"
        detail = _request_json(f"{server.base_url}/api/sessions/web-test")
        contents = [message["content"] for message in detail["messages"]]
        assert any("我是测试助手" in str(content) for content in contents)


def test_tool_call_and_result_events(tmp_path: Path) -> None:
    """假模型发起 calculator 调用时，SSE 依次给出 tool_call 与 tool_result。"""
    model = FakeModel(
        [
            [
                StreamItem(
                    kind="end",
                    tool_calls=[
                        ToolCall(
                            id="call_1",
                            name="calculator",
                            arguments='{"expression": "123*456"}',
                        )
                    ],
                    usage=make_usage(20, 10),
                    finish_reason="tool_calls",
                ),
            ],
            [
                StreamItem(kind="text", text="结果是 56088。"),
                StreamItem(
                    kind="end",
                    usage=make_usage(30, 12),
                    finish_reason="stop",
                ),
            ],
        ]
    )
    app = _make_app(tmp_path, model)
    with _Server(app) as server:
        events = _chat(server.base_url, {"prompt": "用计算器算 123*456"})
        types = [event["type"] for event in events]
        assert "tool_call" in types
        assert "tool_result" in types
        result = next(event for event in events if event["type"] == "tool_result")
        assert result["data"]["ok"] is True
        assert "56088" in str(result["data"]["output"])
        done = next(event for event in events if event["type"] == "done")
        assert done["data"]["reason"] == "completed"


def test_write_tool_waits_for_confirmation(tmp_path: Path) -> None:
    """Write 工具先发 confirm 事件，浏览器允许后才写文件并继续回答。"""
    model = FakeModel(
        [
            [
                StreamItem(
                    kind="end",
                    tool_calls=[
                        ToolCall(
                            id="call_write",
                            name="file_write",
                            arguments='{"path": "out.txt", "content": "hello"}',
                        )
                    ],
                    usage=make_usage(20, 5),
                    finish_reason="tool_calls",
                )
            ],
            [
                StreamItem(kind="text", text="已写入。"),
                StreamItem(kind="end", usage=make_usage(30, 5), finish_reason="stop"),
            ],
        ]
    )
    app = _make_app(tmp_path, model, auto_confirm=False)
    with _Server(app) as server:
        events = _chat_with_confirm(
            server.base_url, {"prompt": "写入 out.txt"}, allow=True
        )
        confirm = next(event for event in events if event["type"] == "confirm")
        assert confirm["data"]["name"] == "file_write"
        result = next(event for event in events if event["type"] == "tool_result")
        assert result["data"]["status"] == "ok"
        output = tmp_path / "workspace" / "out.txt"
        assert output.read_text(encoding="utf-8") == "hello"
        done = next(event for event in events if event["type"] == "done")
        assert done["data"]["reason"] == "completed"


def test_delete_session_route(tmp_path: Path) -> None:
    """DELETE /api/sessions/<id>：存在删三表返回 ok；再删 404；不影响其它会话。"""
    from agent.storage import SQLiteStore

    app = WebApp(_config(tmp_path), db_path=tmp_path / "agent.db")
    db = tmp_path / "agent.db"
    with SQLiteStore(db) as store:
        store.ensure_conversation("del-me", "fake-model")
        store.append_message("del-me", {"role": "user", "content": "你好"})
        store.ensure_conversation("keep-me", "fake-model")
    with _Server(app) as server:
        request = urllib.request.Request(
            f"{server.base_url}/api/sessions/del-me", method="DELETE"
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            parsed = json.loads(response.read().decode("utf-8"))
        assert parsed == {"ok": True, "deleted": "del-me"}
        again = urllib.request.Request(
            f"{server.base_url}/api/sessions/del-me", method="DELETE"
        )
        try:
            urllib.request.urlopen(again, timeout=10)
            raise AssertionError("重复删除应返回 404")
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
    with SQLiteStore(db) as store:
        assert store.get_conversation("del-me") is None
        assert store.load_messages("del-me") == []
        assert store.get_tool_logs("del-me") == []
        assert store.get_conversation("keep-me") is not None


def test_delete_empty_id_bad_request(tmp_path: Path) -> None:
    """DELETE /api/sessions/（空编号）返回 400。"""
    app = WebApp(_config(tmp_path), db_path=tmp_path / "agent.db")
    with _Server(app) as server:
        request = urllib.request.Request(
            f"{server.base_url}/api/sessions/", method="DELETE"
        )
        try:
            urllib.request.urlopen(request, timeout=10)
            raise AssertionError("空编号应返回 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
