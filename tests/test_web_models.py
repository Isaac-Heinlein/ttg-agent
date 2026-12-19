"""Web 多厂商接口测试：/api/models 清单、/api/chat 的 model 字段与设置后的条目重建。"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeModel, StreamItem, make_usage
from test_web import _chat, _request_json, _Server

from agent.config import Config, ModelEntry
from agent.loop import ModelProtocol
from agent.web import WebApp

DEFAULT_KEY = "test-key"
QWEN_KEY = "qwen-web-key"
KIMI_KEY = "kimi-web-key"


def _config(tmp_path: Path) -> Config:
    """构造含主模型与两个备用厂商条目的配置（不读真实 .env）。"""
    return Config(
        model="fake-model",
        base_url="http://127.0.0.1/v1",
        api_key=DEFAULT_KEY,
        workspace=tmp_path / "workspace",
        models=(
            ModelEntry(
                "default",
                "主模型",
                "fake-model",
                "http://127.0.0.1/v1",
                DEFAULT_KEY,
            ),
            ModelEntry(
                "qwen",
                "通义千问",
                "qwen-plus",
                "https://dashscope.example.test/v1",
                QWEN_KEY,
                provider="qwen",
                supports_reasoning_effort=False,
            ),
            ModelEntry(
                "kimi",
                "Kimi",
                "kimi-k2-0905-preview",
                "https://api.moonshot.example.test/v1",
                KIMI_KEY,
                provider="kimi",
                supports_reasoning_effort=False,
            ),
        ),
    )


def _answer_model() -> FakeModel:
    """直接回答一句的假模型。"""
    return FakeModel(
        [
            [
                StreamItem(kind="text", text="好的。"),
                StreamItem(kind="end", usage=make_usage(6, 3), finish_reason="stop"),
            ]
        ]
    )


def _get_json(url: str) -> Any:
    """GET 并解析任意形状的 JSON（/api/models 返回数组）。"""
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def _get_text(url: str) -> str:
    """GET 并返回原始文本。"""
    with urllib.request.urlopen(url, timeout=10) as response:
        return str(response.read().decode("utf-8"))


def _make_app(tmp_path: Path, model: FakeModel) -> tuple[WebApp, list[Config]]:
    """用记录入参的假模型工厂构造 WebApp。"""
    seen: list[Config] = []

    def factory(config: Config) -> ModelProtocol:
        seen.append(config)
        return model

    callback: Callable[[Config], ModelProtocol] = factory
    app = WebApp(
        _config(tmp_path),
        db_path=tmp_path / "agent.db",
        auto_confirm=True,
        model_factory=callback,
    )
    return app, seen


def test_models_endpoint_lists_entries_without_secrets(tmp_path: Path) -> None:
    """GET /api/models 返回条目数组：主模型第一项，只含四个字段，不含地址与密钥。"""
    app, _seen = _make_app(tmp_path, _answer_model())
    with _Server(app) as server:
        with urllib.request.urlopen(
            f"{server.base_url}/api/models", timeout=10
        ) as response:
            raw = response.read().decode("utf-8")
        payload = json.loads(raw)
    assert isinstance(payload, list)
    assert [item["name"] for item in payload] == ["default", "qwen", "kimi"]
    assert payload[0] == {
        "name": "default",
        "display_name": "主模型",
        "model": "fake-model",
        "provider": "default",
    }
    assert payload[1] == {
        "name": "qwen",
        "display_name": "通义千问",
        "model": "qwen-plus",
        "provider": "qwen",
    }
    for item in payload:
        assert set(item) == {"name", "display_name", "model", "provider"}
    assert QWEN_KEY not in raw
    assert KIMI_KEY not in raw
    assert DEFAULT_KEY not in raw
    assert "base_url" not in raw


def test_models_endpoint_without_entries_synthesizes_primary(tmp_path: Path) -> None:
    """配置里没有条目（如测试直接构造 Config）时仍返回主模型条目。"""
    app = WebApp(
        Config(model="solo", base_url="http://127.0.0.1/v1", api_key="k"),
        db_path=tmp_path / "agent.db",
    )
    with _Server(app) as server:
        payload = _get_json(f"{server.base_url}/api/models")
    assert payload == [
        {
            "name": "default",
            "display_name": "主模型",
            "model": "solo",
            "provider": "default",
        }
    ]


def test_chat_with_model_name_switches_provider_entry(tmp_path: Path) -> None:
    """请求体 model 命中条目名称时，模型工厂收到该厂商的模型、地址、密钥与能力。"""
    app, seen = _make_app(tmp_path, _answer_model())
    with _Server(app) as server:
        events = _chat(
            server.base_url,
            {"prompt": "你好", "session_id": "web-qwen", "model": "qwen"},
        )
        assert [event["type"] for event in events][:1] == ["session"]
        assert any(event["type"] == "done" for event in events)
        sessions = _request_json(f"{server.base_url}/api/sessions")["sessions"]
    assert seen[0].model == "qwen-plus"
    assert seen[0].base_url == "https://dashscope.example.test/v1"
    assert seen[0].api_key == QWEN_KEY
    assert seen[0].supports_reasoning_effort is False
    assert sessions[0]["model"] == "qwen-plus"


def test_chat_without_model_uses_default_entry(tmp_path: Path) -> None:
    """缺省 model 时使用默认配置（主模型）。"""
    app, seen = _make_app(tmp_path, _answer_model())
    with _Server(app) as server:
        _chat(server.base_url, {"prompt": "你好", "session_id": "web-default"})
    assert seen[0].model == "fake-model"
    assert seen[0].base_url == "http://127.0.0.1/v1"
    assert seen[0].api_key == DEFAULT_KEY
    assert seen[0].supports_reasoning_effort is True


def test_chat_with_unknown_model_keeps_legacy_override(tmp_path: Path) -> None:
    """未命中条目名称的 model 按自定义模型名覆盖主模型，地址与密钥沿用默认配置。"""
    app, seen = _make_app(tmp_path, _answer_model())
    with _Server(app) as server:
        _chat(
            server.base_url,
            {"prompt": "你好", "session_id": "web-custom", "model": "x"},
        )
    assert seen[0].model == "x"
    assert seen[0].base_url == "http://127.0.0.1/v1"
    assert seen[0].api_key == DEFAULT_KEY


def test_resolve_model_directly(tmp_path: Path) -> None:
    """resolve_model：空名称原样返回；条目名称切换整条；其它按自定义模型名覆盖。"""
    app, _seen = _make_app(tmp_path, _answer_model())
    config = app.config
    assert app.resolve_model(config, "  ") is config
    kimi = app.resolve_model(config, "KIMI")
    assert kimi.model == "kimi-k2-0905-preview"
    assert kimi.api_key == KIMI_KEY
    custom = app.resolve_model(config, "my-model")
    assert custom.model == "my-model"
    assert custom.api_key == DEFAULT_KEY


def test_config_payload_keeps_model_ids_for_compatibility(tmp_path: Path) -> None:
    """/api/config 的 models 仍为模型名列表（含主模型与默认候选），且不含密钥。"""
    app, _seen = _make_app(tmp_path, _answer_model())
    payload = app.config_payload()
    assert payload["model"] == "fake-model"
    assert "fake-model" in payload["models"]
    assert "deepseek-flash" in payload["models"]
    assert QWEN_KEY not in json.dumps(payload)


def test_setup_rebuilds_primary_entry_and_keeps_alternates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """保存设置后 default 条目按新模型重建，备用厂商条目保持不变。"""
    monkeypatch.setenv("TTG_HOME", str(tmp_path))
    app, _seen = _make_app(tmp_path, _answer_model())
    with _Server(app) as server:
        result = _request_json(
            f"{server.base_url}/api/setup",
            {
                "model": "new-main",
                "base_url": "https://new.example.test",
                "api_key": "new-key",
                "thinking": "high",
                "mode": "workspace",
            },
        )
        assert result["ok"] is True
        payload = _get_json(f"{server.base_url}/api/models")
    assert [item["name"] for item in payload] == ["default", "qwen", "kimi"]
    assert payload[0]["model"] == "new-main"
    assert payload[1]["model"] == "qwen-plus"
    assert app.config.model == "new-main"
    assert app.config.models[0].base_url == "https://new.example.test"
    assert app.config.models[0].api_key == "new-key"
    assert app.config.models[2].api_key == KIMI_KEY


@pytest.mark.parametrize("path", ["/api/models", "/api/config"])
def test_get_endpoints_never_expose_keys(tmp_path: Path, path: str) -> None:
    """两个 GET 接口的原始响应都不含任何厂商密钥。"""
    app, _seen = _make_app(tmp_path, _answer_model())
    with _Server(app) as server:
        raw = _get_text(f"{server.base_url}{path}")
    for secret in (QWEN_KEY, KIMI_KEY, DEFAULT_KEY):
        assert secret not in raw
