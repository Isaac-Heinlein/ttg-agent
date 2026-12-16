"""首跑配置接口测试：写 .env、空 Key 保留、非法值 400 且不落盘。"""

from __future__ import annotations

import urllib.error
from pathlib import Path

import pytest
from test_web import _request_json, _Server

from agent.config import Config
from agent.web import WebApp


def _empty_app(tmp_path: Path) -> WebApp:
    """构造空配置 WebApp，模拟首跑未配置状态。"""
    return WebApp(
        Config(model="", base_url="", api_key="", workspace=tmp_path / "ws"),
        db_path=tmp_path / "agent.db",
    )


def test_setup_writes_env_and_updates_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Setup 成功后写 .env、配置翻转为已配置；空 Key 保留原值。"""
    monkeypatch.setenv("TTG_HOME", str(tmp_path))
    app = _empty_app(tmp_path)
    with _Server(app) as server:
        before = _request_json(f"{server.base_url}/api/config")
        assert before["configured"] is False
        assert before["env_path"] == str(tmp_path / ".env")
        result = _request_json(
            f"{server.base_url}/api/setup",
            {
                "model": "deepseek-flash",
                "base_url": "https://api.deepseek.com",
                "api_key": "sk-test",
                "thinking": "high",
                "mode": "workspace",
            },
        )
        assert result["ok"] is True
        assert result["config"]["configured"] is True
        env_text = (tmp_path / ".env").read_text(encoding="utf-8")
        assert 'API_KEY="sk-test"' in env_text
        again = _request_json(
            f"{server.base_url}/api/setup",
            {"model": "m2", "base_url": "https://example.com", "api_key": ""},
        )
        assert again["config"]["model"] == "m2"
        assert app.config.api_key == "sk-test"
        assert 'API_KEY="sk-test"' in (tmp_path / ".env").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "body",
    [
        {"model": "", "base_url": "https://x.example", "api_key": "k"},
        {"model": "m", "base_url": "ftp://x", "api_key": "k"},
        {"model": "m", "base_url": "https://x.example", "api_key": ""},
        {
            "model": "m",
            "base_url": "https://x.example",
            "api_key": "k",
            "thinking": "x",
        },
        {"model": "m", "base_url": "https://x.example", "api_key": "k", "mode": "x"},
    ],
)
def test_setup_rejects_bad_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, body: dict[str, str]
) -> None:
    """非法取值返回 400，且不写 .env。"""
    monkeypatch.setenv("TTG_HOME", str(tmp_path))
    app = _empty_app(tmp_path)
    with _Server(app) as server:
        try:
            _request_json(f"{server.base_url}/api/setup", body)
            raise AssertionError("非法配置应返回 400")
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    assert not (tmp_path / ".env").exists()
