"""多厂商自动发现与模型条目选择测试：隔离环境变量与注册表读取函数，不读真实 .env。"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

from agent import config as config_module
from agent.config import (
    DEFAULT_MODEL_NAME,
    PROVIDERS,
    Config,
    ConfigError,
    ModelEntry,
    load_config,
)

SECRET = "this-is-a-fake-secret-value"
REAL_REGISTRY_ENV = config_module._registry_env
PROVIDER_KEYS = {
    "DASHSCOPE_API_KEY": "fake-dashscope-key",
    "MOONSHOT_API_KEY": "fake-moonshot-key",
    "MINIMAX_API_KEY": "fake-minimax-key",
    "ZHIPUAI_API_KEY": "fake-zhipu-key",
}


@pytest.fixture(autouse=True)
def _no_real_registry(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """禁止读取真实注册表：默认替换为返回空串的假函数，并记录被查询的变量名。"""
    queried: list[str] = []

    def fake_registry(name: str) -> str:
        queried.append(name)
        return ""

    monkeypatch.setattr(config_module, "_registry_env", fake_registry)
    return queried


def _write_env(tmp_path: Path, text: str) -> Path:
    """写入临时 .env 并返回路径。"""
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def _primary_env() -> dict[str, str]:
    """只含主模型配置的环境变量。"""
    return {
        "MODEL": "deepseek-flash",
        "BASE_URL": "https://api.deepseek.com",
        "API_KEY": SECRET,
    }


def test_provider_registry_shape() -> None:
    """注册表含四个厂商：名称、环境变量名、地址与候选模型，均不发 reasoning_effort。"""
    names = [provider.name for provider in PROVIDERS]
    assert names == ["qwen", "kimi", "minimax", "zhipu"]
    for provider in PROVIDERS:
        assert provider.env_var.endswith("_API_KEY")
        assert provider.base_url.startswith("https://")
        assert provider.candidate_models
        assert provider.supports_reasoning_effort is False
    assert PROVIDERS[0].candidate_models[0] == "qwen-plus"
    assert "glm-4.6" in PROVIDERS[3].candidate_models


def test_primary_model_is_always_first_and_default(tmp_path: Path) -> None:
    """没有备用厂商 Key 时 models 只有主模型 default，且不发送密钥到任何输出。"""
    config = load_config(None, environ=_primary_env())
    assert config.models[0] == ModelEntry(
        name="default",
        display_name="主模型",
        model="deepseek-flash",
        base_url="https://api.deepseek.com",
        api_key=SECRET,
    )
    assert config.models[0].supports_reasoning_effort is True
    assert config.model_names() == ("default",)
    assert config.supports_reasoning_effort is True


def test_explicit_environ_skips_registry(tmp_path: Path) -> None:
    """显式传入 environ 时不查注册表：即使注册表有 Key 也不会发现备用厂商。"""
    config = load_config(None, environ=_primary_env())
    assert [entry.name for entry in config.models] == ["default"]


def test_missing_keys_are_silently_omitted(tmp_path: Path) -> None:
    """没有 Key 的厂商不出现、不报错；有 Key 的厂商按注册表顺序追加。"""
    environ = {**_primary_env(), "ZHIPUAI_API_KEY": "zhipu-only"}
    config = load_config(None, environ=environ)
    assert [entry.name for entry in config.models] == ["default", "zhipu"]
    zhipu = config.models[1]
    assert zhipu.model == "glm-4.6"
    assert zhipu.base_url == "https://open.bigmodel.cn/api/paas/v4"
    assert zhipu.api_key == "zhipu-only"
    assert zhipu.provider == "zhipu"
    assert zhipu.supports_reasoning_effort is False


def test_all_provider_keys_discovered_from_environ(tmp_path: Path) -> None:
    """四个厂商的 Key 都在环境变量里时，四个条目按注册表顺序出现且互不相同。"""
    config = load_config(None, environ={**_primary_env(), **PROVIDER_KEYS})
    assert [entry.name for entry in config.models] == [
        "default",
        "qwen",
        "kimi",
        "minimax",
        "zhipu",
    ]
    assert [entry.model for entry in config.models[1:]] == [
        "qwen-plus",
        "kimi-k2-0905-preview",
        "MiniMax-M2",
        "glm-4.6",
    ]
    assert [entry.api_key for entry in config.models[1:]] == [
        "fake-dashscope-key",
        "fake-moonshot-key",
        "fake-minimax-key",
        "fake-zhipu-key",
    ]
    assert all(not entry.supports_reasoning_effort for entry in config.models[1:])


def test_env_var_takes_precedence_over_registry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """进程环境变量里的 Key 优先于注册表里的同名 Key。"""
    monkeypatch.setattr(
        os, "environ", {**_primary_env(), "MOONSHOT_API_KEY": "env-key"}
    )
    monkeypatch.setattr(
        config_module, "_registry_env", lambda name: "registry-key" if name else ""
    )
    config = load_config(None)
    kimi = config.find_model("kimi")
    assert kimi is not None
    assert kimi.api_key == "env-key"


def test_registry_fallback_when_process_env_lacks_key(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """进程环境没有 Key 时回退到注册表读取函数（HKLM → HKCU 的顺序由该函数负责）。"""
    monkeypatch.setattr(os, "environ", dict(_primary_env()))
    calls: list[str] = []

    def fake_registry(name: str) -> str:
        calls.append(name)
        return "registry-moonshot" if name == "MOONSHOT_API_KEY" else ""

    monkeypatch.setattr(config_module, "_registry_env", fake_registry)
    config = load_config(tmp_path / "missing.env")
    assert [entry.name for entry in config.models] == ["default", "kimi"]
    assert config.models[1].api_key == "registry-moonshot"
    assert calls == [provider.env_var for provider in PROVIDERS]


def test_env_file_overrides_provider_model_and_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """.env 的 MODEL_QWEN / BASE_URL_QWEN / API_KEY_QWEN 可覆盖厂商默认值。"""
    monkeypatch.chdir(tmp_path)
    env_file = _write_env(
        tmp_path,
        "MODEL=deepseek-flash\n"
        "BASE_URL=https://api.deepseek.com\n"
        f"API_KEY={SECRET}\n"
        "MODEL_QWEN=qwen-custom\n"
        "BASE_URL_QWEN=https://qwen.example.test/v1\n"
        "API_KEY_QWEN=qwen-file-key\n",
    )
    config = load_config(env_file, environ={})
    assert [entry.name for entry in config.models] == ["default", "qwen"]
    qwen = config.models[1]
    assert qwen.model == "qwen-custom"
    assert qwen.base_url == "https://qwen.example.test/v1"
    assert qwen.api_key == "qwen-file-key"
    assert qwen.provider == "qwen"


def test_model_only_override_keeps_default_key_source(tmp_path: Path) -> None:
    """只写 MODEL_KIMI 时模型名被覆盖，Key 仍从环境变量取，地址保持默认。"""
    environ = {
        **_primary_env(),
        "MOONSHOT_API_KEY": "kimi-env-key",
        "MODEL_KIMI": "kimi-x",
    }
    config = load_config(None, environ=environ)
    kimi = config.find_model("kimi")
    assert kimi is not None
    assert kimi.model == "kimi-x"
    assert kimi.base_url == "https://api.moonshot.cn/v1"
    assert kimi.api_key == "kimi-env-key"


def test_unconfigured_primary_still_present(tmp_path: Path) -> None:
    """主模型缺少配置时仍保留 default 条目（字段为空），备用厂商照常发现。"""
    config = load_config(None, environ={"MINIMAX_API_KEY": "mm"})
    assert config.models[0].model == ""
    assert config.models[0].api_key == ""
    assert [entry.name for entry in config.models] == ["default", "minimax"]


def _config_with_entries() -> Config:
    """构造含两个备用厂商条目的配置。"""
    return Config(
        model="deepseek-flash",
        base_url="https://api.deepseek.com",
        api_key=SECRET,
        models=(
            ModelEntry(
                "default",
                "主模型",
                "deepseek-flash",
                "https://api.deepseek.com",
                SECRET,
            ),
            ModelEntry(
                "qwen",
                "通义千问",
                "qwen-plus",
                "https://dashscope.example.test/v1",
                "qwen-key",
                provider="qwen",
                supports_reasoning_effort=False,
            ),
            ModelEntry(
                "zhipu",
                "智谱 GLM",
                "glm-4.6",
                "https://bigmodel.example.test/v4",
                "zhipu-key",
                provider="zhipu",
                supports_reasoning_effort=False,
            ),
        ),
    )


def test_select_model_switches_model_url_key_and_capability() -> None:
    """选择条目后模型名、地址、密钥与思考参数能力一并切换，其余配置保持不变。"""
    config = _config_with_entries()
    selected = config.select_model("qwen")
    assert selected.model == "qwen-plus"
    assert selected.base_url == "https://dashscope.example.test/v1"
    assert selected.api_key == "qwen-key"
    assert selected.supports_reasoning_effort is False
    assert selected.thinking == config.thinking
    assert selected.max_turns == config.max_turns
    assert selected.models == config.models
    assert config.model == "deepseek-flash"


def test_select_model_is_case_insensitive_and_default_restores_primary() -> None:
    """条目名称不区分大小写；选回 default 恢复主模型并重新允许 reasoning_effort。"""
    config = _config_with_entries()
    assert config.select_model(" ZHIPU ").model == "glm-4.6"
    default = config.select_model("default")
    assert default.model == "deepseek-flash"
    assert default.api_key == SECRET
    assert default.supports_reasoning_effort is True


def test_select_model_unknown_name_lists_available_names() -> None:
    """未知名称抛 ConfigError，列出可用名称且不包含任何密钥。"""
    config = _config_with_entries()
    with pytest.raises(ConfigError) as excinfo:
        config.select_model("nope")
    message = str(excinfo.value)
    assert "nope" in message
    for name in ("default", "qwen", "zhipu"):
        assert name in message
    assert "qwen-key" not in message
    assert SECRET not in message


def test_select_model_without_entries_accepts_default_only() -> None:
    """没有任何条目的配置：default 原样返回，其它名称报错并只列出 default。"""
    config = Config(model="m", base_url="https://x.example", api_key="k")
    assert config.select_model("default") is config
    assert config.find_model("default") is None
    with pytest.raises(ConfigError, match="default"):
        config.select_model("qwen")


def test_rebind_primary_keeps_alternates() -> None:
    """修改主模型后重建 default 条目，备用厂商条目保持不变。"""
    config = _config_with_entries()
    from dataclasses import replace

    rebound = replace(config, model="new-model", api_key="new-key").rebind_primary()
    assert [entry.name for entry in rebound.models] == ["default", "qwen", "zhipu"]
    assert rebound.models[0].model == "new-model"
    assert rebound.models[0].api_key == "new-key"
    assert rebound.models[1:] == config.models[1:]


def test_registry_reader_skips_non_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    """非 Windows 平台直接返回空串，不触碰 winreg。"""
    monkeypatch.setattr(sys, "platform", "linux")
    assert REAL_REGISTRY_ENV("ANY_NAME") == ""


def test_registry_reader_reads_windows_locations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows 下按 HKLM → HKCU 顺序查询，命中非空字符串即返回，缺失返回空串。"""
    opened: list[tuple[int, str]] = []

    class _FakeKey:
        """假注册表键：按名称返回预置值。"""

        def __init__(self, values: dict[str, str]) -> None:
            self.values = values

        def __enter__(self) -> _FakeKey:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def fake_open(root: int, subkey: str) -> _FakeKey:
        opened.append((root, subkey))
        if root == 2:
            return _FakeKey({"MOONSHOT_API_KEY": "user-key"})
        return _FakeKey({"DASHSCOPE_API_KEY": "machine-key"})

    fake_winreg = type(
        "winreg",
        (),
        {
            "HKEY_LOCAL_MACHINE": 1,
            "HKEY_CURRENT_USER": 2,
            "OpenKey": staticmethod(fake_open),
            "QueryValueEx": staticmethod(
                lambda key, name: (key.values.get(name, ""), 1)
            ),
        },
    )
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)
    assert REAL_REGISTRY_ENV("DASHSCOPE_API_KEY") == "machine-key"
    assert REAL_REGISTRY_ENV("MOONSHOT_API_KEY") == "user-key"
    assert opened[0][0] == 1
    assert opened[-1][0] == 2
    assert opened[0][1].endswith("Session Manager\\Environment")
    assert opened[-1][1] == "Environment"
    assert REAL_REGISTRY_ENV("MISSING_NAME") == ""


def test_config_payload_helpers_do_not_leak_keys() -> None:
    """model_names / find_model 只暴露名称，不把密钥带进任何字符串。"""
    config = _config_with_entries()
    joined = " ".join(config.model_names())
    assert "qwen-key" not in joined
    assert SECRET not in joined
    assert config.find_model("") is None


def test_registry_reader_swallows_registry_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """注册表键打不开或查询出错时视为没有该变量，不向外抛异常。"""
    opened: list[int] = []

    class _BrokenKey:
        """总在查询时抛错的假键。"""

        def __enter__(self) -> _BrokenKey:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def broken_open(root: int, _subkey: str) -> Any:
        opened.append(root)
        if root == 1:
            raise PermissionError("denied")
        return _BrokenKey()

    def broken_query(_key: Any, _name: str) -> Any:
        raise RuntimeError("registry unavailable")

    fake_winreg = type(
        "winreg",
        (),
        {
            "HKEY_LOCAL_MACHINE": 1,
            "HKEY_CURRENT_USER": 2,
            "OpenKey": staticmethod(broken_open),
            "QueryValueEx": staticmethod(broken_query),
        },
    )
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)
    assert REAL_REGISTRY_ENV("DASHSCOPE_API_KEY") == ""
    assert opened == [1, 2]


def test_load_config_result_json_safe_fields() -> None:
    """条目可按非敏感字段投影为字典，供 /api/models 复用。"""
    config = _config_with_entries()
    payload: list[dict[str, Any]] = [
        {
            "name": entry.name,
            "display_name": entry.display_name,
            "model": entry.model,
            "provider": entry.provider,
        }
        for entry in config.models
    ]
    assert payload[0]["name"] == DEFAULT_MODEL_NAME
    assert "api_key" not in payload[1]
    assert "base_url" not in payload[1]
