"""命令行 --model 选择模型的回归测试：注入假配置与假模型，不读真实 .env、不发起网络。"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeModel, StreamItem, make_usage

import agent.__main__ as cli
from agent.config import Config, ModelEntry

TEST_API_KEY = "test-secret-key"
QWEN_KEY = "qwen-test-key"


@pytest.fixture(autouse=True)
def isolate_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """把工作目录固定到 tmp_path，避免在项目根生成 data/agent.db。"""
    monkeypatch.chdir(tmp_path)


def make_config(tmp_path: Path) -> Config:
    """构造含主模型与通义千问条目的配置。"""
    return Config(
        model="fake-model",
        base_url="https://example.test",
        api_key=TEST_API_KEY,
        thinking="high",
        mode="workspace",
        workspace=tmp_path,
        models=(
            ModelEntry(
                "default", "主模型", "fake-model", "https://example.test", TEST_API_KEY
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
        ),
    )


def install_fakes(
    monkeypatch: pytest.MonkeyPatch, config: Config, model: FakeModel
) -> list[Config]:
    """替换 load_config 与 ModelAdapter，返回适配器入参记录。"""
    adapter_configs: list[Config] = []

    def fake_load_config(
        *, thinking: str | None = None, mode: str | None = None
    ) -> Config:
        # 与真实 load_config 一致：显式参数覆盖 .env 中的档位 / 模式
        return replace(
            config,
            thinking=config.thinking if thinking is None else thinking,
            mode=config.mode if mode is None else mode,
        )

    def fake_model_adapter(cfg: Config) -> FakeModel:
        adapter_configs.append(cfg)
        return model

    monkeypatch.setattr(cli, "load_config", fake_load_config)
    monkeypatch.setattr(cli, "ModelAdapter", fake_model_adapter)
    return adapter_configs


def _answer_model() -> FakeModel:
    """直接回答一句的假模型。"""
    return FakeModel(
        [
            [
                StreamItem(kind="text", text="你好。"),
                StreamItem(kind="end", usage=make_usage(4, 2), finish_reason="stop"),
            ]
        ]
    )


def test_model_option_selects_provider_entry(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--model qwen 时适配器收到绑定到通义条目的配置（模型、地址、密钥与能力）。"""
    config = make_config(tmp_path)
    adapter_configs = install_fakes(monkeypatch, config, _answer_model())

    exit_code = cli.main(["你好", "--model", "qwen"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "你好。" in captured.out
    assert captured.err == ""
    assert len(adapter_configs) == 1
    selected = adapter_configs[0]
    assert selected.model == "qwen-plus"
    assert selected.base_url == "https://dashscope.example.test/v1"
    assert selected.api_key == QWEN_KEY
    assert selected.supports_reasoning_effort is False
    assert selected.workspace == tmp_path
    assert selected.models == config.models
    assert QWEN_KEY not in captured.out + captured.err
    assert "qwen-test-key" not in captured.out + captured.err


def test_model_option_unknown_name_reports_config_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """未知名称：退出码 1，stderr 给出 config_error 并列出可用名称，不创建适配器。"""
    config = make_config(tmp_path)
    adapter_configs = install_fakes(monkeypatch, config, _answer_model())

    exit_code = cli.main(["你好", "--model", "nope"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "config_error" in captured.err
    assert "未知模型名称" in captured.err
    assert "nope" in captured.err
    assert "default" in captured.err
    assert "qwen" in captured.err
    assert adapter_configs == []
    assert QWEN_KEY not in captured.err


def test_model_option_is_case_insensitive(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--model QWEN 与 --model qwen 等价。"""
    config = make_config(tmp_path)
    adapter_configs = install_fakes(monkeypatch, config, _answer_model())
    assert cli.main(["你好", "--model", "QWEN"]) == 0
    assert adapter_configs[0].model == "qwen-plus"


def test_model_option_works_with_thinking_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """--model 与 --thinking 可同用：档位覆盖保留，条目的模型与地址生效。"""
    config = make_config(tmp_path)
    adapter_configs = install_fakes(monkeypatch, config, _answer_model())
    assert cli.main(["你好", "--model", "qwen", "--thinking", "low"]) == 0
    assert adapter_configs[0].thinking == "low"
    assert adapter_configs[0].model == "qwen-plus"


def test_model_option_conflicts_with_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """--list 不能与 --model 同用：argparse 退出 2 且不读取配置。"""

    def fail_load_config(**_kwargs: Any) -> Config:
        raise AssertionError("--list 不应读取配置")

    monkeypatch.setattr(cli, "load_config", fail_load_config)
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--list", "--model", "qwen"])
    assert excinfo.value.code == 2


def test_build_parser_has_model_argument() -> None:
    """参数解析器声明 --model，默认 None 表示沿用 .env 的 MODEL。"""
    args = cli.build_parser().parse_args(["你好"])
    assert args.model is None
    args = cli.build_parser().parse_args(["你好", "--model", "kimi"])
    assert args.model == "kimi"
