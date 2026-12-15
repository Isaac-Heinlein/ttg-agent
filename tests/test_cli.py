"""单次任务命令行回归（P1→P2a）：注入假配置与假模型，不读真实 .env、不发起网络。"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeModel, make_usage

import agent.__main__ as cli
from agent.config import Config, ConfigError
from agent.loop import ModelProtocol
from agent.model import ModelError, StreamItem, ToolCall

TEST_API_KEY = "test-secret-key"
SESSION_PATTERN = re.compile(r"会话：([0-9a-f]{12})")


@pytest.fixture(autouse=True)
def isolate_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """把每个测试的工作目录固定到 tmp_path，避免在项目根生成 data/agent.db。"""
    monkeypatch.chdir(tmp_path)


def make_config(
    tmp_path: Path,
    *,
    model: str = "fake-model",
    base_url: str = "https://example.test",
    api_key: str = TEST_API_KEY,
    thinking: str = "high",
) -> Config:
    """构造测试配置：工作区指向 tmp_path，默认使用假模型与测试密钥。"""
    return Config(
        model=model,
        base_url=base_url,
        api_key=api_key,
        thinking=thinking,
        mode="workspace",
        workspace=tmp_path,
    )


def install_load_config(
    monkeypatch: pytest.MonkeyPatch, config: Config
) -> list[dict[str, Any]]:
    """替换 CLI 的 load_config，返回每次调用的 thinking/mode 参数记录。"""
    load_calls: list[dict[str, Any]] = []

    def fake_load_config(
        *, thinking: str | None = None, mode: str | None = None
    ) -> Config:
        load_calls.append({"thinking": thinking, "mode": mode})
        return config

    monkeypatch.setattr(cli, "load_config", fake_load_config)
    return load_calls


def install_fakes(
    monkeypatch: pytest.MonkeyPatch,
    config: Config,
    model: ModelProtocol,
) -> tuple[list[dict[str, Any]], list[Config]]:
    """替换 load_config 与 ModelAdapter，返回 load_config 调用与适配器入参记录。"""
    load_calls = install_load_config(monkeypatch, config)
    adapter_configs: list[Config] = []

    def fake_model_adapter(cfg: Config) -> ModelProtocol:
        adapter_configs.append(cfg)
        return model

    monkeypatch.setattr(cli, "ModelAdapter", fake_model_adapter)
    return load_calls, adapter_configs


class RaisingModel:
    """首次请求即抛出预设异常的假模型，用于覆盖 CLI 的错误输出路径。"""

    def __init__(self, error: Exception) -> None:
        """保存要抛出的异常并初始化请求记录。"""
        self.error = error
        self.calls: list[list[dict[str, Any]]] = []

    async def stream(
        self,
        messages: list[dict[str, Any]],
        tool_schemas: list[dict[str, Any]],
    ) -> AsyncIterator[StreamItem]:
        """记录请求后立即抛出预设异常，保持异步生成器形态。"""
        self.calls.append(deepcopy(messages))
        raise self.error
        yield StreamItem(kind="end")


def test_direct_answer_returns_zero_and_prints_answer(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """直接回答：退出码 0，输出会话编号、流式正文、done 信息与最终回答，不泄露密钥。"""
    config = make_config(tmp_path)
    model = FakeModel(
        [
            [
                StreamItem(kind="text", text="你好，"),
                StreamItem(kind="text", text="我是测试助手。"),
                StreamItem(kind="end", usage=make_usage(12, 8), finish_reason="stop"),
            ]
        ]
    )
    load_calls, adapter_configs = install_fakes(monkeypatch, config, model)

    exit_code = cli.main(["你好"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert SESSION_PATTERN.search(captured.out) is not None
    assert "回答：" in captured.out
    assert "你好，我是测试助手。" in captured.out
    assert "[用量] prompt=12 completion=8 total=20" in captured.out
    assert "[完成]" in captured.out
    assert "reason=completed" in captured.out
    assert "轮次=1" in captured.out
    assert "tokens: prompt=12 completion=8 total=20" in captured.out
    assert "最终回答：" in captured.out
    assert "你好，我是测试助手。" in captured.out.split("最终回答：")[-1]
    assert captured.out.index("会话：") < captured.out.index("[完成]")
    assert captured.err == ""
    assert TEST_API_KEY not in captured.out + captured.err
    assert "sk-" not in captured.out + captured.err
    assert load_calls == [{"thinking": None, "mode": None}]
    assert adapter_configs == [config]
    assert (tmp_path / "data" / "agent.db").exists()
    assert len(model.calls) == 1
    assert model.calls[0][0]["role"] == "system"
    assert model.calls[0][-1] == {"role": "user", "content": "你好"}
    assert {
        "now",
        "calculator",
        "file_read",
        "file_write",
        "fetch_url",
        "sql_query",
        "shell",
    } <= {schema["function"]["name"] for schema in model.tool_schemas[0]}


def test_calculator_tool_call_prints_tool_and_final_answer(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """一次工具调用：执行 calculator，打印调用/结果/后续回答，两轮后 done。"""
    config = make_config(tmp_path)
    model = FakeModel(
        [
            [
                StreamItem(kind="text", text="我来计算。"),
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
                StreamItem(kind="text", text="123*456 的结果是 56088。"),
                StreamItem(kind="end", usage=make_usage(30, 12), finish_reason="stop"),
            ],
        ]
    )
    install_fakes(monkeypatch, config, model)

    exit_code = cli.main(["用 calculator 算 123*456，然后告诉我结果"])

    captured = capsys.readouterr()
    out = captured.out
    assert exit_code == 0
    assert SESSION_PATTERN.search(out) is not None
    assert "调用工具 calculator" in out
    assert '"expression": "123*456"' in out
    assert "calculator 成功" in out
    assert "56088" in out
    assert "123*456 的结果是 56088。" in out
    assert "最终回答：" in out
    assert "123*456 的结果是 56088。" in out.split("最终回答：")[-1]
    assert "reason=completed" in out
    assert "轮次=2" in out
    assert "prompt=50 completion=22 total=72" in out
    assert out.index("会话：") < out.index("调用工具 calculator")
    assert out.index("调用工具 calculator") < out.index("calculator 成功")
    assert out.index("calculator 成功") < out.index("最终回答：")
    assert captured.err == ""
    assert TEST_API_KEY not in out + captured.err
    assert "sk-" not in out + captured.err
    assert (tmp_path / "data" / "agent.db").exists()
    assert len(model.calls) == 2
    second_messages = model.calls[1]
    assistant_messages = [
        message for message in second_messages if message.get("role") == "assistant"
    ]
    assert assistant_messages, "第二轮请求应包含上一轮助手消息"
    tool_calls = assistant_messages[0]["tool_calls"]
    assert tool_calls[0]["id"] == "call_1"
    assert tool_calls[0]["function"]["name"] == "calculator"
    tool_messages = [
        message for message in second_messages if message.get("role") == "tool"
    ]
    assert tool_messages == [
        {"role": "tool", "tool_call_id": "call_1", "content": "56088"}
    ]
    assert model.script == []


@pytest.mark.parametrize("level", ["low", "high", "max"])
def test_thinking_flag_is_forwarded_to_load_config(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    level: str,
) -> None:
    """--thinking 的取值原样传给 load_config，并进入模型适配器配置。"""
    config = make_config(tmp_path, thinking=level)
    model = FakeModel(
        [
            [
                StreamItem(kind="text", text="好的。"),
                StreamItem(kind="end", usage=make_usage(), finish_reason="stop"),
            ]
        ]
    )
    load_calls, adapter_configs = install_fakes(monkeypatch, config, model)

    exit_code = cli.main(["你好", "--thinking", level])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert SESSION_PATTERN.search(captured.out) is not None
    assert load_calls == [{"thinking": level, "mode": None}]
    assert adapter_configs == [config]
    assert adapter_configs[0].thinking == level
    assert "最终回答：" in captured.out
    assert captured.err == ""


@pytest.mark.parametrize(
    ("overrides", "missing_name"),
    [
        ({"api_key": ""}, "API_KEY"),
        ({"model": ""}, "MODEL"),
        ({"base_url": ""}, "BASE_URL"),
    ],
)
def test_missing_required_config_reports_config_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    overrides: dict[str, str],
    missing_name: str,
) -> None:
    """缺少必需配置时由 Agent 报 config_error，退出码非零且不请求模型。"""
    config = make_config(tmp_path, **overrides)
    model = FakeModel(
        [[StreamItem(kind="end", usage=make_usage(), finish_reason="stop")]]
    )
    install_fakes(monkeypatch, config, model)

    exit_code = cli.main(["任务"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "[错误]" in captured.err
    assert "config_error" in captured.err
    assert missing_name in captured.err
    assert captured.out == ""
    assert "会话：" not in captured.out
    assert "最终回答：" not in captured.out
    assert "[完成]" not in captured.out
    assert model.calls == []
    assert TEST_API_KEY not in captured.out + captured.err
    assert "sk-" not in captured.out + captured.err


def test_missing_api_key_with_real_model_adapter_reports_config_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """真实 ModelAdapter 缺 API_KEY 时抛 config_error，main 打印到 stderr 并返回 1。"""
    config = make_config(tmp_path, api_key="")
    install_load_config(monkeypatch, config)

    exit_code = cli.main(["任务"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "[错误]" in captured.err
    assert "config_error" in captured.err
    assert "API_KEY" in captured.err
    assert captured.out == ""
    assert "最终回答：" not in captured.out
    assert "sk-" not in captured.out + captured.err
    assert not (tmp_path / "data" / "agent.db").exists()


def test_config_error_from_load_config_prints_error_and_returns_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """load_config 抛 ConfigError 时打印 config_error 到 stderr，不构造模型。"""

    def fake_load_config(
        *, thinking: str | None = None, mode: str | None = None
    ) -> Config:
        raise ConfigError(f"THINKING 取值无效：{thinking!r}（可选：low/high/max）")

    def fail_model_adapter(config: Config) -> ModelProtocol:
        raise AssertionError("配置出错时不应构造模型适配器")

    monkeypatch.setattr(cli, "load_config", fake_load_config)
    monkeypatch.setattr(cli, "ModelAdapter", fail_model_adapter)

    exit_code = cli.main(["任务", "--thinking", "low"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "[错误]" in captured.err
    assert "config_error" in captured.err
    assert "THINKING 取值无效" in captured.err
    assert captured.out == ""
    assert "最终回答：" not in captured.out
    assert not (tmp_path / "data" / "agent.db").exists()


def test_model_error_event_prints_error_and_returns_one(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """模型抛 ModelError 时输出 model_error 到 stderr，退出码 1，且密钥被脱敏。"""
    config = make_config(tmp_path)
    model = RaisingModel(
        ModelError("model_error", f"上游服务错误，token={TEST_API_KEY}")
    )
    install_fakes(monkeypatch, config, model)

    exit_code = cli.main(["任务"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert SESSION_PATTERN.search(captured.out) is not None
    assert "model_error" in captured.err
    assert "上游服务错误" in captured.err
    assert "***" in captured.err
    assert TEST_API_KEY not in captured.out + captured.err
    assert "思考中" in captured.out
    assert "[完成]" not in captured.out
    assert "最终回答：" not in captured.out


def test_unexpected_model_exception_returns_internal_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """模型抛未预期异常时循环兜底为 internal_error，CLI 返回非零。"""
    config = make_config(tmp_path)
    model = RaisingModel(RuntimeError("意外崩溃"))
    install_fakes(monkeypatch, config, model)

    exit_code = cli.main(["任务"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert SESSION_PATTERN.search(captured.out) is not None
    assert "internal_error" in captured.err
    assert "RuntimeError" in captured.err
    assert "意外崩溃" in captured.err
    assert "[完成]" not in captured.out
    assert "最终回答：" not in captured.out


def test_missing_prompt_exits_with_argparse_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """既无任务文本也无 --list/--show 时 argparse 报参数错误（P2a 退出码 2）。"""

    def fail_load_config(
        *, thinking: str | None = None, mode: str | None = None
    ) -> Config:
        raise AssertionError("参数解析失败时不应读取配置")

    monkeypatch.setattr(cli, "load_config", fail_load_config)

    with pytest.raises(SystemExit) as excinfo:
        cli.main([])

    captured = capsys.readouterr()
    assert excinfo.value.code == 2
    assert "usage:" in captured.err
    assert "任务文本" in captured.err
    assert "P2b" in captured.err
    assert captured.out == ""


def test_invalid_thinking_choice_is_rejected_by_argparse(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--thinking 只接受 low/high/max，非法取值由 argparse 拒绝（退出码 2）。"""

    def fail_load_config(
        *, thinking: str | None = None, mode: str | None = None
    ) -> Config:
        raise AssertionError("参数解析失败时不应读取配置")

    monkeypatch.setattr(cli, "load_config", fail_load_config)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["任务", "--thinking", "ultra"])

    captured = capsys.readouterr()
    assert excinfo.value.code == 2
    assert "ultra" in captured.err
    assert "--thinking" in captured.err
    assert captured.out == ""


def test_invalid_mode_choice_is_rejected_by_argparse(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--mode 只接受 read-only/workspace/full，非法取值由 argparse 拒绝（退出码 2）。"""

    def fail_load_config(
        *, thinking: str | None = None, mode: str | None = None
    ) -> Config:
        raise AssertionError("参数解析失败时不应读取配置")

    monkeypatch.setattr(cli, "load_config", fail_load_config)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["任务", "--mode", "admin"])

    captured = capsys.readouterr()
    assert excinfo.value.code == 2
    assert "admin" in captured.err
    assert "--mode" in captured.err
    assert captured.out == ""


@pytest.mark.parametrize(
    ("argv", "expected_thinking"),
    [
        (["你好"], "high"),
        (["你好", "--thinking", "low"], "low"),
    ],
)
def test_cli_reads_tmp_env_file_and_applies_thinking_override(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    argv: list[str],
    expected_thinking: str,
) -> None:
    """用 chdir(tmp_path) 后的临时 .env 走真实 load_config；--thinking 覆盖文件值。"""
    (tmp_path / ".env").write_text(
        "MODEL=tmp-model\n"
        "BASE_URL=https://tmp.example.test\n"
        f"API_KEY={TEST_API_KEY}\n"
        "THINKING=high\n"
        "MODE=workspace\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    for name in (
        "MODEL",
        "BASE_URL",
        "API_KEY",
        "THINKING",
        "MODE",
        "WORKSPACE",
        "SHELL_TIMEOUT",
    ):
        monkeypatch.delenv(name, raising=False)
    model = FakeModel(
        [
            [
                StreamItem(kind="text", text="来自临时配置的回答。"),
                StreamItem(kind="end", usage=make_usage(), finish_reason="stop"),
            ]
        ]
    )
    adapter_configs: list[Config] = []

    def fake_model_adapter(config: Config) -> ModelProtocol:
        adapter_configs.append(config)
        return model

    monkeypatch.setattr(cli, "ModelAdapter", fake_model_adapter)

    exit_code = cli.main(argv)

    captured = capsys.readouterr()
    assert exit_code == 0
    assert SESSION_PATTERN.search(captured.out) is not None
    assert len(adapter_configs) == 1
    used = adapter_configs[0]
    assert used.model == "tmp-model"
    assert used.base_url == "https://tmp.example.test"
    assert used.api_key == TEST_API_KEY
    assert used.thinking == expected_thinking
    assert used.mode == "workspace"
    assert used.shell_timeout == 10.0
    assert used.workspace == (tmp_path / "workspace").resolve()
    assert (tmp_path / "data" / "agent.db").exists()
    assert "来自临时配置的回答。" in captured.out
    assert captured.err == ""
    assert TEST_API_KEY not in captured.out + captured.err
    assert "sk-" not in captured.out + captured.err
