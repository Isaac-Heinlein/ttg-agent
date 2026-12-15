"""P2b 命令行入口测试：无任务文本进入 TUI、--session 交互恢复与确认委托。

所有测试都把工作目录固定到临时目录，数据库只落在 tmp_path；模型与 TUI
均用注入的假实现，不调用真实 API。
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import AsyncIterator, Callable, Coroutine
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest

import agent.__main__ as cli
from agent.config import Config
from agent.model import StreamItem
from agent.registry import ToolSpec
from agent.storage import SQLiteStore

TEST_API_KEY = "test-secret-key"


@pytest.fixture(autouse=True)
def isolate_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """把每个测试的工作目录固定到 tmp_path，避免写入项目真实 data/agent.db。"""
    monkeypatch.chdir(tmp_path)


def make_config(
    tmp_path: Path,
    *,
    thinking: str = "high",
    mode: str = "workspace",
) -> Config:
    """构造测试配置：工作区位于 tmp_path，数据库随 cwd 落在 tmp_path/data。"""
    return Config(
        model="fake-model",
        base_url="https://example.test",
        api_key=TEST_API_KEY,
        thinking=thinking,
        mode=mode,
        workspace=(tmp_path / "workspace").resolve(),
    )


def install_config(monkeypatch: pytest.MonkeyPatch, base: Config) -> list[Config]:
    """替换 CLI 的 load_config，记录传入的覆盖参数并返回配置。"""
    calls: list[Config] = []

    def fake_load_config(
        *, thinking: str | None = None, mode: str | None = None
    ) -> Config:
        config = replace(
            base,
            thinking=base.thinking if thinking is None else thinking,
            mode=base.mode if mode is None else mode,
        )
        calls.append(config)
        return config

    monkeypatch.setattr(cli, "load_config", fake_load_config)
    return calls


class DummyModel:
    """只用于占位的假模型，CLI 行为测试不会真正请求它。"""

    def __init__(self, config: Config) -> None:
        """保存配置，便于断言传给模型适配器的参数。"""
        self.config = config
        self.thinking = config.thinking

    def set_thinking(self, level: str) -> None:
        """记录思考档位切换。"""
        self.thinking = level


class FakeTUI:
    """记录构造参数与 run 入参的假 TUI，供 CLI 入口接线测试使用。"""

    instances: ClassVar[list[FakeTUI]] = []
    confirm_answer: ClassVar[bool] = True
    confirm_error: ClassVar[BaseException | None] = None

    def __init__(
        self,
        agent: Any,
        *,
        store: SQLiteStore,
        config: Config,
    ) -> None:
        """保存注入的组件并登记实例。"""
        self.agent = agent
        self.store = store
        self.config = config
        self.confirm_calls: list[tuple[str, dict[str, Any]]] = []
        self.run_session_ids: list[str | None] = []
        FakeTUI.instances.append(self)

    async def ask_confirm(self, spec: ToolSpec, args: dict[str, Any]) -> bool:
        """记录确认请求并返回预设结果（可预设异常验证 fail-closed）。"""
        self.confirm_calls.append((spec.name, dict(args)))
        if FakeTUI.confirm_error is not None:
            raise FakeTUI.confirm_error
        return FakeTUI.confirm_answer

    async def run(self, session_id: str | None = None) -> int:
        """记录恢复的会话编号并返回 0。"""
        self.run_session_ids.append(session_id)
        return 0


@pytest.fixture(autouse=True)
def reset_fake_tui(monkeypatch: pytest.MonkeyPatch) -> None:
    """重置假 TUI 的类状态，并把 CLI 的 TUI 与 ModelAdapter 替换为假实现。"""
    FakeTUI.instances = []
    FakeTUI.confirm_answer = True
    FakeTUI.confirm_error = None
    monkeypatch.setattr(cli, "TUI", FakeTUI)
    monkeypatch.setattr(cli, "ModelAdapter", DummyModel)


def test_no_prompt_enters_tui_and_persists_settings(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """无任务文本时进入 TUI：传入新会话（None），并写入非敏感 setting。"""
    config = make_config(tmp_path)
    install_config(monkeypatch, config)

    assert cli.main([]) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    assert len(FakeTUI.instances) == 1
    tui = FakeTUI.instances[0]
    assert tui.run_session_ids == [None]
    assert tui.agent.config == config
    assert tui.config == config
    db_file = tmp_path / "data" / "agent.db"
    assert db_file.exists()
    with SQLiteStore(db_file) as store:
        assert store.get_setting("model") == "fake-model"
        assert store.get_setting("mode") == "workspace"
        assert store.get_setting("confirm") == "true"
        assert store.get_setting("thinking") == "high"
        assert store.get_setting("max_turns") == "8"
        assert store.get_setting("api_key") is None
    assert TEST_API_KEY not in db_file.read_text(encoding="utf-8", errors="ignore")


def test_session_without_prompt_enters_tui_with_existing_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--session 不带任务文本时进入 TUI，并把会话编号传给 run。"""
    db_file = tmp_path / "data" / "agent.db"
    with SQLiteStore(db_file) as store:
        store.ensure_conversation("abcdef123456", "stored-model")
        store.append_message("abcdef123456", {"role": "user", "content": "历史问题"})
        store.append_message(
            "abcdef123456",
            {"role": "assistant", "content": "历史回答"},
        )
    config = make_config(tmp_path)
    install_config(monkeypatch, config)

    assert cli.main(["--session", "abcdef123456"]) == 0

    assert len(FakeTUI.instances) == 1
    assert FakeTUI.instances[0].run_session_ids == ["abcdef123456"]
    with SQLiteStore(db_file) as store:
        assert [row.id for row in store.list_conversations()] == ["abcdef123456"]
        assert len(store.get_message_rows("abcdef123456")) == 2


def test_session_without_prompt_missing_database_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--session 恢复时库不存在：stderr 报会话不存在、退出 1、不建库也不建 TUI。"""
    config = make_config(tmp_path)
    install_config(monkeypatch, config)

    assert cli.main(["--session", "missing00001"]) == 1

    captured = capsys.readouterr()
    assert "会话不存在：missing00001" in captured.err
    assert FakeTUI.instances == []
    assert not (tmp_path / "data").exists()


def test_session_without_prompt_unknown_id_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--session 恢复时库存在但会话编号未知：退出 1、不写 setting、不建 TUI。"""
    db_file = tmp_path / "data" / "agent.db"
    with SQLiteStore(db_file) as store:
        store.ensure_conversation("existing0001", "stored-model")
        store.append_message("existing0001", {"role": "user", "content": "历史问题"})
    before = db_file.read_bytes()
    config = make_config(tmp_path)
    install_config(monkeypatch, config)

    assert cli.main(["--session", "unknown00001"]) == 1

    captured = capsys.readouterr()
    assert "会话不存在：unknown00001" in captured.err
    assert FakeTUI.instances == []
    assert db_file.read_bytes() == before


def test_session_with_prompt_keeps_single_task_mode(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--session 带任务文本仍走单次续跑路径，不进入 TUI。"""
    db_file = tmp_path / "data" / "agent.db"
    with SQLiteStore(db_file) as store:
        store.ensure_conversation("existing0001", "stored-model")
        store.append_message("existing0001", {"role": "user", "content": "旧问题"})
    config = make_config(tmp_path)
    install_config(monkeypatch, config)
    model_calls: list[list[dict[str, Any]]] = []

    class TaskModel:
        def __init__(self, cfg: Config) -> None:
            """保存配置并记录请求历史。"""
            self.config = cfg
            self.thinking = cfg.thinking
            self.calls = model_calls

        async def stream(
            self,
            messages: list[dict[str, Any]],
            tool_schemas: list[dict[str, Any]],
        ) -> AsyncIterator[StreamItem]:
            """返回一条简单的最终回答。"""
            self.calls.append(messages)
            yield StreamItem(kind="text", text="续跑回答")
            yield StreamItem(kind="end", usage=None, finish_reason="stop")

    monkeypatch.setattr(cli, "ModelAdapter", TaskModel)

    assert cli.main(["--session", "existing0001", "继续任务"]) == 0

    captured = capsys.readouterr()
    assert FakeTUI.instances == []
    assert "会话：existing0001" in captured.out
    assert "续跑回答" in captured.out
    assert len(model_calls) == 1


def test_full_mode_prints_warning_when_entering_tui(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--mode full 进入 TUI 前也向 stderr 打印权限警告。"""
    config = make_config(tmp_path, mode="full")
    install_config(monkeypatch, config)

    assert cli.main(["--mode", "full"]) == 0

    captured = capsys.readouterr()
    assert "权限模式 full" in captured.err
    assert len(FakeTUI.instances) == 1


def test_yes_flag_passes_allow_all_confirm_to_executor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """--yes 时执行器使用恒真确认回调，不调用 TUI.ask_confirm。"""
    config = make_config(tmp_path)
    install_config(monkeypatch, config)

    assert cli.main(["--yes"]) == 0

    tui = FakeTUI.instances[0]
    executor = tui.agent.executor
    spec = ToolSpec(
        name="file_write",
        description="写文件",
        parameters={"type": "object", "properties": {}, "required": []},
        permission="write",
    )
    assert executor.confirm is not None
    assert _run(executor.confirm, spec, {}) is True


def test_default_confirm_delegates_to_tui_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """默认真认回调委托给 TUI.ask_confirm；TUI 抛异常时执行器 fail-closed 拒绝。"""
    config = make_config(tmp_path)
    install_config(monkeypatch, config)
    assert cli.main([]) == 0
    tui = FakeTUI.instances[0]
    executor = tui.agent.executor
    spec = ToolSpec(
        name="file_write",
        description="写文件",
        parameters={"type": "object", "properties": {}, "required": []},
        permission="write",
    )

    assert _run(executor.confirm, spec, {}) is True
    assert tui.confirm_calls == [("file_write", {})]

    FakeTUI.confirm_error = RuntimeError("界面崩溃")
    FakeTUI.confirm_answer = True
    denial = _run(executor._confirm_write, spec, {})
    assert denial is not None
    assert "确认过程失败" in denial


def _run(func: Callable[..., Any], *args: Any) -> Any:
    """同步运行可能返回 awaitable 的回调，供确认回调断言使用。"""
    outcome = func(*args)
    if inspect.isawaitable(outcome):
        return asyncio.run(cast(Coroutine[Any, Any, Any], outcome))
    return outcome
