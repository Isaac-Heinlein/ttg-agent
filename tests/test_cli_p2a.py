"""P2a 命令行单测：会话落盘/查询/续跑、权限模式、写前确认与 settings。

所有会运行任务的测试都通过 autouse fixture 把工作目录固定到 tmp_path，因此
`data/agent.db` 只会落在临时目录；真实 `.env` 用临时文件或 monkeypatch 隔离。
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import FakeModel, make_usage

import agent.__main__ as cli
from agent.config import Config
from agent.executor import Executor
from agent.loop import SYSTEM_PROMPT, ModelProtocol
from agent.model import StreamItem, ToolCall
from agent.registry import ToolRegistry, ToolSpec
from agent.storage import SQLiteStore

TEST_API_KEY = "test-secret-key"
DEMO_DB = Path(__file__).resolve().parents[1] / "data" / "demo.db"
SESSION_PATTERN = re.compile(r"会话：([0-9a-f]{12})")
TIMESTAMP_PATTERN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
FULL_WARNING = (
    "[警告] 权限模式 full：已取消工作区路径与 Shell 白名单限制，"
    "模型可访问本机任意路径，请谨慎使用。"
)


@pytest.fixture(autouse=True)
def isolate_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """把每个测试的工作目录固定到 tmp_path，确保 data/agent.db 落在临时目录。"""
    monkeypatch.chdir(tmp_path)


def make_config(
    tmp_path: Path,
    *,
    model: str = "fake-model",
    base_url: str = "https://example.test",
    api_key: str = TEST_API_KEY,
    thinking: str = "high",
    mode: str = "workspace",
    shell_timeout: float = 10.0,
) -> Config:
    """构造测试配置：工作区为 tmp_path/workspace，数据库随 cwd 落在 tmp_path/data。"""
    return Config(
        model=model,
        base_url=base_url,
        api_key=api_key,
        thinking=thinking,
        mode=mode,
        workspace=(tmp_path / "workspace").resolve(),
        shell_timeout=shell_timeout,
    )


def install_config(
    monkeypatch: pytest.MonkeyPatch,
    base: Config,
) -> list[dict[str, Any]]:
    """替换 CLI 的 load_config：记录参数并按真实优先级应用 thinking/mode 覆盖。"""
    calls: list[dict[str, Any]] = []

    def fake_load_config(
        *, thinking: str | None = None, mode: str | None = None
    ) -> Config:
        calls.append({"thinking": thinking, "mode": mode})
        return replace(
            base,
            thinking=base.thinking if thinking is None else thinking,
            mode=base.mode if mode is None else mode,
        )

    monkeypatch.setattr(cli, "load_config", fake_load_config)
    return calls


def install_model(
    monkeypatch: pytest.MonkeyPatch,
    model: ModelProtocol,
) -> list[Config]:
    """替换 CLI 的 ModelAdapter 为返回固定假模型的工厂，返回适配器入参记录。"""
    adapter_configs: list[Config] = []

    def fake_model_adapter(config: Config) -> ModelProtocol:
        adapter_configs.append(config)
        return model

    monkeypatch.setattr(cli, "ModelAdapter", fake_model_adapter)
    return adapter_configs


class ModelQueue:
    """按 ModelAdapter 构造顺序依次提供 FakeModel，并保留实例与配置记录。"""

    def __init__(self, scripts: list[list[list[StreamItem]]]) -> None:
        """保存每次构造要使用的响应脚本队列。"""
        self._scripts = list(scripts)
        self.models: list[FakeModel] = []
        self.configs: list[Config] = []

    def __call__(self, config: Config) -> ModelProtocol:
        """构造下一个 FakeModel；脚本不足时抛出 AssertionError 便于定位。"""
        if not self._scripts:
            raise AssertionError("ModelQueue 没有更多脚本")
        self.configs.append(config)
        model = FakeModel(self._scripts.pop(0))
        self.models.append(model)
        return model


def install_model_queue(
    monkeypatch: pytest.MonkeyPatch,
    scripts: list[list[list[StreamItem]]],
) -> ModelQueue:
    """把 CLI 的 ModelAdapter 替换为按顺序返回假模型的 ModelQueue 工厂。"""
    queue = ModelQueue(scripts)
    monkeypatch.setattr(cli, "ModelAdapter", queue)
    return queue


def fail_load_config(*, thinking: str | None = None, mode: str | None = None) -> Config:
    """断言当前路径不会读取配置。"""
    raise AssertionError("该路径不应读取配置")


def fail_model_adapter(config: Config) -> ModelProtocol:
    """断言当前路径不会构造模型适配器。"""
    raise AssertionError("该路径不应构造模型适配器")


async def fail_confirm(spec: ToolSpec, args: dict[str, Any]) -> bool:
    """断言当前路径不会请求写前确认。"""
    raise AssertionError("该路径不应请求写前确认")


def text_script(
    text: str,
    *,
    reasoning: str = "",
    usage: dict[str, int] | None = None,
) -> list[StreamItem]:
    """构造一轮“可选推理 + 正文 + end”的假模型响应。"""
    items: list[StreamItem] = []
    if reasoning:
        items.append(StreamItem(kind="reasoning", text=reasoning))
    if text:
        items.append(StreamItem(kind="text", text=text))
    items.append(
        StreamItem(
            kind="end",
            usage=make_usage() if usage is None else usage,
            finish_reason="stop",
        )
    )
    return items


def tool_call_script(
    calls: Sequence[ToolCall],
    *,
    text: str = "",
    reasoning: str = "",
    usage: dict[str, int] | None = None,
) -> list[StreamItem]:
    """构造一轮含工具调用的假模型响应。"""
    items: list[StreamItem] = []
    if reasoning:
        items.append(StreamItem(kind="reasoning", text=reasoning))
    if text:
        items.append(StreamItem(kind="text", text=text))
    items.append(
        StreamItem(
            kind="end",
            tool_calls=list(calls),
            usage=make_usage() if usage is None else usage,
            finish_reason="tool_calls",
        )
    )
    return items


def extract_session_id(output: str) -> str:
    """从 CLI 输出中提取 12 位十六进制会话编号。"""
    match = SESSION_PATTERN.search(output)
    assert match is not None, f"输出中未找到会话编号：{output!r}"
    return match.group(1)


def read_settings(db_file: Path) -> dict[str, str]:
    """读取 setting 表的全部键值（用于核对非敏感项集合）。"""
    connection = sqlite3.connect(db_file)
    try:
        rows = connection.execute("SELECT key, value FROM setting").fetchall()
    finally:
        connection.close()
    return {str(key): str(value) for key, value in rows}


def copy_demo_db(tmp_path: Path) -> Path:
    """把项目 data/demo.db 复制到 tmp_path/data/demo.db，供 CLI 的 sql_query 使用。"""
    target = tmp_path / "data" / "demo.db"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(DEMO_DB.read_bytes())
    return target


def clear_config_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """清空可能干扰真实 load_config 的配置环境变量。"""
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


def write_env_file(tmp_path: Path, **overrides: str) -> Path:
    """写临时 .env：默认含测试用 MODEL/BASE_URL/API_KEY，可按需覆盖字段。"""
    values: dict[str, str] = {
        "MODEL": "fake-model",
        "BASE_URL": "https://example.test",
        "API_KEY": TEST_API_KEY,
        "THINKING": "high",
        "MODE": "workspace",
    }
    values.update(overrides)
    path = tmp_path / ".env"
    path.write_text(
        "".join(f"{key}={value}\n" for key, value in values.items()),
        encoding="utf-8",
    )
    return path


def patch_input(monkeypatch: pytest.MonkeyPatch, answer: str | None) -> None:
    """替换 builtins.input：answer 为 None 时模拟 EOF，否则返回给定回答。"""
    if answer is None:

        def raise_eof() -> str:
            raise EOFError

        monkeypatch.setattr("builtins.input", raise_eof)
        return

    def fake_input() -> str:
        return answer

    monkeypatch.setattr("builtins.input", fake_input)


def test_single_task_persists_session_messages_and_reasoning(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """单次任务落盘 data/agent.db：会话、用户/助手消息与 reasoning_content 可回读。"""
    config = make_config(tmp_path)
    install_config(monkeypatch, config)
    model = FakeModel([text_script("你好，我是助手。", reasoning="先想一想")])
    install_model(monkeypatch, model)

    exit_code = cli.main(["你好"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    session_id = extract_session_id(captured.out)
    assert captured.out.index(f"会话：{session_id}") < captured.out.index("[完成]")
    assert "最终回答：" in captured.out
    assert "你好，我是助手。" in captured.out.split("最终回答：")[-1]
    assert TEST_API_KEY not in captured.out + captured.err
    assert "sk-" not in captured.out + captured.err

    db_file = tmp_path / "data" / "agent.db"
    assert db_file.exists()
    assert (tmp_path / "workspace").is_dir()
    with SQLiteStore(db_file) as store:
        conversation = store.get_conversation(session_id)
        assert conversation is not None
        assert conversation.title == "你好"
        assert conversation.model == "fake-model"
        rows = store.get_message_rows(session_id)
        assert [row.role for row in rows] == ["user", "assistant"]
        assert rows[0].content == "你好"
        assert rows[1].content == "你好，我是助手。"
        assert rows[1].reasoning_content == "先想一想"
        assert store.get_tool_logs(session_id) == []
        loaded = store.load_messages(session_id)
        assert loaded[1]["reasoning_content"] == "先想一想"


def test_show_prints_messages_reasoning_tool_calls_and_tool_logs(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--show 展示消息、reasoning_content、tool_calls 与 tool_call_log，且不读配置。"""
    config = make_config(tmp_path)
    install_config(monkeypatch, config)
    model = FakeModel(
        [
            tool_call_script(
                [
                    ToolCall(
                        id="call_1",
                        name="calculator",
                        arguments='{"expression": "123*456"}',
                    )
                ],
                text="我来计算。",
                reasoning="需要算一下",
            ),
            text_script("123*456 的结果是 56088。", reasoning="得到结果"),
        ]
    )
    install_model(monkeypatch, model)

    exit_code = cli.main(["用 calculator 算 123*456"])
    first = capsys.readouterr()
    assert exit_code == 0
    session_id = extract_session_id(first.out)
    assert first.err == ""
    assert "调用工具 calculator" in first.out
    assert "56088" in first.out
    assert "123*456 的结果是 56088。" in first.out

    monkeypatch.setattr(cli, "load_config", fail_load_config)
    monkeypatch.setattr(cli, "ModelAdapter", fail_model_adapter)
    show_code = cli.main(["--show", session_id])

    captured = capsys.readouterr()
    out = captured.out
    assert show_code == 0
    assert captured.err == ""
    assert f"会话：{session_id}" in out
    assert "标题：用 calculator 算 123*456" in out
    assert "模型：fake-model" in out
    assert "--- 消息 ---" in out
    assert "--- 工具调用记录 ---" in out
    assert out.count("[user]") == 1
    assert out.count("[assistant]") == 2
    assert out.count("[tool]") == 1
    assert "需要算一下" in out
    assert "得到结果" in out
    assert "reasoning_content:" in out
    assert "tool_calls:" in out
    assert '"name": "calculator"' in out
    assert "call_id=call_1" in out
    assert "56088" in out
    assert "status=ok" in out
    assert "参数：" in out
    assert '"expression": "123*456"' in out
    assert TEST_API_KEY not in out + captured.err
    assert "sk-" not in out + captured.err

    with SQLiteStore(tmp_path / "data" / "agent.db") as store:
        logs = store.get_tool_logs(session_id)
        assert len(logs) == 1
        assert logs[0].tool_name == "calculator"
        assert logs[0].status == "ok"
        assert logs[0].result == "56088"


def test_show_simple_session_without_reasoning_or_tools(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """无推理、无工具的会话：--show 显示消息并给出“无工具调用记录”占位。"""
    config = make_config(tmp_path)
    install_config(monkeypatch, config)
    install_model(monkeypatch, FakeModel([text_script("直接回答。")]))

    assert cli.main(["简单问题"]) == 0
    first = capsys.readouterr()
    session_id = extract_session_id(first.out)

    monkeypatch.setattr(cli, "load_config", fail_load_config)
    monkeypatch.setattr(cli, "ModelAdapter", fail_model_adapter)
    show_code = cli.main(["--show", session_id])

    captured = capsys.readouterr()
    out = captured.out
    assert show_code == 0
    assert captured.err == ""
    assert "简单问题" in out
    assert "直接回答。" in out
    assert "reasoning_content:" not in out
    assert "tool_calls:" not in out
    assert "（无工具调用记录）" in out


def test_list_shows_sessions_with_id_title_model_and_updated_at(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--list 显示会话编号、标题、模型与更新时间，且不需要读取配置。"""
    config = make_config(tmp_path)
    install_config(monkeypatch, config)
    queue = install_model_queue(
        monkeypatch,
        [
            [text_script("第一个回答。")],
            [text_script("第二个回答。")],
        ],
    )

    assert cli.main(["第一个会话"]) == 0
    first = capsys.readouterr()
    id_one = extract_session_id(first.out)
    assert cli.main(["第二个会话"]) == 0
    second = capsys.readouterr()
    id_two = extract_session_id(second.out)
    assert id_one != id_two
    assert len(queue.models) == 2

    monkeypatch.setattr(cli, "load_config", fail_load_config)
    monkeypatch.setattr(cli, "ModelAdapter", fail_model_adapter)
    list_code = cli.main(["--list"])

    captured = capsys.readouterr()
    out = captured.out
    assert list_code == 0
    assert captured.err == ""
    lines = [line for line in out.splitlines() if line.strip()]
    assert lines[0] == "会话编号\t标题\t模型\t更新时间"
    rows = {line.split("\t")[0]: line.split("\t") for line in lines[1:]}
    assert set(rows) == {id_one, id_two}
    assert rows[id_one][1] == "第一个会话"
    assert rows[id_one][2] == "fake-model"
    assert TIMESTAMP_PATTERN.search(rows[id_one][3]) is not None
    assert len(rows[id_one]) == 4
    assert rows[id_two][1] == "第二个会话"
    assert rows[id_two][2] == "fake-model"
    assert TIMESTAMP_PATTERN.search(rows[id_two][3]) is not None
    assert TEST_API_KEY not in out + captured.err


def test_list_empty_database_prints_hint_and_does_not_create_db(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--list 在无数据库时提示暂无会话，退出 0，且不创建 data/agent.db。"""
    monkeypatch.setattr(cli, "load_config", fail_load_config)
    monkeypatch.setattr(cli, "ModelAdapter", fail_model_adapter)

    exit_code = cli.main(["--list"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "（暂无会话）" in captured.out
    assert captured.err == ""
    assert not (tmp_path / "data").exists()


def test_show_missing_session_returns_nonzero_without_creating_db(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--show 不存在会话时非零退出；无数据库时不创建 data/agent.db。"""
    monkeypatch.setattr(cli, "load_config", fail_load_config)
    monkeypatch.setattr(cli, "ModelAdapter", fail_model_adapter)

    exit_code = cli.main(["--show", "aaaaaaaaaaaa"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "错误：" in captured.err
    assert "会话不存在：aaaaaaaaaaaa" in captured.err
    assert not (tmp_path / "data").exists()


def test_show_missing_session_in_existing_database_returns_nonzero(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """数据库已存在但会话编号不存在时，--show 返回 1 且不写入任何数据。"""
    db_file = tmp_path / "data" / "agent.db"
    with SQLiteStore(db_file) as store:
        store.ensure_conversation("existing0001", "stored-model")
    monkeypatch.setattr(cli, "load_config", fail_load_config)
    monkeypatch.setattr(cli, "ModelAdapter", fail_model_adapter)

    exit_code = cli.main(["--show", "missing00001"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "错误：" in captured.err
    assert "会话不存在：missing00001" in captured.err
    with SQLiteStore(db_file) as store:
        assert [row.id for row in store.list_conversations()] == ["existing0001"]
    assert read_settings(db_file) == {}


def test_session_continue_uses_persisted_history_without_creating_new_session(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--session 续跑：第二轮请求带此前历史、会话不新建、消息继续追加。"""
    config = make_config(tmp_path)
    load_calls = install_config(monkeypatch, config)
    queue = install_model_queue(
        monkeypatch,
        [
            [text_script("第一轮回答。", reasoning="第一轮思考")],
            [text_script("第二轮回答。", reasoning="第二轮思考")],
        ],
    )

    assert cli.main(["第一轮任务"]) == 0
    first = capsys.readouterr()
    session_id = extract_session_id(first.out)
    assert first.err == ""
    assert cli.main(["--session", session_id, "第二轮任务"]) == 0
    second = capsys.readouterr()
    assert second.err == ""
    assert extract_session_id(second.out) == session_id
    assert "最终回答：" in second.out
    assert "第二轮回答。" in second.out.split("最终回答：")[-1]
    transcript = first.out + second.out + first.err + second.err
    assert TEST_API_KEY not in transcript
    assert "sk-" not in transcript
    assert load_calls == [
        {"thinking": None, "mode": None},
        {"thinking": None, "mode": None},
    ]
    assert len(queue.models) == 2

    second_messages = queue.models[1].calls[0]
    assert [str(message["role"]) for message in second_messages] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    assert second_messages[0]["content"] == SYSTEM_PROMPT
    assert second_messages[1] == {"role": "user", "content": "第一轮任务"}
    assert second_messages[2]["content"] == "第一轮回答。"
    assert second_messages[2]["reasoning_content"] == "第一轮思考"
    assert second_messages[3] == {"role": "user", "content": "第二轮任务"}

    with SQLiteStore(tmp_path / "data" / "agent.db") as store:
        conversations = store.list_conversations()
        assert [row.id for row in conversations] == [session_id]
        assert conversations[0].title == "第一轮任务"
        rows = store.get_message_rows(session_id)
        assert [row.role for row in rows] == ["user", "assistant", "user", "assistant"]
        assert [row.content for row in rows] == [
            "第一轮任务",
            "第一轮回答。",
            "第二轮任务",
            "第二轮回答。",
        ]
        assert rows[1].reasoning_content == "第一轮思考"
        assert rows[3].reasoning_content == "第二轮思考"
        assert store.get_tool_logs(session_id) == []


def test_session_not_found_without_database_returns_nonzero_and_creates_nothing(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--session 指定不存在的会话且无数据库：非零退出，不建库/会话，不调用模型。"""
    config = make_config(tmp_path)
    install_config(monkeypatch, config)
    model = FakeModel([text_script("不应调用")])
    install_model(monkeypatch, model)

    exit_code = cli.main(["--session", "aaaaaaaaaaaa", "任务"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "错误：" in captured.err
    assert "会话不存在：aaaaaaaaaaaa" in captured.err
    assert TEST_API_KEY not in captured.out + captured.err
    assert model.calls == []
    assert not (tmp_path / "data").exists()


def test_session_not_found_in_existing_database_does_not_create_or_write(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """数据库存在但无目标会话：--session 非零退出，不新建会话、不写 setting。"""
    db_file = tmp_path / "data" / "agent.db"
    with SQLiteStore(db_file) as store:
        store.ensure_conversation("existing0001", "stored-model")
        store.append_message("existing0001", {"role": "user", "content": "旧问题"})
    config = make_config(tmp_path)
    install_config(monkeypatch, config)
    model = FakeModel([text_script("不应调用")])
    install_model(monkeypatch, model)

    exit_code = cli.main(["--session", "missing00001", "任务"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert "错误：" in captured.err
    assert "会话不存在：missing00001" in captured.err
    assert model.calls == []
    with SQLiteStore(db_file) as store:
        assert [row.id for row in store.list_conversations()] == ["existing0001"]
        assert len(store.get_message_rows("existing0001")) == 1
    assert read_settings(db_file) == {}


@pytest.mark.parametrize(
    ("argv", "fragment"),
    [
        ([], "任务文本"),
        (["--session", "abc"], "需要同时提供任务文本"),
        (["--list", "--show", "abc"], "not allowed with argument"),
        (["--list", "任务"], "不能与"),
        (["--show", "abc", "任务"], "不能与"),
        (["--list", "--session", "abc"], "不能与"),
        (["--show", "abc", "--session", "def"], "不能与"),
        (["--list", "--thinking", "low"], "不能与"),
        (["--list", "--mode", "read-only"], "不能与"),
        (["--list", "--yes"], "不能与"),
        (["--show", "abc", "--yes"], "不能与"),
    ],
)
def test_invalid_argument_combinations_exit_two(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    argv: list[str],
    fragment: str,
) -> None:
    """查询互斥/带任务参数、--session 缺任务文本、无任务文本均由 argparse 退出 2。"""
    monkeypatch.setattr(cli, "load_config", fail_load_config)
    monkeypatch.setattr(cli, "ModelAdapter", fail_model_adapter)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(argv)

    captured = capsys.readouterr()
    assert excinfo.value.code == 2
    assert "usage:" in captured.err
    assert fragment in captured.err
    assert captured.out == ""
    assert not (tmp_path / "data").exists()


def test_list_and_show_do_not_require_api_key_or_modify_database(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--list/--show 不读配置（无需 API_KEY）、不调用模型，也不修改数据库内容。"""
    db_file = tmp_path / "data" / "agent.db"
    with SQLiteStore(db_file) as store:
        store.ensure_conversation("abcdef123456", "stored-model")
        store.append_message("abcdef123456", {"role": "user", "content": "历史问题"})
        store.append_message(
            "abcdef123456",
            {
                "role": "assistant",
                "content": "历史回答",
                "reasoning_content": "历史推理",
            },
        )
    clear_config_env(monkeypatch)
    monkeypatch.setattr(cli, "load_config", fail_load_config)
    monkeypatch.setattr(cli, "ModelAdapter", fail_model_adapter)
    before_bytes = db_file.read_bytes()

    list_code = cli.main(["--list"])
    list_captured = capsys.readouterr()
    assert list_code == 0
    assert list_captured.err == ""
    assert "abcdef123456" in list_captured.out
    assert "历史问题" in list_captured.out
    assert "stored-model" in list_captured.out

    show_code = cli.main(["--show", "abcdef123456"])
    show_captured = capsys.readouterr()
    assert show_code == 0
    assert show_captured.err == ""
    assert "历史回答" in show_captured.out
    assert "历史推理" in show_captured.out
    transcript = list_captured.out + show_captured.out
    assert TEST_API_KEY not in transcript
    assert "sk-" not in transcript

    assert db_file.read_bytes() == before_bytes
    with SQLiteStore(db_file) as store:
        assert [row.id for row in store.list_conversations()] == ["abcdef123456"]
        rows = store.get_message_rows("abcdef123456")
        assert [row.content for row in rows] == ["历史问题", "历史回答"]
        assert rows[1].reasoning_content == "历史推理"
        assert store.get_tool_logs("abcdef123456") == []
    assert read_settings(db_file) == {}


def test_read_only_mode_via_real_config_denies_write_tools_and_allows_read(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """真实 load_config + --mode read-only：读工具可用，写工具 denied 且不落文件。"""
    write_env_file(tmp_path, MODE="workspace")
    clear_config_env(monkeypatch)
    workspace = tmp_path / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "notes.txt").write_text("笔记内容", encoding="utf-8")
    model = FakeModel(
        [
            tool_call_script(
                [
                    ToolCall(
                        id="call_read",
                        name="file_read",
                        arguments='{"path": "notes.txt"}',
                    ),
                    ToolCall(
                        id="call_write",
                        name="file_write",
                        arguments='{"path": "written.txt", "content": "x"}',
                    ),
                    ToolCall(
                        id="call_shell",
                        name="shell",
                        arguments='{"command": "echo hi"}',
                    ),
                ],
                text="我来检查。",
            ),
            text_script("检查完成。"),
        ]
    )
    adapter_configs = install_model(monkeypatch, model)
    monkeypatch.setattr(cli, "_stdin_confirm", fail_confirm)

    exit_code = cli.main(["检查", "--mode", "read-only", "--yes"])

    captured = capsys.readouterr()
    out = captured.out
    assert exit_code == 0
    assert captured.err == ""
    assert len(adapter_configs) == 1
    assert adapter_configs[0].mode == "read-only"
    assert "调用工具 file_read" in out
    assert "file_read 成功" in out
    assert "笔记内容" in out
    assert "file_write 失败" in out
    assert "status=denied" in out
    assert "read-only" in out
    assert "shell 失败" in out
    assert "最终回答：" in out
    assert "检查完成。" in out.split("最终回答：")[-1]
    assert not (workspace / "written.txt").exists()
    assert TEST_API_KEY not in out + captured.err
    assert "sk-" not in out + captured.err

    db_file = tmp_path / "data" / "agent.db"
    session_id = extract_session_id(out)
    with SQLiteStore(db_file) as store:
        logs = store.get_tool_logs(session_id)
        assert [log.tool_name for log in logs] == ["file_read", "file_write", "shell"]
        assert [log.status for log in logs] == ["ok", "denied", "denied"]
        assert "read-only" in logs[1].result
    settings = read_settings(db_file)
    assert settings["mode"] == "read-only"
    assert settings["confirm"] == "false"


def test_read_only_file_read_outside_workspace_reports_path_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """read-only 下 file_read 也限工作区：越界报“路径越出工作区”且不泄露外部内容。"""
    outside = tmp_path / "outside.txt"
    outside.write_text("外部机密内容", encoding="utf-8")
    (tmp_path / "workspace").mkdir(exist_ok=True)
    config = make_config(tmp_path, mode="read-only")
    install_config(monkeypatch, config)
    model = FakeModel(
        [
            tool_call_script(
                [
                    ToolCall(
                        id="call_out",
                        name="file_read",
                        arguments='{"path": "../outside.txt"}',
                    )
                ]
            ),
            text_script("读取被拒绝。"),
        ]
    )
    install_model(monkeypatch, model)

    exit_code = cli.main(["读外部"])

    captured = capsys.readouterr()
    out = captured.out
    assert exit_code == 0
    assert captured.err == ""
    assert "file_read 失败" in out
    assert "status=error" in out
    assert "路径越出工作区" in out
    assert "外部机密内容" not in out
    assert "读取被拒绝。" in out.split("最终回答：")[-1]


@pytest.mark.parametrize(
    ("answer", "allowed"),
    [
        ("y", True),
        ("Y", True),
        ("yes", True),
        (" Y ", True),
        ("n", False),
        ("", False),
        ("no", False),
        ("maybe", False),
        (None, False),
    ],
)
def test_workspace_mode_default_confirmation_reads_stdin(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    answer: str | None,
    allowed: bool,
) -> None:
    """Workspace 默认写前确认：stderr 提示并读 stdin；y/yes 放行，其余与 EOF 拒绝。"""
    config = make_config(tmp_path, mode="workspace")
    install_config(monkeypatch, config)
    model = FakeModel(
        [
            tool_call_script(
                [
                    ToolCall(
                        id="call_write",
                        name="file_write",
                        arguments='{"path": "notes.txt", "content": "hello"}',
                    )
                ]
            ),
            text_script("处理完成。"),
        ]
    )
    install_model(monkeypatch, model)
    patch_input(monkeypatch, answer)

    exit_code = cli.main(["写文件"])

    captured = capsys.readouterr()
    out = captured.out
    target = (tmp_path / "workspace" / "notes.txt").resolve()
    assert exit_code == 0
    assert "[确认]" in captured.err
    assert "file_write" in captured.err
    assert "notes.txt" in captured.err
    assert "hello" in captured.err
    assert "允许执行? [y/N]" in captured.err
    assert TEST_API_KEY not in out + captured.err
    assert "sk-" not in out + captured.err
    assert "最终回答：" in out
    if allowed:
        assert target.exists()
        assert target.read_text(encoding="utf-8") == "hello"
        assert "file_write 成功" in out
        assert f"已写入 5 个字符：{target}" in out
        expected_status = "ok"
    else:
        assert not target.exists()
        assert "file_write 失败" in out
        assert "status=denied" in out
        assert "用户拒绝" in out
        expected_status = "denied"
    session_id = extract_session_id(out)
    with SQLiteStore(tmp_path / "data" / "agent.db") as store:
        logs = store.get_tool_logs(session_id)
        assert [log.status for log in logs] == [expected_status]


def test_yes_flag_skips_confirmation_and_sets_confirm_false(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--yes 使用恒真回调：不提示、不读 stdin、直接写入，setting.confirm=false。"""
    config = make_config(tmp_path, mode="workspace")
    install_config(monkeypatch, config)
    model = FakeModel(
        [
            tool_call_script(
                [
                    ToolCall(
                        id="call_write",
                        name="file_write",
                        arguments='{"path": "notes.txt", "content": "hello"}',
                    )
                ]
            ),
            text_script("写完了。"),
        ]
    )
    install_model(monkeypatch, model)
    monkeypatch.setattr(cli, "_stdin_confirm", fail_confirm)

    exit_code = cli.main(["写文件", "--yes"])

    captured = capsys.readouterr()
    target = (tmp_path / "workspace" / "notes.txt").resolve()
    assert exit_code == 0
    assert target.exists()
    assert target.read_text(encoding="utf-8") == "hello"
    assert "file_write 成功" in captured.out
    assert f"已写入 5 个字符：{target}" in captured.out
    assert "[确认]" not in captured.err
    assert "允许执行?" not in captured.err
    assert captured.err == ""
    assert TEST_API_KEY not in captured.out + captured.err
    session_id = extract_session_id(captured.out)
    db_file = tmp_path / "data" / "agent.db"
    with SQLiteStore(db_file) as store:
        logs = store.get_tool_logs(session_id)
        assert [log.status for log in logs] == ["ok"]
    assert read_settings(db_file)["confirm"] == "false"


def test_mode_flag_overrides_configured_mode_and_reaches_executor(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--mode workspace 覆盖配置里的 read-only，并传给 Executor 允许确认后写文件。"""
    config = make_config(tmp_path, mode="read-only")
    load_calls = install_config(monkeypatch, config)
    model = FakeModel(
        [
            tool_call_script(
                [
                    ToolCall(
                        id="call_write",
                        name="file_write",
                        arguments='{"path": "notes.txt", "content": "hello"}',
                    )
                ]
            ),
            text_script("写完了。"),
        ]
    )
    adapter_configs = install_model(monkeypatch, model)
    monkeypatch.setattr(cli, "_stdin_confirm", fail_confirm)

    exit_code = cli.main(["写文件", "--mode", "workspace", "--yes"])

    captured = capsys.readouterr()
    target = (tmp_path / "workspace" / "notes.txt").resolve()
    assert exit_code == 0
    assert load_calls == [{"thinking": None, "mode": "workspace"}]
    assert adapter_configs[0].mode == "workspace"
    assert target.exists()
    assert target.read_text(encoding="utf-8") == "hello"
    assert "file_write 成功" in captured.out
    assert f"已写入 5 个字符：{target}" in captured.out
    assert captured.err == ""


def test_workspace_mode_blocks_write_outside_workspace(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Workspace 模式越界写被路径检查拒绝（即使 --yes），文件不落盘，日志记 error。"""
    outside = (tmp_path / "outside.txt").resolve()
    config = make_config(tmp_path, mode="workspace")
    install_config(monkeypatch, config)
    arguments = json.dumps(
        {"path": str(outside), "content": "越界"}, ensure_ascii=False
    )
    model = FakeModel(
        [
            tool_call_script(
                [ToolCall(id="call_out", name="file_write", arguments=arguments)]
            ),
            text_script("越界写被拒绝。"),
        ]
    )
    install_model(monkeypatch, model)

    exit_code = cli.main(["越界写", "--yes"])

    captured = capsys.readouterr()
    out = captured.out
    assert exit_code == 0
    assert captured.err == ""
    assert not outside.exists()
    assert "file_write 失败" in out
    assert "status=error" in out
    assert "路径越出工作区" in out
    assert "越界写被拒绝。" in out.split("最终回答：")[-1]
    session_id = extract_session_id(out)
    with SQLiteStore(tmp_path / "data" / "agent.db") as store:
        logs = store.get_tool_logs(session_id)
        assert [log.status for log in logs] == ["error"]


def test_full_mode_allows_write_outside_workspace_with_yes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--mode full：工作区外写可成功（--yes 跳过确认），仍写 tool log 与 setting。"""
    outside = (tmp_path / "outside.txt").resolve()
    config = make_config(tmp_path, mode="workspace")
    load_calls = install_config(monkeypatch, config)
    arguments = json.dumps(
        {"path": str(outside), "content": "full-mode"}, ensure_ascii=False
    )
    model = FakeModel(
        [
            tool_call_script(
                [ToolCall(id="call_out", name="file_write", arguments=arguments)]
            ),
            text_script("已写入外部文件。"),
        ]
    )
    adapter_configs = install_model(monkeypatch, model)

    exit_code = cli.main(["写外部", "--mode", "full", "--yes"])

    captured = capsys.readouterr()
    out = captured.out
    assert exit_code == 0
    assert FULL_WARNING in captured.err
    assert captured.err.count("[警告]") == 1
    assert load_calls == [{"thinking": None, "mode": "full"}]
    assert adapter_configs[0].mode == "full"
    assert outside.exists()
    assert outside.read_text(encoding="utf-8") == "full-mode"
    assert "file_write 成功" in out
    assert f"已写入 9 个字符：{outside}" in out
    assert "已写入外部文件。" in out.split("最终回答：")[-1]
    session_id = extract_session_id(out)
    db_file = tmp_path / "data" / "agent.db"
    with SQLiteStore(db_file) as store:
        logs = store.get_tool_logs(session_id)
        assert [log.status for log in logs] == ["ok"]
    assert read_settings(db_file)["mode"] == "full"


def test_full_mode_without_yes_still_requires_confirmation(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Full 模式跳过路径边界但仍保留写前确认：stdin 拒绝则不写入。"""
    outside = (tmp_path / "outside.txt").resolve()
    config = make_config(tmp_path, mode="full")
    install_config(monkeypatch, config)
    arguments = json.dumps({"path": str(outside), "content": "x"}, ensure_ascii=False)
    model = FakeModel(
        [
            tool_call_script(
                [ToolCall(id="call_out", name="file_write", arguments=arguments)]
            ),
            text_script("没有写入。"),
        ]
    )
    install_model(monkeypatch, model)
    patch_input(monkeypatch, "n")

    exit_code = cli.main(["写外部"])

    captured = capsys.readouterr()
    out = captured.out
    assert exit_code == 0
    assert not outside.exists()
    assert "file_write 失败" in out
    assert "status=denied" in out
    assert "用户拒绝" in out
    assert FULL_WARNING in captured.err
    assert "[确认]" in captured.err
    assert "file_write" in captured.err


def test_full_mode_read_outside_workspace_still_truncates_result(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Full 模式可读工作区外文件，但结果仍按 8000 字符截断并写入日志。"""
    big = tmp_path / "big.txt"
    big.write_text("A" * 9000, encoding="utf-8")
    config = make_config(tmp_path, mode="full")
    install_config(monkeypatch, config)
    arguments = json.dumps({"path": str(big)}, ensure_ascii=False)
    model = FakeModel(
        [
            tool_call_script(
                [ToolCall(id="call_big", name="file_read", arguments=arguments)]
            ),
            text_script("读取完成。"),
        ]
    )
    install_model(monkeypatch, model)

    exit_code = cli.main(["读大文件"])

    captured = capsys.readouterr()
    out = captured.out
    assert exit_code == 0
    assert FULL_WARNING in captured.err
    assert captured.err.count("[警告]") == 1
    assert "file_read 成功" in out
    assert "已截断 1500 字符" in out
    session_id = extract_session_id(out)
    with SQLiteStore(tmp_path / "data" / "agent.db") as store:
        logs = store.get_tool_logs(session_id)
        assert [log.status for log in logs] == ["ok"]
        result = logs[0].result
    assert "已截断 1500 字符" in result
    assert len(result) < 8000
    assert result.startswith("A" * 100)
    assert result.endswith("A" * 100)


def test_settings_persisted_without_api_key_and_confirm_true(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """运行后 setting 写入 6 个非敏感项，confirm=true，数据库/输出不含 API_KEY。"""
    config = make_config(tmp_path, mode="workspace", thinking="low")
    install_config(monkeypatch, config)
    install_model(monkeypatch, FakeModel([text_script("回答。")]))

    exit_code = cli.main(["任务"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    db_file = tmp_path / "data" / "agent.db"
    expected_workspace = str((tmp_path / "workspace").resolve())
    assert read_settings(db_file) == {
        "model": "fake-model",
        "base_url": "https://example.test",
        "workspace": expected_workspace,
        "mode": "workspace",
        "confirm": "true",
        "thinking": "low",
    }
    raw = db_file.read_bytes()
    assert TEST_API_KEY.encode("utf-8") not in raw
    assert b"sk-" not in raw
    assert TEST_API_KEY not in captured.out + captured.err
    assert "sk-" not in captured.out + captured.err


def test_settings_reflect_yes_and_mode_thinking_overrides(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """--yes/--mode/--thinking 生效后，setting 写 confirm=false、read-only、max。"""
    config = make_config(tmp_path, mode="workspace", thinking="high")
    install_config(monkeypatch, config)
    install_model(monkeypatch, FakeModel([text_script("回答。")]))

    exit_code = cli.main(["任务", "--yes", "--mode", "read-only", "--thinking", "max"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    db_file = tmp_path / "data" / "agent.db"
    settings = read_settings(db_file)
    assert settings == {
        "model": "fake-model",
        "base_url": "https://example.test",
        "workspace": str((tmp_path / "workspace").resolve()),
        "mode": "read-only",
        "confirm": "false",
        "thinking": "max",
    }
    assert TEST_API_KEY.encode("utf-8") not in db_file.read_bytes()
    assert TEST_API_KEY not in captured.out + captured.err


def test_sql_query_uses_demo_db_from_working_directory(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """CLI 把 cwd/data/demo.db 传给执行器，sql_query 可查询演示数据。"""
    copy_demo_db(tmp_path)
    config = make_config(tmp_path, mode="workspace")
    install_config(monkeypatch, config)
    arguments = json.dumps(
        {"sql": "SELECT name, class_name FROM students WHERE id = 1"},
        ensure_ascii=False,
    )
    model = FakeModel(
        [
            tool_call_script(
                [ToolCall(id="call_sql", name="sql_query", arguments=arguments)]
            ),
            text_script("查询完成。"),
        ]
    )
    install_model(monkeypatch, model)

    exit_code = cli.main(["查学生"])

    captured = capsys.readouterr()
    out = captured.out
    assert exit_code == 0
    assert captured.err == ""
    assert "sql_query 成功" in out
    assert "张三" in out
    assert "计科2301" in out
    assert "查询完成。" in out.split("最终回答：")[-1]
    session_id = extract_session_id(out)
    with SQLiteStore(tmp_path / "data" / "agent.db") as store:
        logs = store.get_tool_logs(session_id)
        assert [log.status for log in logs] == ["ok"]
        assert "张三" in logs[0].result


@pytest.mark.parametrize(
    ("mode", "expect_warning"),
    [("full", True), ("workspace", False), ("read-only", False)],
)
def test_full_mode_prints_warning_to_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    mode: str,
    expect_warning: bool,
) -> None:
    """--mode full 启动时在 stderr 打印 full 警告；workspace/read-only 不打印。"""
    config = make_config(tmp_path, mode="workspace")
    install_config(monkeypatch, config)
    install_model(monkeypatch, FakeModel([text_script("回答。")]))

    exit_code = cli.main(["任务", "--mode", mode])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert TEST_API_KEY not in captured.out + captured.err
    if expect_warning:
        assert FULL_WARNING in captured.err
        assert captured.err.count("[警告]") == 1
        assert "[警告]" not in captured.out
    else:
        assert "[警告]" not in captured.err
        assert "权限模式 full" not in captured.err
    assert "最终回答：" in captured.out


def test_env_mode_full_prints_warning_to_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """临时 .env 的 MODE=full 同样触发启动警告，警告只走 stderr。"""
    write_env_file(tmp_path, MODE="full")
    clear_config_env(monkeypatch)
    install_model(monkeypatch, FakeModel([text_script("回答。")]))

    exit_code = cli.main(["任务"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert FULL_WARNING in captured.err
    assert "[警告]" not in captured.out
    assert "最终回答：" in captured.out
    assert TEST_API_KEY not in captured.out + captured.err


def test_full_mode_warning_printed_before_model_adapter_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Full 警告在构造 ModelAdapter/数据库之前输出，即使随后报配置错误。"""
    write_env_file(tmp_path, MODE="full", API_KEY="")
    clear_config_env(monkeypatch)

    exit_code = cli.main(["任务"])

    captured = capsys.readouterr()
    assert exit_code == 1
    assert captured.out == ""
    assert FULL_WARNING in captured.err
    assert "config_error" in captured.err
    assert captured.err.index(FULL_WARNING) < captured.err.index("[错误]")
    assert not (tmp_path / "data" / "agent.db").exists()


@pytest.mark.parametrize(
    ("env_file_extra", "env_override", "expected_shell_timeout"),
    [
        ({}, None, 10.0),
        ({"SHELL_TIMEOUT": "25"}, None, 25.0),
        ({"SHELL_TIMEOUT": "25"}, "45.5", 45.5),
        ({"SHELL_TIMEOUT": "120"}, None, 60.0),
    ],
)
def test_executor_receives_shell_timeout_from_config(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    env_file_extra: dict[str, str],
    env_override: str | None,
    expected_shell_timeout: float,
) -> None:
    """load_config 得到的 shell_timeout 通过 timeout_overrides 传入 Executor。"""
    write_env_file(tmp_path, **env_file_extra)
    clear_config_env(monkeypatch)
    if env_override is not None:
        monkeypatch.setenv("SHELL_TIMEOUT", env_override)
    install_model(monkeypatch, FakeModel([text_script("回答。")]))
    real_executor = Executor
    recorded: list[dict[str, Any]] = []

    def spy_executor(registry: ToolRegistry, **kwargs: Any) -> Executor:
        recorded.append(kwargs)
        return real_executor(registry, **kwargs)

    monkeypatch.setattr(cli, "Executor", spy_executor)

    exit_code = cli.main(["任务"])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert "最终回答：" in captured.out
    assert len(recorded) == 1
    assert recorded[0]["timeout_overrides"] == {"shell": expected_shell_timeout}
    assert recorded[0]["workspace"] == (tmp_path / "workspace").resolve()
    assert recorded[0]["demo_db"] == (tmp_path / "data" / "demo.db").resolve()
    assert recorded[0]["confirm"] is cli._stdin_confirm
