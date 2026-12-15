"""配置读取的单测（P1）：全部通过 tmp_path 与环境字典隔离，不读取项目真实 .env。"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.config import (
    DEFAULT_MAX_TURNS,
    DEFAULT_MODE,
    DEFAULT_SHELL_TIMEOUT,
    DEFAULT_THINKING,
    DEFAULT_WORKSPACE,
    MAX_SHELL_TIMEOUT,
    Config,
    ConfigError,
    load_config,
    parse_dotenv,
)

SECRET = "this-is-a-fake-secret-value"


def write_env_file(tmp_path: Path, text: str) -> Path:
    """把给定文本写入 tmp_path 下的 .env 并返回路径。"""
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_parse_dotenv_reads_comments_blank_lines_and_quotes() -> None:
    """解析器支持空行、注释、KEY=VALUE 以及单双引号包裹的值。"""
    text = (
        "# 顶部注释\n"
        "\n"
        "MODEL=deepseek-flash\n"
        "BASE_URL = https://api.deepseek.com  # 行内注释\n"
        "API_KEY='single-quoted-key'\n"
        'THINKING="high"\n'
    )
    assert parse_dotenv(text) == {
        "MODEL": "deepseek-flash",
        "BASE_URL": "https://api.deepseek.com",
        "API_KEY": "single-quoted-key",
        "THINKING": "high",
    }


def test_parse_dotenv_keeps_equals_spaces_and_hash() -> None:
    """值里的等号、空格与不构成行内注释的 # 都原样保留。"""
    text = (
        "BASE_URL=https://example.test/v1?x=1&y=2\n"
        "MODEL=my model\n"
        "API_KEY=abc#def\n"
        'THINKING="quoted # hash"\n'
    )
    assert parse_dotenv(text) == {
        "BASE_URL": "https://example.test/v1?x=1&y=2",
        "MODEL": "my model",
        "API_KEY": "abc#def",
        "THINKING": "quoted # hash",
    }


def test_parse_dotenv_supports_export_and_ignores_invalid_lines() -> None:
    """支持 export 前缀，跳过无等号、非法键名与缺少键名的行。"""
    text = (
        "export MODEL=exported-model\n"
        "NOT_A_PAIR\n"
        "123BAD=ignored\n"
        "=no-key\n"
        "  # 缩进注释\n"
        "MODE = workspace\n"
    )
    assert parse_dotenv(text) == {"MODEL": "exported-model", "MODE": "workspace"}


def test_config_dataclass_defaults() -> None:
    """Config 的默认思考档位、权限模式与工作区与规格一致。"""
    config = Config(
        model="fake-model",
        base_url="https://example.test",
        api_key="test-key",
    )
    assert config.thinking == "high" == DEFAULT_THINKING
    assert config.mode == "workspace" == DEFAULT_MODE
    assert config.workspace == Path("workspace") == Path(DEFAULT_WORKSPACE)


def test_load_config_reads_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """读取 .env 文件并解析出全部配置项，相对工作区按当前目录解析。"""
    monkeypatch.chdir(tmp_path)
    env_file = write_env_file(
        tmp_path,
        "MODEL=deepseek-flash\n"
        "BASE_URL=https://api.deepseek.com\n"
        f"API_KEY={SECRET}\n"
        "THINKING=low\n"
        "MODE=read-only\n"
        "WORKSPACE=my-workspace\n",
    )
    config = load_config(env_file, environ={})
    assert config.model == "deepseek-flash"
    assert config.base_url == "https://api.deepseek.com"
    assert config.api_key == SECRET
    assert config.thinking == "low"
    assert config.mode == "read-only"
    assert config.workspace == (tmp_path / "my-workspace").resolve()


def test_load_config_defaults_without_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """不提供 .env 且环境为空时，必需项为空串，其余使用默认值。"""
    monkeypatch.chdir(tmp_path)
    config = load_config(None, environ={})
    assert config.model == ""
    assert config.base_url == ""
    assert config.api_key == ""
    assert config.thinking == "high"
    assert config.mode == "workspace"
    assert config.workspace == (tmp_path / "workspace").resolve()


def test_environment_variables_override_env_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """环境变量优先于 .env 中的同名项。"""
    monkeypatch.chdir(tmp_path)
    env_file = write_env_file(
        tmp_path,
        "MODEL=file-model\n"
        "BASE_URL=https://file.example.test\n"
        f"API_KEY={SECRET}\n"
        "THINKING=low\n"
        "MODE=read-only\n"
        "WORKSPACE=file-workspace\n",
    )
    environ = {
        "MODEL": "env-model",
        "THINKING": "max",
        "MODE": "full",
        "WORKSPACE": "env-workspace",
    }
    config = load_config(env_file, environ=environ)
    assert config.model == "env-model"
    assert config.base_url == "https://file.example.test"
    assert config.api_key == SECRET
    assert config.thinking == "max"
    assert config.mode == "full"
    assert config.workspace == (tmp_path / "env-workspace").resolve()


def test_thinking_argument_overrides_env_and_file(tmp_path: Path) -> None:
    """参数 thinking 的优先级高于环境变量与 .env；传 None 时沿用环境变量。"""
    env_file = write_env_file(tmp_path, "THINKING=low\n")
    env = {"THINKING": "high"}
    assert load_config(env_file, environ=env, thinking="max").thinking == "max"
    assert load_config(env_file, environ=env, thinking=None).thinking == "high"
    assert load_config(env_file, environ={}, thinking="max").thinking == "max"


def test_workspace_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """WORKSPACE 相对路径按当前目录解析，绝对路径保持原样。"""
    monkeypatch.chdir(tmp_path)
    relative = load_config(None, environ={"WORKSPACE": "relative-dir"})
    assert relative.workspace == (tmp_path / "relative-dir").resolve()

    absolute_dir = (tmp_path / "absolute-dir").resolve()
    absolute = load_config(None, environ={"WORKSPACE": str(absolute_dir)})
    assert absolute.workspace == absolute_dir
    assert absolute.workspace.is_absolute()


@pytest.mark.parametrize("bad_level", ["ultra", "LOW", "max2"])
def test_invalid_thinking_raises_config_error_without_leaking_secret(
    bad_level: str,
) -> None:
    """非法 THINKING 抛 ConfigError，且错误信息不包含 API_KEY。"""
    environ = {
        "MODEL": "fake-model",
        "BASE_URL": "https://example.test",
        "API_KEY": SECRET,
        "THINKING": bad_level,
    }
    with pytest.raises(ConfigError) as excinfo:
        load_config(None, environ=environ)
    message = str(excinfo.value)
    assert "THINKING" in message
    assert bad_level in message
    assert SECRET not in message


@pytest.mark.parametrize("bad_mode", ["admin", "readonly", "full-access"])
def test_invalid_mode_raises_config_error_without_leaking_secret(
    bad_mode: str,
) -> None:
    """非法 MODE 抛 ConfigError，且错误信息不包含 API_KEY。"""
    environ = {
        "MODEL": "fake-model",
        "BASE_URL": "https://example.test",
        "API_KEY": SECRET,
        "MODE": bad_mode,
    }
    with pytest.raises(ConfigError) as excinfo:
        load_config(None, environ=environ)
    message = str(excinfo.value)
    assert "MODE" in message
    assert bad_mode in message
    assert SECRET not in message


def test_invalid_thinking_argument_raises_config_error() -> None:
    """参数 thinking 本身非法时也抛 ConfigError。"""
    with pytest.raises(ConfigError, match="THINKING"):
        load_config(None, environ={}, thinking="extreme")


def test_missing_required_values_return_empty_strings() -> None:
    """缺少必需项不抛异常，对应字段为空串；部分提供时只填已有项。"""
    empty = load_config(None, environ={})
    assert (empty.model, empty.base_url, empty.api_key) == ("", "", "")

    partial = load_config(None, environ={"MODEL": "fake-model"})
    assert partial.model == "fake-model"
    assert partial.base_url == ""
    assert partial.api_key == ""


def test_missing_env_file_is_ignored(tmp_path: Path) -> None:
    """env_file 指向不存在的文件或为 None 时不报错，按无 .env 处理。"""
    missing = tmp_path / "does-not-exist.env"
    config = load_config(missing, environ={"MODEL": "fake-model"})
    assert config.model == "fake-model"
    assert config.base_url == ""
    assert config.api_key == ""
    assert config.thinking == "high"

    config_from_str = load_config(str(missing), environ={})
    assert config_from_str.model == ""
    assert config_from_str.thinking == "high"

    config_none = load_config(None, environ={})
    assert config_none.model == ""


def test_blank_thinking_and_mode_fall_back_to_defaults(tmp_path: Path) -> None:
    """空的 THINKING / MODE 回退到默认值 high / workspace。"""
    env_file = write_env_file(tmp_path, "THINKING=\nMODE=\n")
    config = load_config(env_file, environ={})
    assert config.thinking == "high"
    assert config.mode == "workspace"


def test_config_shell_timeout_defaults() -> None:
    """Config 的 shell_timeout 默认为 10 秒，上限常量为 60 秒。"""
    config = Config(
        model="fake-model",
        base_url="https://example.test",
        api_key="test-key",
    )
    assert config.shell_timeout == 10.0 == DEFAULT_SHELL_TIMEOUT
    assert MAX_SHELL_TIMEOUT == 60.0


def test_shell_timeout_defaults_to_ten(tmp_path: Path) -> None:
    """未配置或留空 SHELL_TIMEOUT 时使用默认值 10 秒。"""
    assert load_config(None, environ={}).shell_timeout == 10.0
    blank_env = write_env_file(tmp_path, "SHELL_TIMEOUT=\n")
    assert load_config(blank_env, environ={}).shell_timeout == 10.0


def test_shell_timeout_from_env_file_and_environment(tmp_path: Path) -> None:
    """SHELL_TIMEOUT 从 .env 解析为浮点数，环境变量优先于 .env。"""
    env_file = write_env_file(tmp_path, "SHELL_TIMEOUT=25\n")
    assert load_config(env_file, environ={}).shell_timeout == 25.0
    config = load_config(env_file, environ={"SHELL_TIMEOUT": "45.5"})
    assert config.shell_timeout == 45.5
    assert load_config(None, environ={"SHELL_TIMEOUT": "30"}).shell_timeout == 30.0


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("60", 60.0), ("60.5", 60.0), ("120", 60.0), ("999", 60.0)],
)
def test_shell_timeout_over_max_is_capped(raw: str, expected: float) -> None:
    """SHELL_TIMEOUT 超过 60 秒时封顶为 60 秒。"""
    config = load_config(None, environ={"SHELL_TIMEOUT": raw})
    assert config.shell_timeout == expected


@pytest.mark.parametrize(
    "raw",
    ["abc", "10s", "0", "-5", "nan", "inf", "-inf"],
)
def test_invalid_shell_timeout_raises_config_error_without_leaking_secret(
    raw: str,
) -> None:
    """非数字、非正数与非有限值都抛 ConfigError，且错误信息不泄露 API_KEY。"""
    environ = {
        "MODEL": "fake-model",
        "BASE_URL": "https://example.test",
        "API_KEY": SECRET,
        "SHELL_TIMEOUT": raw,
    }
    with pytest.raises(ConfigError) as excinfo:
        load_config(None, environ=environ)
    message = str(excinfo.value)
    assert "SHELL_TIMEOUT" in message
    assert SECRET not in message


def test_mode_argument_overrides_env_and_file(tmp_path: Path) -> None:
    """参数 mode 的优先级高于环境变量与 .env；传 None 时沿用环境变量。"""
    env_file = write_env_file(tmp_path, "MODE=read-only\n")
    env = {"MODE": "workspace"}
    assert load_config(env_file, environ=env, mode="full").mode == "full"
    assert load_config(env_file, environ=env, mode=None).mode == "workspace"
    assert load_config(env_file, environ={}, mode="full").mode == "full"
    assert load_config(env_file, environ={}, mode="read-only").mode == "read-only"
    assert load_config(None, environ={}, mode="workspace").mode == "workspace"
    assert load_config(None, environ={}, mode=" full ").mode == "full"


def test_mode_argument_combines_with_thinking_argument(tmp_path: Path) -> None:
    """参数 mode 与 thinking 可同时覆盖环境变量与 .env 中的对应项。"""
    env_file = write_env_file(
        tmp_path,
        f"THINKING=low\nMODE=workspace\nAPI_KEY={SECRET}\n",
    )
    config = load_config(
        env_file,
        environ={"THINKING": "high", "MODE": "workspace"},
        thinking="max",
        mode="read-only",
    )
    assert config.thinking == "max"
    assert config.mode == "read-only"
    assert config.api_key == SECRET


@pytest.mark.parametrize("bad_mode", ["admin", "readonly", "READ-ONLY"])
def test_invalid_mode_argument_raises_config_error(bad_mode: str) -> None:
    """参数 mode 非法时抛 ConfigError。"""
    with pytest.raises(ConfigError, match="MODE"):
        load_config(None, environ={}, mode=bad_mode)


def test_max_turns_default_and_dataclass_default() -> None:
    """MAX_TURNS 默认 8；未配置或留空时使用默认值。"""
    config = Config(
        model="fake-model",
        base_url="https://example.test",
        api_key="test-key",
    )
    assert config.max_turns == 8 == DEFAULT_MAX_TURNS
    assert load_config(None, environ={}).max_turns == 8


@pytest.mark.parametrize(
    ("source", "raw", "expected"),
    [
        ("env", "0", 0),
        ("env", "1", 1),
        ("env", " 12 ", 12),
        ("file", "3", 3),
        ("file", "0", 0),
    ],
)
def test_max_turns_parsed_from_env_and_file(
    tmp_path: Path,
    source: str,
    raw: str,
    expected: int,
) -> None:
    """MAX_TURNS 支持 .env 与环境变量，0 与非负整数均合法。"""
    if source == "env":
        config = load_config(None, environ={"MAX_TURNS": raw})
    else:
        env_file = write_env_file(tmp_path, f"MAX_TURNS={raw}\n")
        config = load_config(env_file, environ={})
    assert config.max_turns == expected


def test_max_turns_environment_overrides_file(tmp_path: Path) -> None:
    """环境变量 MAX_TURNS 优先于 .env。"""
    env_file = write_env_file(tmp_path, "MAX_TURNS=3\n")
    assert load_config(env_file, environ={"MAX_TURNS": "5"}).max_turns == 5


@pytest.mark.parametrize("raw", ["-1", "-8", "abc", "1.5", "8s", "0x10"])
def test_invalid_max_turns_raises_config_error_without_leaking_secret(
    raw: str,
) -> None:
    """非整数或负数 MAX_TURNS 抛 ConfigError，且错误信息不包含 API_KEY。"""
    environ = {
        "MODEL": "fake-model",
        "BASE_URL": "https://example.test",
        "API_KEY": SECRET,
        "MAX_TURNS": raw,
    }
    with pytest.raises(ConfigError) as excinfo:
        load_config(None, environ=environ)
    message = str(excinfo.value)
    assert "MAX_TURNS" in message
    assert raw in message
    assert SECRET not in message
