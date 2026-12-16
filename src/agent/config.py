"""配置读取：解析 .env 与环境变量，生成运行配置。"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from agent import paths

THINKING_LEVELS: tuple[str, ...] = ("low", "high", "max")
MODE_VALUES: tuple[str, ...] = ("read-only", "workspace", "full")
DEFAULT_THINKING = "high"
DEFAULT_MODE = "workspace"
DEFAULT_WORKSPACE = "workspace"
DEFAULT_SHELL_TIMEOUT = 10.0
MAX_SHELL_TIMEOUT = 60.0
DEFAULT_MAX_TURNS = 8
DEFAULT_ENV_FILE = Path(".env")

_KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConfigError(Exception):
    """配置取值错误（例如非法的思考档位或权限模式）。"""


@dataclass(frozen=True)
class Config:
    """运行所需配置；API Key 只保存在内存中，不写入日志或数据库。"""

    model: str
    base_url: str
    api_key: str
    thinking: str = DEFAULT_THINKING
    mode: str = DEFAULT_MODE
    workspace: Path = Path(DEFAULT_WORKSPACE)
    shell_timeout: float = DEFAULT_SHELL_TIMEOUT
    max_turns: int = DEFAULT_MAX_TURNS


def _parse_value(raw_value: str) -> str:
    """解析 .env 中一个值：去掉引号与未加引号时的行内注释。"""
    value = raw_value.strip()
    if value[:1] in ("'", '"'):
        quote = value[0]
        end = value.find(quote, 1)
        if end != -1:
            return value[1:end]
    for index, char in enumerate(value):
        if char == "#" and index > 0 and value[index - 1].isspace():
            return value[:index].rstrip()
    return value


def parse_dotenv(text: str) -> dict[str, str]:
    """解析 .env 文本，支持空行、# 注释、KEY=VALUE、可选引号与 export 前缀。"""
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        key = key.strip()
        if _KEY_PATTERN.fullmatch(key) is None:
            continue
        values[key] = _parse_value(raw_value)
    return values


def load_config(
    env_file: Path | str | None = DEFAULT_ENV_FILE,
    *,
    environ: Mapping[str, str] | None = None,
    thinking: str | None = None,
    mode: str | None = None,
    base_dir: Path | None = None,
) -> Config:
    """读取配置：环境变量优先于 .env，thinking/mode 参数优先于两者。

    缺少 MODEL / BASE_URL / API_KEY 时返回空字符串，由 Agent.run 统一报
    config_error；非法的 THINKING / MODE / SHELL_TIMEOUT / MAX_TURNS 取值抛出
    ConfigError。SHELL_TIMEOUT 默认 10 秒，超过 60 秒时封顶为 60 秒；
    MAX_TURNS 默认 8，必须是非负整数（0 表示不给模型任何工具）。
    base_dir 用于解析相对 WORKSPACE（默认当前目录；安装后传用户数据目录）。
    """
    if env_file == DEFAULT_ENV_FILE:
        env_file = paths.env_file()
    if base_dir is None:
        base_dir = paths.home_dir()
    env = os.environ if environ is None else environ
    file_values: dict[str, str] = {}
    if env_file is not None:
        path = Path(env_file)
        if path.is_file():
            file_values = parse_dotenv(path.read_text(encoding="utf-8"))

    def raw(name: str, default: str = "") -> str:
        if name in env:
            return env[name]
        return file_values.get(name, default)

    if thinking is not None:
        selected_thinking = thinking.strip()
    else:
        selected_thinking = (
            raw("THINKING", DEFAULT_THINKING) or DEFAULT_THINKING
        ).strip()
    if selected_thinking not in THINKING_LEVELS:
        raise ConfigError(
            f"THINKING 取值无效：{selected_thinking!r}（可选：low/high/max）"
        )

    if mode is not None:
        selected_mode = mode.strip()
    else:
        selected_mode = (raw("MODE", DEFAULT_MODE) or DEFAULT_MODE).strip()
    if selected_mode not in MODE_VALUES:
        raise ConfigError(
            f"MODE 取值无效：{selected_mode!r}（可选：read-only/workspace/full）"
        )

    raw_workspace = (raw("WORKSPACE", DEFAULT_WORKSPACE) or DEFAULT_WORKSPACE).strip()
    workspace = Path(raw_workspace).expanduser()
    if not workspace.is_absolute():
        workspace = (base_dir / workspace).resolve()

    raw_shell_timeout = (raw("SHELL_TIMEOUT", "") or "").strip()
    shell_timeout = DEFAULT_SHELL_TIMEOUT
    if raw_shell_timeout:
        try:
            parsed_shell_timeout = float(raw_shell_timeout)
        except ValueError as exc:
            raise ConfigError(
                f"SHELL_TIMEOUT 取值无效：{raw_shell_timeout!r}（应为正数，上限 60 秒）"
            ) from exc
        if not math.isfinite(parsed_shell_timeout) or parsed_shell_timeout <= 0:
            raise ConfigError(
                f"SHELL_TIMEOUT 取值无效：{raw_shell_timeout!r}（应为正数，上限 60 秒）"
            )
        shell_timeout = min(parsed_shell_timeout, MAX_SHELL_TIMEOUT)

    raw_max_turns = (raw("MAX_TURNS", "") or "").strip()
    max_turns = DEFAULT_MAX_TURNS
    if raw_max_turns:
        try:
            parsed_max_turns = int(raw_max_turns)
        except ValueError as exc:
            raise ConfigError(
                f"MAX_TURNS 取值无效：{raw_max_turns!r}（应为非负整数）"
            ) from exc
        if parsed_max_turns < 0:
            raise ConfigError(f"MAX_TURNS 取值无效：{raw_max_turns!r}（应为非负整数）")
        max_turns = parsed_max_turns

    return Config(
        model=raw("MODEL").strip(),
        base_url=raw("BASE_URL").strip(),
        api_key=raw("API_KEY").strip(),
        thinking=selected_thinking,
        mode=selected_mode,
        workspace=workspace,
        shell_timeout=shell_timeout,
        max_turns=max_turns,
    )
