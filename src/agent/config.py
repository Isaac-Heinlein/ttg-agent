"""配置读取：解析 .env 与环境变量，生成运行配置。"""

from __future__ import annotations

import math
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, replace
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
DEFAULT_MODEL_NAME = "default"
DEFAULT_PROVIDER_NAME = "default"
DEFAULT_MODEL_DISPLAY_NAME = "主模型"

_KEY_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ConfigError(Exception):
    """配置取值错误（例如非法的思考档位或权限模式）。"""


@dataclass(frozen=True)
class Provider:
    """备用厂商注册表项：Key 的环境变量名、OpenAI 兼容地址与按优先级排列的候选模型。

    ``supports_reasoning_effort`` 为 False 表示请求里不发送顶层
    ``reasoning_effort``（这些厂商的兼容接口不接受该参数）。
    """

    name: str
    display_name: str
    env_var: str
    base_url: str
    candidate_models: tuple[str, ...]
    supports_reasoning_effort: bool = False


PROVIDERS: tuple[Provider, ...] = (
    Provider(
        name="qwen",
        display_name="通义千问",
        env_var="DASHSCOPE_API_KEY",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        candidate_models=("qwen-plus", "qwen3-max"),
    ),
    Provider(
        name="kimi",
        display_name="Kimi",
        env_var="MOONSHOT_API_KEY",
        base_url="https://api.moonshot.cn/v1",
        candidate_models=("kimi-k3.1-pro", "kimi-k3", "kimi-k2.6", "kimi-k2.7-code"),
    ),
    Provider(
        name="minimax",
        display_name="MiniMax",
        env_var="MINIMAX_API_KEY",
        base_url="https://api.minimaxi.com/v1",
        candidate_models=(
            "MiniMax-M4",
            "MiniMax-M3",
            "MiniMax-M3.1-Flash",
            "MiniMax-M2.7",
        ),
    ),
    Provider(
        name="zhipu",
        display_name="智谱 GLM",
        env_var="ZHIPUAI_API_KEY",
        base_url="https://open.bigmodel.cn/api/paas/v4",
        candidate_models=("glm-4.6", "glm-4.5", "glm-4.5-flash"),
    ),
)


@dataclass(frozen=True)
class ModelEntry:
    """一个可选模型：条目名称、所属厂商与发起请求所需的模型名、地址与密钥。

    ``api_key`` 只保存在内存中；对外接口（如 ``/api/models``）只暴露
    name / display_name / model / provider 四个字段。
    """

    name: str
    display_name: str
    model: str
    base_url: str
    api_key: str
    provider: str = DEFAULT_PROVIDER_NAME
    supports_reasoning_effort: bool = True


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
    models: tuple[ModelEntry, ...] = ()
    supports_reasoning_effort: bool = True

    def model_names(self) -> tuple[str, ...]:
        """返回全部可选模型的条目名称；没有任何条目时只有主模型 default。"""
        if not self.models:
            return (DEFAULT_MODEL_NAME,)
        return tuple(entry.name for entry in self.models)

    def find_model(self, name: str) -> ModelEntry | None:
        """按条目名称（不区分大小写）查找模型条目；没有时返回 None。"""
        key = name.strip().lower()
        if not key:
            return None
        for entry in self.models:
            if entry.name.lower() == key:
                return entry
        return None

    def select_model(self, name: str) -> Config:
        """返回绑定到指定条目的新配置（模型名、地址、密钥与思考参数能力一并切换）。

        未知名称抛出 ConfigError 并列出可用名称；没有任何条目且名称为
        default 时原样返回。
        """
        entry = self.find_model(name)
        if entry is not None:
            return replace(
                self,
                model=entry.model,
                base_url=entry.base_url,
                api_key=entry.api_key,
                supports_reasoning_effort=entry.supports_reasoning_effort,
            )
        key = name.strip()
        if not self.models and key.lower() == DEFAULT_MODEL_NAME:
            return self
        raise ConfigError(
            f"未知模型名称：{key!r}（可用：{'、'.join(self.model_names())}）"
        )

    def rebind_primary(self) -> Config:
        """按当前 model/base_url/api_key 重建第一项主模型条目，备用厂商条目保持不变。"""
        rest = tuple(entry for entry in self.models if entry.name != DEFAULT_MODEL_NAME)
        primary = ModelEntry(
            name=DEFAULT_MODEL_NAME,
            display_name=DEFAULT_MODEL_DISPLAY_NAME,
            model=self.model,
            base_url=self.base_url,
            api_key=self.api_key,
        )
        return replace(self, models=(primary, *rest))


def _registry_env(name: str) -> str:
    """从 Windows 注册表读取持久化的环境变量（HKLM → HKCU）。

    用于当前进程没有继承新设置的环境变量的场景；非 Windows、键不存在或
    读取失败都返回空字符串。只返回值，不打印、不记录。
    """
    if sys.platform != "win32":
        return ""
    try:
        import winreg
    except ImportError:  # pragma: no cover - Windows 总带有 winreg
        return ""
    locations: tuple[tuple[int, str], ...] = (
        (
            winreg.HKEY_LOCAL_MACHINE,
            r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
        ),
        (winreg.HKEY_CURRENT_USER, r"Environment"),
    )
    for root, subkey in locations:
        try:
            with winreg.OpenKey(root, subkey) as key:
                value, _kind = winreg.QueryValueEx(key, name)
        except Exception:  # 键不存在、无权限或注册表不可用都视为没有该变量
            continue
        if isinstance(value, str) and value.strip():
            return value
    return ""


def _no_registry(_name: str) -> str:
    """显式传入 environ 时使用的空注册表查找：不读取系统注册表。"""
    return ""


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

    ``models`` 为可选模型条目：主模型（.env 的 MODEL）固定为第一项
    ``default``；之后按 ``PROVIDERS`` 顺序追加有 Key 的备用厂商，Key 按
    ``os.environ`` → Windows 注册表（HKLM → HKCU）查找，显式传入 environ
    时不查注册表。.env 或环境变量可用 ``MODEL_<厂商大写>`` / ``BASE_URL_<…>``
    / ``API_KEY_<…>`` 覆盖某厂商的默认值；没有 Key 的厂商不出现、不报错。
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

    model = raw("MODEL").strip()
    base_url = raw("BASE_URL").strip()
    api_key = raw("API_KEY").strip()
    registry = _registry_env if environ is None else _no_registry

    entries: list[ModelEntry] = [
        ModelEntry(
            name=DEFAULT_MODEL_NAME,
            display_name=DEFAULT_MODEL_DISPLAY_NAME,
            model=model,
            base_url=base_url,
            api_key=api_key,
        )
    ]
    for provider in PROVIDERS:
        suffix = provider.name.upper()
        provider_key = (
            raw(f"API_KEY_{suffix}")
            or raw(provider.env_var)
            or registry(provider.env_var)
        ).strip()
        if not provider_key:
            continue
        entries.append(
            ModelEntry(
                name=provider.name,
                display_name=provider.display_name,
                model=(raw(f"MODEL_{suffix}").strip() or provider.candidate_models[0]),
                base_url=(raw(f"BASE_URL_{suffix}").strip() or provider.base_url),
                api_key=provider_key,
                provider=provider.name,
                supports_reasoning_effort=provider.supports_reasoning_effort,
            )
        )

    return Config(
        model=model,
        base_url=base_url,
        api_key=api_key,
        thinking=selected_thinking,
        mode=selected_mode,
        workspace=workspace,
        shell_timeout=shell_timeout,
        max_turns=max_turns,
        models=tuple(entries),
    )
