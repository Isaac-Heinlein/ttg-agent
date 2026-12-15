"""工具注册表：ToolSpec 定义、装饰器登记与自动发现。

约定一个工具一个文件，放在 ``agent.tools`` 包下，用 ``@tool(...)`` 装饰器登记到
模块级 ``default_registry``；``discover_tools()`` 按模块名排序扫描并导入工具模块。
新增工具只需增加文件，不改循环与注册表。
"""

from __future__ import annotations

import copy
import importlib
import pkgutil
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "TOOL_TIMEOUT_DEFAULT",
    "ToolRegistry",
    "ToolSpec",
    "default_registry",
    "discover_tools",
    "tool",
]

TOOL_TIMEOUT_DEFAULT: float = 10.0
_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")
_NAME_MAX_LEN = 64
_PERMISSIONS: tuple[str, ...] = ("read", "write")


@dataclass
class ToolSpec:
    """一个工具的完整定义：给模型看的描述、参数 Schema 与执行信息。"""

    name: str
    description: str
    parameters: dict[str, Any]
    timeout: float = TOOL_TIMEOUT_DEFAULT
    permission: str = "read"
    concurrency: bool = False
    handler: Callable[..., Any] | None = None


def _validate_spec(spec: ToolSpec) -> None:
    """校验工具定义；名称、描述、Schema、超时、权限或处理函数非法时抛出 ValueError。"""
    if not isinstance(spec.name, str) or _NAME_PATTERN.fullmatch(spec.name) is None:
        raise ValueError(
            f"工具名称非法：{spec.name!r}（只允许小写字母、数字与下划线，且以字母开头）"
        )
    if len(spec.name) > _NAME_MAX_LEN:
        raise ValueError(f"工具名称过长：{spec.name!r}（最多 {_NAME_MAX_LEN} 个字符）")
    if not isinstance(spec.description, str) or not spec.description.strip():
        raise ValueError(f"工具描述不能为空：{spec.name}")
    if not isinstance(spec.parameters, dict):
        raise ValueError(f"工具参数 Schema 必须是字典：{spec.name}")
    if (
        not isinstance(spec.timeout, (int, float))
        or isinstance(spec.timeout, bool)
        or spec.timeout <= 0
    ):
        raise ValueError(f"工具超时必须是正数：{spec.name}")
    if spec.permission not in _PERMISSIONS:
        raise ValueError(
            f"工具权限只能是 read 或 write：{spec.name}（当前 {spec.permission!r}）"
        )
    if spec.handler is not None and not callable(spec.handler):
        raise ValueError(f"工具处理函数不可调用：{spec.name}")


class ToolRegistry:
    """工具注册表：按注册顺序保存工具定义，并按名称过滤导出模型可用的工具 Schema。"""

    def __init__(self) -> None:
        """初始化空注册表，内部字典保持工具的注册顺序。"""
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        """登记一个工具；名称非法或与已登记工具重名时抛出 ValueError。"""
        _validate_spec(spec)
        if spec.name in self._specs:
            raise ValueError(f"工具重名：{spec.name}")
        self._specs[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        """按名称取工具定义；未登记时返回 None。"""
        return self._specs.get(name)

    def names(self) -> list[str]:
        """返回全部工具名，顺序与注册顺序一致。"""
        return list(self._specs)

    def specs(self, names: list[str] | None = None) -> list[ToolSpec]:
        """按注册顺序返回工具定义。

        ``names`` 为 None 取全部，为空列表返回空列表，否则只保留名单中已登记的工具。
        """
        if names is None:
            return list(self._specs.values())
        if not names:
            return []
        wanted = set(names)
        return [spec for name, spec in self._specs.items() if name in wanted]

    def schemas(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        """导出 Chat Completions 的 tools 数组。

        每项形如 ``{"type": "function", "function": {"name", "description",
        "parameters"}}``；``names`` 的过滤规则与 :meth:`specs` 相同，输出顺序与注册
        顺序一致。``parameters`` 会深拷贝，避免调用方误改注册表内的定义。
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": copy.deepcopy(spec.parameters),
                },
            }
            for spec in self.specs(names)
        ]


default_registry = ToolRegistry()


def tool[F: Callable[..., Any]](
    *,
    name: str,
    description: str,
    parameters: dict[str, Any],
    timeout: float = TOOL_TIMEOUT_DEFAULT,
    permission: str = "read",
    concurrency: bool = False,
) -> Callable[[F], F]:
    """装饰器：把被装饰函数登记为工具并原样返回该函数。

    登记目标是模块级 :data:`default_registry`；重名或名称非法会在模块导入阶段
    立即抛出 ValueError，便于启动时尽早发现。
    """

    def decorator(func: F) -> F:
        """构造 ToolSpec 并登记，返回原函数以保持可直接调用。"""
        default_registry.register(
            ToolSpec(
                name=name,
                description=description,
                parameters=parameters,
                timeout=timeout,
                permission=permission,
                concurrency=concurrency,
                handler=func,
            )
        )
        return func

    return decorator


def discover_tools() -> ToolRegistry:
    """扫描并导入 ``agent.tools`` 下的全部工具模块，返回 :data:`default_registry`。

    模块按完整名称排序后逐个导入，名称以下划线开头的模块跳过。重复调用是幂等的：
    已导入的模块不会再次执行，因此不会重复登记。
    """
    package = importlib.import_module("agent.tools")
    prefix = f"{package.__name__}."
    module_infos = sorted(
        pkgutil.iter_modules(package.__path__, prefix=prefix),
        key=lambda info: info.name,
    )
    for info in module_infos:
        short_name = info.name[len(prefix) :]
        if short_name.startswith("_"):
            continue
        importlib.import_module(info.name)
    return default_registry
