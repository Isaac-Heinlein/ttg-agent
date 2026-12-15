"""file_read 工具：读取工作区内的 UTF-8 文本文件。"""

from __future__ import annotations

from agent.executor import ToolContext, ToolError
from agent.registry import tool
from agent.tools.sandbox import resolve_path


@tool(
    name="file_read",
    description=(
        "读取工作区内的 UTF-8 文本文件并返回其内容。"
        "需要查看工作区里已有的文本文件（源代码、配置、笔记等）时使用；"
        "写入或修改文件请用 file_write，读取工作区外的路径、二进制文件或超大文件时"
        "不要使用。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "要读取的文件路径；相对路径按工作区解析，"
                    "非 full 模式下不能越出工作区。"
                ),
            }
        },
        "required": ["path"],
    },
    timeout=10.0,
    permission="read",
)
def file_read(path: str, ctx: ToolContext) -> str:
    """读取工作区内的 UTF-8 文本文件并返回内容；越界、目录或解码失败抛 ToolError。"""
    target = resolve_path(path, ctx.workspace, ctx.mode)
    if target.is_dir():
        raise ToolError(f"路径是目录，无法读取文件：{path}")
    if not target.exists():
        raise ToolError(f"文件不存在：{path}")
    try:
        return target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        raise ToolError(f"文件不是合法的 UTF-8 文本：{path}") from None
    except OSError as exc:
        raise ToolError(f"读取文件失败：{path}（{exc}）") from None
