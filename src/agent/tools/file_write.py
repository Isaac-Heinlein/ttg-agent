"""file_write 工具：把文本内容覆盖写入工作区内的 UTF-8 文件。"""

from __future__ import annotations

from agent.executor import ToolContext, ToolError
from agent.registry import tool
from agent.tools.sandbox import resolve_path

__all__ = ["FILE_WRITE_LIMIT", "file_write"]

FILE_WRITE_LIMIT = 200000


@tool(
    name="file_write",
    description=(
        "把文本内容写入工作区内的文件：覆盖写入，必要时自动创建父目录。"
        "需要新建文件或整体改写已有文本文件时使用（执行前会请求用户确认）；"
        "只读查看请用 file_read，追加内容、读写二进制文件或越出工作区（full 模式除外）"
        "时不要使用。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "要写入的文件路径；相对路径按工作区解析，"
                    "非 full 模式下不能越出工作区。"
                ),
            },
            "content": {
                "type": "string",
                "description": "要写入的完整文本内容（UTF-8，最多 200000 个字符）。",
            },
        },
        "required": ["path", "content"],
    },
    timeout=10.0,
    permission="write",
)
def file_write(path: str, content: str, ctx: ToolContext) -> str:
    """把内容覆盖写入工作区内的 UTF-8 文件，返回写入字符数与解析后的绝对路径。"""
    target = resolve_path(path, ctx.workspace, ctx.mode)
    if len(content) > FILE_WRITE_LIMIT:
        raise ToolError(
            f"写入内容过长：最多 {FILE_WRITE_LIMIT} 个字符（当前 {len(content)} 个）"
        )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        # newline="" 保持原样写入，避免 Windows 下 \n 被改写成 \r\n。
        target.write_text(content, encoding="utf-8", newline="")
    except OSError as exc:
        raise ToolError(f"写入文件失败：{path}（{exc}）") from None
    return f"已写入 {len(content)} 个字符：{target}"
