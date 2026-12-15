"""shell 工具：在工作区目录下执行一条 shell 命令并返回输出。"""

from __future__ import annotations

import locale
import subprocess

from agent.executor import ToolContext, ToolError, ToolTimeout
from agent.registry import tool
from agent.tools.sandbox import validate_shell_command

__all__ = ["shell"]


def _local_encoding() -> str:
    """返回当前系统的本地编码（用于解码子进程输出），缺省为 UTF-8。"""
    return locale.getpreferredencoding(False) or "utf-8"


def _decode_output(data: bytes | None) -> str:
    """按系统本地编码解码子进程输出，无法解码的字节用替换字符代替。

    统一换行符并去掉每行末尾空白与首尾空行，便于跨平台比较和回填模型。
    """
    if not data:
        return ""
    text = data.decode(_local_encoding(), errors="replace")
    return "\n".join(line.rstrip() for line in text.splitlines()).strip()


def _merge_output(stdout_text: str, stderr_text: str) -> str:
    """合并 stdout 与 stderr 文本；两者都非空时以换行连接。"""
    if stdout_text and stderr_text:
        return f"{stdout_text}\n{stderr_text}"
    return stdout_text or stderr_text


@tool(
    name="shell",
    description=(
        "在工作区目录下执行一条 shell 命令并返回输出（stdout 与 stderr 合并）。"
        "需要运行命令行程序（如 python、git、dir/ls）查看信息或执行脚本时使用；"
        "读写文件优先用 file_read/file_write，查询演示数据库用 sql_query，"
        "执行危险或破坏性命令时不要使用；workspace 模式下只允许白名单内的简单命令。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": (
                    '要执行的单条 shell 命令，例如 dir 或 python -c "print(1+1)"；'
                    "workspace 模式下不能包含 ; | & > < 反引号或换行。"
                ),
            }
        },
        "required": ["command"],
    },
    timeout=10.0,
    permission="write",
)
def shell(command: str, ctx: ToolContext) -> str:
    """在工作区内执行 shell 命令并返回合并后的输出。

    ``cwd`` 固定为 ``ctx.workspace``（full 模式也不改变）；超时抛 ToolTimeout，
    退出码非 0 或无法启动进程抛 ToolError；成功但无输出时返回 ``（无输出）``。
    """
    validate_shell_command(command, ctx.mode)
    workspace = ctx.workspace
    if not workspace.is_dir():
        raise ToolError(f"工作区目录不存在：{workspace}")
    try:
        completed = subprocess.run(
            command,
            shell=True,
            cwd=workspace,
            capture_output=True,
            timeout=ctx.timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise ToolTimeout(f"shell 命令执行超时（超过 {ctx.timeout:g} 秒）") from None
    except OSError as exc:
        raise ToolError(f"无法执行 shell 命令：{exc}") from None
    except ValueError as exc:
        raise ToolError(f"shell 命令无效：{exc}") from None

    stdout_text = _decode_output(completed.stdout)
    stderr_text = _decode_output(completed.stderr)
    output = _merge_output(stdout_text, stderr_text)
    if completed.returncode != 0:
        detail = output or "（无输出）"
        raise ToolError(f"命令执行失败（退出码 {completed.returncode}）：{detail}")
    return output or "（无输出）"
