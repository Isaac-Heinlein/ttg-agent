r"""终端原始按键读取（P2b 全屏客户端模式）：跨平台返回统一的按键 token。

Windows 使用 ``msvcrt.getwch()``：扩展键以 ``\x00``/``\xe0`` 开头，再读第二个
字符映射为方向键、Home/End/Delete/PgUp/PgDn；POSIX 使用 ``termios`` 原始模式
与 ``os.read`` 读取字节，并解析 ANSI 转义序列（尽力支持；主平台为 Windows）。
可打印字符（含中文）直接返回单个字符，其余按键返回本模块导出的 ``KEY_*``
常量；无法识别的按键忽略。输入结束（EOF）时抛出 EOFError；Ctrl+C 既可能由
界面的 SIGINT 处理函数表现为 KeyboardInterrupt，也可能读成 ``KEY_CTRL_C``。
"""

from __future__ import annotations

import contextlib
import importlib
import os
import select
import sys
from collections.abc import Callable, Iterator
from typing import Any, cast

__all__ = [
    "KEY_BACKSPACE",
    "KEY_CTRL_C",
    "KEY_CTRL_D",
    "KEY_CTRL_U",
    "KEY_DELETE",
    "KEY_DOWN",
    "KEY_END",
    "KEY_ENTER",
    "KEY_ESC",
    "KEY_HOME",
    "KEY_LEFT",
    "KEY_PAGE_DOWN",
    "KEY_PAGE_UP",
    "KEY_RIGHT",
    "KEY_UP",
    "POSIX_ESCAPE_SEQUENCES",
    "SPECIAL_KEYS",
    "WINDOWS_SPECIAL_KEYS",
    "decode_posix_escape",
    "map_windows_key",
    "parse_posix_bytes",
    "read_key",
    "read_posix_key",
    "read_windows_key",
]

KEY_ENTER = "<enter>"
KEY_BACKSPACE = "<backspace>"
KEY_DELETE = "<delete>"
KEY_LEFT = "<left>"
KEY_RIGHT = "<right>"
KEY_HOME = "<home>"
KEY_END = "<end>"
KEY_UP = "<up>"
KEY_DOWN = "<down>"
KEY_PAGE_UP = "<page_up>"
KEY_PAGE_DOWN = "<page_down>"
KEY_CTRL_C = "<ctrl_c>"
KEY_CTRL_D = "<ctrl_d>"
KEY_CTRL_U = "<ctrl_u>"
KEY_ESC = "<esc>"

SPECIAL_KEYS: frozenset[str] = frozenset(
    {
        KEY_ENTER,
        KEY_BACKSPACE,
        KEY_DELETE,
        KEY_LEFT,
        KEY_RIGHT,
        KEY_HOME,
        KEY_END,
        KEY_UP,
        KEY_DOWN,
        KEY_PAGE_UP,
        KEY_PAGE_DOWN,
        KEY_CTRL_C,
        KEY_CTRL_D,
        KEY_CTRL_U,
        KEY_ESC,
    }
)

# msvcrt.getwch() 在 \x00/\xe0 之后返回的扫描码字符 → 统一 token。
WINDOWS_SPECIAL_KEYS: dict[str, str] = {
    "H": KEY_UP,
    "P": KEY_DOWN,
    "K": KEY_LEFT,
    "M": KEY_RIGHT,
    "G": KEY_HOME,
    "O": KEY_END,
    "S": KEY_DELETE,
    "I": KEY_PAGE_UP,
    "Q": KEY_PAGE_DOWN,
}

# POSIX 终端（xterm 等）常见转义序列 → 统一 token；未知序列由解析器忽略。
POSIX_ESCAPE_SEQUENCES: dict[bytes, str] = {
    b"\x1b[A": KEY_UP,
    b"\x1b[B": KEY_DOWN,
    b"\x1b[C": KEY_RIGHT,
    b"\x1b[D": KEY_LEFT,
    b"\x1b[H": KEY_HOME,
    b"\x1b[F": KEY_END,
    b"\x1b[1~": KEY_HOME,
    b"\x1b[4~": KEY_END,
    b"\x1b[7~": KEY_HOME,
    b"\x1b[8~": KEY_END,
    b"\x1b[3~": KEY_DELETE,
    b"\x1b[5~": KEY_PAGE_UP,
    b"\x1b[6~": KEY_PAGE_DOWN,
    b"\x1bOA": KEY_UP,
    b"\x1bOB": KEY_DOWN,
    b"\x1bOC": KEY_RIGHT,
    b"\x1bOD": KEY_LEFT,
    b"\x1bOH": KEY_HOME,
    b"\x1bOF": KEY_END,
}

_CONTROL_KEYS: dict[str, str] = {
    "\r": KEY_ENTER,
    "\n": KEY_ENTER,
    "\x08": KEY_BACKSPACE,
    "\x7f": KEY_BACKSPACE,
    "\x03": KEY_CTRL_C,
    "\x04": KEY_CTRL_D,
    "\x15": KEY_CTRL_U,
    "\x1b": KEY_ESC,
}

# POSIX 原始单字节控制字符 → token；0x7f 为 DEL（退格）。
_POSIX_SINGLE_BYTES: dict[int, str] = {
    0x0D: KEY_ENTER,
    0x0A: KEY_ENTER,
    0x08: KEY_BACKSPACE,
    0x7F: KEY_BACKSPACE,
    0x03: KEY_CTRL_C,
    0x04: KEY_CTRL_D,
    0x15: KEY_CTRL_U,
}


def map_windows_key(first: str, second: str | None = None) -> str | None:
    r"""把 Windows ``getwch`` 读到的一或两个字符映射为统一 token。

    ``first`` 为 ``\x00`` 或 ``\xe0`` 时表示扩展键，``second`` 是随后读到的扫描码
    字符（如 ``H`` 对应上方向键）；普通控制键与可打印字符（含中文）直接映射。
    无法识别的按键返回 None。
    """
    if first in ("\x00", "\xe0"):
        if second is None:
            return None
        return WINDOWS_SPECIAL_KEYS.get(second.upper())
    if first in _CONTROL_KEYS:
        return _CONTROL_KEYS[first]
    if not first or first < " ":
        return None
    return first


def _load_getwch() -> Callable[[], str]:
    """加载 Windows 的 ``msvcrt.getwch``；仅在未注入读取函数时调用。"""
    msvcrt = importlib.import_module("msvcrt")
    getwch = getattr(msvcrt, "getwch", None)
    if not callable(getwch):
        raise RuntimeError("当前平台不支持 msvcrt.getwch")
    return cast(Callable[[], str], getwch)


def read_windows_key(getwch: Callable[[], str] | None = None) -> str:
    """从 Windows 控制台读取一个按键 token；无法识别的按键忽略并继续读取。

    ``getwch`` 可注入（测试用假队列）；默认使用 ``msvcrt.getwch``。输入结束时
    ``getwch`` 抛出的 EOFError/KeyboardInterrupt 原样交给调用方处理。
    """
    reader = _load_getwch() if getwch is None else getwch
    while True:
        first = reader()
        second: str | None = None
        if first in ("\x00", "\xe0"):
            second = reader()
        token = map_windows_key(first, second)
        if token is not None:
            return token


def decode_posix_escape(sequence: bytes) -> str | None:
    """把一条完整 ANSI 转义序列映射为 token；未知序列返回 None。"""
    return POSIX_ESCAPE_SEQUENCES.get(sequence)


def _utf8_length(byte: int) -> int:
    """返回 UTF-8 首字节对应的字符字节数；非法首字节返回 0。"""
    if 0xC2 <= byte <= 0xDF:
        return 2
    if 0xE0 <= byte <= 0xEF:
        return 3
    if 0xF0 <= byte <= 0xF4:
        return 4
    return 0


def _consume_escape(data: bytes, index: int) -> tuple[str | None, int] | None:
    """尝试解析 ``data[index]`` 处以 ESC 开头的转义序列。

    返回 ``(token, 消费字节数)``，未知完整序列的 token 为 None；数据不足以判断
    序列是否完整时返回 None（需要继续读取字节）。裸 ESC（后接普通字符）按
    ``KEY_ESC`` 消费一个字节。
    """
    total = len(data)
    if index + 1 >= total:
        return None
    following = data[index + 1]
    if following == 0x5B:  # "["：CSI 序列，最终字节位于 0x40–0x7E。
        cursor = index + 2
        while cursor < total:
            byte = data[cursor]
            if 0x40 <= byte <= 0x7E:
                sequence = data[index : cursor + 1]
                return POSIX_ESCAPE_SEQUENCES.get(sequence), cursor + 1 - index
            cursor += 1
        return None
    if following == 0x4F:  # "O"：SS3 序列（应用模式方向键），固定 3 字节。
        if index + 2 >= total:
            return None
        sequence = data[index : index + 3]
        return POSIX_ESCAPE_SEQUENCES.get(sequence), 3
    return KEY_ESC, 1


def parse_posix_bytes(data: bytes) -> tuple[list[str], bytes]:
    """把 POSIX 原始字节缓冲解析为按键 token 列表与未完成的剩余字节。

    可打印 ASCII 与 UTF-8 字符（含中文）逐个解出；控制字节映射为对应 token；
    CSI/SS3 转义序列按已知映射识别，未知的完整序列与未知控制字节忽略；不完整
    的转义序列或 UTF-8 字符原样留在剩余字节中，交给调用方继续读取。数据末尾
    的裸 ESC 视为不完整（可能是序列开头），由读取函数在超时后按 ESC 处理。
    """
    tokens: list[str] = []
    index = 0
    total = len(data)
    while index < total:
        byte = data[index]
        if byte == 0x1B:
            escape = _consume_escape(data, index)
            if escape is None:
                return tokens, data[index:]
            token, consumed = escape
            if token is not None:
                tokens.append(token)
            index += consumed
            continue
        if byte in _POSIX_SINGLE_BYTES:
            tokens.append(_POSIX_SINGLE_BYTES[byte])
            index += 1
            continue
        if byte < 0x20 or byte == 0x7F:
            index += 1
            continue
        if byte < 0x80:
            tokens.append(chr(byte))
            index += 1
            continue
        length = _utf8_length(byte)
        if length == 0:
            index += 1
            continue
        if index + length > total:
            return tokens, data[index:]
        try:
            char = data[index : index + length].decode("utf-8")
        except UnicodeDecodeError:
            index += 1
            continue
        tokens.append(char)
        index += length
    return tokens, b""


@contextlib.contextmanager
def _posix_raw_mode() -> Iterator[None]:
    """临时把标准输入切到原始模式（关闭回显与行缓冲），退出时恢复设置。"""
    termios = importlib.import_module("termios")
    tty = importlib.import_module("tty")
    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def _read_posix_raw(timeout: float) -> bytes:
    """在 ``timeout`` 秒内等待标准输入并读取至多 1 个原始字节；超时返回空字节。"""
    fd = sys.stdin.fileno()
    ready, _, _ = select.select([fd], [], [], timeout)
    if not ready:
        return b""
    data = os.read(fd, 1)
    if not data:
        raise EOFError
    return data


def read_posix_key(read_bytes: Callable[[float], bytes] | None = None) -> str:
    """从 POSIX 终端原始输入读取一个按键 token（可注入 ``read_bytes`` 便于测试）。

    默认把标准输入临时切到原始模式；``read_bytes(timeout)`` 返回至多一个字节，
    超时返回 ``b""``，输入结束抛出 EOFError。单独的 ESC 在短超时后按 ESC 键
    返回；不完整的转义序列或 UTF-8 字符超时后安全丢弃；未知按键忽略。仅在
    注入 ``read_bytes`` 时不改动终端设置。
    """
    reader = _read_posix_raw if read_bytes is None else read_bytes
    raw_mode: Any = (
        contextlib.nullcontext() if read_bytes is not None else _posix_raw_mode()
    )
    with raw_mode:
        buffer = b""
        while True:
            if not buffer:
                chunk = reader(0.0)
                if not chunk:
                    chunk = reader(0.05)
                if chunk:
                    buffer += chunk
                continue
            tokens, leftover = parse_posix_bytes(buffer)
            if tokens:
                return tokens[0]
            if leftover == b"\x1b":
                more = reader(0.05)
                if more:
                    buffer = leftover + more
                    continue
                return KEY_ESC
            if not leftover:
                buffer = b""
                continue
            more = reader(0.05)
            if more:
                buffer = leftover + more
                continue
            buffer = b""


def _is_windows() -> bool:
    """判断当前平台是否为 Windows（测试可替换以验证 ``read_key`` 分派）。"""
    return os.name == "nt"


def read_key() -> str:
    """读取一个按键 token：Windows 用 ``msvcrt.getwch``，POSIX 解析原始字节。"""
    if _is_windows():
        return read_windows_key()
    return read_posix_key()
