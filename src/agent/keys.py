r"""终端原始按键读取（P2b 全屏客户端模式）：跨平台返回统一的按键 token。

Windows 真实路径使用 ``ReadConsoleInputW`` 统一读按键与鼠标滚轮（虚拟键码映射
方向键、Home/End/Delete/PgUp/PgDn，滚轮映射 ``KEY_WHEEL_*``）；注入 ``getwch``
时仍走旧 ``msvcrt`` 扩展键路径（``\x00``/``\xe0`` 开头再读第二字符）。POSIX 使用
``termios`` 原始模式与 ``os.read`` 读取字节，并解析 ANSI 转义序列（尽力支持；
主平台为 Windows，滚轮仅 Windows）。
可打印字符（含中文）直接返回单个字符，其余按键返回本模块导出的 ``KEY_*``
常量；无法识别的按键忽略。输入结束（EOF）时抛出 EOFError；Ctrl+C 既可能由
界面的 SIGINT 处理函数表现为 KeyboardInterrupt，也可能读成 ``KEY_CTRL_C``。
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import os
import select
import sys
from collections.abc import Callable, Iterator
from typing import Any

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
    "KEY_WHEEL_DOWN",
    "KEY_WHEEL_UP",
    "POSIX_ESCAPE_SEQUENCES",
    "SPECIAL_KEYS",
    "WINDOWS_SPECIAL_KEYS",
    "decode_posix_escape",
    "map_console_key",
    "map_windows_key",
    "parse_posix_bytes",
    "read_key",
    "read_posix_key",
    "read_windows_key",
    "wheel_token",
    "windows_input_mode",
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
KEY_WHEEL_UP = "<wheel_up>"
KEY_WHEEL_DOWN = "<wheel_down>"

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
        KEY_WHEEL_UP,
        KEY_WHEEL_DOWN,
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


# Windows 控制台输入（ReadConsoleInputW）所需常量与结构体；仅 Windows 真实路径使用。
_STD_INPUT_HANDLE = -10
_KEY_EVENT = 0x0001
_MOUSE_EVENT = 0x0002
_MOUSE_WHEELED = 0x0004
_ENABLE_MOUSE_INPUT = 0x0010
_ENABLE_EXTENDED_FLAGS = 0x0080
_ENABLE_QUICK_EDIT_MODE = 0x0040
_ENABLE_LINE_INPUT = 0x0002
_ENABLE_ECHO_INPUT = 0x0004
_LEFT_CTRL_PRESSED = 0x0008
_RIGHT_CTRL_PRESSED = 0x0004
_VK_BACK = 0x08
_VK_RETURN = 0x0D
_VK_ESCAPE = 0x1B
_VK_PRIOR = 0x21
_VK_NEXT = 0x22
_VK_END = 0x23
_VK_HOME = 0x24
_VK_LEFT = 0x25
_VK_UP = 0x26
_VK_RIGHT = 0x27
_VK_DOWN = 0x28
_VK_DELETE = 0x2E

_VK_TOKENS: dict[int, str] = {
    _VK_RETURN: KEY_ENTER,
    _VK_ESCAPE: KEY_ESC,
    _VK_BACK: KEY_BACKSPACE,
    _VK_DELETE: KEY_DELETE,
    _VK_PRIOR: KEY_PAGE_UP,
    _VK_NEXT: KEY_PAGE_DOWN,
    _VK_UP: KEY_UP,
    _VK_DOWN: KEY_DOWN,
    _VK_LEFT: KEY_LEFT,
    _VK_RIGHT: KEY_RIGHT,
    _VK_HOME: KEY_HOME,
    _VK_END: KEY_END,
}


class _COORD(ctypes.Structure):
    """控制台坐标（鼠标位置）。"""

    _fields_ = [("X", ctypes.c_short), ("Y", ctypes.c_short)]


class _KEY_EVENT_RECORD(ctypes.Structure):
    """KEY_EVENT_RECORD：按键按下/抬起、虚拟键码与 Unicode 字符。"""

    _fields_ = [
        ("bKeyDown", ctypes.c_int),
        ("wRepeatCount", ctypes.c_ushort),
        ("wVirtualKeyCode", ctypes.c_ushort),
        ("wVirtualScanCode", ctypes.c_ushort),
        ("UnicodeChar", ctypes.c_wchar),
        ("dwControlKeyState", ctypes.c_uint),
    ]


class _MOUSE_EVENT_RECORD(ctypes.Structure):
    """MOUSE_EVENT_RECORD：滚轮时 dwButtonState 高 16 位为有符号增量。"""

    _fields_ = [
        ("dwMousePosition", _COORD),
        ("dwButtonState", ctypes.c_uint),
        ("dwControlKeyState", ctypes.c_uint),
        ("dwEventFlags", ctypes.c_uint),
    ]


class _INPUT_EVENT(ctypes.Union):
    """INPUT_RECORD 的事件联合；补 padding 保证不小于真实联合尺寸。"""

    _fields_ = [
        ("KeyEvent", _KEY_EVENT_RECORD),
        ("MouseEvent", _MOUSE_EVENT_RECORD),
        ("_pad", ctypes.c_ubyte * 16),
    ]


class _INPUT_RECORD(ctypes.Structure):
    """INPUT_RECORD：EventType + 事件联合。"""

    _fields_ = [("EventType", ctypes.c_ushort), ("Event", _INPUT_EVENT)]


def _kernel32() -> ctypes.WinDLL:
    """懒加载 kernel32 并声明签名（仅 Windows 调用，避免 POSIX 导入失败）。"""
    lib = ctypes.WinDLL("kernel32", use_last_error=True)
    lib.GetStdHandle.restype = ctypes.c_void_p
    lib.GetStdHandle.argtypes = [ctypes.c_uint]
    lib.ReadConsoleInputW.restype = ctypes.c_int
    lib.ReadConsoleInputW.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(_INPUT_RECORD),
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_uint),
    ]
    lib.GetConsoleMode.restype = ctypes.c_int
    lib.GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
    lib.SetConsoleMode.restype = ctypes.c_int
    lib.SetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    return lib


def map_console_key(vk: int, char: str, ctrl: bool) -> str | None:
    """把控制台 KEY_EVENT 映射为统一 token；Ctrl+C/D/U 优先，其余 Ctrl+导航等同普通键。

    与旧 getwch 扩展键路径保持一致（扩展前缀不看修饰键），避免 Ctrl+方向等行为回归。
    """
    if ctrl:
        if vk == ord("C") or char == "\x03":
            return KEY_CTRL_C
        if vk == ord("D") or char == "\x04":
            return KEY_CTRL_D
        if vk == ord("U") or char == "\x15":
            return KEY_CTRL_U
    if vk in _VK_TOKENS:
        return _VK_TOKENS[vk]
    if char and char >= " ":
        return char
    return None


def wheel_token(event_flags: int, button_state: int) -> str | None:
    """垂直滚轮→WHEEL_UP/DOWN（delta 高 16 位有符号）；水平滚轮与其它鼠标事件忽略。"""
    if not event_flags & _MOUSE_WHEELED:
        return None
    delta = (button_state >> 16) & 0xFFFF
    if delta >= 0x8000:
        delta -= 0x10000
    if delta > 0:
        return KEY_WHEEL_UP
    if delta < 0:
        return KEY_WHEEL_DOWN
    return None


@contextlib.contextmanager
def windows_input_mode() -> Iterator[None]:
    """临时启用鼠标输入与扩展标志（保留 Ctrl+C 处理语义），退出恢复原控制台模式。

    非 Windows 为空操作。关闭行输入/回显以原始读取按键；清除 QuickEdit（否则传统
    conhost 把滚轮消费为缓冲区滚动、不进输入缓冲）；滚轮事件由此进入输入缓冲。
    SetConsoleMode 失败时按旧模式降级（按键仍可用、滚轮静默缺失）。
    """
    if os.name != "nt":
        yield
        return
    kernel32 = _kernel32()
    handle = kernel32.GetStdHandle(_STD_INPUT_HANDLE)
    old = ctypes.c_uint()
    if not kernel32.GetConsoleMode(handle, ctypes.byref(old)):
        yield
        return
    new = (old.value | _ENABLE_MOUSE_INPUT | _ENABLE_EXTENDED_FLAGS) & ~(
        _ENABLE_LINE_INPUT | _ENABLE_ECHO_INPUT | _ENABLE_QUICK_EDIT_MODE
    )
    if not kernel32.SetConsoleMode(handle, new):
        yield
        return
    try:
        yield
    finally:
        kernel32.SetConsoleMode(handle, old.value)


def _read_console_token(handle: int) -> str | None:
    """读一条 INPUT_RECORD：按键按下→map_console_key，滚轮→wheel_token；其余忽略。"""
    kernel32 = _kernel32()
    record = _INPUT_RECORD()
    read = ctypes.c_uint()
    ok = kernel32.ReadConsoleInputW(handle, ctypes.byref(record), 1, ctypes.byref(read))
    if not ok or read.value == 0:
        raise EOFError
    if record.EventType == _KEY_EVENT and record.Event.KeyEvent.bKeyDown:
        key = record.Event.KeyEvent
        ctrl = bool(key.dwControlKeyState & (_LEFT_CTRL_PRESSED | _RIGHT_CTRL_PRESSED))
        return map_console_key(key.wVirtualKeyCode, key.UnicodeChar, ctrl)
    if record.EventType == _MOUSE_EVENT:
        mouse = record.Event.MouseEvent
        return wheel_token(mouse.dwEventFlags, mouse.dwButtonState)
    return None


def read_windows_key(getwch: Callable[[], str] | None = None) -> str:
    """从 Windows 控制台读取一个按键/滚轮 token；无法识别的输入忽略并继续读取。

    ``getwch`` 可注入（测试用假队列）走旧 msvcrt 扩展键路径；真实路径用
    ``ReadConsoleInputW`` 统一读按键与鼠标滚轮（Windows Terminal 滚轮翻页）。
    输入结束时抛出 EOFError；Ctrl+C 由 SIGINT 处理函数表现为 KeyboardInterrupt。
    """
    if getwch is not None:
        while True:
            first = getwch()
            second: str | None = None
            if first in ("\x00", "\xe0"):
                second = getwch()
            token = map_windows_key(first, second)
            if token is not None:
                return token
    handle = _kernel32().GetStdHandle(_STD_INPUT_HANDLE)
    while True:
        token = _read_console_token(handle)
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
    """读取一个按键/滚轮 token：Windows 用 ReadConsoleInputW，POSIX 解析原始字节。"""
    if _is_windows():
        return read_windows_key()
    return read_posix_key()
