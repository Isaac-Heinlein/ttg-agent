"""按键读取模块单测（P2b 全屏客户端模式）：Windows 映射与 POSIX 字节解析。

不访问真实终端：Windows 侧注入假 ``getwch`` 队列，POSIX 侧注入假字节源并测试
纯解析函数；平台分派用 monkeypatch 验证，因此 Windows 与 Linux CI 都能运行。
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import pytest

import agent.keys as keys
from agent.keys import (
    KEY_BACKSPACE,
    KEY_CTRL_C,
    KEY_CTRL_D,
    KEY_CTRL_U,
    KEY_DELETE,
    KEY_DOWN,
    KEY_END,
    KEY_ENTER,
    KEY_ESC,
    KEY_HOME,
    KEY_LEFT,
    KEY_PAGE_DOWN,
    KEY_PAGE_UP,
    KEY_RIGHT,
    KEY_UP,
    KEY_WHEEL_DOWN,
    KEY_WHEEL_UP,
    POSIX_ESCAPE_SEQUENCES,
    SPECIAL_KEYS,
    WINDOWS_SPECIAL_KEYS,
    decode_posix_escape,
    map_windows_key,
    parse_posix_bytes,
    read_key,
    read_posix_key,
    read_windows_key,
)


class FakeGetwch:
    """假 ``msvcrt.getwch``：按队列返回字符；耗尽时抛 EOFError，可注入异常。"""

    def __init__(self, queue: Sequence[str | BaseException]) -> None:
        """保存按键队列并记录调用次数。"""
        self._queue = list(queue)
        self.calls = 0

    def __call__(self) -> str:
        """返回下一个字符或抛出脚本中的异常；队列为空时抛 EOFError。"""
        self.calls += 1
        if not self._queue:
            raise EOFError
        item = self._queue.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeBytes:
    """假 POSIX 字节源：按队列返回原始字节，耗尽后返回空字节或抛 EOFError。"""

    def __init__(self, chunks: Sequence[bytes | BaseException], *, eof: bool) -> None:
        """保存字节块队列与耗尽后的行为标记。"""
        self._chunks = list(chunks)
        self._eof = eof
        self.calls = 0

    def __call__(self, timeout: float) -> bytes:
        """返回下一块字节或脚本中的异常；队列耗尽按 eof 标记返回空字节。"""
        self.calls += 1
        if self._chunks:
            item = self._chunks.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item
        if self._eof:
            raise EOFError
        return b""


def test_key_constants_are_unique_special_tokens() -> None:
    """15 个按键常量互不相同、均为尖括号 token，并全部登记在 SPECIAL_KEYS。"""
    constants = [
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
    ]
    assert len(set(constants)) == 17
    assert frozenset(constants) == SPECIAL_KEYS
    for token in constants:
        assert token.startswith("<") and token.endswith(">")
        assert len(token) > 1


def test_map_windows_key_printable_and_control() -> None:
    """可打印字符（含中文）原样返回，控制键映射为对应 token。"""
    table = [
        ("a", "a"),
        ("Z", "Z"),
        ("中", "中"),
        ("\r", KEY_ENTER),
        ("\n", KEY_ENTER),
        ("\x08", KEY_BACKSPACE),
        ("\x7f", KEY_BACKSPACE),
        ("\x03", KEY_CTRL_C),
        ("\x04", KEY_CTRL_D),
        ("\x15", KEY_CTRL_U),
        ("\x1b", KEY_ESC),
    ]
    for first, expected in table:
        assert map_windows_key(first) == expected


def test_map_windows_key_extended_and_unknown() -> None:
    """扩展键首字符 0x00/0xe0 加第二字符映射方向键等；未知键返回 None。"""
    table = [
        ("H", KEY_UP),
        ("P", KEY_DOWN),
        ("K", KEY_LEFT),
        ("M", KEY_RIGHT),
        ("G", KEY_HOME),
        ("O", KEY_END),
        ("S", KEY_DELETE),
        ("I", KEY_PAGE_UP),
        ("Q", KEY_PAGE_DOWN),
    ]
    for second, expected in table:
        assert WINDOWS_SPECIAL_KEYS[second] == expected
        assert map_windows_key("\x00", second) == expected
        assert map_windows_key("\xe0", second) == expected
        assert map_windows_key("\x00", second.lower()) == expected
    assert map_windows_key("\x00") is None
    assert map_windows_key("\xe0", "?") is None
    assert map_windows_key("\x02") is None
    assert map_windows_key("\t") is None
    assert map_windows_key("") is None


def test_read_windows_key_maps_fake_queue() -> None:
    """假 getwch 队列：普通字符、中文、控制键与扩展键都返回预期 token。"""

    def first_of(queue: Sequence[str | BaseException]) -> str:
        """用假队列读取一个 token。"""
        return read_windows_key(FakeGetwch(queue))

    assert first_of(["a"]) == "a"
    assert first_of(["中"]) == "中"
    assert first_of(["\r"]) == KEY_ENTER
    assert first_of(["\x08"]) == KEY_BACKSPACE
    assert first_of(["\x7f"]) == KEY_BACKSPACE
    assert first_of(["\x03"]) == KEY_CTRL_C
    assert first_of(["\x04"]) == KEY_CTRL_D
    assert first_of(["\x15"]) == KEY_CTRL_U
    assert first_of(["\x1b"]) == KEY_ESC
    assert first_of(["\x00", "H"]) == KEY_UP
    assert first_of(["\xe0", "P"]) == KEY_DOWN
    assert first_of(["\x00", "K"]) == KEY_LEFT
    assert first_of(["\x00", "M"]) == KEY_RIGHT
    assert first_of(["\x00", "G"]) == KEY_HOME
    assert first_of(["\x00", "O"]) == KEY_END
    assert first_of(["\x00", "S"]) == KEY_DELETE
    assert first_of(["\x00", "I"]) == KEY_PAGE_UP
    assert first_of(["\xe0", "Q"]) == KEY_PAGE_DOWN


def test_read_windows_key_skips_unknown_and_handles_errors() -> None:
    """无法识别的按键被忽略并继续读取；队列耗尽与注入异常原样抛出。"""
    fake = FakeGetwch(["\x00", "?", "a"])
    assert read_windows_key(fake) == "a"
    assert fake.calls == 3

    fake = FakeGetwch(["\x02", "\t", "中"])
    assert read_windows_key(fake) == "中"

    with pytest.raises(EOFError):
        read_windows_key(FakeGetwch([]))
    with pytest.raises(EOFError):
        read_windows_key(FakeGetwch(["\x00"]))
    with pytest.raises(KeyboardInterrupt):
        read_windows_key(FakeGetwch([KeyboardInterrupt()]))


def test_decode_posix_escape_positive_and_negative() -> None:
    """完整 ANSI 序列映射为对应 token；未知或非序列字节返回 None。"""
    assert decode_posix_escape(b"\x1b[A") == KEY_UP
    assert decode_posix_escape(b"\x1b[B") == KEY_DOWN
    assert decode_posix_escape(b"\x1b[C") == KEY_RIGHT
    assert decode_posix_escape(b"\x1b[D") == KEY_LEFT
    assert decode_posix_escape(b"\x1b[H") == KEY_HOME
    assert decode_posix_escape(b"\x1b[F") == KEY_END
    assert decode_posix_escape(b"\x1b[1~") == KEY_HOME
    assert decode_posix_escape(b"\x1b[4~") == KEY_END
    assert decode_posix_escape(b"\x1b[3~") == KEY_DELETE
    assert decode_posix_escape(b"\x1b[5~") == KEY_PAGE_UP
    assert decode_posix_escape(b"\x1b[6~") == KEY_PAGE_DOWN
    assert decode_posix_escape(b"\x1bOA") == KEY_UP
    assert decode_posix_escape(b"\x1bOD") == KEY_LEFT
    assert decode_posix_escape(b"\x1b[99~") is None
    assert decode_posix_escape(b"\x1b[Z") is None
    assert decode_posix_escape(b"\x1b") is None
    assert decode_posix_escape(b"a") is None
    assert decode_posix_escape(b"") is None
    assert set(POSIX_ESCAPE_SEQUENCES) >= {b"\x1b[A", b"\x1b[6~", b"\x1bOF"}


def test_parse_posix_bytes_printable_utf8_and_control() -> None:
    """事件字节解析：ASCII、中文 UTF-8、控制字节与非法字节。"""
    assert parse_posix_bytes(b"abc") == (["a", "b", "c"], b"")
    assert parse_posix_bytes("中文".encode()) == (["中", "文"], b"")
    assert parse_posix_bytes(b"a" + "中".encode()) == (["a", "中"], b"")
    assert parse_posix_bytes(b"\xffa") == (["a"], b"")
    assert parse_posix_bytes(b"\x03") == ([KEY_CTRL_C], b"")
    assert parse_posix_bytes(b"\x04") == ([KEY_CTRL_D], b"")
    assert parse_posix_bytes(b"\x15") == ([KEY_CTRL_U], b"")
    assert parse_posix_bytes(b"\r") == ([KEY_ENTER], b"")
    assert parse_posix_bytes(b"\x7f") == ([KEY_BACKSPACE], b"")
    assert parse_posix_bytes(b"\x08") == ([KEY_BACKSPACE], b"")
    assert parse_posix_bytes(b"\x02x") == (["x"], b"")


def test_parse_posix_bytes_escape_sequences() -> None:
    """方向键、Home/End/Delete/PgUp/PgDn、应用模式序列与文本混合解析。"""
    arrows = b"\x1b[A\x1b[B\x1b[C\x1b[D"
    assert parse_posix_bytes(arrows) == (
        [KEY_UP, KEY_DOWN, KEY_RIGHT, KEY_LEFT],
        b"",
    )
    assert parse_posix_bytes(b"\x1b[H\x1b[F\x1b[1~\x1b[4~") == (
        [KEY_HOME, KEY_END, KEY_HOME, KEY_END],
        b"",
    )
    assert parse_posix_bytes(b"\x1b[3~\x1b[5~\x1b[6~") == (
        [KEY_DELETE, KEY_PAGE_UP, KEY_PAGE_DOWN],
        b"",
    )
    assert parse_posix_bytes(b"\x1bOA\x1bOB\x1bOC\x1bOD") == (
        [KEY_UP, KEY_DOWN, KEY_RIGHT, KEY_LEFT],
        b"",
    )
    assert parse_posix_bytes(b"x\x1b[Ay") == (["x", KEY_UP, "y"], b"")
    assert parse_posix_bytes(b"\x1b[99~x") == (["x"], b"")
    assert parse_posix_bytes(b"\x1b[Zx") == (["x"], b"")
    assert parse_posix_bytes(b"\x1bq") == ([KEY_ESC, "q"], b"")


def test_parse_posix_bytes_keeps_incomplete_tail() -> None:
    """不完整转义序列、UTF-8 与裸 ESC 留在剩余字节中，补全后可继续解析。"""
    assert parse_posix_bytes(b"\x1b") == ([], b"\x1b")
    assert parse_posix_bytes(b"\x1b[") == ([], b"\x1b[")
    assert parse_posix_bytes(b"\x1b[3") == ([], b"\x1b[3")
    assert parse_posix_bytes(b"\x1bO") == ([], b"\x1bO")
    assert parse_posix_bytes(b"ok\x1b[") == (["o", "k"], b"\x1b[")
    partial = "中".encode()[:2]
    assert parse_posix_bytes(partial) == ([], partial)
    assert parse_posix_bytes(b"a" + partial) == (["a"], partial)
    assert parse_posix_bytes(b"\x1b[" + b"A") == ([KEY_UP], b"")


def test_read_posix_key_with_fake_bytes() -> None:
    """假字节源：单键、方向键、中文、单独 ESC、未知序列与未知控制字节。"""
    assert read_posix_key(FakeBytes([b"a"], eof=False)) == "a"
    assert read_posix_key(FakeBytes([b"\r"], eof=False)) == KEY_ENTER
    assert read_posix_key(FakeBytes([b"\x03"], eof=False)) == KEY_CTRL_C
    assert read_posix_key(FakeBytes([b"\x1b"], eof=False)) == KEY_ESC
    assert read_posix_key(FakeBytes([b"\x1b", b"[", b"A"], eof=False)) == KEY_UP
    assert read_posix_key(FakeBytes([b"\x1b", b"O", b"D"], eof=False)) == KEY_LEFT
    assert (
        read_posix_key(FakeBytes([b"\x1b", b"[", b"5", b"~"], eof=False)) == KEY_PAGE_UP
    )
    assert read_posix_key(FakeBytes(["中".encode()], eof=False)) == "中"
    assert read_posix_key(FakeBytes([b"\xe4", b"\xb8", b"\xad"], eof=False)) == "中"
    assert read_posix_key(FakeBytes([b"\x1b", b"[", b"Z", b"x"], eof=False)) == "x"
    assert read_posix_key(FakeBytes([b"\x02", b"y"], eof=False)) == "y"


def test_read_posix_key_incomplete_sequence_handled_safely() -> None:
    """不完整序列后输入结束：抛 EOFError（不返回错误按键）；超时则丢弃后继续读。"""
    with pytest.raises(EOFError):
        read_posix_key(FakeBytes([b"\x1b", b"["], eof=True))
    with pytest.raises(EOFError):
        read_posix_key(FakeBytes([b"\xe4", b"\xb8"], eof=True))
    # 超时无后续字节（b""）：不完整序列被安全丢弃，继续等待下一个按键。
    fake = FakeBytes([b"\x1b", b"[", b"", b"a"], eof=False)
    assert read_posix_key(fake) == "a"


def test_read_key_dispatches_by_platform(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """read_key 按平台分派到 Windows 或 POSIX 读取函数。"""
    calls: list[str] = []

    def fake_windows() -> str:
        """记录 Windows 分支调用并返回占位 token。"""
        calls.append("windows")
        return KEY_UP

    def fake_posix() -> str:
        """记录 POSIX 分支调用并返回占位 token。"""
        calls.append("posix")
        return KEY_DOWN

    monkeypatch.setattr(keys, "read_windows_key", fake_windows)
    monkeypatch.setattr(keys, "read_posix_key", fake_posix)

    monkeypatch.setattr(keys, "_is_windows", lambda: True)
    assert read_key() == KEY_UP
    monkeypatch.setattr(keys, "_is_windows", lambda: False)
    assert read_key() == KEY_DOWN
    assert calls == ["windows", "posix"]


def test_map_console_key_virtual_keys_and_ctrl() -> None:
    """ReadConsoleInputW 键映射：翻页/方向/回车/退格/Delete、Ctrl 组合与可打印字符。"""
    assert keys.map_console_key(0x21, "", False) == keys.KEY_PAGE_UP
    assert keys.map_console_key(0x22, "", False) == keys.KEY_PAGE_DOWN
    assert keys.map_console_key(0x26, "", False) == keys.KEY_UP
    assert keys.map_console_key(0x28, "", False) == keys.KEY_DOWN
    assert keys.map_console_key(0x0D, "\r", False) == keys.KEY_ENTER
    assert keys.map_console_key(0x08, "", False) == keys.KEY_BACKSPACE
    assert keys.map_console_key(0x2E, "", False) == keys.KEY_DELETE
    assert keys.map_console_key(ord("C"), "\x03", True) == keys.KEY_CTRL_C
    assert keys.map_console_key(ord("U"), "\x15", True) == keys.KEY_CTRL_U
    assert keys.map_console_key(ord("A"), "a", False) == "a"
    assert keys.map_console_key(0x10, "", False) is None


def test_wheel_token_vertical_sign_and_ignore_horizontal() -> None:
    """垂直滚轮 delta 高 16 位有符号→WHEEL_UP/DOWN；水平/非滚轮/零增量忽略。"""
    assert keys.wheel_token(0x0004, 120 << 16) == keys.KEY_WHEEL_UP
    assert keys.wheel_token(0x0004, ((-120) & 0xFFFF) << 16) == keys.KEY_WHEEL_DOWN
    assert keys.wheel_token(0x0008, 120 << 16) is None
    assert keys.wheel_token(0x0000, 120 << 16) is None
    assert keys.wheel_token(0x0004, 0) is None


def test_map_console_key_ctrl_navigation_matches_legacy() -> None:
    """Ctrl+导航/退格等同普通键（与旧 getwch 扩展路径一致）；Ctrl+其它字母忽略。"""
    assert keys.map_console_key(0x26, "", True) == keys.KEY_UP
    assert keys.map_console_key(0x21, "", True) == keys.KEY_PAGE_UP
    assert keys.map_console_key(0x08, "", True) == keys.KEY_BACKSPACE
    assert keys.map_console_key(ord("A"), "\x01", True) is None


@pytest.mark.skipif(os.name != "nt", reason="windows_input_mode 仅 Windows 生效")
def test_windows_input_mode_enables_mouse_clears_quickedit_and_restores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """模式运算：加 MOUSE/EXTENDED、清 LINE/ECHO/QuickEdit、留 PROCESSED；退出恢复。"""
    old_mode = 0x0001 | 0x0002 | 0x0004 | 0x0040

    class FakeK32:
        def __init__(self) -> None:
            self.modes: list[int] = []

        def GetStdHandle(self, _n: int) -> int:
            return 123

        def GetConsoleMode(self, _h: int, ptr: Any) -> int:
            ptr._obj.value = old_mode
            return 1

        def SetConsoleMode(self, _h: int, mode: int) -> int:
            self.modes.append(mode)
            return 1

    fake = FakeK32()
    monkeypatch.setattr(keys, "_kernel32", lambda: fake)
    with keys.windows_input_mode():
        active = fake.modes[-1]
        assert active & 0x0010
        assert active & 0x0080
        assert not active & 0x0040
        assert not active & 0x0002
        assert not active & 0x0004
        assert active & 0x0001
    assert fake.modes[-1] == old_mode
