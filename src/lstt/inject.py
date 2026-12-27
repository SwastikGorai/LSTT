"""Win32 text insertion at the focused control: clipboard paste + Unicode typing fallback."""

from __future__ import annotations

import ctypes
import logging
import time
from ctypes import wintypes
from dataclasses import dataclass

from .hotkeys import INJECT_MAGIC

log = logging.getLogger("lstt.inject")

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

ULONG_PTR = ctypes.c_size_t
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004
CF_UNICODETEXT = 13
CF_TEXT = 1
CF_OEMTEXT = 7
CF_LOCALE = 16
GMEM_MOVEABLE = 0x0002

VK_CONTROL = 0x11
VK_RETURN = 0x0D
VK_V = 0x56


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class INPUT(ctypes.Structure):
    class _U(ctypes.Union):
        _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT)]

    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _U)]


user32.SendInput.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
user32.SendInput.restype = wintypes.UINT
user32.GetForegroundWindow.argtypes = ()
user32.GetForegroundWindow.restype = wintypes.HWND
user32.OpenClipboard.argtypes = (wintypes.HWND,)
user32.OpenClipboard.restype = wintypes.BOOL
user32.CloseClipboard.argtypes = ()
user32.CloseClipboard.restype = wintypes.BOOL
user32.EmptyClipboard.argtypes = ()
user32.EmptyClipboard.restype = wintypes.BOOL
user32.SetClipboardData.argtypes = (wintypes.UINT, wintypes.HANDLE)
user32.SetClipboardData.restype = wintypes.HANDLE
user32.GetClipboardData.argtypes = (wintypes.UINT,)
user32.GetClipboardData.restype = wintypes.HANDLE
user32.CountClipboardFormats.argtypes = ()
user32.CountClipboardFormats.restype = ctypes.c_int
user32.EnumClipboardFormats.argtypes = (wintypes.UINT,)
user32.EnumClipboardFormats.restype = wintypes.UINT
user32.IsClipboardFormatAvailable.argtypes = (wintypes.UINT,)
user32.IsClipboardFormatAvailable.restype = wintypes.BOOL
kernel32.GlobalAlloc.argtypes = (wintypes.UINT, ctypes.c_size_t)
kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
kernel32.GlobalLock.argtypes = (wintypes.HGLOBAL,)
kernel32.GlobalLock.restype = wintypes.LPVOID
kernel32.GlobalUnlock.argtypes = (wintypes.HGLOBAL,)
kernel32.GlobalUnlock.restype = wintypes.BOOL
kernel32.GlobalFree.argtypes = (wintypes.HGLOBAL,)
kernel32.GlobalFree.restype = wintypes.HGLOBAL


def _key_event(vk: int = 0, scan: int = 0, flags: int = 0) -> INPUT:
    return INPUT(
        type=INPUT_KEYBOARD,
        u=INPUT._U(ki=KEYBDINPUT(wVk=vk, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=INJECT_MAGIC)),
    )


def _send(inputs: list[INPUT]) -> None:
    if not inputs:
        return
    arr = (INPUT * len(inputs))(*inputs)
    sent = user32.SendInput(len(inputs), arr, ctypes.sizeof(INPUT))
    if sent != len(inputs):
        raise OSError(f"SendInput injected {sent}/{len(inputs)} events (target may be elevated)")


def send_ctrl_v() -> None:
    _send(
        [
            _key_event(vk=VK_CONTROL),
            _key_event(vk=VK_V),
            _key_event(vk=VK_V, flags=KEYEVENTF_KEYUP),
            _key_event(vk=VK_CONTROL, flags=KEYEVENTF_KEYUP),
        ]
    )


def send_unicode(text: str) -> None:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    pending: list[INPUT] = []
    chars_in_chunk = 0
    for ch in text:
        if ch == "\n":
            pending.append(_key_event(vk=VK_RETURN))
            pending.append(_key_event(vk=VK_RETURN, flags=KEYEVENTF_KEYUP))
        else:
            data = ch.encode("utf-16-le")
            for off in range(0, len(data), 2):
                unit = int.from_bytes(data[off : off + 2], "little")
                pending.append(_key_event(scan=unit, flags=KEYEVENTF_UNICODE))
                pending.append(_key_event(scan=unit, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP))
        chars_in_chunk += 1
        if chars_in_chunk >= 64:
            _send(pending)
            pending = []
            chars_in_chunk = 0
            time.sleep(0.002)
    _send(pending)


def get_foreground_window() -> int:
    return int(user32.GetForegroundWindow() or 0)


def _open_clipboard(retries: int = 12) -> None:
    for _ in range(retries):
        if user32.OpenClipboard(None):
            return
        time.sleep(0.02)
    raise OSError("clipboard is busy")


def _alloc_hglobal(text: str):
    data = text.encode("utf-16-le") + b"\x00\x00"
    handle = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(data))
    if not handle:
        raise OSError(f"GlobalAlloc failed ({ctypes.get_last_error()})")
    ptr = kernel32.GlobalLock(handle)
    if not ptr:
        kernel32.GlobalFree(handle)
        raise OSError(f"GlobalLock failed ({ctypes.get_last_error()})")
    try:
        ctypes.memmove(ptr, data, len(data))
    finally:
        kernel32.GlobalUnlock(handle)
    return handle


def copy_to_clipboard(text: str | None) -> None:
    """Replace clipboard with text; text=None leaves the clipboard empty."""
    _open_clipboard()
    try:
        if not user32.EmptyClipboard():
            raise OSError(f"EmptyClipboard failed ({ctypes.get_last_error()})")
        if text is not None:
            handle = _alloc_hglobal(text)
            if not user32.SetClipboardData(CF_UNICODETEXT, handle):
                err = ctypes.get_last_error()
                kernel32.GlobalFree(handle)
                raise OSError(f"SetClipboardData failed ({err})")
    finally:
        user32.CloseClipboard()


@dataclass(frozen=True)
class ClipboardSnapshot:
    text: str | None
    empty: bool
    has_other: bool


def clipboard_snapshot() -> ClipboardSnapshot:
    _open_clipboard()
    try:
        if user32.CountClipboardFormats() == 0:
            return ClipboardSnapshot(None, True, False)
        text = None
        if user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            handle = user32.GetClipboardData(CF_UNICODETEXT)
            if handle:
                ptr = kernel32.GlobalLock(handle)
                if ptr:
                    try:
                        text = ctypes.wstring_at(ptr)
                    finally:
                        kernel32.GlobalUnlock(handle)
        has_other = False
        fmt = 0
        while True:
            fmt = user32.EnumClipboardFormats(fmt)
            if not fmt:
                break
            if fmt not in (CF_UNICODETEXT, CF_TEXT, CF_OEMTEXT, CF_LOCALE):
                has_other = True
                break
        return ClipboardSnapshot(text, False, has_other)
    finally:
        user32.CloseClipboard()


def restore_clipboard(snapshot: ClipboardSnapshot) -> None:
    if snapshot.text is not None:
        copy_to_clipboard(snapshot.text)
    elif snapshot.empty:
        copy_to_clipboard(None)
    else:
        log.warning("clipboard held only non-text formats; not overwriting it now")


def insert_text(text: str, mode: str = "paste", restore: bool = True, settle_s: float = 0.25) -> str:
    """Insert text into the current foreground control.

    Returns a short outcome tag: pasted / pasted-clipboard-kept / typed /
    typed-clipboard-preserved / empty. Raises OSError on injection failure.
    """
    if not text:
        return "empty"
    if mode == "type":
        send_unicode(text)
        return "typed"
    snapshot = clipboard_snapshot()
    if restore and snapshot.has_other:
        # Preserve rich/HTML/image clipboards by typing instead of overwriting and losing formats.
        send_unicode(text)
        return "typed-clipboard-preserved"
    copy_to_clipboard(text)
    time.sleep(0.02)
    send_ctrl_v()
    if not restore:
        return "pasted-clipboard-kept"
    time.sleep(max(0.0, settle_s))
    try:
        restore_clipboard(snapshot)
    except OSError:
        log.warning("could not restore clipboard after paste", exc_info=True)
    return "pasted"
