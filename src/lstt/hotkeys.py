"""Global hotkey/macro trigger + shortcut capture (pure logic separated from pynput hooks)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass

log = logging.getLogger("lstt.hotkeys")

INJECT_MAGIC = 0x4C535454  # 'LSTT' in dwExtraInfo, marks our own SendInput events
VK_ESCAPE = 0x1B

# Generic modifier vk -> group name used in combos.
MODIFIER_VKS: dict[int, str] = {
    0x11: "ctrl",
    0xA2: "ctrl",
    0xA3: "ctrl",
    0x10: "shift",
    0xA0: "shift",
    0xA1: "shift",
    0x12: "alt",
    0xA4: "alt",
    0xA5: "alt",
    0x5B: "win",
    0x5C: "win",
}
MODIFIER_ORDER = ("ctrl", "alt", "shift", "win")
MOD_ALIASES = {"control": "ctrl", "windows": "win", "meta": "win", "option": "alt"}

# Specific left/right modifiers allowed as the main key of a single-key trigger.
MODIFIER_MAIN_VKS: dict[str, int] = {
    "ctrl_l": 0xA2,
    "ctrl_r": 0xA3,
    "shift_l": 0xA0,
    "shift_r": 0xA1,
    "alt_l": 0xA4,
    "alt_r": 0xA5,
    "win_l": 0x5B,
    "win_r": 0x5C,
}
MOD_TOKENS_BY_VK = {v: k for k, v in MODIFIER_MAIN_VKS.items()}

VK_TO_NAME: dict[int, str] = {
    0x08: "backspace",
    0x09: "tab",
    0x0D: "enter",
    0x13: "pause",
    0x14: "caps_lock",
    0x1B: "esc",
    0x20: "space",
    0x21: "page_up",
    0x22: "page_down",
    0x23: "end",
    0x24: "home",
    0x25: "left",
    0x26: "up",
    0x27: "right",
    0x28: "down",
    0x2C: "print_screen",
    0x2D: "insert",
    0x2E: "delete",
    0x5D: "menu",
    0x5F: "sleep",
    0x90: "num_lock",
    0x91: "scroll_lock",
    0x6A: "num_multiply",
    0x6B: "num_add",
    0x6C: "num_separator",
    0x6D: "num_subtract",
    0x6E: "num_decimal",
    0x6F: "num_divide",
    0xAC: "volume_up",
    0xAD: "volume_down",
    0xAE: "mute",
    0xAF: "media_play_pause",
    0xB0: "media_next",
    0xB1: "media_prev",
    0xB2: "media_stop",
    0xBA: ";",
    0xBB: "=",
    0xBC: ",",
    0xBD: "-",
    0xBE: ".",
    0xBF: "/",
    0xC0: "`",
    0xDB: "[",
    0xDC: "\\",
    0xDD: "]",
    0xDE: "'",
}
for _i in range(26):
    VK_TO_NAME[0x41 + _i] = chr(ord("a") + _i)
for _i in range(10):
    VK_TO_NAME[0x30 + _i] = str(_i)
    VK_TO_NAME[0x60 + _i] = f"num{_i}"
for _i in range(24):
    VK_TO_NAME[0x70 + _i] = f"f{_i + 1}"

NAME_TO_VK: dict[str, int] = {name: vk for vk, name in VK_TO_NAME.items()}
NAME_TO_VK.update(MODIFIER_MAIN_VKS)
MOUSE_BUTTONS = ("x1", "x2", "middle")


def format_combo(mods, main: str) -> str:
    mod_set = set(mods)
    ordered = [m for m in MODIFIER_ORDER if m in mod_set]
    return "+".join(ordered + [main])


@dataclass(frozen=True)
class Hotkey:
    kind: str  # "keyboard" | "mouse"
    mods: frozenset[str]
    vk: int
    button: str
    spec: str

    @classmethod
    def parse(cls, spec: str) -> Hotkey:
        if not isinstance(spec, str) or not spec.strip():
            raise ValueError("empty shortcut")
        raw = spec.strip().lower()
        if raw.startswith("mouse."):
            button = raw[len("mouse.") :]
            if button not in MOUSE_BUTTONS:
                raise ValueError(f"unsupported mouse button {button!r}")
            return cls("mouse", frozenset(), 0, button, f"mouse.{button}")
        parts = raw.split("+")
        if any(not p.strip() for p in parts):
            raise ValueError(f"bad shortcut {spec!r}")
        mods: set[str] = set()
        main: str | None = None
        for part in (p.strip() for p in parts):
            part = MOD_ALIASES.get(part, part)
            if part in MODIFIER_ORDER:
                mods.add(part)
            elif main is None:
                main = part
            else:
                raise ValueError(f"more than one non-modifier key in {spec!r}")
        if main is None:
            raise ValueError(f"shortcut {spec!r} has modifiers only; use e.g. " + format_combo(mods, "space"))
        if main in MODIFIER_MAIN_VKS:
            if mods:
                raise ValueError(f"{main} cannot be combined with modifiers")
            return cls("keyboard", frozenset(), MODIFIER_MAIN_VKS[main], "", main)
        if main not in NAME_TO_VK:
            raise ValueError(f"unknown key {main!r}")
        return cls("keyboard", frozenset(mods), NAME_TO_VK[main], "", format_combo(mods, main))


def _is_own_injection(data) -> bool:
    try:
        return int(data.dwExtraInfo or 0) == INJECT_MAGIC
    except TypeError, ValueError, AttributeError:
        return False


class KeyboardTrigger:
    """State machine for a keyboard hotkey (hold-to-talk or press-to-toggle)."""

    def __init__(
        self,
        hotkey: Hotkey,
        mode: str,
        on_start: Callable[[], bool],
        on_stop: Callable[[], None],
        on_cancel: Callable[[], None],
    ):
        self.hk = hotkey
        self.mode = mode
        self._on_start, self._on_stop, self._on_cancel = on_start, on_stop, on_cancel
        self._lock = threading.RLock()
        self._held: set[int] = set()
        self._suppressed: set[int] = set()
        self._active = False
        self._main_is_modifier = hotkey.vk in MODIFIER_VKS and hotkey.vk in MOD_TOKENS_BY_VK and not hotkey.mods

    def reset(self) -> None:
        with self._lock:
            self._active = False
            self._held.clear()
            self._suppressed.clear()

    def _mods(self, exclude: int | None = None) -> frozenset[str]:
        return frozenset(MODIFIER_VKS[v] for v in self._held if v in MODIFIER_VKS and v != exclude)

    def _trigger_down(self) -> None:
        if self.mode == "hold":
            if not self._active and self._on_start():
                self._active = True
        else:
            if self._active:
                self._active = False
                self._on_stop()
            elif self._on_start():
                self._active = True

    def _deactivate(self, cancel: bool) -> None:
        self._active = False
        if cancel:
            self._on_cancel()
        else:
            self._on_stop()

    def handle(self, vk: int, down: bool) -> bool:
        """Feed one key event; returns True when the event should be swallowed."""
        with self._lock:
            if down:
                if vk in self._held:  # auto-repeat
                    return vk in self._suppressed
                self._held.add(vk)
                if vk == VK_ESCAPE and self._active:
                    self._suppressed.add(vk)
                    self._deactivate(cancel=True)
                    return True
                if self._main_is_modifier:
                    if vk == self.hk.vk and not self._mods(exclude=vk):
                        self._suppressed.add(vk)
                        self._trigger_down()
                        return True
                    return False
                if vk != self.hk.vk:
                    return False
                if self._mods() != self.hk.mods:
                    return False
                self._suppressed.add(vk)
                self._trigger_down()
                return True
            self._held.discard(vk)
            consume = vk in self._suppressed
            self._suppressed.discard(vk)
            if self._active and self.mode == "hold":
                if vk == self.hk.vk or (vk in MODIFIER_VKS and MODIFIER_VKS[vk] in self.hk.mods):
                    self._active = False
                    self._on_stop()
            return consume


class MouseTrigger:
    def __init__(
        self,
        hotkey: Hotkey,
        mode: str,
        on_start: Callable[[], bool],
        on_stop: Callable[[], None],
        on_cancel: Callable[[], None],
    ):
        self.hk = hotkey
        self.mode = mode
        self._on_start, self._on_stop, self._on_cancel = on_start, on_stop, on_cancel
        self._lock = threading.RLock()
        self._active = False
        self._down = False

    def reset(self) -> None:
        with self._lock:
            self._active = False
            self._down = False

    def handle(self, button: str, down: bool) -> bool:
        with self._lock:
            if button != self.hk.button:
                return False
            if down:
                if self._down:
                    return True
                self._down = True
                if self.mode == "hold":
                    if not self._active and self._on_start():
                        self._active = True
                elif self._active:
                    self._active = False
                    self._on_stop()
                elif self._on_start():
                    self._active = True
                return True
            if not self._down:
                return False
            self._down = False
            if self._active and self.mode == "hold":
                self._active = False
                self._on_stop()
            return True


_KB_PRESS = (0x0100, 0x0104)
_KB_RELEASE = (0x0101, 0x0105)
_MS_XDOWN, _MS_XUP, _MS_MDOWN, _MS_MUP = 0x020B, 0x020C, 0x0207, 0x0208


def _mouse_button_from_msg(msg: int, data) -> tuple[str | None, bool | None]:
    if msg in (_MS_XDOWN, _MS_XUP):
        num = (int(data.mouseData) >> 16) & 0xFFFF
        button = {1: "x1", 2: "x2"}.get(num)
        return button, msg == _MS_XDOWN
    if msg in (_MS_MDOWN, _MS_MUP):
        return "middle", msg == _MS_MDOWN
    return None, None


class TriggerListener:
    """pynput hook wrapper around a KeyboardTrigger/MouseTrigger."""

    def __init__(
        self,
        spec: str,
        mode: str,
        on_start: Callable[[], bool],
        on_stop: Callable[[], None],
        on_cancel: Callable[[], None],
    ):
        from pynput import keyboard, mouse

        self.hotkey = Hotkey.parse(spec)
        if mode not in ("hold", "toggle"):
            raise ValueError(f"bad mode {mode!r}")
        self._listener = None
        if self.hotkey.kind == "mouse":
            self._core = MouseTrigger(self.hotkey, mode, on_start, on_stop, on_cancel)
            self._listener = mouse.Listener(win32_event_filter=self._mouse_filter)
        else:
            self._core = KeyboardTrigger(self.hotkey, mode, on_start, on_stop, on_cancel)
            self._listener = keyboard.Listener(win32_event_filter=self._key_filter)

    def _key_filter(self, msg, data) -> bool:
        consume = False
        try:
            down = msg in _KB_PRESS
            if down or msg in _KB_RELEASE:
                if not _is_own_injection(data):
                    consume = self._core.handle(int(data.vkCode), down)
        except Exception:
            log.exception("keyboard hook handler failed")
        if consume:
            self._listener.suppress_event()
        return True

    def _mouse_filter(self, msg, data) -> bool:
        consume = False
        try:
            button, down = _mouse_button_from_msg(msg, data)
            if button is not None and not _is_own_injection(data):
                consume = self._core.handle(button, bool(down))
        except Exception:
            log.exception("mouse hook handler failed")
        if consume:
            self._listener.suppress_event()
        return True

    def start(self) -> None:
        self._listener.start()

    def stop(self) -> None:
        try:
            if self._listener is not None:
                self._listener.stop()
                self._listener = None
        except Exception:
            log.exception("stopping trigger listener failed")

    def reset(self) -> None:
        self._core.reset()


class KeyCapture:
    """Turns raw key events into a canonical shortcut; Esc cancels (returns None)."""

    def __init__(self):
        self._held_mods: set[int] = set()
        self._done = False

    def feed(self, vk: int, down: bool) -> tuple[bool, str | None]:
        if self._done:
            return True, None
        if down:
            if vk in self._held_mods or vk == VK_ESCAPE:
                if vk == VK_ESCAPE:
                    self._done = True
                    return True, None
                return False, None
            if vk in MODIFIER_VKS:
                self._held_mods.add(vk)
                return False, None
            name = VK_TO_NAME.get(vk)
            if name is None:
                return False, None
            mods = {MODIFIER_VKS[m] for m in self._held_mods}
            self._done = True
            return True, format_combo(mods, name)
        if vk in self._held_mods:
            self._held_mods.discard(vk)
            if not self._held_mods and vk in MOD_TOKENS_BY_VK:
                self._done = True
                return True, MOD_TOKENS_BY_VK[vk]
        return False, None


class MouseCapture:
    def __init__(self):
        self._done = False

    def feed(self, button: str, down: bool) -> tuple[bool, str | None]:
        if self._done:
            return True, None
        if down and button in MOUSE_BUTTONS:
            self._done = True
            return True, f"mouse.{button}"
        return False, None


class CaptureController:
    """Listens to keyboard + mouse until one shortcut is pressed; on_done(spec|None)."""

    def __init__(self, on_done: Callable[[str | None], None]):
        self._on_done = on_done
        self._lock = threading.Lock()
        self._finished = False
        self._keycap: KeyCapture | None = None
        self._mousecap: MouseCapture | None = None
        self._kb = None
        self._ms = None

    def _finish(self, finished: bool, spec: str | None) -> None:
        if not finished:
            return
        with self._lock:
            if self._finished:
                return
            self._finished = True
        try:
            self._on_done(spec)
        except Exception:
            log.exception("capture callback failed")

    def start(self) -> None:
        from pynput import keyboard, mouse

        self._finished = False
        self._keycap = KeyCapture()
        self._mousecap = MouseCapture()
        self._kb = keyboard.Listener(win32_event_filter=self._kb_filter)
        self._ms = mouse.Listener(win32_event_filter=self._ms_filter)
        self._kb.start()
        self._ms.start()

    def _kb_filter(self, msg, data) -> bool:
        try:
            if not self._finished and self._keycap is not None and not _is_own_injection(data):
                if msg in _KB_PRESS:
                    self._finish(*self._keycap.feed(int(data.vkCode), True))
                elif msg in _KB_RELEASE:
                    self._finish(*self._keycap.feed(int(data.vkCode), False))
        except Exception:
            log.exception("capture keyboard handler failed")
        return True

    def _ms_filter(self, msg, data) -> bool:
        try:
            if not self._finished and self._mousecap is not None:
                button, down = _mouse_button_from_msg(msg, data)
                if button is not None and down:
                    self._finish(*self._mousecap.feed(button, True))
        except Exception:
            log.exception("capture mouse handler failed")
        return True

    def stop(self) -> None:
        with self._lock:
            self._finished = True
        for listener in (self._kb, self._ms):
            if listener is not None:
                try:
                    listener.stop()
                except Exception:
                    log.exception("stopping capture listener failed")
        self._kb = self._ms = None
