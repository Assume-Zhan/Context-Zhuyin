"""IBus front end: a thin engine that forwards keys to the conversion server.

Runs in the user's desktop session (where ibus-daemon runs) and needs only
the standard library and PyGObject with the IBus typelib. All conversion
happens in the server (python -m zhuyin_ime.server), reachable through a
Unix socket; if the server is down, keys pass through untouched.

Tapping Shift alone switches between Chinese and English input and drops the
text not committed yet, so a wrong start needs no BackSpace; the mode is
shared by all windows and shown as the InputMode property (GNOME Shell puts
its symbol in the top bar).

Run directly to register the engine on the running IBus bus (no root
needed), then switch to it with `ibus engine zhuyin-lm`:

    python3 -m zhuyin_ime.ibus_engine --socket /path/to/zhuyin-ime.sock

ibus-daemon starts it with --ibus when the component XML is installed
(scripts/ibus/install.sh --system).
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import gi

gi.require_version("IBus", "1.0")
from gi.repository import GLib, GObject, IBus  # noqa: E402

from zhuyin_ime.client import ServerClient  # noqa: E402

ENGINE_NAME = "zhuyin-lm"
BUS_NAME = "org.freedesktop.IBus.ZhuyinLM"
DEFAULT_SOCKET = os.environ.get(
    "ZHUYIN_IME_SOCKET", os.path.join(os.path.dirname(__file__), "../../outputs/run/zhuyin-ime.sock")
)

SPECIAL_KEYS = {
    IBus.KEY_Return: "Return",
    IBus.KEY_KP_Enter: "Return",
    IBus.KEY_BackSpace: "BackSpace",
    IBus.KEY_Delete: "Delete",
    IBus.KEY_Escape: "Escape",
    IBus.KEY_Left: "Left",
    IBus.KEY_Right: "Right",
    IBus.KEY_Up: "Up",
    IBus.KEY_Down: "Down",
    IBus.KEY_Page_Up: "Page_Up",
    IBus.KEY_Page_Down: "Page_Down",
    IBus.KEY_Home: "Home",
    IBus.KEY_End: "End",
    IBus.KEY_Tab: "Tab",
}
MODIFIER_KEYS = {
    IBus.KEY_Shift_L, IBus.KEY_Shift_R, IBus.KEY_Control_L, IBus.KEY_Control_R,
    IBus.KEY_Alt_L, IBus.KEY_Alt_R, IBus.KEY_Super_L, IBus.KEY_Super_R,
    IBus.KEY_Meta_L, IBus.KEY_Meta_R, IBus.KEY_Caps_Lock,
}  # fmt: skip

SHIFT_KEYS = {IBus.KEY_Shift_L, IBus.KEY_Shift_R}
# A Shift press and release with no other key in between, within this time,
# toggles the mode; a longer hold (Shift+click, a change of mind) does not.
SHIFT_TAP_SECONDS = 0.5
MODE_SYMBOLS = {False: "中", True: "英"}

# Model led mode: the switch, pausing the text memory, forgetting it.
MEMORY_MENU = {
    "ModelLed": ("模型主導（試用）", IBus.PropType.TOGGLE),
    "MemoryPause": ("暫停記錄句子", IBus.PropType.TOGGLE),
    "MemoryClear": ("清除記住的句子", IBus.PropType.NORMAL),
}

SOCKET_PATH = DEFAULT_SOCKET


class ZhuyinLmEngine(IBus.Engine):
    __gtype_name__ = "ZhuyinLmEngine"
    english = False  # class level: one mode for every input context

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.client = ServerClient(SOCKET_PATH, timeout=0.5)
        self.table = IBus.LookupTable.new(9, 0, True, True)
        # Up and Down move the highlight, so list the candidates vertically.
        self.table.set_orientation(IBus.Orientation.VERTICAL)
        self.watch_id = 0
        self.version = 0
        self.seq = 0
        self.busy = False  # the last state had a preedit or candidates
        self.shift_down_at = 0.0
        self.mode_prop = IBus.Property(
            key="InputMode",
            prop_type=IBus.PropType.NORMAL,
            label=IBus.Text.new_from_string(MODE_SYMBOLS[self.english]),
            symbol=IBus.Text.new_from_string(MODE_SYMBOLS[self.english]),
            tooltip=IBus.Text.new_from_string("Chinese / English (tap Shift)"),
            sensitive=True,
            visible=True,
            state=IBus.PropState.UNCHECKED,
        )
        self.props = IBus.PropList()
        self.props.append(self.mode_prop)
        self.private = False  # the focused field asks not to be recorded
        self.menu = {}
        for key, (label, kind) in MEMORY_MENU.items():
            self.menu[key] = IBus.Property(
                key=key,
                prop_type=kind,
                label=IBus.Text.new_from_string(label),
                sensitive=True,
                visible=False,  # until the server says the mode is available
                state=IBus.PropState.UNCHECKED,
            )
            self.props.append(self.menu[key])

    # ------------------------------------------------------------ connection
    def _ensure_connected(self) -> bool:
        if self.client.sock is not None:
            return True
        try:
            self.client.connect()
        except OSError:
            return False
        self.version = self.seq = 0  # a new session counts from the start
        events = GLib.IO_IN | GLib.IO_HUP | GLib.IO_ERR
        fd = self.client.fileno()
        self.watch_id = GLib.io_add_watch(fd, GLib.PRIORITY_DEFAULT, events, self._on_readable)
        return True

    def _disconnect(self) -> None:
        if self.watch_id:
            GLib.source_remove(self.watch_id)
            self.watch_id = 0
        self.client.close()

    def _on_readable(self, fd, condition) -> bool:
        if condition & (GLib.IO_HUP | GLib.IO_ERR):
            self.watch_id = 0
            self.client.close()
            return False
        try:
            self.client.read_available()
        except (OSError, ConnectionError, ValueError):
            self.watch_id = 0
            self.client.close()
            return False
        self._apply_pushes()
        return True

    def _apply_pushes(self) -> None:
        for push in self.client.take_pushes():
            if push.get("version", 0) >= self.version and push.get("seq", self.seq) >= self.seq:
                self._apply(push)

    # ---------------------------------------------------------------- drawing
    def _apply(self, st: dict) -> None:
        if st.get("op") != "state":
            return  # e.g. a stats reply; nothing to draw
        self.version = max(self.version, st.get("version", 0))
        self.seq = max(self.seq, st.get("seq", 0))
        self.busy = bool(st.get("preedit") or st.get("candidates"))
        if st.get("commit"):
            self.commit_text(IBus.Text.new_from_string(st["commit"]))
        preedit = st.get("preedit", "")
        if preedit:
            text = IBus.Text.new_from_string(preedit)
            text.append_attribute(IBus.AttrType.UNDERLINE, IBus.AttrUnderline.SINGLE, 0, len(preedit))
            self.update_preedit_text(text, min(st.get("cursor", len(preedit)), len(preedit)), True)
        else:
            self.hide_preedit_text()
        cands = st.get("candidates") or []
        if cands:
            self.table.clear()
            for i, c in enumerate(cands):
                self.table.append_candidate(IBus.Text.new_from_string(c))
                self.table.set_label(i, IBus.Text.new_from_string(f"{i + 1}."))
            self.table.set_cursor_pos(min(st.get("highlight", 0), len(cands) - 1))
            self.update_lookup_table(self.table, True)
            page = f"{st.get('page', 0) + 1}/{max(st.get('pages', 1), 1)}"
            self.update_auxiliary_text(IBus.Text.new_from_string(page), True)
        else:
            self.hide_lookup_table()
            self.hide_auxiliary_text()

    def _request(self, op: str, **fields) -> dict | None:
        if not self._ensure_connected():
            return None
        try:
            st = self.client.request(op, **fields)
        except (OSError, ConnectionError, ValueError):
            self._disconnect()
            return None
        self._apply(st)
        self._apply_pushes()
        return st

    # ------------------------------------------------------------------- mode
    def _show_mode(self) -> None:
        text = IBus.Text.new_from_string(MODE_SYMBOLS[ZhuyinLmEngine.english])
        self.mode_prop.set_label(text)
        self.mode_prop.set_symbol(text)
        self.update_property(self.mode_prop)

    def _toggle_mode(self) -> None:
        # Drop the preedit, the syllable being composed and the candidate window.
        self._request("reset")
        ZhuyinLmEngine.english = not ZhuyinLmEngine.english
        self._show_mode()

    # ----------------------------------------------------------------- events
    def do_process_key_event(self, keyval, keycode, state):
        released = bool(state & IBus.ModifierType.RELEASE_MASK)
        if keyval in SHIFT_KEYS:
            # Let the application see Shift; toggle on a quick lone tap.
            if not released:
                self.shift_down_at = self.shift_down_at or time.monotonic()
            else:
                if self.shift_down_at and time.monotonic() - self.shift_down_at < SHIFT_TAP_SECONDS:
                    self._toggle_mode()
                self.shift_down_at = 0.0
            return False
        if not released:
            self.shift_down_at = 0.0  # Shift was a modifier for this key
        if released or keyval in MODIFIER_KEYS:
            return False
        if ZhuyinLmEngine.english and not self.busy:
            return False  # plain English typing never waits for the server
        name = SPECIAL_KEYS.get(keyval, "")
        char = ""
        if not name:
            # PyGObject maps gunichar to a one character str ("\x00" if none).
            uni = IBus.keyval_to_unicode(keyval)
            char = uni if uni and uni != "\x00" else ""
        st = self._request(
            "key",
            char=char,
            name=name,
            shift=bool(state & IBus.ModifierType.SHIFT_MASK),
            ctrl=bool(state & IBus.ModifierType.CONTROL_MASK),
            alt=bool(state & IBus.ModifierType.MOD1_MASK),
            english=ZhuyinLmEngine.english,
            private=self.private,
        )
        return bool(st and st.get("handled"))

    def do_focus_in(self):
        self.register_properties(self.props)
        self._show_mode()  # another window may have switched the mode
        self._memory("status")

    def do_set_content_type(self, purpose, hints):
        secret = (int(IBus.InputPurpose.PASSWORD), int(IBus.InputPurpose.PIN))
        self.private = int(purpose) in secret or bool(int(hints) & int(IBus.InputHints.PRIVATE))

    def _memory(self, action: str) -> None:
        """Send a menu action and show the resulting state in the menu."""
        st = self._request("memory", action=action) or {}
        on = bool(st.get("enabled"))
        checked = {"ModelLed": on, "MemoryPause": bool(st.get("paused"))}
        for key, prop in self.menu.items():
            prop.set_visible(bool(st.get("available")) and (on or key != "MemoryPause"))
            prop.set_state(IBus.PropState.CHECKED if checked.get(key) else IBus.PropState.UNCHECKED)
            self.update_property(prop)

    def do_property_activate(self, prop_name, prop_state):
        if prop_name == "InputMode":
            self._toggle_mode()
        elif prop_name in self.menu:
            checked = self.menu[prop_name].get_state() == IBus.PropState.CHECKED
            actions = {
                "ModelLed": "off" if checked else "on",
                "MemoryPause": "resume" if checked else "pause",
                "MemoryClear": "clear",
            }
            self._memory(actions[prop_name])

    def do_focus_out(self):
        self._request("focus_out")

    def do_reset(self):
        self._request("reset")

    def do_disable(self):
        self._request("reset")
        self._disconnect()


def make_component(exec_path: str) -> IBus.Component:
    component = IBus.Component(
        name=BUS_NAME,
        description="Zhuyin input with n-gram decoding and LM reranking",
        version="0.1",
        license="Apache-2.0",
        author="Phonetic-Symbols-Candidate",
        homepage="",
        command_line=exec_path,
        textdomain="",
    )
    engine = IBus.EngineDesc(
        name=ENGINE_NAME,
        longname="Zhuyin LM",
        description="Zhuyin with n-gram decoding and LM reranking",
        language="zh_TW",
        license="Apache-2.0",
        author="Phonetic-Symbols-Candidate",
        icon="",
        layout="us",
        symbol="ZY",
        rank=0,
    )
    component.add_engine(engine)
    return component


def main() -> None:
    global SOCKET_PATH
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ibus", action="store_true", help="started by ibus-daemon from the component XML")
    ap.add_argument("--socket", default=DEFAULT_SOCKET, help="conversion server socket")
    args = ap.parse_args()
    SOCKET_PATH = os.path.abspath(args.socket)

    IBus.init()
    bus = IBus.Bus()
    if not bus.is_connected():
        sys.exit("cannot connect to ibus-daemon")
    bus.connect("disconnected", lambda *_: GLib.MainLoop().quit() or sys.exit(0))
    factory = IBus.Factory.new(bus.get_connection())
    factory.add_engine(ENGINE_NAME, GObject.type_from_name("ZhuyinLmEngine"))
    if args.ibus:
        bus.request_name(BUS_NAME, 0)
    else:
        exec_path = " ".join([sys.executable, "-m", "zhuyin_ime.ibus_engine", "--ibus"])
        bus.register_component(make_component(exec_path))
    GLib.MainLoop().run()


if __name__ == "__main__":
    main()
