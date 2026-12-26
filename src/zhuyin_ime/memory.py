"""Recent committed text, the long context of the model led mode.

Off until the user turns the mode on. Then the text committed through the
IME is kept, newest last, so the LM reads it (from its KV cache) before every
conversion and finds the names and words used before. It is a plain JSON
file that only its owner can read, holds the last few thousand characters at
most, and can be paused or cleared at any time. Input fields that say they
are private (passwords) are never recorded; see Session.private.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

MAX_CHARS = 3000  # about 2,400 tokens
KEEP_CHARS = 2000  # left when it is full: trimming moves the start, so the cache is rebuilt
MIN_OVERLAP = 8
# Copy bonus (u, v) in the fusion of the model led mode: a character that
# occurs in the memory gains u, and v for every further character of a string
# of the memory that it ends (at most COPY_SPAN characters). Off: Qwen already
# copies from the memory it reads; on 120 tuning cases every bonus tried was
# at best neutral (docs/ime.md). Meant for a small converter model, which
# copies poorly by itself and gained a lot from it.
COPY_BONUS = (0.0, 0.0)
COPY_SPAN = 4


def copy_bonus(memory: str, before: str, text: str, weights: tuple[float, float] = COPY_BONUS) -> float:
    """Bonus of text typed after before, for continuing strings of memory.
    Names and words typed once come back even where the LM is unsure."""
    u, v = weights
    if not memory or not (u or v):
        return 0.0
    total, seen = 0.0, before[-(COPY_SPAN - 1) :]
    for c in text:
        if c in memory:
            longest = 1
            for k in range(1, len(seen) + 1):
                if seen[-k:] + c not in memory:
                    break
                longest = k + 1
            total += u + v * (longest - 1)
        seen = (seen + c)[-(COPY_SPAN - 1) :]
    return total


def write_private(path: Path, data: dict) -> None:
    """Replace a JSON file in one step, readable by its owner only."""
    tmp = path.with_suffix(".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=0)
    os.replace(tmp, path)


class TextMemory:
    def __init__(self, path: str | Path | None = None):
        """path: JSON file to load from and save to; None keeps it in memory."""
        self.path = Path(path) if path else None
        self.lock = threading.Lock()
        self.enabled = False  # the model led mode
        self.paused = False  # read, but not extended
        self.text = ""
        if self.path and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.enabled, self.paused = bool(data["enabled"]), bool(data["paused"])
                self.text = str(data["text"])
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"memory {self.path} is unreadable, starting empty: {exc}", flush=True)

    def _save(self) -> None:
        if self.path is None:
            return
        data = {"version": 1, "enabled": self.enabled, "paused": self.paused, "text": self.text}
        try:
            write_private(self.path, data)
        except OSError as exc:  # must never take the IME down
            print(f"memory not saved: {exc}", flush=True)

    def control(self, action: str) -> dict:
        """on, off, pause, resume, clear; anything else only reports."""
        with self.lock:
            before = (self.enabled, self.paused, self.text)
            if action in ("on", "off"):
                self.enabled = action == "on"
            elif action in ("pause", "resume"):
                self.paused = action == "pause"
            elif action == "clear":
                self.text = ""
            if (self.enabled, self.paused, self.text) != before:
                self._save()
            return {"enabled": self.enabled, "paused": self.paused, "chars": len(self.text)}

    # ------------------------------------------------------------------ recording
    def add(self, text: str, history: str) -> None:
        """Text committed after history (of that input context)."""
        with self.lock:
            if not self.enabled or self.paused or not text:
                return
            if self.text and not self.text.endswith("\n") and not self._continues(history):
                self.text += "\n"  # another window
            self.text += text
            if len(self.text) > MAX_CHARS:
                cut = len(self.text) - KEEP_CHARS
                line = self.text.find("\n", cut, cut + 200)
                self.text = self.text[line + 1 if line >= 0 else cut :]
            self._save()

    def end_line(self) -> None:
        with self.lock:
            if self.enabled and not self.paused and self.text and not self.text.endswith("\n"):
                self.text += "\n"
                self._save()

    def backspace(self, history: str) -> None:
        """The application deletes the last character of history."""
        with self.lock:
            if self.enabled and not self.paused and self._continues(history):
                self.text = self.text[:-1]
                self._save()

    def _continues(self, history: str) -> bool:
        """The memory ends where history ends: nothing was typed in between
        in another window, or while paused."""
        line, last = history.rsplit("\n", 1)[-1], self.text.rsplit("\n", 1)[-1]
        if not line or not last:
            return False
        # The memory may have started in the middle of the line, or the history
        # may have been cut; a few characters in common could be chance.
        return line.endswith(last) or (len(line) >= MIN_OVERLAP and last.endswith(line))

    # -------------------------------------------------------------------- reading
    def _overlap(self, context: str) -> int:
        """Length of the start of context (or all of it) that the memory ends with."""
        context = context[-64:]
        for n in range(min(len(context), len(self.text)), 0, -1):
            if self.text.endswith(context[:n]):
                rest = self.text[: len(self.text) - n]
                # A short match counts only if it is the whole last line.
                return n if n >= MIN_OVERLAP or not rest or rest.endswith("\n") else 0
        return 0

    def prompt(self, context: str) -> str:
        """The text the model reads before the input: the memory, then
        context (committed text and preedit) without repeating its start."""
        with self.lock:
            if not self.text:
                return context
            n = self._overlap(context)
            if n:
                return self.text + context[-64:][n:]
            return self.text + ("" if self.text.endswith("\n") else "\n") + context
