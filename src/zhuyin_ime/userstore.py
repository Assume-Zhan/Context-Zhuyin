"""What the user picked by hand, kept across restarts.

Only explicit picks from the candidate window that end up committed are
learned: accepted conversions say nothing new, and learning them would
reinforce the converter's own mistakes. The store maps a typed reading to the
phrases picked for it with a count; it never holds sentences. It is a plain
JSON file, readable by its owner only.

A learned phrase gets a bonus (in log probability units) wherever the
converter scores that phrase for a matching reading. Picking another phrase
for the same reading halves the counts of its competitors, so a changed mind
or a one off pick does not stick.
"""

from __future__ import annotations

import json
import math
import os
import threading
from pathlib import Path

from zhuyin_rescore.zhuyin import has_tone, strip_tone

MAX_ENTRIES = 5000
MAX_PHRASE = 6
MIN_COUNT = 0.3
# Bonus = scale * log2(1 + count), capped. One character has many homophones
# and is right in fewer places than a phrase, so it moves the score less.
SINGLE_BONUS = (1.5, 4.5)
PHRASE_BONUS = (2.5, 5.0)  # per character: the longer, the less likely a homophone


def reading_compatible(stored: tuple[str, ...], typed: tuple[str, ...]) -> bool:
    """A syllable typed with a tone must match it; one typed without matches any."""
    return all(s == t for s, t in zip(stored, typed, strict=True) if has_tone(t))


class UserStore:
    def __init__(self, path: str | Path | None = None):
        """path: JSON file to load from and save to; None keeps it in memory."""
        self.path = Path(path) if path else None
        self.lock = threading.Lock()
        # (phrase, reading) -> count, least recently picked first.
        self.counts: dict[tuple[str, tuple[str, ...]], float] = {}
        self.index: dict[tuple[str, ...], dict[tuple[str, tuple[str, ...]], float]] = {}
        self.generation = 0  # changes whenever a score may change
        if self.path and self.path.exists():
            self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.counts = {(p, tuple(r)): float(c) for p, r, c in data["entries"] if len(p) == len(r)}
            self._reindex()
        except (OSError, ValueError, KeyError, TypeError) as exc:
            # Keep the unreadable file for the user instead of overwriting it.
            print(f"user store {self.path} is unreadable, starting empty: {exc}", flush=True)
            self.counts, self.index = {}, {}
            try:
                self.path.replace(self.path.with_suffix(".bad"))
            except OSError:
                self.path = None

    def _reindex(self) -> None:
        index: dict = {}
        for (phrase, reading), count in self.counts.items():
            index.setdefault(tuple(strip_tone(s) for s in reading), {})[(phrase, reading)] = count
        self.index = index  # replaced in one step: readers take no lock

    def _save(self) -> None:
        if self.path is None:
            return
        rows = [[p, list(r), round(c, 3)] for (p, r), c in self.counts.items()]
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "entries": rows}, f, ensure_ascii=False, indent=0)
            os.replace(tmp, self.path)
        except OSError as exc:  # learning must never take the IME down
            print(f"user store not saved: {exc}", flush=True)

    def learn(self, picks: list[tuple[str, tuple[str, ...]]]) -> None:
        """Count each (phrase, reading) once and save."""
        picks = [(p, tuple(r)) for p, r in picks if 0 < len(p) == len(r) <= MAX_PHRASE]
        if not picks:
            return
        with self.lock:
            for phrase, reading in dict.fromkeys(picks):
                for other, r in self.index.get(tuple(strip_tone(s) for s in reading), {}):
                    if other != phrase and r == reading and (other, r) in self.counts:
                        self.counts[(other, r)] *= 0.5
                        if self.counts[(other, r)] < MIN_COUNT:
                            del self.counts[(other, r)]
                self.counts[(phrase, reading)] = self.counts.pop((phrase, reading), 0.0) + 1.0
            while len(self.counts) > MAX_ENTRIES:
                del self.counts[next(iter(self.counts))]
            self._reindex()
            self.generation += 1
            self._save()

    def bonuses(self, syllables: tuple[str, ...]) -> dict[str, float]:
        """Learned phrases that match the typed span, with their bonus."""
        if not self.index:
            return {}
        hits = self.index.get(tuple(strip_tone(s) for s in syllables))
        if not hits:
            return {}
        n = len(syllables)
        scale, cap = SINGLE_BONUS if n == 1 else (n * PHRASE_BONUS[0], n * PHRASE_BONUS[1])
        out: dict[str, float] = {}
        for (phrase, reading), count in hits.items():
            if reading_compatible(reading, syllables):
                out[phrase] = max(out.get(phrase, 0.0), min(cap, scale * math.log2(1.0 + count)))
        return out
