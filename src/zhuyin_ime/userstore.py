"""What the user picked by hand, kept across restarts.

Only explicit picks from the candidate window that end up committed are
learned: accepted conversions say nothing new, and learning them would
reinforce the converter's own mistakes. The store maps a typed reading to the
phrases picked for it with a count. It is a plain JSON file, readable by its
owner only.

A learned phrase gets a bonus (in log probability units) wherever the
converter scores that phrase for a matching reading. A single character has
many homophones and is right in few places, so it is stored with the (at
most two) characters before it and gets its bonus only after the same ones.
Picks in several different places show a habit and give a small bonus
everywhere.

Picking another phrase for the same reading (and place) cuts the counts of
its competitors, so a changed mind wins. Counts fade with a half life unless
the phrase is still being typed.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path

from zhuyin_rescore.textproc import HAN_CHAR
from zhuyin_rescore.zhuyin import SYMBOLS, has_tone, strip_tone

MAX_ENTRIES = 5000
MAX_PHRASE = 6
MIN_COUNT = 0.3
MAX_COUNT = 3.0  # the bonuses are at their caps here; more would only slow down a change
HALF_LIFE_DAYS = 60.0
# Bonus = scale * log2(1 + count), capped.
PHRASE_BONUS = (2.5, 5.0)  # per character: the longer, the less likely a homophone
PLACE_BONUS = (5.0, 8.0)  # a character after the same two characters
ONE_CHAR_MATCH = 0.7  # share of it when only the character before is the same
START_MATCH = 0.5  # share of it at the start of a clause, which says little
HABIT_BONUS = (1.0, 2.0)  # a character anywhere, by the number of places beyond the first
CONTEXT_CHARS = 2
START = "^"
UNKNOWN = ""  # picked before places were stored

Entry = tuple[str, tuple[str, ...], str]  # phrase, reading, place ("" for phrases)


def place_of(left: str) -> str:
    """The Han characters right before a position, at most two; START marks
    a clause start (punctuation, a line start or other text)."""
    out = ""
    for ch in reversed(left[-CONTEXT_CHARS:]):
        if not HAN_CHAR.match(ch):
            return START + out
        out = ch + out
    return out if len(out) == CONTEXT_CHARS else START + out


def reading_compatible(stored: tuple[str, ...], typed: tuple[str, ...]) -> bool:
    """A syllable typed with a tone must match it; one typed without matches any."""
    return all(s == t for s, t in zip(stored, typed, strict=True) if has_tone(t))


def _bonus(weights: tuple[float, float], count: float) -> float:
    return min(weights[1], weights[0] * math.log2(1.0 + count))


class Learned:
    """Bonus of one learned phrase, given the text before it."""

    __slots__ = ("anywhere", "places")

    def __init__(self, anywhere: float, places: dict[str, float] | None = None):
        self.anywhere = anywhere
        self.places = places or {}

    def bonus(self, left: str) -> float:
        if not self.places:
            return self.anywhere
        here = place_of(left)
        best = self.places.get(here, 0.0) * (START_MATCH if here == START else 1.0)
        if here != START:
            near = max((b for p, b in self.places.items() if p[-1:] == here[-1]), default=0.0)
            best = max(best, ONE_CHAR_MATCH * near)
        return max(self.anywhere, best)


class UserStore:
    def __init__(self, path: str | Path | None = None, clock: Callable[[], float] = time.time):
        """path: JSON file to load from and save to; None keeps it in memory.
        clock: seconds, for the fading."""
        self.path = Path(path) if path else None
        self.clock = clock
        self.lock = threading.Lock()
        # entry -> (count, day last used), least recently picked first.
        self.counts: dict[Entry, tuple[float, float]] = {}
        self.index: dict[tuple[str, ...], list[Entry]] = {}
        self.generation = 0  # changes whenever a score may change
        if self.path and self.path.exists():
            self._load()

    def _today(self) -> float:
        return self.clock() / 86400.0

    def _strength(self, entry: Entry) -> float:
        count, day = self.counts[entry]
        return count * 0.5 ** (max(0.0, self._today() - day) / HALF_LIFE_DAYS)

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            today = self._today()
            for row in data["entries"]:
                # Version 1 rows end after the count.
                phrase, reading, count, place, day = row if len(row) == 5 else (*row, UNKNOWN, today)
                if len(phrase) == len(reading):
                    self.counts[(phrase, tuple(reading), str(place))] = (float(count), float(day))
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
        for entry in self.counts:
            index.setdefault(tuple(strip_tone(s) for s in entry[1]), []).append(entry)
        self.index = index  # replaced in one step: readers take no lock

    def _save(self) -> None:
        if self.path is None:
            return
        rows = [[p, list(r), round(c, 3), at, round(d, 2)] for (p, r, at), (c, d) in self.counts.items()]
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"version": 2, "entries": rows}, f, ensure_ascii=False, indent=0)
            os.replace(tmp, self.path)
        except OSError as exc:  # learning must never take the IME down
            print(f"user store not saved: {exc}", flush=True)

    def learn(self, picks: list[tuple[str, tuple[str, ...], str]]) -> None:
        """Count each (phrase, reading, text before it) once and save."""
        entries = [
            (p, tuple(r), place_of(left) if len(p) == 1 else "")
            for p, r, left in picks
            if 0 < len(p) == len(r) <= MAX_PHRASE
        ]
        if not entries:
            return
        with self.lock:
            today = self._today()
            counts = dict(self.counts)  # replaced in one step, like the index
            for entry in dict.fromkeys(entries):
                phrase, reading, place = entry
                for other, (count, day) in list(counts.items()):
                    if other[0] != phrase and other[1:] == (reading, place):
                        counts[other] = (count * (0.25 if len(phrase) == 1 else 0.5), day)
                old = self._strength(entry) if entry in self.counts else 0.0
                counts.pop(entry, None)
                counts[entry] = (min(MAX_COUNT, old + 1.0), today)
            self.counts = counts
            weak = [e for e in counts if self._strength(e) < MIN_COUNT]
            for entry in weak + [e for e in counts if e not in weak][: max(0, len(counts) - MAX_ENTRIES)]:
                counts.pop(entry, None)
            self._reindex()
            self.generation += 1
            self._save()

    def used(self, text: str, syllables: list[str], before: str = "") -> None:
        """Committed text: learned phrases in it are still in use, so they
        stop fading. Their counts do not grow."""
        today = self._today()
        fresh = {}
        for i in range(len(text)):
            for j in range(i + 1, min(len(text), i + MAX_PHRASE) + 1):
                if syllables[j - 1][0] not in SYMBOLS:
                    break  # punctuation or English text
                for entry in self.index.get(tuple(strip_tone(s) for s in syllables[i:j]), ()):
                    phrase, reading, place = entry
                    here = phrase == text[i:j] and reading == tuple(syllables[i:j])
                    if here and place in ("", place_of(before + text[:i])):
                        count, day = self.counts.get(entry, (0.0, today))
                        if today - day > 1.0:
                            fresh[entry] = (count, today)
        if fresh:
            with self.lock:
                self.counts = self.counts | fresh
                self.generation += 1
                self._save()

    def matches(self, syllables: tuple[str, ...]) -> dict[str, Learned]:
        """Learned phrases that match the typed span."""
        if not self.index:
            return {}
        entries = self.index.get(tuple(strip_tone(s) for s in syllables))
        if not entries:
            return {}
        n, counts = len(syllables), self.counts
        found: dict[str, dict[str, float]] = {}
        for entry in entries:
            if entry in counts and reading_compatible(entry[1], syllables):
                places = found.setdefault(entry[0], {})
                places[entry[2]] = max(places.get(entry[2], 0.0), self._strength(entry))
        if n > 1:
            scale = (n * PHRASE_BONUS[0], n * PHRASE_BONUS[1])
            return {p: Learned(_bonus(scale, max(places.values()))) for p, places in found.items()}
        # In how many places each character was picked; an unknown place
        # counts twice, so such a pick alone still gives a bonus.
        spread = {
            p: sum(min(1.0, c) * (2.0 if at == UNKNOWN else 1.0) for at, c in places.items())
            for p, places in found.items()
        }
        out = {}
        for p, places in found.items():
            rival = max((s for q, s in spread.items() if q != p), default=0.0)
            habit = _bonus(HABIT_BONUS, max(0.0, spread[p] - rival - 1.0))
            known = {at: _bonus(PLACE_BONUS, c) for at, c in places.items() if at != UNKNOWN}
            out[p] = Learned(habit, known)
        return out
