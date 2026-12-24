"""libchewing dictionary as a lexicon of (phrase, reading, frequency).

The binary dictionaries are dumped with chewing-cli (CSV: phrase, freq,
space separated bopomofo) and indexed by the condition specific key of the
reading, so the decoder can look up every phrase that matches a span of the
typed input in any of the three input conditions.
"""

from __future__ import annotations

import csv
import math
import os
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from zhuyin_rescore.textproc import PURE_HAN, cp950_ok
from zhuyin_rescore.zhuyin import derive_condition, has_tone, normalize, strip_tone

DICT_FILES = ("tsi.dat", "word.dat", "alt.dat")

# (character, reading) pairs that a syllable typed with this tone does not
# match in the "mixed" (live typing) lexicon. The libchewing dictionary keeps
# some readings from an old usage in which one character was written for
# another; modern text writes the other character and typists choose between
# the two by the tone. With these readings matched, a toned syllable meant for
# one character also produces the other, and the n-gram and LM, which do not
# see readings, often prefer it. Syllables typed without a tone still match
# them, so words listed only with such a reading (some transliterated place
# names) stay reachable. Offline benchmark lexicons are unchanged.
VARIANT_READINGS: frozenset[tuple[str, str]] = frozenset(
    {
        # The demonstrative read with tone 3, an old spelling of the
        # interrogative that has this reading.
        ("那", "ㄋㄚˇ"),
    }
)


# Weight of a dictionary phrase in the reading statistics besides its frequency,
# so the many phrases listed with frequency 0 still count as evidence.
READING_BASE = 1.0
# Share of the probability kept for readings the dictionary rarely shows.
READING_FLOOR = 0.01


@dataclass(frozen=True)
class Entry:
    phrase: str
    full: tuple[str, ...]
    freq: int


def uses_variant(
    text: str, syllables: list[str] | tuple[str, ...], exclude: frozenset[tuple[str, str]] = VARIANT_READINGS
) -> bool:
    """True if a character of text is typed with one of its excluded readings."""
    return any((c, s) in exclude for c, s in zip(text, syllables, strict=True))


def dump_dictionary(dat_path: str, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["chewing-cli", "dump", "--csv", dat_path, str(csv_path)], check=True, capture_output=True)


def load_entries(cache_dir: str | Path = "outputs/dict", syspath: str | None = None) -> list[Entry]:
    syspath = syspath or os.environ.get("CHEWING_PATH", "/opt/libchewing/share/libchewing")
    best: dict[tuple[str, tuple[str, ...]], int] = {}
    for name in DICT_FILES:
        csv_path = Path(cache_dir) / (name.replace(".dat", ".csv"))
        if not csv_path.exists():
            dump_dictionary(os.path.join(syspath, name), csv_path)
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.reader(f):
                if len(row) < 3 or row[0].startswith("#"):
                    continue
                phrase, freq, bopo = row[0], row[1], row[2]
                syls = bopo.split("　")
                if len(syls) != len(phrase):
                    continue
                try:
                    # Interned: a few thousand distinct syllables shared by 160k entries.
                    full = tuple(sys.intern(normalize(s)) for s in syls)
                    freq_i = int(freq)
                except ValueError:
                    continue
                key = (sys.intern(phrase), full)
                best[key] = max(best.get(key, 0), freq_i)
    return [Entry(p, r, f) for (p, r), f in best.items()]


class Lexicon:
    """Phrase lookup by condition specific reading key.

    Conditions: "full", "notone" and "initial" as in the benchmark, plus
    "mixed" for live typing, where a syllable typed with a tone mark must
    match exactly and a syllable typed without one matches any tone. In the
    mixed condition a phrase that matches a toned span is ranked by the
    frequency of the readings that match, not of all its readings, and a
    phrase does not match a span that types one of its characters with a
    reading in `exclude` (default VARIANT_READINGS).
    """

    def __init__(
        self,
        entries: list[Entry],
        condition: str,
        charset: str | None = "cp950",
        max_len: int = 6,
        exclude: frozenset[tuple[str, str]] | None = None,
    ):
        self.condition = condition
        self.max_len = max_len
        key_condition = "notone" if condition == "mixed" else condition
        self._key_condition = key_condition
        if exclude is None:
            exclude = VARIANT_READINGS if condition == "mixed" else frozenset()
        self.exclude = exclude
        index: dict[tuple[str, ...], dict[str, int]] = defaultdict(dict)
        # Full readings of every phrase with their frequency, for exact
        # matching, consistency checks and toned lookups.
        self.full_readings: dict[str, dict[tuple[str, ...], int]] = defaultdict(dict)
        for e in entries:
            if len(e.phrase) > max_len or not PURE_HAN.match(e.phrase):
                continue
            if charset == "cp950" and not cp950_ok(e.phrase):
                continue
            key = tuple(sys.intern(x) for x in derive_condition(list(e.full), key_condition))
            bucket = index[key]
            bucket[e.phrase] = max(bucket.get(e.phrase, 0), e.freq)
            readings = self.full_readings[e.phrase]
            readings[e.full] = max(readings.get(e.full, 0), e.freq)
        self.char_readings = self._char_readings() if condition == "mixed" else {}
        self._logp_cache: dict[tuple[str, tuple[str, ...], float], float] = {}
        # Sort each bucket by frequency, most frequent first.
        self.index = {k: sorted(v.items(), key=lambda kv: -kv[1]) for k, v in index.items()}
        self._span_cache: dict[tuple[tuple[str, ...], int | None], list[tuple[str, int]]] = {}

    def _char_readings(self) -> dict[str, dict[str, float]]:
        """Share of each reading of a character over the dictionary phrases
        that contain it. Single character entries only add the base weight:
        their frequencies are shared by groups of homophones."""
        counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
        for phrase, readings in self.full_readings.items():
            for reading, freq in readings.items():
                weight = READING_BASE + (freq if len(phrase) > 1 else 0)
                for c, r in zip(phrase, reading, strict=True):
                    counts[c][r] += weight
        return {c: {r: n / sum(rs.values()) for r, n in rs.items()} for c, rs in counts.items()}

    def reading_logp(self, phrase: str, syllables: tuple[str, ...], tone1_penalty: float = 0.0) -> float:
        """log P(typed reading | phrase), for scores that only see characters.

        Without it a character typed with one of its rare readings gets the
        probability of all its uses. A syllable typed without a tone matches
        any tone; tone1_penalty is taken off for each such syllable that is
        read with a marked tone, for users who do type tones (they mean
        tone 1). A character without a matching reading gets the floor."""
        key = (phrase, syllables, tone1_penalty)
        hit = self._logp_cache.get(key)
        if hit is not None:
            return hit
        if len(phrase) == 1:
            shares = {(r,): p for r, p in self.char_readings.get(phrase, {}).items()}
        else:
            readings = self.full_readings.get(phrase, {})
            total = sum(readings.values()) + READING_BASE * len(readings)
            shares = {r: (f + READING_BASE) / total for r, f in readings.items()}
        p = 0.0
        for reading, share in shares.items():
            if not self.typed_as(reading, syllables):
                continue
            n = sum(has_tone(r) and not has_tone(s) for r, s in zip(reading, syllables, strict=True))
            p += share * math.exp(-tone1_penalty * n)
        out = math.log(READING_FLOOR + (1 - READING_FLOOR) * p)
        if len(self._logp_cache) > 100_000:
            self._logp_cache.clear()
        self._logp_cache[key] = out
        return out

    def key(self, syllables: list[str] | tuple[str, ...]) -> tuple[str, ...]:
        if self.condition == "mixed":
            return tuple(strip_tone(s) for s in syllables)
        return tuple(syllables)

    def _reading_ok(self, full: tuple[str, ...], syllables: tuple[str, ...]) -> bool:
        if self.condition == "mixed":
            return all(r == s for r, s in zip(full, syllables, strict=True) if has_tone(s))
        return tuple(derive_condition(list(full), self.condition)) == syllables

    def typed_as(self, reading: tuple[str, ...], syllables: tuple[str, ...]) -> bool:
        """True if a full reading matches the typed syllables."""
        return self.key(reading) == self.key(syllables) and self._reading_ok(reading, syllables)

    def lookup(self, key: tuple[str, ...], limit: int | None = None) -> list[tuple[str, int]]:
        hits = self.index.get(key, [])
        return hits[:limit] if limit else hits

    def lookup_span(self, syllables: tuple[str, ...], limit: int | None = None) -> list[tuple[str, int]]:
        """Phrases (most frequent first) whose reading matches the typed span."""
        cache_key = (syllables, limit)
        hit = self._span_cache.get(cache_key)
        if hit is not None:
            return hit
        hits = self.index.get(self.key(syllables), [])
        if self.condition == "mixed" and any(has_tone(s) for s in syllables):
            # The bucket holds the highest frequency over all tones; a toned
            # span ranks a phrase by the readings it actually matches.
            matched = []
            for p, _ in hits:
                if self.exclude and uses_variant(p, syllables, self.exclude):
                    continue
                freqs = [f for r, f in self.full_readings[p].items() if self._reading_ok(r, syllables)]
                if freqs:
                    matched.append((p, max(freqs)))
            matched.sort(key=lambda pf: -pf[1])  # stable: ties keep the bucket order
            hits = matched
        hits = hits[:limit] if limit else hits
        if len(self._span_cache) > 20_000:
            self._span_cache.clear()
        self._span_cache[cache_key] = hits
        return hits

    def reading_matches(self, phrase: str, syllables: tuple[str, ...]) -> bool | None:
        """None if phrase is not a multi char dictionary word, else whether
        any of its readings matches the typed syllables."""
        if len(phrase) < 2:
            return None
        readings = self.full_readings.get(phrase)
        if not readings:
            return None
        if self.exclude and len(phrase) == len(syllables) and uses_variant(phrase, syllables, self.exclude):
            return False
        return any(len(r) == len(syllables) and self._reading_ok(r, syllables) for r in readings)

    def edges(self, syllables: list[str], single_limit: int | None = None):
        """All (start, end, phrase, freq) spans matching the condition input."""
        out = []
        n = len(syllables)
        for i in range(n):
            for length in range(1, min(self.max_len, n - i) + 1):
                limit = single_limit if length == 1 else None
                hits = self.lookup_span(tuple(syllables[i : i + length]), limit)
                for phrase, freq in hits:
                    out.append((i, i + length, phrase, freq))
        return out

    @staticmethod
    def log_prior(freq: int) -> float:
        return math.log1p(freq)
