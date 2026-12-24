"""Lattice beam search over dictionary phrases scored by a char n-gram.

The lattice edges are libchewing dictionary phrases whose reading matches a
span of the typed syllables (under the lexicon's input condition), so every
multi character word on a path has a valid reading. Hypotheses are kept per
end position; each extension is scored with

    score = ngram + w_prior * log(1 + freq) + w_edge + w_mismatch * mismatches
            + w_reading * log P(typed reading | phrase) + user bonus

where a mismatch is a window of 2 to 4 characters that crosses an edge
boundary, is itself a dictionary phrase, and has no reading that matches the
typed syllables (for example a common two character word assembled from
single characters whose own readings fit, for an input that is not read as
that word). The reading term is there because the n-gram only sees
characters: without it a character typed with a rare reading scores like its
common one. The user bonus comes from phrases the user picked before; it can
depend on the text before the phrase, so it is added per hypothesis.

With w.fresh set, the first character may either continue the history or
start a new clause (at that cost), since users commit in the middle of a
phrase as well as between clauses.

The search is pull based: the beam at end position j gathers extensions of
the beams at j - 1 .. j - max_len. A beam only depends on the syllables
before it, so when the user types one more syllable, decode() reuses the
cached beams of the unchanged prefix and computes one new position
(incremental decoding). Locked spans (phrases the user picked) restrict the
lattice to edges consistent with them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from zhuyin_rescore.lexicon import Lexicon
from zhuyin_rescore.ngram import EOS, CharNgram

SINGLE_LIMIT = {"full": None, "notone": 40, "initial": 40, "mixed": 40}
LOCK_FREQ = 10**7
# Lowest n-gram score of a character inside a learned phrase: names use rare
# characters that the n-gram has not seen, but the user has.
LEARNED_FLOOR = -9.0


@dataclass
class Weights:
    prior: float = 0.0
    edge: float = 0.0
    mismatch: float = -3.0
    # Live typing only ("mixed" lexicon); off by default, as in the benchmark.
    reading: float = 0.0
    tone1: float = 0.0  # penalty per unmarked syllable read with a marked tone, for users who type tones
    fresh: float | None = None  # log cost of not continuing the history


@dataclass
class Hyp:
    text: str
    ctx: tuple[int, ...]
    score: float
    feats: np.ndarray = field(default_factory=lambda: np.zeros(4))  # ngram, prior, edges, mismatch


@dataclass
class Decoded:
    text: str
    score: float
    feats: list[float]


Lock = tuple[int, int, str]


def keeps_locks(text: str, locks: tuple[Lock, ...] | list[Lock]) -> bool:
    """True if text has every locked phrase in its place."""
    return all(text[s:e] == phrase for s, e, phrase in locks)


def side_score(
    lexicon: Lexicon,
    weights: Weights,
    text: str,
    syllables: list[str],
    toned: bool = False,
    user=None,
    history: str = "",
) -> float:
    """What a character level score of text cannot see: its best
    segmentation under the prior, edge and reading weights, plus the bonus of
    learned phrases. user has matches(syllables) -> {phrase: learned}, where
    learned.bonus(text before the phrase) is its bonus."""
    tone1 = weights.tone1 if toned else 0.0
    n = len(text)
    best = [0.0] + [float("-inf")] * n
    for j in range(1, n + 1):
        for i in range(max(0, j - lexicon.max_len), j):
            phrase, span = text[i:j], tuple(syllables[i:j])
            readings = lexicon.full_readings.get(phrase)
            if j - i > 1 and not (readings and lexicon.reading_matches(phrase, span)):
                score = float("-inf")
            else:
                score = weights.edge + weights.reading * lexicon.reading_logp(phrase, span, tone1)
                if weights.prior:
                    freqs = [f for r, f in (readings or {}).items() if lexicon.typed_as(r, span)]
                    score += weights.prior * Lexicon.log_prior(max(freqs, default=0))
            learned = user.matches(span).get(phrase) if user is not None else None
            bonus = learned.bonus(history + text[:i]) if learned is not None else 0.0
            if bonus:
                if j - i > 1:
                    score = max(score, side_score(lexicon, weights, phrase, list(span), toned))
                score += bonus
            best[j] = max(best[j], best[i] + score)
    return best[n]


class BeamDecoder:
    def __init__(
        self,
        lexicon: Lexicon,
        ngram: CharNgram,
        beam: int = 32,
        weights: Weights | None = None,
        single_limit: int | None = -1,
        expand_factor: int = 4,
        user=None,
    ):
        """user: learned phrases (zhuyin_ime.userstore.UserStore), optional."""
        self.lexicon = lexicon
        self.ngram = ngram
        self.beam = beam
        self.weights = weights or Weights()
        self.single_limit = SINGLE_LIMIT[lexicon.condition] if single_limit == -1 else single_limit
        self.expand_factor = expand_factor
        self.user = user
        self.last_ms = 0.0
        self.last_new_positions = 0
        # Incremental state: the inputs the cached beams were built from.
        self._cache_key: tuple | None = None
        self._cache_syllables: list[str] = []
        self._cache_beams: list[list[Hyp]] = []

    # ------------------------------------------------------------------ lattice
    def _edges_ending_at(self, syllables: list[str], j: int, locks: tuple[Lock, ...], toned: bool = False):
        """Edges (start, phrase, freq, score, learned) that end at position j;
        score is everything about the edge except the n-gram, the mismatches
        and the bonus of learned (None for a phrase that is not learned)."""
        w = self.weights
        tone1 = w.tone1 if toned else 0.0
        out = []
        for length in range(1, min(self.lexicon.max_len, j) + 1):
            i = j - length
            span = tuple(syllables[i:j])
            limit = self.single_limit if length == 1 else None
            matches = self.user.matches(span) if self.user is not None else {}
            for phrase, freq in self.lexicon.lookup_span(span, limit):
                score = w.prior * Lexicon.log_prior(freq) + w.edge
                if w.reading:
                    score += w.reading * self.lexicon.reading_logp(phrase, span, tone1)
                if phrase not in matches:
                    out.append((i, phrase, freq, score, None))
            for phrase, learned in matches.items():
                # Also phrases the dictionary does not list, scored like their
                # best segmentation so that the bonus is a real advantage.
                base = side_score(self.lexicon, w, phrase, list(span), toned)
                out.append((i, phrase, 0, base, learned))
        for s, e, text in locks:
            # Locked span: only the locked phrase may cover it, and nothing may
            # straddle its boundaries.
            out = [x for x in out if not (x[0] < e and j > s) or (x[0] == s and j == e and x[1] == text)]
            if e == j and not any(x[0] == s and x[1] == text for x in out):
                out.append((s, text, LOCK_FREQ, w.prior * Lexicon.log_prior(LOCK_FREQ) + w.edge, None))
        return out

    def _mismatches(self, syllables: list[str], text: str, start: int) -> int:
        """Windows that end in the new edge, start before it, and misread."""
        n_bad = 0
        end = len(text)
        for e in range(start + 1, end + 1):
            for length in (2, 3, 4):
                s = e - length
                if s < 0 or s >= start:
                    continue
                if self.lexicon.reading_matches(text[s:e], tuple(syllables[s:e])) is False:
                    n_bad += 1
        return n_bad

    # ------------------------------------------------------------------ search
    def _extend(
        self,
        beams: list[list[Hyp]],
        syllables: list[str],
        j: int,
        locks: tuple[Lock, ...],
        toned: bool = False,
        history: str = "",
    ) -> list[Hyp]:
        w = self.weights
        per_group = self.beam * self.expand_factor
        by_start: dict[int, list[tuple]] = {}
        for i, *edge in self._edges_ending_at(syllables, j, locks, toned):
            by_start.setdefault(i, []).append(tuple(edge))
        cand: list[tuple[float, Hyp, str, int, float, tuple[int, ...]]] = []
        for i, group in by_start.items():
            # Positions keep every surviving hypothesis (the final one feeds
            # the k-best list); only the top `beam` are extended further.
            hyps = beams[i][: self.beam]
            if not hyps:
                continue
            length = j - i
            m = len(hyps) * len(group)
            hyp_idx = np.repeat(np.arange(len(hyps)), len(group))
            edge_idx = np.tile(np.arange(len(group)), len(hyps))
            hyp_ctx = np.array([h.ctx for h in hyps], dtype=np.int64)
            edge_ids = np.array([self.ngram.ids(p) for p, *_ in group], dtype=np.int64)
            ctx = hyp_ctx[hyp_idx]
            chars = edge_ids[edge_idx]
            static = np.array([x for _, _, x, _ in group])[edge_idx]
            extra = np.zeros((len(hyps), len(group)))
            for g, (*_, learned) in enumerate(group):
                if learned is not None:
                    extra[:, g] = [learned.bonus(history + h.text) for h in hyps]
            extra = extra.ravel()  # same order as hyp_idx, edge_idx
            floor = np.where(extra > 0, LEARNED_FLOOR, -np.inf)
            lp = np.zeros(m)
            for t in range(length):
                lp += np.maximum(self.ngram.logp(ctx, chars[:, t]), floor)
                ctx = np.concatenate([ctx[:, 1:], chars[:, t : t + 1]], axis=1)
            base = np.array([h.score for h in hyps])[hyp_idx]
            total = base + lp + static + extra
            top = np.argpartition(-total, per_group)[:per_group] if m > per_group else np.arange(m)
            for r in top:
                phrase, freq, _, _ = group[edge_idx[r]]
                cand.append((total[r], hyps[hyp_idx[r]], phrase, freq, lp[r], tuple(ctx[r])))
        cand.sort(key=lambda c: -c[0])
        out = []
        # Mismatch checks are Python level; only run them on the best few.
        for total, h, phrase, freq, lp_r, new_ctx in cand[: per_group * 2]:
            text = h.text + phrase
            bad = self._mismatches(syllables, text, len(h.text)) if h.text else 0
            feats = h.feats + np.array([lp_r, Lexicon.log_prior(freq), 1.0, bad])
            out.append(Hyp(text, new_ctx, total + w.mismatch * bad, feats))
        out.sort(key=lambda h: -h.score)
        return out

    def decode(
        self,
        syllables: list[str],
        history: str = "",
        k: int = 30,
        locks: list[Lock] | None = None,
        incremental: bool = True,
        toned: bool = False,
    ) -> list[Decoded]:
        """toned: the user types tone marks, so an unmarked syllable is tone 1."""
        t0 = time.perf_counter()
        n = len(syllables)
        locks_t = tuple(sorted(locks or []))
        key = (history, locks_t, toned, self.user.generation if self.user is not None else 0)
        reuse = 0
        if incremental and key == self._cache_key:
            for a, b in zip(self._cache_syllables, syllables, strict=False):
                if a != b:
                    break
                reuse += 1
        if reuse:
            beams = self._cache_beams[: reuse + 1]
        else:
            beams = [[Hyp("", self.ngram.start_context(history), 0.0)]]
            clause_start = self.ngram.start_context("")
            if self.weights.fresh is not None and beams[0][0].ctx != clause_start:
                beams[0].append(Hyp("", clause_start, -self.weights.fresh))
        for j in range(len(beams), n + 1):
            beams.append(self._extend(beams, syllables, j, locks_t, toned, history))
        self._cache_key, self._cache_syllables, self._cache_beams = key, list(syllables), beams
        self.last_new_positions = n - reuse

        finals = beams[n] if n else []
        if not finals:
            self.last_ms = (time.perf_counter() - t0) * 1000
            return []
        ctx = np.array([h.ctx for h in finals], dtype=np.int64)
        end_lp = self.ngram.logp(ctx, np.full(len(finals), EOS))
        best: dict[str, Decoded] = {}
        for h, e in zip(finals, end_lp, strict=True):
            feats = h.feats.copy()
            feats[0] += e
            d = Decoded(h.text, h.score + e, feats.tolist())
            if h.text not in best or d.score > best[h.text].score:
                best[h.text] = d
        out = sorted(best.values(), key=lambda d: -d.score)[:k]
        self.last_ms = (time.perf_counter() - t0) * 1000
        return out
