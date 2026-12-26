"""Conversion led by the language model: a beam search over the typed
syllables in which the LM is the only language score.

The dictionary only says which characters a syllable can be, and gives
log P(typed reading | text), which a character level score cannot see. The
LM's tokens may span several characters; they are used when every character
fits its syllable. Characters that the tokenizer splits into bytes are
followed through their byte tokens.

Two things keep it fast enough to run after every syllable:
- PrefixCache keeps the KV cache of the text before the input and only
  computes the tokens after the longest common prefix with the last text, so
  a long memory costs one forward when it is loaded, not on every key;
- all hypotheses go through the model as one sequence, a token trie with tree
  attention, so shared beginnings are computed once and the cache is not
  copied per hypothesis; and the search is incremental: one more syllable
  needs one more forward.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch
from transformers import DynamicCache

from zhuyin_rescore.beam import Lock, Weights, side_score
from zhuyin_rescore.lexicon import Lexicon
from zhuyin_rescore.scorer import LMScorer
from zhuyin_rescore.textproc import PURE_HAN

MAX_PIECE = 6  # longest token used, in characters


class PrefixCache:
    """KV cache of the text before the input, extended in place."""

    def __init__(self, scorer: LMScorer):
        self.s = scorer
        self.tokens: list[int] = []
        self.past = DynamicCache()
        self.last: torch.Tensor | None = None  # hidden state after the last token
        self.computed = 0  # tokens the last load had to compute

    @torch.inference_mode()
    def load(self, text: str) -> None:
        tokens = [self.s.start_id] + self.s.encode(text)
        self.computed = 0
        if tokens == self.tokens:
            return
        keep = 0
        for a, b in zip(tokens, self.tokens, strict=False):
            if a != b:
                break
            keep += 1
        keep = min(keep, len(tokens) - 1)  # the last token is always run, for its state
        try:
            if keep and keep < len(self.tokens):
                self.past.crop(keep - len(self.tokens))
            elif not keep:
                self.past = DynamicCache()
            new = torch.tensor([tokens[keep:]], device=self.s.device)
            out = self.s.decoder(
                input_ids=new,
                position_ids=torch.arange(keep, len(tokens), device=self.s.device)[None],
                past_key_values=self.past,
                use_cache=True,
            )
        except Exception:
            self.tokens, self.past, self.last = [], DynamicCache(), None
            raise
        self.last = out.last_hidden_state[0, -1:]
        self.tokens, self.computed = tokens, len(tokens) - keep


class LMDecoder:
    def __init__(
        self,
        scorer: LMScorer,
        lexicon: Lexicon,
        weights: Weights | None = None,
        beam: int = 8,
        toned: bool = True,
    ):
        """weights: reading and tone1 are used; toned: unmarked means tone 1."""
        self.s, self.lexicon, self.beam, self.toned = scorer, lexicon, beam, toned
        w = weights or Weights(reading=1.0, tone1=5.0)
        self.weights = Weights(edge=0.0, reading=w.reading, tone1=w.tone1 if toned else 0.0)
        self.prefix = PrefixCache(scorer)
        self.forwards = 0
        tok = scorer.tokenizer
        self._chars: dict[str, list[int]] = {}
        # First character -> tokens of several characters.
        self._pieces: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for i, text in enumerate(tok.batch_decode([[i] for i in range(tok.vocab_size)])):
            if 1 < len(text) <= MAX_PIECE and PURE_HAN.match(text):
                self._pieces[text[0]].append((text, i))
        self._reset(None)

    def _reset(self, key: tuple | None) -> None:
        self._key, self._typed = key, []
        # _done[j]: text of j characters -> (LM score, tokens)
        # _rows[j]: beam at j, the pieces that may follow, their scores
        self._done: list[dict] = [{"": (0.0, ())}]
        self._rows: list[tuple] = []
        self._side: dict[str, float] = {}

    # --------------------------------------------------------------------- model
    @torch.inference_mode()
    def _states(self, seqs: list[tuple[int, ...]]) -> tuple[torch.Tensor, list[list[int]]]:
        """Hidden states after the prefix (row 0) and after every node of the
        token trie of seqs; and the rows along each sequence."""
        nodes: dict[tuple[int, ...], int] = {(): 0}
        parent, token, depth = [-1], [0], [0]
        paths = []
        for seq in seqs:
            path = [0]
            for t in range(1, len(seq) + 1):
                head = seq[:t]
                if head not in nodes:
                    nodes[head] = len(parent)
                    parent.append(path[-1])
                    token.append(seq[t - 1])
                    depth.append(t)
                path.append(nodes[head])
            paths.append(path)
        n, p = len(parent) - 1, len(self.prefix.tokens)
        if not n:
            return self.prefix.last, paths
        seen = np.zeros((n + 1, n + 1), dtype=bool)
        for i in range(1, n + 1):  # a parent always comes first
            seen[i] = seen[parent[i]]
            seen[i, i] = True
        device, dtype = self.s.device, self.prefix.last.dtype
        mask = torch.zeros((1, 1, n, p + n), dtype=dtype, device=device)
        block = torch.from_numpy(~seen[1:, 1:]).to(device)
        mask[0, 0, :, p:].masked_fill_(block, torch.finfo(dtype).min)
        past = DynamicCache()  # shares the prefix tensors; the forward makes new ones
        for k, layer in enumerate(self.prefix.past.layers):
            past.update(layer.keys, layer.values, k)
        self.forwards += 1
        out = self.s.decoder(
            input_ids=torch.tensor([token[1:]], device=device),
            attention_mask=mask,
            position_ids=torch.tensor([depth[1:]], device=device) + p - 1,
            past_key_values=past,
            use_cache=True,
        ).last_hidden_state[0]
        return torch.cat([self.prefix.last, out]), paths

    @torch.inference_mode()
    def _next(self, seqs: list[tuple[int, ...]], ids: list[list[int]] | list[int]) -> list[np.ndarray]:
        """Log-probs of the given next tokens after each sequence."""
        states, paths = self._states(seqs)
        lp = torch.log_softmax(self.s.lm_head(states[[p[-1] for p in paths]]).float(), -1)
        if ids and isinstance(ids[0], int):
            return list(lp[:, torch.tensor(ids, device=lp.device)].cpu().numpy())
        rows = [i for i, x in enumerate(ids) for _ in x]
        flat = lp[rows, [t for x in ids for t in x]].cpu().numpy()
        return np.split(flat, np.cumsum([len(x) for x in ids])[:-1])

    @torch.inference_mode()
    def score(self, texts: list[str]) -> list[float]:
        """log P(text | prefix) for whole candidates."""
        if not texts:
            return []
        seqs = [tuple(self.s.encode(t)) for t in texts]
        states, paths = self._states(seqs)
        rows = [r for p in paths for r in p[:-1]]
        lp = torch.log_softmax(self.s.lm_head(states).float(), -1)
        flat = lp[rows, [t for q in seqs for t in q]].cpu().numpy()
        return [float(x.sum()) for x in np.split(flat, np.cumsum([len(q) for q in seqs])[:-1])]

    # -------------------------------------------------------------------- search
    def _char(self, c: str) -> list[int]:
        if c not in self._chars:
            self._chars[c] = self.s.encode(c)
        return self._chars[c]

    def _allowed(self, typed: tuple[str, str]) -> set[str]:
        syllable, locked = typed
        return {locked} if locked else {p for p, _ in self.lexicon.lookup_span((syllable,))}

    def _reading(self, text: str, syllables: list[str], user, history: str) -> float:
        if text not in self._side:
            span = syllables[: len(text)]
            self._side[text] = side_score(self.lexicon, self.weights, text, span, self.toned, user, history)
        return self._side[text]

    def decode(
        self,
        prefix: str,
        syllables: list[str],
        locks: tuple[Lock, ...] = (),
        k: int = 8,
        user=None,
        history: str = "",
    ) -> list[tuple[str, float]]:
        """Best texts for the syllables after prefix, with their scores.
        locks: phrases that must stay; user, history: learned phrases."""
        self.prefix.load(prefix)
        key = (prefix, history, id(user), user.generation if user is not None else 0)
        if key != self._key:
            self._reset(key)
        typed = [(s, "") for s in syllables]
        for start, _, phrase in locks:
            for t, c in enumerate(phrase):
                typed[start + t] = (syllables[start + t], c)
        same = 0
        for a, b in zip(typed, self._typed, strict=False):
            if a != b:
                break
            same += 1
        del self._done[same + 1 :], self._rows[same:]
        if same < len(self._typed):
            self._side = {t: x for t, x in self._side.items() if len(t) <= same}
        self._typed = typed
        try:
            for j in range(len(self._done), len(typed) + 1):
                self._step(j, syllables, user, history)
        except Exception:
            self._reset(None)  # a half built step must not be reused
            raise
        n = len(typed)
        out = [(t, x + self._reading(t, syllables, user, history)) for t, (x, _) in self._done[n].items()]
        return sorted(out, key=lambda x: -x[1])[:k]

    def _expand(self, i: int, syllables: list[str], user, history: str) -> None:
        """Run the beam at position i through the model once."""
        rough = sorted(self._done[i].items(), key=lambda x: -x[1][0])[: self.beam * 6]
        rough.sort(key=lambda x: -(x[1][0] + self._reading(x[0], syllables, user, history)))
        hyps = [(text, x, tokens) for text, (x, tokens) in rough[: self.beam]]
        by_length: dict[int, list[tuple[str, int, list[int]]]] = defaultdict(list)
        ids: list[int] = []
        for c in self._allowed(self._typed[i]):
            tokens = self._char(c)
            if tokens:
                by_length[1].append((c, len(ids), tokens))
                ids.append(tokens[0])
            for text, token in self._pieces.get(c, ()):
                by_length[len(text)].append((text, len(ids), [token]))
                ids.append(token)
        lp = np.stack(self._next([h[2] for h in hyps], ids)) if hyps and ids else None
        self._rows.append((hyps, by_length, lp))

    def _step(self, j: int, syllables: list[str], user, history: str) -> None:
        """Texts of j characters from the beams before them."""
        if len(self._rows) < j:
            self._expand(j - 1, syllables, user, history)
        done: dict[str, tuple[float, tuple[int, ...]]] = {}
        partial: list[tuple[str, float, tuple[int, ...], list[int]]] = []

        def keep(text: str, x: float, tokens: tuple[int, ...]) -> None:
            if text not in done or x > done[text][0]:
                done[text] = (x, tokens)

        for i in range(max(0, j - MAX_PIECE), j):
            hyps, by_length, lp = self._rows[i]
            pieces = by_length.get(j - i, [])
            if j - i > 1:
                sets = [self._allowed(t) for t in self._typed[i:j]]
                span = tuple(syllables[i:j])
                pieces = [
                    p
                    for p in pieces
                    if all(c in s for c, s in zip(p[0], sets, strict=True))
                    and self.lexicon.reading_matches(p[0], span) is not False
                ]
            if lp is None or not pieces:
                continue
            gain = lp[:, [p[1] for p in pieces]]
            rank = gain + np.array([h[1] for h in hyps])[:, None]
            if j - i == 1:  # rare readings must not crowd out the others
                w, tone1 = self.weights.reading, self.weights.tone1
                rank = rank + [w * self.lexicon.reading_logp(p[0], (syllables[i],), tone1) for p in pieces]
            for flat in np.argsort(-rank, axis=None)[: self.beam * 12]:
                h, e = divmod(int(flat), len(pieces))
                text, x, tokens = hyps[h]
                piece, _, own = pieces[e]
                x += float(gain[h, e])
                if len(own) == 1:
                    keep(text + piece, x, (*tokens, own[0]))
                else:
                    partial.append((text + piece, x, (*tokens, own[0]), own[1:]))
        while partial:
            partial.sort(key=lambda x: -x[1])  # these scores can only fall
            batch, partial = partial[: self.beam], []
            floor = sorted((x for x, _ in done.values()), reverse=True)[: self.beam * 2][-1:]
            batch = [b for b in batch if not floor or len(done) < self.beam * 2 or b[1] > floor[0]]
            if not batch:
                break
            gains = self._next([b[2] for b in batch], [[b[3][0]] for b in batch])
            for (text, x, tokens, rest), g in zip(batch, gains, strict=True):
                x, tokens = x + float(g[0]), (*tokens, rest[0])
                if rest[1:]:
                    partial.append((text, x, tokens, rest[1:]))
                else:
                    keep(text, x, tokens)
        self._done.append(done)
