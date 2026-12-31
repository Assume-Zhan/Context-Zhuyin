"""Reading-conditioned character LM: predicts each character from the text
before it, the syllable typed for it and the next LOOKAHEAD syllables, and
converts typed syllables with a beam over each syllable's homophones.

Trained by scripts/exp_reading_lm.py; ReadLM loads such a model folder
(config.json, model.pt, and syllables.json / vocab.json when the folder is
meant to stand alone) for decoding, in experiments and in the IME.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from zhuyin_rescore.charvocab import BOS, UNK, CharVocab

SYL_PAD, SYL_NONE, SYL_LIT, SYL_UNK = 0, 1, 2, 3
LOOKAHEAD = 2
VOCAB = Path("outputs/charlm/small/vocab.json")


def syllable_vocab(lexicon) -> list[str]:
    syls = set()
    for readings in lexicon.full_readings.values():
        for r in readings:
            syls.update(r)
    for shares in lexicon.char_readings.values():
        syls.update(shares)
    return ["<pad>", "<none>", "<lit>", "<unk>"] + sorted(syls)


def annotate(lexicon, text: str) -> list[str | None]:
    """A reading per character: longest dictionary match with its most
    frequent reading; None for characters that are not Han."""
    out: list[str | None] = []
    while len(out) < len(text):
        i = len(out)
        for length in range(min(lexicon.max_len, len(text) - i), 1, -1):
            readings = lexicon.full_readings.get(text[i : i + length])
            if readings:
                out += max(readings.items(), key=lambda x: x[1])[0]
                break
        else:
            shares = lexicon.char_readings.get(text[i])
            out.append(max(shares, key=shares.get) if shares else None)
    return out


def encode_syllables(index: dict[str, int], readings: list[str | None], text: str) -> list[int]:
    from zhuyin_rescore.textproc import PURE_HAN

    return [
        index.get(r, SYL_UNK) if r is not None else (SYL_UNK if PURE_HAN.match(c) else SYL_LIT)
        for r, c in zip(readings, text, strict=True)
    ]


def rope_tables(t: int, dim: int, device) -> tuple:
    import torch

    inv = 1.0 / (10000 ** (torch.arange(0, dim, 2, device=device).float() / dim))
    f = torch.outer(torch.arange(t, device=device).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    """x [b, h, t, dim]: rotate pairs (first half, second half) by position."""
    import torch

    a, b = x.float().chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1).type_as(x)


def build_model(
    arm: str,
    n_chars: int,
    n_syls: int,
    d: int,
    layers: int,
    heads: int,
    ctx: int,
    enc_layers: int = 0,
    modern: bool = False,
):
    """modern: rotary positions instead of a position table, RMS-normed
    queries and keys (QK-Norm), and a squared ReLU MLP."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ReLU2(nn.Module):
        """Squared ReLU, the modded-nanogpt MLP activation."""

        def forward(self, x):
            return x.relu().square()

    class Block(nn.Module):
        def __init__(self, causal: bool = True):
            super().__init__()
            self.causal = causal
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
            act = ReLU2() if modern else nn.GELU()
            self.ff = nn.Sequential(nn.Linear(d, 4 * d), act, nn.Linear(4 * d, d))

        def forward(self, x, rope=None):
            b, t, _ = x.shape
            q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
            if modern:
                q = F.rms_norm(q, (q.shape[-1],))
                k = F.rms_norm(k, (k.shape[-1],))
                q, k = apply_rope(q, *rope), apply_rope(k, *rope)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
            x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
            return x + self.ff(self.ln2(x))

        def cached(self, x, rope, past: list):
            """As forward, after the keys and values in past (pairs of
            [1 or b, heads, n, dh]); with past, x is one position per row.
            Also returns this call's keys and values."""
            b, t, _ = x.shape
            q, k, v = self.qkv(self.ln1(x)).view(b, t, 3, heads, d // heads).permute(2, 0, 3, 1, 4)
            if modern:
                q = F.rms_norm(q, (q.shape[-1],))
                k = F.rms_norm(k, (k.shape[-1],))
                q, k = apply_rope(q, *rope), apply_rope(k, *rope)
            keys = torch.cat([pk.expand(b, -1, -1, -1) for pk, _ in past] + [k], 2)
            values = torch.cat([pv.expand(b, -1, -1, -1) for _, pv in past] + [v], 2)
            mask = None
            if past and t > 1:  # every cached position, then causal among the new ones
                n_past = keys.shape[2] - t
                mask = torch.ones(t, n_past + t, dtype=torch.bool, device=x.device)
                mask[:, n_past:] = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
            y = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask, is_causal=not past)
            x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
            return x + self.ff(self.ln2(x)), (k, v)

    class ReadLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.arm = arm
            self.chars = nn.Embedding(n_chars, d)
            self.pos = None if modern else nn.Embedding(ctx, d)
            n_syl_inputs = {"A": 0, "B": 1, "C": 1 + LOOKAHEAD, "D": 0}[arm]
            self.syls = nn.ModuleList(nn.Embedding(n_syls, d) for _ in range(n_syl_inputs))
            self.blocks = nn.ModuleList(Block() for _ in range(layers))
            if arm == "D":
                self.syl_emb = nn.Embedding(n_syls, d)
                self.syl_pos = nn.Embedding(ctx + 64, d)
                self.encoder = nn.ModuleList(Block(causal=False) for _ in range(enc_layers))
            self.ln = nn.LayerNorm(d)
            for m in self.modules():
                if isinstance(m, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(m.weight, std=0.02)
                if isinstance(m, nn.Linear):
                    nn.init.zeros_(m.bias)

        def forward(self, chars, syls=None, last: bool = False):
            """chars [b, t]; syls [b, t, k]: syllable of the next character
            and the k - 1 after it at each position. Arm D: syls [b, s], s >= t,
            the syllable of the next character at each position and those typed
            after the last one."""
            t = chars.shape[1]
            x = self.chars(chars)
            rope = None
            if modern:
                rope = rope_tables(t, d // heads, chars.device)
            else:
                x = x + self.pos(torch.arange(t, device=chars.device))
            if self.arm == "D":
                h = self.syl_emb(syls) + self.syl_pos(torch.arange(syls.shape[1], device=syls.device))
                assert not modern, "arm D keeps the position table"
                for block in self.encoder:
                    h = block(h)
                x = x + h[:, :t]
            for i, emb in enumerate(self.syls):
                x = x + emb(syls[..., i])
            for block in self.blocks:
                x = block(x, rope)
            if last:  # decoding needs the next character only
                x = x[:, -1:]
            return self.ln(x) @ self.chars.weight.T

        def extend(self, chars, syls, start: int, past: list | None = None, every: bool = False):
            """Logits after the last of chars [b, t] at positions start.., given
            past: per block, a list of (keys, values) for positions 0..start-1
            (batch 1 or b). Returns the logits [b, n_chars] ([b, t, n_chars]
            with every) and per block the keys and values of these positions.
            Arm C only."""
            t = chars.shape[1]
            x = self.chars(chars)
            rope = None
            if modern:
                cos, sin = rope_tables(start + t, d // heads, chars.device)
                rope = (cos[start:], sin[start:])
            else:
                x = x + self.pos(torch.arange(start, start + t, device=chars.device))
            for i, emb in enumerate(self.syls):
                x = x + emb(syls[..., i])
            new = []
            for i, block in enumerate(self.blocks):
                x, kv = block.cached(x, rope, past[i] if past else [])
                new.append(kv)
            return (self.ln(x if every else x[:, -1]) @ self.chars.weight.T), new

    return ReadLM()


def syllable_inputs(syls: np.ndarray, rng: np.random.Generator | None) -> np.ndarray:
    """[b, t + 1 + LOOKAHEAD] syllables per character -> [b, t, 1 + LOOKAHEAD]
    inputs for predicting characters 1..t. In training some lookahead is
    hidden, as at the end of what has been typed."""
    t = syls.shape[1] - 1 - LOOKAHEAD
    out = np.stack([syls[:, 1 + k : 1 + k + t] for k in range(1 + LOOKAHEAD)], -1).astype(np.int64)
    if rng is not None:
        seen = rng.choice(LOOKAHEAD + 1, size=out.shape[:2], p=[0.1, 0.1, 0.8])
        for k in range(1, LOOKAHEAD + 1):
            out[..., k][seen < k] = SYL_NONE
    return out


def homophones(lexicon, vocab: CharVocab, syllable: str) -> list[str]:
    """The single characters a syllable can be, as the decoder offers them."""
    chars = [p for p, _ in lexicon.lookup_span((syllable,)) if len(p) == 1]
    return [c for c in chars if vocab.index.get(c, UNK) != UNK]


def cache_bonus(memory: str, before: str, c: str, cache: tuple[float, float]) -> float:
    if c not in memory:
        return 0.0
    longest = 1
    for k in range(1, len(before) + 1):
        if before[-k:] + c not in memory:
            break
        longest = k + 1
    return cache[0] + cache[1] * (longest - 1)


class ReadLM:
    """A trained model folder, ready to decode."""

    def __init__(self, model_dir: str | Path, lexicon, vocab: str | Path = VOCAB, device: str = "cuda"):
        import torch

        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text())
        arm = cfg["arm"]
        self.model = build_model(
            arm,
            cfg["n_chars"],
            cfg["n_syls"],
            cfg["d"],
            cfg["layers"],
            cfg["heads"],
            cfg["ctx"],
            cfg.get("enc_layers", 0),
            bool(cfg.get("modern")),
        )
        self.model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu", weights_only=True))
        self.model.to(device).eval()
        self.arm, self.device, self.ctx = arm, device, cfg["ctx"]
        # Trained over homophones only: its mass outside them means nothing.
        self.narrow = bool(cfg.get("homophone"))
        own_vocab = model_dir / "vocab.json"
        self.vocab = CharVocab.load(own_vocab if own_vocab.exists() else Path(vocab))
        self.lex = lexicon
        syl_path = model_dir / "syllables.json"
        if not syl_path.exists():
            syl_path = Path(cfg.get("data", "data/readlm")) / "syllables.json"
        self.syl = {s: i for i, s in enumerate(json.loads(syl_path.read_text()))}
        self._allowed: dict[str, tuple[list[str], np.ndarray, np.ndarray]] = {}
        self._words: dict[tuple[str, ...], dict[str, int]] = {}

    def word_bonus(
        self, syllables: list[str], j: int, text: str, word: tuple[float, float], free: int = 0
    ) -> float:
        """Bonus for the longest dictionary word ending at syllable j that
        starts at or after free (words already credited do not overlap)."""
        for k in range(min(j + 1 - free, self.lex.max_len), 1, -1):  # longest word first
            span = tuple(syllables[j - k + 1 : j + 1])
            words = self._words.get(span)
            if words is None:
                words = self._words[span] = dict(self.lex.lookup_span(span))
            freq = words.get(text[-k:])
            if freq is not None:
                return word[0] + word[1] * math.log1p(freq)
        return 0.0

    def learned_spans(self, syllables: list[str], user) -> dict[tuple[int, int], dict]:
        """Phrases learned from the user's picks (user: zhuyin_ime.userstore.
        UserStore) that match each span (start, length) of the input."""
        out = {}
        for i in range(len(syllables)):
            for k in range(1, min(self.lex.max_len, len(syllables) - i) + 1):
                found = user.matches(tuple(syllables[i : i + k]))
                if found:
                    out[(i, k)] = found
        return out

    @staticmethod
    def user_bonus(spans: dict, j: int, text: str, history: str) -> float:
        """A learned phrase's bonus, shared out over its characters so that its
        first character survives the beam before the phrase is complete: the
        largest share of a phrase over syllable j whose characters so far are
        the end of text (text: the hypothesis through syllable j)."""
        best = 0.0
        for (i, k), found in spans.items():
            if i <= j < i + k:
                done = text[i:]
                for phrase, learned in found.items():
                    if phrase.startswith(done):
                        best = max(best, learned.bonus(history + text[:i]) / k)
        return best

    def allowed(self, syllable: str):
        if syllable not in self._allowed:
            chars = homophones(self.lex, self.vocab, syllable)
            ids = np.array([self.vocab.index[c] for c in chars])
            reading = np.array([self.lex.reading_logp(c, (syllable,), 5.0) for c in chars])
            self._allowed[syllable] = (chars, ids, reading)
        return self._allowed[syllable]

    def _locked(self, syllable: str, c: str):
        """The allowed set of a position the user fixed to character c."""
        chars, ids, reading = self.allowed(syllable)
        if c in chars:
            i = chars.index(c)
            return [c], ids[i : i + 1], reading[i : i + 1]
        return [c], np.array([self.vocab.index.get(c, UNK)]), np.zeros(1)

    def decode(
        self,
        context: str,
        syllables: list[str],
        beam: int,
        reading: float,
        cache: tuple[float, float] = (0.0, 0.0),
        memory: str | None = None,
        word: tuple[float, float] = (0.0, 0.0),
        locks: tuple[tuple[int, int, str], ...] = (),
        user=None,
        history: str = "",
        ngram=None,
    ) -> list[tuple[str, float]]:
        """The beam after the last syllable, best first, as (text, score).
        cache (u, v): a character that occurs in memory (default: the
        context) gains u, plus v for every further character of a string of
        memory that it ends (at most four). word (a, b): a character that
        ends a dictionary word of two or more characters read as the typed
        syllables gains a + b * log(1 + freq) of the longest such word; a
        credited word's characters are not credited again. locks: (start,
        end, phrase) spans the user picked, kept as they are. user, history:
        phrases learned from picks and the text before the input.
        ngram (model, weight): adds weight times the char n-gram's log score
        of each character after the context and the hypothesis, and of the
        end of the clause after the last one (as CharNgram.score_batch)."""
        import torch

        memory = context if memory is None else memory
        ng_start = ngram[0].start_context(context) if ngram else ()
        fixed = {start + t: c for start, _, phrase in locks for t, c in enumerate(phrase)}
        spans = self.learned_spans(syllables, user) if user is not None else {}

        ctx_ids = [BOS] + self.vocab.encode_chars(context)
        ctx_syl = [SYL_LIT] + encode_syllables(self.syl, annotate(self.lex, context), context)
        typed = [self.syl.get(s, SYL_UNK) for s in syllables]
        sy = ctx_syl + typed + [SYL_NONE] * (LOOKAHEAD + 1)
        n_ctx = len(ctx_ids)
        # Keys and values of the context once, then one position per
        # hypothesis and syllable; else every step reads everything again.
        cached = self.arm == "C" and n_ctx + len(syllables) <= self.ctx
        if cached:
            state = self._start(ctx_ids, sy)
        hyps: list[tuple[str, float, list[int]]] = [("", 0.0, [])]
        free = [0]  # per hypothesis: first syllable not inside a credited word
        for j, s in enumerate(syllables):
            chars, ids, rterm = self._locked(s, fixed[j]) if j in fixed else self.allowed(s)
            if not len(ids):
                hyps = [(t + "?", x, h + [UNK]) for t, x, h in hyps]
                free = [j + 1] * len(hyps)
                if cached and j + 1 < len(syllables):
                    state = self._advance(state, list(range(len(hyps))), [UNK] * len(hyps), n_ctx + j, sy)
                continue
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                if cached:
                    logits = state[0].float()
                else:
                    seqs = [ctx_ids + h for _, _, h in hyps]
                    keep = min(len(seqs[0]), self.ctx)
                    x = torch.tensor([q[-keep:] for q in seqs], device=self.device)
                    sa = np.array([sy[len(seqs[0]) - keep : len(seqs[0]) + 1 + LOOKAHEAD]])
                    si = torch.from_numpy(syllable_inputs(sa, None)).to(self.device).expand(len(seqs), -1, -1)
                    if self.arm == "D":
                        sd = np.array([sy[len(seqs[0]) - keep + 1 :]], dtype=np.int64)
                        si = torch.from_numpy(sd).to(self.device).expand(len(seqs), -1)
                    logits = self.model(x, si, last=True)[:, -1].float()
                if self.narrow:
                    lp = torch.log_softmax(logits[:, ids], -1).cpu().numpy()
                else:
                    lp = torch.log_softmax(logits, -1)[:, ids].cpu().numpy()
            total = lp + reading * rterm + np.array([x for _, x, _ in hyps])[:, None]
            learned = None
            if any(i <= j < i + k for i, k in spans):
                learned = np.array(
                    [[self.user_bonus(spans, j, t + c, history) for c in chars] for t, _, _ in hyps]
                )
                total = total + learned
            if ngram:
                ng = self._ngram_scores(ngram[0], ng_start, hyps, chars, j == len(syllables) - 1)
                if learned is not None:
                    # A learned phrase is often one the n-gram has rarely seen:
                    # its characters get the best n-gram score of the step (over
                    # every hypothesis, since the phrase's own start may be what
                    # the n-gram has not seen), so the n-gram cannot undo what
                    # the user taught.
                    ng = np.where(learned > 0, ng.max(), ng)
                total = total + ngram[1] * ng
            if any(cache) and memory:
                total = total + np.array(
                    [[cache_bonus(memory, (context + t)[-3:], c, cache) for c in chars] for t, _, _ in hyps]
                )
            bonus = None
            if any(word) and j:
                bonus = np.array(
                    [
                        [self.word_bonus(syllables, j, t + c, word, f) for c in chars]
                        for (t, _, _), f in zip(hyps, free, strict=True)
                    ]
                )
                total = total + bonus
            best = np.argsort(-total, axis=None)[:beam]
            picked = [divmod(int(b), len(ids)) for b in best]
            free = [j + 1 if bonus is not None and bonus[h, e] else free[h] for h, e in picked]
            hyps = [
                (hyps[h][0] + chars[e], float(total[h, e]), hyps[h][2] + [int(ids[e])]) for h, e in picked
            ]
            if cached and j + 1 < len(syllables):
                state = self._advance(
                    state, [h for h, _ in picked], [int(ids[e]) for _, e in picked], n_ctx + j, sy
                )
        return [(t, x) for t, x, _ in hyps]

    @staticmethod
    def _ngram_scores(model, start: tuple[int, ...], hyps, chars: list[str], last: bool) -> np.ndarray:
        """[hypotheses, chars] n-gram log scores of each char after each
        hypothesis, plus the end of the clause after it when last."""
        from zhuyin_rescore.ngram import EOS

        width = len(start)
        ctx = np.array([(list(start) + model.ids(t))[-width:] for t, _, _ in hyps], dtype=np.int64)
        w = np.array(model.ids("".join(chars)), dtype=np.int64)
        rows = np.repeat(ctx, len(w), axis=0)
        cols = np.tile(w, len(ctx))
        out = model.logp(rows, cols)
        if last:
            after = np.concatenate([rows[:, 1:], cols[:, None]], axis=1)
            out = out + model.logp(after, np.full(len(cols), EOS, dtype=np.int64))
        return out.reshape(len(ctx), len(w))

    def score(self, context: str, texts: list[str], syllables: list[str]) -> list[float]:
        """log P(text | context, typed syllables) of each text read as the
        syllables: the context runs once, the texts in one batch after it."""
        import torch

        if not texts:
            return []
        ctx_ids = [BOS] + self.vocab.encode_chars(context)
        ctx_syl = [SYL_LIT] + encode_syllables(self.syl, annotate(self.lex, context), context)
        sy = ctx_syl + [self.syl.get(s, SYL_UNK) for s in syllables] + [SYL_NONE] * (LOOKAHEAD + 1)
        n_ctx, n = len(ctx_ids), len(syllables)
        if self.arm != "C" or n_ctx + n > self.ctx:
            raise ValueError("score needs arm C and context plus input within the model's context")
        ids = torch.tensor([self.vocab.encode_chars(t) for t in texts], device=self.device)  # [k, n]
        first, ctx_kv, _ = self._start(ctx_ids, sy)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lp = torch.log_softmax(first.float(), -1)[0, ids[:, 0]]
            if n > 1:
                si = torch.tensor([sy[n_ctx + i + 1 : n_ctx + i + 2 + LOOKAHEAD] for i in range(n - 1)])
                si = si.to(self.device)[None].expand(len(texts), -1, -1)
                logits, _ = self.model.extend(ids[:, :-1], si, n_ctx, [[kv] for kv in ctx_kv], every=True)
                rest = torch.log_softmax(logits.float(), -1).gather(-1, ids[:, 1:, None])[..., 0]
                lp = lp + rest.sum(-1)
        return lp.cpu().tolist()

    def _start(self, ctx_ids: list[int], sy: list[int]):
        """(logits for the first character [1, n], context keys and values
        per block, no hypothesis keys yet)."""
        import torch

        n = len(ctx_ids)
        x = torch.tensor([ctx_ids], device=self.device)
        si = torch.from_numpy(syllable_inputs(np.array([sy[: n + 1 + LOOKAHEAD]]), None)).to(self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits, kv = self.model.extend(x, si, 0)
        return logits, kv, None

    def _advance(self, state, parents: list[int], tokens: list[int], pos: int, sy: list[int]):
        """Feed each kept hypothesis its newest character, at position pos,
        after the keys and values of its parent hypothesis."""
        import torch

        _, ctx_kv, hyp_kv = state
        idx = torch.tensor(parents, device=self.device)
        if hyp_kv is not None:
            hyp_kv = [(k.index_select(0, idx), v.index_select(0, idx)) for k, v in hyp_kv]
        x = torch.tensor(tokens, device=self.device)[:, None]
        si = torch.tensor(sy[pos + 1 : pos + 2 + LOOKAHEAD], device=self.device).view(1, 1, -1)
        si = si.expand(len(tokens), -1, -1)
        past = [
            [c] + ([h] if hyp_kv is not None else []) for c, h in zip(ctx_kv, hyp_kv or ctx_kv, strict=True)
        ]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            logits, new = self.model.extend(x, si, pos, past)
        if hyp_kv is not None:
            new = [
                (torch.cat([k, nk], 2), torch.cat([v, nv], 2))
                for (k, v), (nk, nv) in zip(hyp_kv, new, strict=True)
            ]
        return logits, ctx_kv, new


class _NoPrefix:
    """The server warms the lead's prefix cache after a commit; this model
    reads its context afresh, so there is nothing to warm."""

    def load(self, text: str) -> None:
        pass


class ReadLMLead:
    """The model led mode with this model alone: stands in for LMDecoder in
    zhuyin_ime.server.Reranker, which then shows the model's best text with
    no n-gram or fusion (alone = True)."""

    alone = True

    def __init__(
        self,
        model_dir: str | Path,
        lexicon,
        device: str = "cuda",
        beam: int = 8,
        reading: float = 0.5,
        word: tuple[float, float] = (3.0, 0.0),
        context_chars: int = 200,
        ngram=None,
        copy: tuple[float, float] = (0.0, 0.0),
    ):
        """Defaults: beam 8 and word bonus 3, chosen on data/dict-dev; reading
        weight 0.5, with which a model trained with --read-aug loses nothing
        on dict-dev; 200 characters of context. ngram: (CharNgram, weight)
        added inside the beam search (ReadLM.decode), or None. copy: the
        cache bonus of ReadLM.decode over the whole prompt (the text memory
        too, not only the last context_chars that the model reads)."""
        self.model = ReadLM(model_dir, lexicon, device=device)
        self.prefix = _NoPrefix()
        self.beam, self.reading, self.word, self.context_chars = beam, reading, word, context_chars
        self.ngram, self.copy = ngram, copy

    def decode(
        self,
        prompt: str,
        syllables: list[str],
        locks: tuple[tuple[int, int, str], ...] = (),
        k: int = 8,
        user=None,
        history: str = "",
    ) -> list[tuple[str, float]]:
        context = prompt[-self.context_chars :] if self.context_chars else ""
        out = self.model.decode(
            context,
            syllables,
            self.beam,
            self.reading,
            word=self.word,
            locks=locks,
            user=user,
            history=history,
            ngram=self.ngram,
            cache=self.copy,
            memory=prompt,
        )
        return out[:k]
