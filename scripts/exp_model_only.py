"""Experiment: conversion by a language model alone, without the n-gram decoder.

A beam search over the typed syllables in which the LM is the only language
score. The dictionary just says which characters a syllable can be, plus
log P(typed reading | text) with weight --reading. Tokens of several
characters are used when every character fits its syllable; characters the
tokenizer splits into bytes are followed through their byte tokens.
Compared with the current decoder and with the decoder plus reranker.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np

from zhuyin_ime.pool import PoolBuilder
from zhuyin_ime.server import COUNTS_NGRAM, Reranker, build_engine, build_scorer
from zhuyin_rescore.beam import Weights, side_score
from zhuyin_rescore.textproc import PURE_HAN


class QwenModel:
    """Next token log-probs after a cached context, for a batch of token lists."""

    def __init__(self, scorer):
        self.s = scorer
        tok = scorer.tokenizer
        self.single: dict[str, list[int]] = {}
        self.multi: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for i in range(tok.vocab_size):
            text = tok.decode([i])
            if 1 < len(text) <= 6 and PURE_HAN.match(text):
                self.multi[text[0]].append((text, i))

    def char_tokens(self, c: str) -> list[int]:
        if c not in self.single:
            self.single[c] = self.s.encode(c)
        return self.single[c]

    def logprobs(self, cache, seqs: list[list[int]]) -> np.ndarray:
        import torch
        from transformers import DynamicCache

        s = self.s
        past, last, p = cache
        with torch.inference_mode():
            if not seqs[0]:
                hidden = last[:, -1]
            else:
                n, width = len(seqs), max(map(len, seqs))
                ids = torch.full((n, width), s.pad_id, dtype=torch.long)
                mask = torch.zeros((n, p + width), dtype=torch.long)
                mask[:, :p] = 1
                for i, q in enumerate(seqs):
                    ids[i, : len(q)] = torch.tensor(q)
                    mask[i, p : p + len(q)] = 1
                batch = DynamicCache()
                for k, layer in enumerate(past.layers):
                    batch.update(layer.keys.expand(n, -1, -1, -1), layer.values.expand(n, -1, -1, -1), k)
                out = s.decoder(
                    input_ids=ids.to(s.device),
                    attention_mask=mask.to(s.device),
                    position_ids=torch.arange(p, p + width, device=s.device).expand(n, -1),
                    past_key_values=batch,
                    use_cache=True,
                ).last_hidden_state
                end = torch.tensor([len(q) - 1 for q in seqs], device=s.device)
                hidden = out[torch.arange(n, device=s.device), end]
            return torch.log_softmax(s.lm_head(hidden).float(), -1).cpu().numpy()


class CharModel:
    """The same interface for the character LM (one token per character)."""

    multi: dict = {}

    def __init__(self, scorer):
        self.s = scorer

    def char_tokens(self, c: str) -> list[int]:
        return [self.s.vocab.index[c]] if c in self.s.vocab.index else []

    def logprobs(self, cache, seqs: list[list[int]]) -> np.ndarray:
        import torch

        past, last, p = cache
        with torch.inference_mode():
            hidden = last[:, -1]
            if seqs[0]:
                ids = torch.tensor(seqs, device=self.s.device)
                h, _ = self.s.model.hidden(ids, pos_offset=p, past=past, mask=self.s._mask(p, ids.shape[1]))
                hidden = h[:, -1]
            return torch.log_softmax(hidden @ self.s.model.emb.weight.T, -1).cpu().numpy()


class ModelDecoder:
    def __init__(self, model, lexicon, beam: int = 16, reading: float = 1.0, words=False, user=None):
        """words: also the word frequency and per word weights of the IME decoder."""
        self.model, self.lexicon, self.beam = model, lexicon, beam
        self.weights = Weights(
            prior=0.3 if words else 0.0, edge=-1.0 if words else 0.0, reading=reading, tone1=5.0
        )
        self.user, self.history = user, ""
        self.step_ms: list[float] = []

    def _edges(self, syllables: list[str], j: int, allowed: list[set[str]]):
        for c in allowed[j]:
            ids = self.model.char_tokens(c)
            if ids:
                yield c, ids
            for text, i in self.model.multi.get(c, ()):
                k = len(text)
                if j + k > len(syllables) or any(x not in allowed[j + t] for t, x in enumerate(text)):
                    continue
                if self.lexicon.reading_matches(text, tuple(syllables[j : j + k])) is not False:
                    yield text, [i]

    def decode(self, cache, syllables: list[str], k: int = 10) -> list[tuple[str, float]]:
        lex, n = self.lexicon, len(syllables)
        allowed = [{p for p, _ in lex.lookup_span((s,))} for s in syllables]
        # done[j]: text -> (LM score, tokens); part[j]: byte tokens still to follow.
        done: list[dict] = [{} for _ in range(n + 1)]
        part: list[list] = [[] for _ in range(n + 1)]
        done[0][""] = (0.0, [])
        side: dict[str, float] = {}

        def reading(text: str) -> float:
            if text not in side:
                side[text] = side_score(
                    lex, self.weights, text, syllables[: len(text)], True, self.user, self.history
                )
            return side[text]

        def keep(at: int, text: str, score: float, tokens: list[int]) -> None:
            if text not in done[at] or score > done[at][text][0]:
                done[at][text] = (score, tokens)

        for j in range(n + 1):
            t0 = time.perf_counter()
            while part[j]:
                # A partial score only falls, so hopeless ones can go.
                part[j].sort(key=lambda x: -x[1])
                batch, part[j] = part[j][: self.beam], []
                lp = self.model.logprobs(cache, [b[2] for b in batch])
                for row, (text, score, tokens, rest) in zip(lp, batch, strict=True):
                    score += float(row[rest[0]])
                    if rest[1:]:
                        part[j].append((text, score, tokens + rest[:1], rest[1:]))
                    else:
                        keep(j, text, score, tokens + rest)
            rough = sorted(done[j].items(), key=lambda x: -x[1][0])[: self.beam * 6]
            hyps = sorted(rough, key=lambda x: -(x[1][0] + reading(x[0])))
            if j == n:
                self.step_ms.append((time.perf_counter() - t0) * 1000)
                return [(text, score + reading(text)) for text, (score, _) in hyps[:k]]
            hyps = hyps[: self.beam]
            if not hyps:
                continue
            edges = list(self._edges(syllables, j, allowed))
            lp = self.model.logprobs(cache, [tokens for _, (_, tokens) in hyps])
            first = np.array([ids[0] for _, ids in edges])
            bias = np.array([lex.reading_logp(t[0], (syllables[j],), 5.0) for t, _ in edges])
            for row, (text, (score, tokens)) in zip(lp, hyps, strict=True):
                gain = row[first]
                for e in np.argsort(-(gain + self.weights.reading * bias))[: self.beam * 4]:
                    piece, ids = edges[e]
                    at, new = j + len(piece), text + piece
                    if len(ids) == 1:
                        keep(at, new, score + float(gain[e]), tokens + ids)
                    else:
                        part[at].append((new, score + float(gain[e]), tokens + ids[:1], ids[1:]))
            self.step_ms.append((time.perf_counter() - t0) * 1000)
        return []


def errors(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b, strict=True)) if len(a) == len(b) else len(b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int, default=700)
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--model", choices=["qwen", "charlm"], default="qwen")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--beam", type=int, default=16)
    ap.add_argument("--reading", type=float, nargs="+", default=[0.0, 1.0])
    ap.add_argument("--words", action="store_true", help="add dictionary word frequencies")
    ap.add_argument("--out", required=True, help="JSON lines, one per clause")
    args = ap.parse_args()

    engine = build_engine(COUNTS_NGRAM, "outputs/dict", 32, None, always_toned=True)
    if args.model == "qwen":
        scorer = build_scorer("outputs/lm/qwen2.5-0.5b-zhtw", args.device, "float16", 1)
        model = QwenModel(scorer)
        Reranker._run = lambda self: None  # no worker thread: choose() is called here
        pool = PoolBuilder(os.environ.get("CHEWING14_LIB"), os.environ.get("CHEWING14_PATH"), k=30)
        rerank = Reranker(scorer, engine, pool)
    else:
        from zhuyin_rescore.charlm import CharLMScorer

        scorer = CharLMScorer("outputs/charlm/small", device=args.device)
        model, rerank = CharModel(scorer), None
    decoders = {r: ModelDecoder(model, engine.lexicon, args.beam, r, args.words) for r in args.reading}
    rows = [json.loads(x) for x in open(args.data, encoding="utf-8")][args.start : args.start + args.limit]
    with open(args.out, "w", encoding="utf-8") as f:
        for r in rows:
            s = engine.new_session()
            s.history, s.syllables = r["context"], list(r["zhuyin_full"])
            s._decode()
            kbest = [d.text for d in s.segments[s.segment_keys[0]].kbest]
            res = {"gold": r["text"], "decoder": kbest[0]}
            if rerank is not None:
                chosen = rerank.choose(r["context"], kbest, s.syllables, (), True)[1]
                res["decoder+rerank"] = chosen or kbest[0]
            cache = scorer.context_cache(r["context"])
            for w, d in decoders.items():
                out = d.decode(cache, s.syllables)
                res[f"{args.model}, reading {w:g}"] = out[0][0] if out else ""
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
    for w, d in decoders.items():
        q = np.percentile(d.step_ms, (50, 95))
        print(f"{args.model} {args.device} reading {w:g}: per syllable p50 {q[0]:.1f} p95 {q[1]:.1f} ms")


if __name__ == "__main__":
    main()
