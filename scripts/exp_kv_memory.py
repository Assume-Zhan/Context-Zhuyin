"""Experiment: earlier text in the KV cache as the user's vocabulary.

Each case is a clause late in a news article that repeats a rare string of
three characters (mostly names) from the first part of the article, which
stands for what the same user typed before. Compared:
  none       the last 64 characters only, as in the IME
  memory     the first part of the article in the KV cache before them
  diluted    the same, buried between unrelated articles
  unrelated  only unrelated articles (does useless memory hurt?)
  picks      no memory, but the user store has learned what the user would
             have corrected by hand in the first part
  both       memory and picks
for the current system (decoder pool, reranker) and for the LM alone.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

from build_dict_dev import read_clause
from exp_model_only import ModelDecoder, QwenModel
from zhuyin_ime.pool import PoolBuilder
from zhuyin_ime.server import COUNTS_NGRAM, Reranker, build_engine, build_scorer
from zhuyin_ime.userstore import UserStore

HAN = re.compile("[\u4e00-\u9fff]+")


def make_cases(engine, args) -> list[dict]:
    path = hf_hub_download(
        "liswei/news-collection-zhtw", "data/train-00002-of-00005.parquet", repo_type="dataset"
    )
    texts = pd.read_parquet(path, columns=["text"])["text"]
    texts = [t for t in texts.sample(6000, random_state=7) if 700 <= len(t) <= 2500]
    rng, cases = random.Random(7), []
    for i, text in enumerate(texts):
        half = len(text) // 2
        memory, found = text[:half], []
        for m in HAN.finditer(text, half + 80):
            clause = m.group()
            if not 5 <= len(clause) <= 20:
                continue
            near = text[m.start() - 64 : m.start()]
            grams = [(k, clause[k : k + 3]) for k in range(len(clause) - 2)]
            rare = [
                k
                for k, g in grams
                if g in memory and g not in near and engine.ngram.score_text(g, end=False) < args.rare
            ]
            syllables = read_clause(engine.lexicon, clause) if rare else None
            if syllables:
                spans = sorted({k + d for k in rare for d in range(3)})
                found.append({"gold": clause, "syl": syllables, "context": near, "repeated": spans})
        if found:
            others = [texts[(i + d) % len(texts)][:700] for d in range(1, 4)]
            cases.append(rng.choice(found) | {"memory": memory, "others": others})
        if len(cases) == args.cases:
            break
    return cases


def simulated_picks(engine, memory: str) -> UserStore:
    """Type the memory with the decoder and correct every wrong word by hand."""
    store = UserStore()
    engine.user = store
    lex = engine.lexicon
    for m in HAN.finditer(memory):
        clause = m.group()
        syllables = read_clause(lex, clause) if 2 <= len(clause) <= 20 else None
        if not syllables:
            continue
        s = engine.new_session()
        left = memory[max(0, m.start() - 64) : m.start()]
        s.history, s.syllables = left, list(syllables)
        s._decode()
        if len(s.text) != len(clause) or s.text == clause:
            continue
        wrong = [a != b for a, b in zip(s.text, clause, strict=True)]
        i = 0
        while i < len(clause):
            if not wrong[i]:
                i += 1
                continue
            j = i
            while j < len(clause) and wrong[j]:
                j += 1
            # The user picks the dictionary word around the error if there is one.
            spans = [(a, b) for a in range(i + 1) for b in range(j, len(clause) + 1) if 2 <= b - a <= 6]
            words = [(a, b) for a, b in spans if clause[a:b] in lex.full_readings]
            a, b = min(words, key=lambda x: x[1] - x[0]) if words else (i, min(j, i + 6))
            store.learn([(clause[a:b], tuple(syllables[a:b]), left + clause[:a])])
            i = j
    return store


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", type=int, default=100)
    ap.add_argument("--rare", type=float, default=-30.0, help="n-gram log-prob of the repeated string")
    ap.add_argument("--shard", type=int, nargs=2, default=[0, 1], metavar=("I", "N"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    engine = build_engine(COUNTS_NGRAM, "outputs/dict", 32, None, always_toned=True)
    cases = make_cases(engine, args)[args.shard[0] :: args.shard[1]]
    scorer = build_scorer("outputs/lm/qwen2.5-0.5b-zhtw", "cuda", "float16", 1)
    Reranker._run = lambda self: None
    pool = PoolBuilder(os.environ.get("CHEWING14_LIB"), os.environ.get("CHEWING14_PATH"), k=30)
    rerank = Reranker(scorer, engine, pool)
    model = QwenModel(scorer)
    timing: dict[str, list[float]] = {}

    def cache_for(text: str):
        ids = [scorer.start_id] + scorer.encode(text)
        with torch.inference_mode():
            out = scorer.decoder(input_ids=torch.tensor([ids], device=scorer.device), use_cache=True)
            last = out.last_hidden_state[:, -1:]
            last.sum().item()  # wait for the GPU
        return out.past_key_values, last, len(ids)

    with open(args.out, "w", encoding="utf-8") as f:
        for c in cases:
            near, memory, others = c["context"], c["memory"], c["others"]
            prefixes = {
                "none": near,
                "memory": memory + "\n" + near,
                "diluted": "\n".join([others[0], memory, *others[1:], near]),
                "unrelated": "\n".join([*others, near]),
            }
            empty, learned = UserStore(), simulated_picks(engine, memory)
            res = {"gold": c["gold"], "repeated": c["repeated"], "picks": len(learned.counts), "tokens": {}}
            runs = [(n, n, empty) for n in prefixes] + [
                ("picks", "none", learned),
                ("both", "memory", learned),
            ]
            for name, prefix, store in runs:
                t0 = time.perf_counter()
                cache = cache_for(prefixes[prefix])
                t1 = time.perf_counter()
                scorer.context_cache = lambda _context, cache=cache: cache
                engine.user = store
                s = engine.new_session()
                s.history, s.syllables = near, list(c["syl"])
                s._decode()
                kbest = [d.text for d in s.segments[s.segment_keys[0]].kbest]
                t2 = time.perf_counter()
                best = rerank.choose(near, kbest, s.syllables, (), True)[1] or kbest[0]
                t3 = time.perf_counter()
                lm = ModelDecoder(model, engine.lexicon, 8, 1.0, words=True, user=store)
                lm.history = near
                out = lm.decode(cache, s.syllables)
                res[f"system/{name}"], res[f"lm/{name}"] = best, out[0][0] if out else ""
                res["tokens"][name] = cache[2]
                for key, ms in (("prefill", t1 - t0), ("rerank", t3 - t2)):
                    timing.setdefault(f"{key} {name}", []).append(ms * 1000)
                timing.setdefault(f"lm key {name}", []).extend(lm.step_ms)
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
    for key, ms in timing.items():
        print(f"{key:22} p50 {np.percentile(ms, 50):6.1f}  p95 {np.percentile(ms, 95):6.1f} ms")


if __name__ == "__main__":
    main()
