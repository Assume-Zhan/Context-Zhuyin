"""Tune the live typing terms of the decoder on dev: readings, tone 1, clause start.

Decodes dev clauses with the IME lexicon ("mixed") under a grid of weights
and reports the CER of the 1-best for four ways of typing:
  toned     with tone marks (Space for tone 1), context as in the text
  toneless  the same without tone marks
  glued     with tone marks, the previous clause as context but without the
            punctuation between them (text committed clause by clause)
  split     with tone marks, the first part of the clause already committed
            and only the rest typed and scored
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

from zhuyin_rescore.beam import BeamDecoder, Weights
from zhuyin_rescore.data import read_jsonl
from zhuyin_rescore.lexicon import Lexicon, load_entries
from zhuyin_rescore.ngram import CharNgram
from zhuyin_rescore.textproc import HAN_CHAR, han_clauses
from zhuyin_rescore.zhuyin import has_tone

_LEX: Lexicon | None = None
_NGRAM: CharNgram | None = None


def _init(ngram: str) -> None:
    global _LEX, _NGRAM
    _LEX = Lexicon(load_entries(), "mixed")
    _NGRAM = CharNgram.load(ngram)


def make_cases(rows: list[dict]) -> dict[str, list[tuple[str, str, list[str]]]]:
    """(history, answer, typed syllables) per way of typing."""
    cases: dict[str, list] = {"toned": [], "toneless": [], "glued": [], "split": []}
    for r in rows:
        text, full, bare = r["text"], r["zhuyin_full"], r["zhuyin_notone"]
        cases["toned"].append((r["context"], text, full))
        cases["toneless"].append((r["context"], text, bare))
        previous = list(han_clauses(r["context"], 2, 80))
        if previous and not HAN_CHAR.match(r["context"][-1]):
            cases["glued"].append((previous[-1], text, full))
        cut = 1 + sum(map(ord, text)) % (len(text) - 1)  # fixed, spread over the clause
        cases["split"].append((text[:cut], text[cut:], full[cut:]))
    return cases


def _work(job: tuple[int, str, Weights, list]) -> tuple[int, str, int, int]:
    index, name, weights, cases = job
    decoder = BeamDecoder(_LEX, _NGRAM, weights=weights)
    wrong = total = 0
    for history, text, syllables in cases:
        toned = sum(map(has_tone, syllables)) * 3 >= len(syllables)
        out = decoder.decode(syllables, history=history, k=1, toned=toned, incremental=False)
        best = out[0].text if out else ""
        wrong += sum(a != b for a, b in zip(best, text, strict=False)) if best else len(text)
        total += len(text)
    return index, name, wrong, total


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", nargs="+", default=["data/dict-dev/news.jsonl", "data/dict-dev/cv.jsonl"])
    ap.add_argument("--limit", type=int, default=300, help="clauses per file")
    ap.add_argument("--skip", type=int, default=0, help="first clauses left out, for a heldout check")
    ap.add_argument("--ngram", default="outputs/ngram/zhtw-o4")
    ap.add_argument("--reading", nargs="+", type=float, default=[0.0, 1.0])
    ap.add_argument("--tone1", nargs="+", type=float, default=[0.0, 3.0])
    ap.add_argument("--fresh", nargs="+", type=float, default=[-1.0, 2.0], help="negative: off")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rows = [r for path in args.data for r in list(read_jsonl(path))[args.skip : args.skip + args.limit]]
    cases = make_cases(rows)
    grid = [
        Weights(prior=0.3, edge=-1.0, reading=r, tone1=t, fresh=None if f < 0 else f)
        for r in args.reading
        for t in (args.tone1 if r else args.tone1[:1])
        for f in args.fresh
    ]
    jobs = [
        (i, name, w, items[k : k + 50])
        for i, w in enumerate(grid)
        for name, items in cases.items()
        for k in range(0, len(items), 50)
    ]
    sums: dict[tuple[int, str], list[int]] = {}
    with mp.Pool(args.workers, initializer=_init, initargs=(args.ngram,)) as pool:
        for i, name, wrong, total in pool.imap_unordered(_work, jobs):
            acc = sums.setdefault((i, name), [0, 0])
            acc[0] += wrong
            acc[1] += total
    report = []
    print("reading tone1 fresh | " + " ".join(f"{n:>8}" for n in cases))
    for i, w in enumerate(grid):
        cer = {n: 100 * sums[(i, n)][0] / sums[(i, n)][1] for n in cases}
        print(f"{w.reading:7} {w.tone1:5} {w.fresh!s:>5} | " + " ".join(f"{c:7.2f}%" for c in cer.values()))
        report.append({"reading": w.reading, "tone1": w.tone1, "fresh": w.fresh, "cer": cer})
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"clauses": len(rows), "grid": report}, indent=2) + "\n")


if __name__ == "__main__":
    main()
