"""Build small dev sets with dictionary readings, without the g2pW model.

For hosts where the g2pW model is not available. The clauses come from the
same news shard and Common Voice list as the benchmark, but the readings
come from the libchewing dictionary: a clause is kept only if its longest
match segmentation consists of words with one reading and characters that
are nearly always read one way. The IME uses the same dictionary, so error
rates look better than in the benchmark: use these sets to compare settings,
not to report accuracy.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from zhuyin_rescore.data import write_jsonl
from zhuyin_rescore.lexicon import Lexicon, load_entries
from zhuyin_rescore.textproc import PURE_HAN, extract_examples
from zhuyin_rescore.zhuyin import derive_condition

MIN_SHARE = 0.85  # of the main reading of a character that stands alone


def read_clause(lexicon: Lexicon, text: str) -> list[str] | None:
    """Readings of an unambiguous clause, else None."""
    out: list[str] = []
    while len(out) < len(text):
        i = len(out)
        for length in range(min(lexicon.max_len, len(text) - i), 1, -1):
            readings = lexicon.full_readings.get(text[i : i + length])
            if readings:
                if len(readings) > 1:
                    return None
                out += next(iter(readings))
                break
        else:
            shares = lexicon.char_readings.get(text[i], {})
            best = max(shares, key=shares.get, default="")
            if not best or shares[best] < MIN_SHARE:
                return None
            out.append(best)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="data/dict-dev")
    ap.add_argument("--n", type=int, default=1000, help="clauses per source")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    lexicon = Lexicon(load_entries(), "mixed")
    rng = random.Random(args.seed)

    path = hf_hub_download(
        "liswei/news-collection-zhtw", "data/train-00002-of-00005.parquet", repo_type="dataset"
    )
    news = []
    for article in pd.read_parquet(path, columns=["text"])["text"].sample(4 * args.n, random_state=args.seed):
        found = list(extract_examples(article, 5, 20, 80))
        news += rng.sample(found, min(2, len(found)))
    path = hf_hub_download(
        "OpenFormosa/common_voice_25_zh-TW", "source/validated_sentences.tsv", repo_type="dataset"
    )
    with open(path, encoding="utf-8") as f:
        texts = [r["sentence"].strip() for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)]
    texts = sorted({t.rstrip("。！？!?.，,、") for t in texts})
    rng.shuffle(texts)
    cv = [(t, "") for t in texts if 5 <= len(t) <= 20 and PURE_HAN.match(t)]

    for name, examples in (("news", news), ("cv", cv)):
        rows, tried = [], 0
        for text, context in examples:
            if len(rows) == args.n:
                break
            tried += 1
            full = read_clause(lexicon, text)
            if full is not None:
                bare = derive_condition(full, "notone")
                rows.append({"text": text, "context": context, "zhuyin_full": full, "zhuyin_notone": bare})
        write_jsonl(Path(args.out_dir) / f"{name}.jsonl", rows)
        print(f"{name}: kept {len(rows)} of {tried} clauses")


if __name__ == "__main__":
    main()
