"""Does a small model convert better when it sees the zhuyin itself?

Three character models with the same size, data, steps and seed:
- A: characters only (as outputs/charlm/small); the syllable enters at
  decode time through the homophone restriction and the reading term;
- B: plus the syllable of the character to predict;
- C: plus the next two syllables, which a left to right model otherwise
  never sees (what the 4-gram beam gets from searching the whole input);
- D: every typed syllable, through a small bidirectional encoder whose output
  at each position joins the character input (fewer character layers, so the
  size stays close to C).

Readings of the training text come from the libchewing dictionary (longest
match, most frequent reading), so polyphones are labelled, if not always
correctly. Evaluation decodes data/dict-dev with one per character beam for
every arm; the reading weight is chosen on the first 200 rows of each set and
the rest is reported.

  prep:  news shard 1 -> data/readlm/{train,val}.npz
  train:  one arm -> outputs/readlm/<name>/model.pt
  eval:   all arms -> outputs/reports/readlm/eval.json
  memory: names and words from earlier text (the cases of exp_kv_memory.py)
  cache:  the same with a bonus for characters that continue a string of the
          earlier text, tuned on other cases, and its cost on ordinary clauses
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import time
import zlib
from pathlib import Path

import numpy as np

from zhuyin_rescore.charvocab import BOS, SEP, UNK, CharVocab

DATA = Path("data/readlm")
OUT = Path("outputs/readlm")
VOCAB = Path("outputs/charlm/small/vocab.json")
SYL_PAD, SYL_NONE, SYL_LIT, SYL_UNK = 0, 1, 2, 3
LOOKAHEAD = 2

# ------------------------------------------------------------------ readings
_LEX = None
_EVAL: set[str] = set()


def _lexicon():
    global _LEX
    if _LEX is None:
        from zhuyin_rescore.lexicon import Lexicon, load_entries

        _LEX = Lexicon(load_entries(), "mixed")
    return _LEX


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


def _init_worker(eval_clauses: set[str]) -> None:
    global _EVAL
    _EVAL = eval_clauses
    _lexicon()


def _encode_doc(text: str):
    from zhuyin_rescore.textproc import clean_paragraphs, iter_clauses

    paras = clean_paragraphs(text or "")
    if sum(len(p) for p in paras) < 100:
        return None
    for p in paras:
        if any(c in _EVAL for _, c in iter_clauses(p)):
            return None  # an evaluation clause: drop the whole document
    lex, vocab, index = _lexicon(), _ENC["vocab"], _ENC["syl"]
    chars, syls = [BOS], [SYL_LIT]
    for p in paras:
        chars += vocab.encode_chars(p) + [SEP]
        syls += encode_syllables(index, annotate(lex, p), p) + [SYL_LIT]
    chars, syls = np.array(chars, np.uint16), np.array(syls, np.uint16)
    # Spaces, digits and Latin letters are outside the vocabulary: one UNK per run.
    keep = np.ones(len(chars), dtype=bool)
    keep[1:] = ~((chars[1:] == UNK) & (chars[:-1] == UNK))
    return chars[keep], syls[keep]


_ENC: dict = {}


def eval_clauses() -> set[str]:
    out = set()
    for name in ("news", "cv"):
        for line in open(Path("data/dict-dev") / f"{name}.jsonl", encoding="utf-8"):
            out.add(json.loads(line)["text"])
    return out


def prep(args) -> None:
    import pandas as pd
    from huggingface_hub import hf_hub_download

    lex = _lexicon()
    syls = syllable_vocab(lex)
    _ENC.update(vocab=CharVocab.load(VOCAB), syl={s: i for i, s in enumerate(syls)})
    if args.sources == ["news1"]:
        path = hf_hub_download(
            "liswei/news-collection-zhtw", "data/train-00001-of-00005.parquet", repo_type="dataset"
        )
        texts = pd.read_parquet(path, columns=["text"])["text"].tolist()
    else:  # the training shards of build_corpus.py (news without shard 2, ptt, ...)
        from build_corpus import ITERS

        texts = [text for source in args.sources for _, _, _, text in ITERS[source]()]
    random.Random(0).shuffle(texts)
    del texts[args.max_docs :]
    import gc

    gc.collect()
    gc.freeze()  # workers are forked: keep the collector from copying the texts
    data = Path(args.out)
    data.mkdir(parents=True, exist_ok=True)
    (data / "syllables.json").write_text(json.dumps(syls, ensure_ascii=False))
    docs, total, dropped = [], 0, 0
    t0 = time.time()
    with mp.Pool(args.workers, initializer=_init_worker, initargs=(eval_clauses(),)) as pool:
        for out in pool.imap(_encode_doc, texts, chunksize=64):
            if out is None:
                dropped += 1
                continue
            docs.append(out)
            total += len(out[0])
            if total >= args.max_chars:
                pool.terminate()
                break
    n_val = max(1, len(docs) // 100)
    for name, part in (("val", docs[:n_val]), ("train", docs[n_val:])):
        np.savez(
            data / f"{name}.npz",
            chars=np.concatenate([d[0] for d in part]),
            syls=np.concatenate([d[1] for d in part]),
        )
    syl_all = np.concatenate([d[1] for d in docs])
    stats = {
        "docs": len(docs),
        "dropped_or_short": dropped,
        "chars": int(total),
        "unk_char_share": float(np.mean(np.concatenate([d[0] for d in docs]) == UNK)),
        "unk_syllable_share": float(np.mean(syl_all == SYL_UNK)),
        "seconds": round(time.time() - t0),
    }
    (data / "stats.json").write_text(json.dumps(stats | {"sources": args.sources}, indent=1))
    print(json.dumps(stats), flush=True)


def _init_strict(eval_clauses: set[str]) -> None:
    global _EVAL_LONG
    _init_worker(eval_clauses)
    # Short clauses are common phrases that any corpus holds; long ones identify a source.
    _EVAL_LONG = [c for c in eval_clauses if len(c) >= 10]


def _encode_strict(text: str):
    """As _encode_doc, but also drop a document that contains an evaluation
    clause anywhere, not only as a whole clause (Common Voice sentences may
    come from Wikipedia)."""
    if any(c in text for c in _EVAL_LONG):
        return "leak"
    return _encode_doc(text)


def iter_new_source(source: str, keep: float):
    """Stream cleaned train documents of wiki or web, file by file and row
    group by row group, without the heldout documents of build_corpus.py.
    keep: the hashed share of documents to keep, spread over the source."""
    import pyarrow.parquet as pq

    from build_corpus import SOURCES, _clean_doc, bucket, is_taiwan_host
    from fetch_corpora import download

    _, files = SOURCES[source]
    paths = [download(source, f) for f in files]
    cut = int(keep * 10_000)
    if source == "wiki":
        ids = np.sort(np.concatenate([pq.read_table(f, columns=["id"])["id"].to_numpy() for f in paths]))
        held_min = int(ids[int(len(ids) * 0.98)])  # newest 2 percent: build_corpus heldout pool
        for f in paths:
            pf = pq.ParquetFile(f)
            for g in range(pf.num_row_groups):
                t = pf.read_row_group(g, columns=["id", "text"])
                for pid, text in zip(t["id"].to_pylist(), t["text"].to_pylist(), strict=True):
                    doc_id = f"wiki-{int(pid)}"
                    if int(pid) >= held_min or bucket(doc_id, 10_000) >= cut:
                        continue
                    lines = [ln for ln in (text or "").splitlines()[1:] if not ln.lstrip().startswith("#")]
                    doc = _clean_doc((doc_id, "wiki", None, "\n".join(lines)))
                    if doc:
                        yield doc["text"]
        return
    seen_urls: set[str] = set()
    seen_lines: set[int] = set()
    for f in paths:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["url", "text"])
            for url, text in zip(t["url"].to_pylist(), t["text"].to_pylist(), strict=True):
                if not url or url in seen_urls or not is_taiwan_host(url):
                    continue
                seen_urls.add(url)
                doc_id = f"web-{zlib.crc32(url.encode()):08x}-{len(seen_urls)}"
                if bucket(doc_id, 50) == 0 or bucket(doc_id, 10_000) >= cut:
                    continue  # heldout, or not sampled
                doc = _clean_doc((doc_id, "web", 2025, text or ""))
                if not doc:
                    continue
                kept = []
                for line in doc["text"].splitlines():  # site boilerplate: keep the first copy
                    h = hash(line)
                    if h not in seen_lines:
                        seen_lines.add(h)
                        kept.append(line)
                body = "\n".join(kept)
                if len(body) >= 100:
                    yield body


def mix(args) -> None:
    """Add capped wiki and web text to an existing prepared folder."""
    import shutil

    lex = _lexicon()
    syls = syllable_vocab(lex)
    base = Path(args.base)
    assert json.loads((base / "syllables.json").read_text()) == syls, "syllable vocabulary changed"
    _ENC.update(vocab=CharVocab.load(VOCAB), syl={s: i for i, s in enumerate(syls)})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    caps = {k: float(v) for k, v in (a.split("=") for a in args.add)}
    keeps = {k: float(v) for k, v in (a.split("=") for a in args.keep)}
    room = int(sum(caps.values())) + 1_000_000
    new_c, new_s = np.empty(room, np.uint16), np.empty(room, np.uint16)
    n, stats, t0 = 0, {}, time.time()
    for source, cap in caps.items():
        got = {"docs": 0, "chars": 0, "short": 0, "eval_leak": 0}
        with mp.Pool(args.workers, initializer=_init_strict, initargs=(eval_clauses(),)) as pool:
            for res in pool.imap(_encode_strict, iter_new_source(source, keeps[source]), chunksize=64):
                if isinstance(res, str):
                    got["eval_leak"] += 1
                    continue
                if res is None:
                    got["short"] += 1
                    continue
                c, sy = res
                k = min(len(c), room - n)
                new_c[n : n + k], new_s[n : n + k] = c[:k], sy[:k]
                n += k
                got["docs"] += 1
                got["chars"] += k
                if got["chars"] >= cap:
                    pool.terminate()
                    break
        got["reached_cap"] = got["chars"] >= cap
        got["seconds"] = round(time.time() - t0)
        stats[source] = got
        print(source, json.dumps(got), flush=True)
    data = np.load(base / "train.npz")
    np.savez(
        out / "train.npz",
        chars=np.concatenate([data["chars"], new_c[:n]]),
        syls=np.concatenate([data["syls"], new_s[:n]]),
    )
    base_chars = len(data["chars"])
    del data
    for name in ("val.npz", "syllables.json"):
        shutil.copy(base / name, out / name)  # same validation set as the base
    stats = {"base": str(base), "base_train_chars": base_chars, "added": stats, "keep": keeps}
    stats["unk_char_share_added"] = float(np.mean(new_c[:n] == UNK))
    stats["unk_syllable_share_added"] = float(np.mean(new_s[:n] == SYL_UNK))
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats), flush=True)


def iter_heldout(source: str):
    """Documents that no training folder holds: news shard 2 (the phase 0
    shard), the newest wiki articles and the hashed heldout web pages."""
    import pyarrow.parquet as pq

    from build_corpus import _clean_doc, bucket, is_taiwan_host
    from fetch_corpora import SOURCES, download

    if source == "news":
        pf = pq.ParquetFile(download("news", "data/train-00002-of-00005.parquet"))
        i = 0
        for g in range(pf.num_row_groups):
            for text in pf.read_row_group(g, columns=["text"])["text"].to_pylist():
                doc = _clean_doc((f"news-00002-{i:06d}", "news", None, text or ""))
                i += 1
                if doc:
                    yield doc["id"], doc["text"]
        return
    _, files = SOURCES[source]
    paths = [download(source, f) for f in files]
    if source == "wiki":
        ids = np.sort(np.concatenate([pq.read_table(f, columns=["id"])["id"].to_numpy() for f in paths]))
        held_min = int(ids[int(len(ids) * 0.98)])
        for f in reversed(paths):
            pf = pq.ParquetFile(f)
            for g in range(pf.num_row_groups):
                t = pf.read_row_group(g, columns=["id", "text"])
                for pid, text in zip(t["id"].to_pylist(), t["text"].to_pylist(), strict=True):
                    if int(pid) < held_min:
                        continue
                    lines = [ln for ln in (text or "").splitlines()[1:] if not ln.lstrip().startswith("#")]
                    doc = _clean_doc((f"wiki-{int(pid)}", "wiki", None, "\n".join(lines)))
                    if doc and len(doc["text"]) >= 300:
                        yield doc["id"], doc["text"]
        return
    seen_urls: set[str] = set()
    for f in paths:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g, columns=["url", "text"])
            for url, text in zip(t["url"].to_pylist(), t["text"].to_pylist(), strict=True):
                if not url or url in seen_urls or not is_taiwan_host(url):
                    continue
                seen_urls.add(url)
                doc_id = f"web-{zlib.crc32(url.encode()):08x}-{len(seen_urls)}"
                if bucket(doc_id, 50) != 0:
                    continue
                doc = _clean_doc((doc_id, "web", 2025, text or ""))
                if doc:
                    yield doc["id"], doc["text"]


def ctxset(args) -> None:
    """Clauses with up to --context-chars of the preceding document text and
    g2pW readings, from documents no model trained on."""
    import resource

    from zhuyin_rescore.textproc import extract_examples, g2pw_readings
    from zhuyin_rescore.zhuyin import normalize

    rng = random.Random(0)
    lex = _lexicon()
    used = eval_clauses()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {}

    def collect(source: str) -> tuple[list[dict], int]:
        picked, docs = [], 0
        docs_iter = iter_heldout(source)
        for doc_id, text in docs_iter:
            if rng.random() > args.doc_share:
                continue
            exs = [
                (c, ctx)
                for c, ctx in extract_examples(text, 5, 20, args.context_chars)
                if c not in used and len(ctx) >= args.min_context
            ]
            for c, ctx in rng.sample(exs, min(len(exs), 2)):
                used.add(c)
                picked.append({"id": f"{doc_id}-{len(picked)}", "context": ctx, "text": c})
            docs += 1
            if len(picked) >= args.n * 1.15:
                break
        docs_iter.close()  # drop the source tables before the g2pW model loads
        return picked, docs

    for source in args.sources:
        if (out_dir / f"{source}.jsonl").exists():
            continue
        picked, docs = collect(source)
        readings = g2pw_readings([r["text"] for r in picked], args.g2pw_dir, workers=args.workers)
        rows, dropped, differ, chars = [], 0, 0, 0
        for r, reading in zip(picked, readings, strict=True):
            try:
                full = [normalize(x) for x in reading]
            except (ValueError, TypeError, AttributeError):
                dropped += 1
                continue
            if len(full) != len(r["text"]):
                dropped += 1
                continue
            mine = annotate(lex, r["context"] + r["text"])[len(r["context"]) :]
            differ += sum(a != b for a, b in zip(mine, full, strict=True))
            chars += len(full)
            rows.append(r | {"zhuyin_full": full, "dict_full": mine})
            if len(rows) >= args.n:
                break
        with open(out_dir / f"{source}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        meta[source] = {
            "rows": len(rows),
            "docs_seen": docs,
            "dropped_g2pw": dropped,
            "avg_context": round(float(np.mean([len(r["context"]) for r in rows])), 1),
            "dict_vs_g2pw_differ": round(differ / max(chars, 1), 4),
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
        }
        print(source, json.dumps(meta[source]), flush=True)
    old = json.loads((out_dir / "meta.json").read_text()) if (out_dir / "meta.json").exists() else {}
    (out_dir / "meta.json").write_text(json.dumps(old | meta, indent=1))


# --------------------------------------------------------------------- model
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

        def forward(self, chars, syls=None):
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
            return self.ln(x) @ self.chars.weight.T

    return ReadLM()


def newton_schulz(g, steps: int = 5):
    """Approximately orthogonalize a 2D update (Muon's quintic iteration)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    tall = x.size(0) > x.size(1)
    if tall:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        m = x @ x.T
        x = a * x + (b * m + c * m @ m) @ x
    return (x.T if tall else x).type_as(g)


def make_muon(params, lr: float, momentum: float = 0.95):
    """Muon (Keller Jordan): Nesterov momentum, then an orthogonalized step,
    for the hidden 2D weights only."""
    import torch

    class Muon(torch.optim.Optimizer):
        def __init__(self):
            super().__init__(params, {"lr": lr, "momentum": momentum})

        @torch.no_grad()
        def step(self):
            for g in self.param_groups:
                for p in g["params"]:
                    if p.grad is None:
                        continue
                    buf = self.state[p].setdefault("buf", torch.zeros_like(p.grad))
                    buf.lerp_(p.grad, 1 - g["momentum"])
                    u = newton_schulz(p.grad.lerp(buf, g["momentum"]))
                    p.add_(u, alpha=-g["lr"] * max(1.0, p.size(0) / p.size(1)) ** 0.5)

    return Muon()


def reading_alternatives(data_dir: Path, n_chars: int, alpha: float, k: int = 8):
    """Per character id: up to k syllable ids it can be read as, and sampling
    weights share ** alpha (alpha < 1 lifts rare readings such as Taiwan
    standard ones). -1 pads; characters with one reading get no weight."""
    vocab, lex = CharVocab.load(VOCAB), _lexicon()
    index = {s: i for i, s in enumerate(json.loads((data_dir / "syllables.json").read_text()))}
    ids = np.full((n_chars, k), -1, np.int32)
    weights = np.zeros((n_chars, k), np.float32)
    for c, shares in lex.char_readings.items():
        i = vocab.index.get(c, UNK)
        if i == UNK or len(shares) < 2:
            continue
        top = sorted(shares.items(), key=lambda x: -x[1])[:k]
        for j, (reading, share) in enumerate(top):
            if reading in index:
                ids[i, j] = index[reading]
                weights[i, j] = (share + 1e-4) ** alpha
    return ids, weights


def augment_readings(cb: np.ndarray, sb: np.ndarray, alts, p: float, r) -> np.ndarray:
    """With probability p, give a polyphonic character another of its
    readings, as people type Taiwan standard or neutral-tone readings that
    the dictionary-derived training readings never show."""
    ids, weights = alts[0][cb], alts[1][cb].copy()  # [b, t, k]
    weights[ids == sb[..., None].astype(np.int32)] = 0  # never the current reading
    total = weights.sum(-1)
    pick = (r.random(sb.shape) < p) & (total > 0) & (sb > SYL_UNK)
    if not pick.any():
        return sb
    cum = (weights[pick] / total[pick, None]).cumsum(-1)
    j = np.minimum((cum < r.random(len(cum))[:, None]).sum(-1), ids.shape[-1] - 1)
    out = sb.copy()
    out[pick] = ids[pick, j]
    return out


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


def train(args) -> None:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data_dir = Path(args.data)
    data = np.load(data_dir / "train.npz")
    chars, syls = data["chars"], data["syls"]
    val = np.load(data_dir / "val.npz")
    n_syls = len(json.loads((data_dir / "syllables.json").read_text()))
    n_chars = len(CharVocab.load(VOCAB))
    if args.init:
        # Continue an earlier model: its shape wins over the flags.
        init = json.loads((OUT / args.init / "config.json").read_text())
        for k in ("arm", "d", "layers", "heads", "ctx", "enc_layers"):
            setattr(args, k, init[k])
        args.modern = bool(init.get("modern"))
    model = build_model(
        args.arm, n_chars, n_syls, args.d, args.layers, args.heads, args.ctx, args.enc_layers, args.modern
    ).cuda()
    if args.init:
        model.load_state_dict(torch.load(OUT / args.init / "model.pt", map_location="cuda"))
    region = int(min(args.region or len(chars), len(chars)))
    kd = None
    if args.kd > 0:
        # Target at a labelled position: softmax(frozen start model + alpha * teacher)
        # over the teacher's top homophones, mixed with the true character.
        labs = [np.load(f) for f in args.labels]
        pos = np.concatenate([lab["pos"] for lab in labs])
        lab_ids = np.concatenate([lab["ids"] for lab in labs])
        lab_lp = np.concatenate([lab["lp"] for lab in labs])
        assert (chars[pos] == np.concatenate([lab["gold"] for lab in labs])).all(), "labels from other data"
        del labs
        kd_row = np.full(len(chars), -1, np.int32)  # position -> label row
        kd_row[pos] = np.arange(len(pos), dtype=np.int32)
        frozen = build_model(
            args.arm, n_chars, n_syls, args.d, args.layers, args.heads, args.ctx, args.enc_layers, args.modern
        ).cuda()
        frozen.load_state_dict(model.state_dict())
        frozen.eval().requires_grad_(False)
        kd = (kd_row, lab_ids, lab_lp, frozen)
        print(f"labelled positions: {len(pos)}, up to {int(pos.max())}", flush=True)
    hmask = None
    if args.homophone:
        # Loss over the homophones of the typed syllable only, as the decoder
        # chooses (PinyinGPT's pinyin-constrained training).
        vocab, lex = CharVocab.load(VOCAB), _lexicon()
        names = json.loads((data_dir / "syllables.json").read_text())
        hmask = torch.zeros(n_syls, n_chars, dtype=torch.bool)
        for i, name in enumerate(names[SYL_UNK + 1 :], SYL_UNK + 1):
            ids = [vocab.index[c] for c in homophones(lex, vocab, name)]
            hmask[i, ids] = True
        hmask = hmask.cuda()
    alts = reading_alternatives(data_dir, n_chars, args.read_alpha) if args.read_aug > 0 else None
    params = sum(p.numel() for p in model.parameters())
    opts = []
    if args.muon:
        # Muon for the hidden matrices; embeddings, the tied head, norms and biases stay on AdamW.
        hidden = [p for n, p in model.named_parameters() if p.ndim == 2 and ".blocks." in f".{n}"]
        ids = {id(p) for p in hidden}
        rest = [p for p in model.parameters() if id(p) not in ids]
        opts.append(make_muon(hidden, args.muon))
    else:
        rest = list(model.parameters())
    opts.append(torch.optim.AdamW(rest, lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95)))
    for o in opts:
        for g in o.param_groups:
            g["base_lr"] = g["lr"]
    span = args.ctx + 1 + LOOKAHEAD

    def batch(c, s, size, r, limit=None, focus=0):
        starts = r.integers(0, (limit or len(c)) - span, size)
        if focus:  # a share of the windows from the labelled part, the same in every arm
            near = r.integers(0, focus - span, size)
            starts = np.where(np.arange(size) < round(size * args.focus_share), near, starts)
        batch.starts, batch.sb = starts, None
        cb = np.stack([c[i : i + span] for i in starts]).astype(np.int64)
        sb = np.stack([s[i : i + span] for i in starts])
        if alts is not None and r is rng:  # training batches only
            sb = augment_readings(cb, sb, alts, args.read_aug, r)
        x = torch.from_numpy(cb[:, : args.ctx]).cuda()
        y = torch.from_numpy(cb[:, 1 : args.ctx + 1]).cuda()
        si = torch.from_numpy(syllable_inputs(sb, r if r is rng else None)).cuda()
        batch.sb = sb
        if args.arm == "D":
            # Typing ends somewhere in the window: no syllables (and no loss) after it.
            sd = sb[:, 1 : args.ctx + 1].astype(np.int64)
            ends = r.integers(args.ctx // 4, args.ctx + 1, size)
            gone = np.arange(args.ctx)[None] >= ends[:, None]
            sd[gone] = SYL_NONE
            if not args.loss_all:
                y = y.masked_fill(torch.from_numpy(gone).cuda(), -100)
            si = torch.from_numpy(sd).cuda()
        return x, y, si

    def evaluate():
        model.eval()
        r, losses = np.random.default_rng(123), []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for _ in range(80):  # 16 windows at a time: 64 with a 1024 context need 3.5 GB of logits
                x, y, si = batch(val["chars"], val["syls"], 16, r)
                losses.append(F.cross_entropy(model(x, si).float().flatten(0, 1), y.flatten()).item())
        model.train()
        return float(np.mean(losses))

    out = OUT / (args.name or args.arm)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "w")

    def save(where: Path) -> None:
        where.mkdir(parents=True, exist_ok=True)
        config = {
            k: getattr(args, k)
            for k in (
                "arm",
                "d",
                "layers",
                "enc_layers",
                "heads",
                "ctx",
                "steps",
                "batch",
                "lr",
                "seed",
                "data",
                "init",
                "region",
                "focus",
                "focus_share",
                "warmup",
                "kd",
                "alpha",
                "labels",
                "homophone",
                "modern",
                "muon",
                "read_aug",
                "read_alpha",
            )
        }
        config |= {
            "params": params,
            "n_chars": n_chars,
            "n_syls": n_syls,
            "minutes": round((time.time() - t0) / 60, 1),
        }
        (where / "config.json").write_text(json.dumps(config, indent=1))
        torch.save(model.state_dict(), where / "model.pt")

    t0 = time.time()
    for step in range(1, args.steps + 1):
        scale = min(1.0, step / args.warmup)
        scale *= 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))
        for o in opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * scale
        x, y, si = batch(chars, syls, args.batch, rng, region, int(args.focus))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x, si).float()
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view_as(y)
        if hmask is not None:
            m = hmask[si[..., 0]]  # homophones of the syllable typed for each target
            ok = m.gather(-1, y.unsqueeze(-1)).squeeze(-1)
            narrow = F.cross_entropy(
                logits.masked_fill(~m, -1e4).flatten(0, 1), y.flatten(), reduction="none"
            ).view_as(y)
            ce = torch.where(ok, narrow, ce)  # the full vocabulary elsewhere (punctuation, unknown)
        if kd is None:
            loss = ce.mean()
        else:
            kd_row, lab_ids, lab_lp, frozen = kd
            rows = kd_row[batch.starts[:, None] + 1 + np.arange(args.ctx)[None]]
            full = torch.from_numpy(syllable_inputs(batch.sb, None)).cuda()
            has = torch.from_numpy(rows >= 0).cuda() & (si == full).all(-1)
            ids = torch.from_numpy(lab_ids[np.maximum(rows, 0)].astype(np.int64)).cuda()
            q = torch.from_numpy(lab_lp[np.maximum(rows, 0)].astype(np.float32)).cuda()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                f = frozen(x, full).float().gather(-1, ids)
            pad = ~torch.isfinite(q)
            target = torch.softmax((f + args.alpha * q).masked_fill(pad, -1e9), -1)
            mine = torch.log_softmax(logits.gather(-1, ids).masked_fill(pad, -1e9), -1)
            soft = -(target * mine).sum(-1)
            mix = torch.where(has, (1 - args.kd) * ce + args.kd * soft, ce)
            loss = mix.mean()
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts:
            o.step()
        if step % args.eval_every == 0 or step == args.steps:
            row = {"step": step, "train": round(loss.item(), 4), "val": round(evaluate(), 4)}
            row["tok_per_s"] = round(step * args.batch * args.ctx / (time.time() - t0))
            log.write(json.dumps(row) + "\n")
            log.flush()
            print(args.arm, row, flush=True)
        if args.save_every and step % args.save_every == 0 and step < args.steps:
            save(out / f"ck{step}")

    save(out)


# ---------------------------------------------------------------------- eval
def homophones(lexicon, vocab: CharVocab, syllable: str) -> list[str]:
    """The single characters a syllable can be, as the decoder offers them."""
    chars = [p for p, _ in lexicon.lookup_span((syllable,)) if len(p) == 1]
    return [c for c in chars if vocab.index.get(c, UNK) != UNK]


class Converter:
    def __init__(self, name: str, device: str = "cuda"):
        import torch

        cfg = json.loads((OUT / name / "config.json").read_text())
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
        self.model.load_state_dict(torch.load(OUT / name / "model.pt", map_location="cpu"))
        self.model.to(device).eval()
        self.arm, self.device, self.ctx = arm, device, cfg["ctx"]
        # Trained over homophones only: its mass outside them means nothing.
        self.narrow = bool(cfg.get("homophone"))
        self.vocab = CharVocab.load(VOCAB)
        self.lex = _lexicon()
        data = Path(cfg.get("data", DATA))
        self.syl = {s: i for i, s in enumerate(json.loads((data / "syllables.json").read_text()))}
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

    def allowed(self, syllable: str):
        if syllable not in self._allowed:
            chars = homophones(self.lex, self.vocab, syllable)
            ids = np.array([self.vocab.index[c] for c in chars])
            reading = np.array([self.lex.reading_logp(c, (syllable,), 5.0) for c in chars])
            self._allowed[syllable] = (chars, ids, reading)
        return self._allowed[syllable]

    def decode(
        self,
        context: str,
        syllables: list[str],
        beam: int,
        reading: float,
        cache: tuple[float, float] = (0.0, 0.0),
        memory: str | None = None,
        word: tuple[float, float] = (0.0, 0.0),
    ) -> str:
        """cache (u, v): a character that occurs in memory (default: the
        context) gains u, plus v for every further character of a string of
        memory that it ends (at most four). word (a, b): a character that
        ends a dictionary word of two or more characters read as the typed
        syllables gains a + b * log(1 + freq) of the longest such word; a
        credited word's characters are not credited again."""
        import torch

        memory = context if memory is None else memory

        ctx_ids = [BOS] + self.vocab.encode_chars(context)
        ctx_syl = [SYL_LIT] + encode_syllables(self.syl, annotate(self.lex, context), context)
        typed = [self.syl.get(s, SYL_UNK) for s in syllables]
        hyps: list[tuple[str, float, list[int]]] = [("", 0.0, [])]
        free = [0]  # per hypothesis: first syllable not inside a credited word
        for j, s in enumerate(syllables):
            chars, ids, rterm = self.allowed(s)
            if not len(ids):
                hyps = [(t + "?", x, h + [UNK]) for t, x, h in hyps]
                free = [j + 1] * len(hyps)
                continue
            seqs = [ctx_ids + h for _, _, h in hyps]
            sy = ctx_syl + typed[:j] + typed[j:] + [SYL_NONE] * (LOOKAHEAD + 1)
            keep = min(len(seqs[0]), self.ctx)
            x = torch.tensor([q[-keep:] for q in seqs], device=self.device)
            sa = np.array([sy[len(seqs[0]) - keep : len(seqs[0]) + 1 + LOOKAHEAD]])
            si = torch.from_numpy(syllable_inputs(sa, None)).to(self.device).expand(len(seqs), -1, -1)
            if self.arm == "D":
                sd = np.array([sy[len(seqs[0]) - keep + 1 :]], dtype=np.int64)
                si = torch.from_numpy(sd).to(self.device).expand(len(seqs), -1)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                logits = self.model(x, si)[:, -1].float()
                if self.narrow:
                    lp = torch.log_softmax(logits[:, ids], -1).cpu().numpy()
                else:
                    lp = torch.log_softmax(logits, -1)[:, ids].cpu().numpy()
            total = lp + reading * rterm + np.array([x for _, x, _ in hyps])[:, None]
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
        return hyps[0][0]


def cache_bonus(memory: str, before: str, c: str, cache: tuple[float, float]) -> float:
    if c not in memory:
        return 0.0
    longest = 1
    for k in range(1, len(before) + 1):
        if before[-k:] + c not in memory:
            break
        longest = k + 1
    return cache[0] + cache[1] * (longest - 1)


def errors(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b, strict=True)) if len(a) == len(b) else len(b)


def evaluate_arms(args) -> None:
    rows = {
        name: [json.loads(line) for line in open(Path(args.set_dir) / f"{name}.jsonl", encoding="utf-8")]
        for name in args.sets
    }
    tune = {n: r[: args.tune] for n, r in rows.items()}
    test = {n: r[args.tune :] for n, r in rows.items()}
    result: dict = {"tune_rows": args.tune, "test_rows": {n: len(r) for n, r in test.items()}, "arms": {}}
    per_clause: dict = {}
    convs: dict[str, Converter] = {}
    for arm in args.arms:
        # "name+a,b": the same model decoded with dictionary word bonus (a, b).
        name, _, bonus = arm.partition("+")
        word = tuple(float(x) for x in bonus.split(",")) if bonus else (0.0, 0.0)
        conv = convs.setdefault(name, Converter(name))

        def run(sets, beam, w, conv=conv, word=word):
            out = {}
            for name, rs in sets.items():
                out[name] = [
                    errors(
                        conv.decode(
                            r["context"][-args.context :] if args.context else "",
                            r["zhuyin_full"],
                            beam,
                            w,
                            word=word,
                        ),
                        r["text"],
                    )
                    for r in rs
                ]
            return out

        tried = {}
        for w in args.weights:
            e = run(tune, args.beam, w)
            tried[w] = sum(map(sum, e.values())) / sum(len(r["text"]) for rs in tune.values() for r in rs)
        w = min(tried, key=tried.get)
        res = {"reading_weight": w, "tune_cer": {str(k): round(100 * v, 2) for k, v in tried.items()}}
        t0 = time.perf_counter()
        for beam in (args.beam, 1):
            e = run(test, beam, w)
            per_clause[(arm, beam)] = e
            res[f"beam{beam}"] = {
                n: round(100 * sum(e[n]) / sum(len(r["text"]) for r in test[n]), 2) for n in test
            } | {"sentences_right": round(100 * np.mean([x == 0 for n in test for x in e[n]]), 1)}
        res["seconds"] = round(time.perf_counter() - t0)
        result["arms"][arm] = res
        print(arm, json.dumps(res), flush=True)
    lengths = np.array([len(r["text"]) for n in test for r in test[n]])
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(lengths), (2000, len(lengths)))
    pairs = [(x, y) for i, x in enumerate(args.arms) for y in args.arms[i + 1 :]]
    for base, arm in pairs:
        for beam in (args.beam, 1):
            a = np.array([x for n in test for x in per_clause[(base, beam)][n]])
            b = np.array([x for n in test for x in per_clause[(arm, beam)][n]])
            diff = (b[idx].sum(1) - a[idx].sum(1)) / lengths[idx].sum(1) * 100
            result[f"{arm}-{base} beam{beam}"] = {
                "cer_change": round(100 * (b.sum() - a.sum()) / lengths.sum(), 2),
                "ci95": [
                    round(float(np.percentile(diff, 2.5)), 2),
                    round(float(np.percentile(diff, 97.5)), 2),
                ],
                "better": int((b < a).sum()),
                "worse": int((b > a).sum()),
            }
    out = Path("outputs/reports/readlm")
    out.mkdir(parents=True, exist_ok=True)
    (out / args.out).write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in result.items() if k != "arms"}, indent=1), flush=True)


def memory_cases(args) -> None:
    """Clauses that repeat a rare string from the first half of their article,
    converted with nothing before them but their own sentence (none), after
    the first half (memory), or after three unrelated articles (unrelated)."""
    from exp_kv_memory import COUNTS_NGRAM, build_engine, make_cases

    engine = build_engine(COUNTS_NGRAM, "outputs/dict", 32, None, always_toned=True)
    cases = make_cases(engine, argparse.Namespace(rare=-30.0, cases=args.cases))
    weights = json.loads(Path("outputs/reports/readlm/eval.json").read_text())["arms"]
    result = {"cases": len(cases), "chars": sum(len(c["gold"]) for c in cases)}
    result["repeated"] = sum(len(c["repeated"]) for c in cases)
    for name in args.arms:
        conv = Converter(name)
        w = weights.get(name, weights.get(conv.arm, {})).get("reading_weight", 1.0)
        res = {"ctx": conv.ctx, "reading_weight": w}
        for cond in ("none", "memory", "unrelated"):
            for beam in (args.beam, 1):
                wrong = rep = right = 0
                for c in cases:
                    prior = {
                        "none": "",
                        "memory": c["memory"] + "\n",
                        "unrelated": "\n".join(c["others"]) + "\n",
                    }
                    out = conv.decode(prior[cond] + c["context"], c["syl"], beam, w)
                    e = [x != y for x, y in zip(out, c["gold"], strict=True)]
                    wrong, rep, right = (
                        wrong + sum(e),
                        rep + sum(e[k] for k in c["repeated"]),
                        right + (not any(e)),
                    )
                res[f"{cond} beam{beam}"] = {
                    "cer": round(100 * wrong / result["chars"], 2),
                    "repeated_cer": round(100 * rep / result["repeated"], 2),
                    "sentences_right": right,
                }
        result[name] = res
        print(name, json.dumps(res), flush=True)
    out = Path("outputs/reports/readlm/memory.json")
    out.write_text(json.dumps(result, indent=1))


def cache_eval(args) -> None:
    from exp_kv_memory import COUNTS_NGRAM, build_engine, make_cases

    engine = build_engine(COUNTS_NGRAM, "outputs/dict", 32, None, always_toned=True)
    cases = make_cases(engine, argparse.Namespace(rare=-30.0, cases=2 * args.cases))
    test, tune = cases[: args.cases], cases[args.cases :]
    conv = Converter(args.arm)
    w = json.loads(Path("outputs/reports/readlm/eval.json").read_text())["arms"].get(conv.arm, {})
    w = w.get("reading_weight", 0.0)

    def run(cs, cond, beam, cache):
        wrong = rep = right = 0
        for c in cs:
            prior = {"none": "", "memory": c["memory"] + "\n", "unrelated": "\n".join(c["others"]) + "\n"}[
                cond
            ]
            out = conv.decode(prior + c["context"], c["syl"], beam, w, cache)
            e = [x != y for x, y in zip(out, c["gold"], strict=True)]
            wrong, rep, right = wrong + sum(e), rep + sum(e[k] for k in c["repeated"]), right + (not any(e))
        n, r = sum(len(c["gold"]) for c in cs), sum(len(c["repeated"]) for c in cs)
        return {
            "cer": round(100 * wrong / n, 2),
            "repeated_cer": round(100 * rep / r, 2),
            "sentences_right": right,
        }

    grid = [(u, v) for u in (0.0, 0.5, 1.0, 2.0) for v in (0.0, 1.0, 2.0, 3.0, 4.0)]
    # Tune on other cases, half memory and half unrelated text, so the bonus
    # must not hurt when the earlier text has nothing to do with the clause.
    scores = {
        g: run(tune, "memory", args.beam, g)["cer"] + run(tune, "unrelated", args.beam, g)["cer"]
        for g in grid
    }
    best = min(scores, key=scores.get)
    result = {"arm": args.arm, "cases": len(test), "tune_cases": len(tune), "best": best}
    result["tune"] = {f"{u},{v}": s for (u, v), s in scores.items()}
    for cache in ((0.0, 0.0), best):
        for cond in ("none", "memory", "unrelated"):
            for beam in (args.beam, 1):
                result[f"{cache} {cond} beam{beam}"] = run(test, cond, beam, cache)
                print(cache, cond, beam, result[f"{cache} {cond} beam{beam}"], flush=True)
    # Ordinary clauses after unrelated earlier text.
    rows = [json.loads(line) for name in ("news", "cv") for line in open(f"data/dict-dev/{name}.jsonl")]
    rows = [r for i, r in enumerate(rows) if i % 1000 >= 200][:: args.dev_step]
    others = [o for c in cases for o in c["others"]]
    for cache in ((0.0, 0.0), best):
        wrong = n = 0
        for i, r in enumerate(rows):
            prior = "\n".join(others[3 * i % len(others) : 3 * i % len(others) + 3]) + "\n"
            out = conv.decode(prior + r["context"][-64:], r["zhuyin_full"], args.beam, w, cache)
            wrong, n = wrong + errors(out, r["text"]), n + len(r["text"])
        result[f"{cache} ordinary clauses"] = round(100 * wrong / n, 2)
        print(cache, "ordinary", result[f"{cache} ordinary clauses"], len(rows), flush=True)
    Path(f"outputs/reports/readlm/cache_{args.arm}.json").write_text(json.dumps(result, indent=1))


# ------------------------------------------------------------------- teacher
TEACHER = Path("outputs/lm/qwen2.5-0.5b-zhtw")


class Teacher:
    """Qwen's distribution over the homophones of each typed syllable, from
    one forward pass over the true text: a character gets the probability of
    every token that starts with it and whose further characters can be read
    as the syllables typed after it. Only positions where a token starts have
    a distribution; the rest (inside a token, or split into bytes) get None."""

    def __init__(self, lexicon, path: Path = TEACHER, device: str = "cuda"):
        from zhuyin_rescore.scorer import LMScorer
        from zhuyin_rescore.textproc import PURE_HAN

        self.s = LMScorer(str(path), device, "bfloat16", max_context_tokens=-1)
        self.lex = lexicon
        self.checked = self.missed = 0
        self.by_first: dict[str, list[tuple[int, str]]] = {}
        tok = self.s.tokenizer
        for i in range(len(tok)):
            piece = tok.decode([i])
            if piece and PURE_HAN.match(piece):
                self.by_first.setdefault(piece[0], []).append((i, piece[1:]))

    def readable(self, rest: str, after: list[str]) -> bool:
        return len(rest) <= len(after) and all(
            a in self.lex.char_readings.get(c, {}) for c, a in zip(rest, after, strict=False)
        )

    def distributions(self, context: str, text: str, syllables: list[str], allowed):
        """allowed(syllable) -> (chars, ids, reading); returns per character
        None or (ids, log probabilities over the allowed characters)."""
        import torch

        s = self.s
        prefix = s.prefix_ids(context)
        enc = s.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        row, first = {}, {}
        for k, (a, _) in enumerate(offsets):
            row.setdefault(a, len(prefix) + k - 1)
            first.setdefault(a, ids[k])
        with torch.inference_mode():
            x = torch.tensor([prefix + ids], device=s.device)
            hidden = s.decoder(input_ids=x).last_hidden_state[0]
            logp = torch.log_softmax(s.lm_head(hidden).float(), -1)
        out: list = []
        for i, syl in enumerate(syllables):
            if i not in row or i >= len(text):
                out.append(None)
                continue
            chars, cids, _ = allowed(syl)
            groups = [
                [t for t, rest in self.by_first.get(c, ()) if self.readable(rest, syllables[i + 1 :])]
                for c in chars
            ]
            flat = [t for g in groups for t in g]
            if text[i] in chars:  # the true token must be among those counted for the true character
                self.checked += 1
                self.missed += first[i] not in groups[chars.index(text[i])]
            if not flat:
                out.append(None)
                continue
            lp = logp[row[i], torch.tensor(flat, device=s.device)].cpu().numpy()
            vals, j = np.full(len(chars), -np.inf), 0
            for n, g in enumerate(groups):
                if g:
                    vals[n] = np.logaddexp.reduce(lp[j : j + len(g)])
                    j += len(g)
            vals -= np.logaddexp.reduce(vals[np.isfinite(vals)])
            out.append((cids, vals))
        return out


def label(args) -> None:
    """Teacher distributions for the training text, aligned with train.npz:
    for every typed character where a Qwen token starts, the teacher's top-k
    homophones (character ids, log probabilities renormalized over the
    homophones that have a token). The true character must be among them."""
    import torch

    data_dir = Path(args.data)
    chars = np.load(data_dir / "train.npz")["chars"]
    names = json.loads((data_dir / "syllables.json").read_text())
    conv = Converter(args.arm)
    teacher = Teacher(conv.lex)
    s, tok = teacher.s, teacher.s.tokenizer
    longest = max(len(r) for g in teacher.by_first.values() for _, r in g)
    text_of = np.array([t if len(t) == 1 else " " for t in conv.vocab.tokens])
    text_of[SEP] = text_of[BOS] = "\n"
    syls = np.load(data_dir / "train.npz")["syls"]
    cache: dict = {}

    def groups(i: int, sy: list):
        key = tuple(sy[i : i + 1 + longest])
        if len(cache) > 100_000:  # keys rarely repeat: keep memory bounded
            cache.clear()
        if key not in cache:
            chars_, cids, _ = conv.allowed(sy[i])
            g = [
                [t for t, rest in teacher.by_first.get(c, ()) if teacher.readable(rest, sy[i + 1 :])]
                for c in chars_
            ]
            cache[key] = (cids, g, [t for x in g for t in x], np.array([len(x) for x in g]))
        return cache[key]

    total, width, skip, k = int(args.chars), args.chunk, args.skip, args.topk
    cap = int(total * 0.8) + 1024
    out_pos, out_gold = np.zeros(cap, np.uint32), np.zeros(cap, np.uint16)
    out_ids, out_lp = np.zeros((cap, k), np.uint16), np.full((cap, k), -np.inf, np.float16)
    n_out = 0
    first = int(args.start)
    t0, done, starts = time.time(), 0, list(range(first, first + total, width - skip))
    for b in range(0, len(starts), args.batch):
        chunk = []
        for p in starts[b : b + args.batch]:
            ids_ = chars[p : p + width]
            sy = [names[x] if x > SYL_UNK else None for x in syls[p : p + width]]
            text = "".join(text_of[ids_])
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            chunk.append((p, ids_, sy, enc["input_ids"], enc["offset_mapping"]))
        width_t = 1 + max(len(c[3]) for c in chunk)
        x = torch.full((len(chunk), width_t), s.pad_id, dtype=torch.long)
        for j, c in enumerate(chunk):
            x[j, : 1 + len(c[3])] = torch.tensor([s.start_id] + c[3])
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = s.decoder(input_ids=x.to(s.device)).last_hidden_state
        for j, (p, ids_, sy, _tids, offsets) in enumerate(chunk):
            rows, flat, spans = [], [], []
            for kk, (a, _) in enumerate(offsets):
                if a < skip or (kk and offsets[kk - 1][0] == a) or sy[a] is None:
                    continue
                cids, g, f, lens = groups(a, sy)
                gold = int(ids_[a])
                hit = np.flatnonzero(cids == gold)
                if not f or not len(hit) or not lens[hit[0]]:
                    continue
                rows.append(kk)  # hidden row kk (after the start token) predicts token kk
                spans.append((a, cids, lens, int(hit[0]), len(flat), len(f)))
                flat += f
            if not rows:
                continue
            with torch.inference_mode():
                h = hidden[j, torch.tensor(rows, device=s.device)]
                logits = s.lm_head(h).float()
                lse = torch.logsumexp(logits, -1)
                where = torch.tensor([r for r, sp in enumerate(spans) for _ in range(sp[5])], device=s.device)
                lp = (logits[where, torch.tensor(flat, device=s.device)] - lse[where]).cpu().numpy()
            for a, cids, lens, gi, off, n in spans:
                vals = np.full(len(cids), -np.inf)
                seg, o = lp[off : off + n], 0
                for m, ln in enumerate(lens):
                    if ln:
                        vals[m] = np.logaddexp.reduce(seg[o : o + ln])
                        o += ln
                vals -= np.logaddexp.reduce(vals[np.isfinite(vals)])
                top = np.argsort(-vals)[:k]
                if gi not in top:
                    continue
                out_ids[n_out, : len(top)], out_lp[n_out, : len(top)] = cids[top], vals[top]
                out_pos[n_out], out_gold[n_out] = p + a, int(ids_[a])
                n_out += 1
        done = min(total, starts[min(b + args.batch, len(starts) - 1)] - first)
        if b // args.batch % 20 == 0:
            rate = done / (time.time() - t0)
            print(f"{done} chars, {n_out} labelled, {rate:.0f} chars/s", flush=True)
    out = Path(args.out)
    np.savez(
        out,
        pos=out_pos[:n_out],
        ids=out_ids[:n_out],
        lp=out_lp[:n_out],
        gold=out_gold[:n_out],
    )
    print(json.dumps({"chars": total, "labelled": n_out, "minutes": round((time.time() - t0) / 60, 1)}))


def student_distributions(conv, context: str, text: str, syllables: list[str], lookahead: bool = True):
    """The small model's log probabilities over the allowed characters at
    every position, teacher forced on the true text."""
    import torch

    ids = [BOS] + conv.vocab.encode_chars(context) + conv.vocab.encode_chars(text)
    sy = [SYL_LIT] + encode_syllables(conv.syl, annotate(conv.lex, context), context)
    sy += [conv.syl.get(x, SYL_UNK) for x in syllables] + [SYL_NONE] * (LOOKAHEAD + 1)
    n = len(ids) - 1  # inputs predicting characters 1 .. n
    keep = min(n, conv.ctx)
    x = torch.tensor([ids[n - keep : n]], device=conv.device)
    si = syllable_inputs(np.array([sy[n - keep : n + 1 + LOOKAHEAD]]), None)
    if not lookahead:
        si[..., 1:] = SYL_NONE
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        lp = torch.log_softmax(conv.model(x, torch.from_numpy(si).to(conv.device))[0].float(), -1)
    lp = lp[keep - len(text) :].cpu().numpy()
    out = []
    for i, syl in enumerate(syllables):
        _, cids, _ = conv.allowed(syl)
        v = lp[i, cids] if len(cids) else np.zeros(0)
        out.append((cids, v - np.logaddexp.reduce(v)) if len(cids) else None)
    return out


def teacher_probe(args) -> None:
    """Is Qwen a better judge of homophones than the small model, position by
    position on the true text? Top-1 and gold NLL over the allowed characters
    on the tuning rows of both sets."""
    conv = Converter(args.arm)
    teacher = Teacher(conv.lex)
    weak = Converter(args.weak) if args.weak else None
    stats: dict = {}
    t0 = time.perf_counter()
    for name in ("news", "cv"):
        rows = [json.loads(line) for line in open(Path("data/dict-dev") / f"{name}.jsonl", encoding="utf-8")]
        for r in rows[: args.rows]:
            ctx, text, syls = r["context"][-64:], r["text"], r["zhuyin_full"]
            tq = teacher.distributions(ctx, text, syls, conv.allowed)
            sc = student_distributions(conv, ctx, text, syls)
            sa = student_distributions(conv, ctx, text, syls, lookahead=False)
            sw = student_distributions(weak, ctx, text, syls) if weak else sc
            for i, gold in enumerate(text):
                g = conv.vocab.index.get(gold, UNK)
                if sc[i] is None or g not in sc[i][0]:
                    continue
                k = int(np.flatnonzero(sc[i][0] == g)[0])
                d = stats.setdefault(name, {"all": 0, "labelled": 0})
                d["all"] += 1
                if tq[i] is None or not np.isfinite(tq[i][1][k]):
                    continue
                d["labelled"] += 1
                q, s, a = tq[i][1], sc[i][1], sa[i][1]
                fin = np.where(np.isfinite(q), q, -30.0)
                for key, v in (
                    ("qwen", fin),
                    ("small", s),
                    ("small_no_lookahead", a),
                    ("small+qwen", s + fin),
                    ("small+0.5qwen", s + 0.5 * fin),
                    ("small+0.7qwen", s + 0.7 * fin),
                    ("small+1.5qwen", s + 1.5 * fin),
                    # Control: is the gain Qwen's, or any second model's?
                    ("small+0.7weak", s + 0.7 * sw[i][1]),
                    # Bayes: Qwen's prior times what the lookahead adds for the small model.
                    ("bayes", fin + s - a),
                ):
                    d[key + "_right"] = d.get(key + "_right", 0) + int(np.argmax(v) == k)
                    d[key + "_nll"] = d.get(key + "_nll", 0.0) - float(v[k] - np.logaddexp.reduce(v))
                d["qwen_only_right"] = d.get("qwen_only_right", 0) + int(np.argmax(fin) == k != np.argmax(s))
                d["small_only_right"] = d.get("small_only_right", 0) + int(
                    np.argmax(s) == k != np.argmax(fin)
                )
    report = {}
    for name, d in stats.items():
        n = d["labelled"]
        report[name] = (
            {"positions": d["all"], "labelled": round(d["labelled"] / d["all"], 3)}
            | {
                k.replace("_right", "_err%"): round(100 * (1 - v / n), 2)
                for k, v in d.items()
                if k.endswith("_right") and "only" not in k
            }
            | {k: round(v / n, 4) for k, v in d.items() if k.endswith("_nll")}
            | {k: v for k, v in d.items() if "only" in k}
        )
    report["true_token_missed"] = [teacher.missed, teacher.checked]
    report["seconds"] = round(time.perf_counter() - t0)
    out = Path("outputs/reports/readlm") / args.out
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--max-chars", type=float, default=80e6)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--sources", nargs="+", default=["news1"], help="news1, or build_corpus sources")
    p.add_argument("--out", default=str(DATA))
    p.add_argument("--max-docs", type=int, default=400_000)
    cs = sub.add_parser("ctxset")
    cs.add_argument("--out", default="data/ctx-eval")
    cs.add_argument("--sources", nargs="+", default=["news", "wiki", "web"])
    cs.add_argument("--n", type=int, default=600, help="clauses per source")
    cs.add_argument("--context-chars", type=int, default=200)
    cs.add_argument("--min-context", type=int, default=20, help="skip clauses near the document start")
    cs.add_argument("--doc-share", type=float, default=0.2, help="share of documents sampled")
    cs.add_argument("--g2pw-dir", default="/cache/huggingface/g2pw/G2PWModel/")
    cs.add_argument("--workers", type=int, default=1, help="g2pW processes, each loads its own model")
    mx = sub.add_parser("mix")
    mx.add_argument("--base", default="data/readlm_big")
    mx.add_argument("--out", required=True)
    mx.add_argument("--add", nargs="+", default=["wiki=2e8", "web=2e8"], help="source=character cap")
    mx.add_argument("--keep", nargs="+", default=["wiki=0.25", "web=0.6"], help="source=hashed doc share")
    mx.add_argument("--workers", type=int, default=6)
    t = sub.add_parser("train")
    t.add_argument("--arm", choices=["A", "B", "C", "D"], required=True)
    t.add_argument("--name", default="", help="output folder name (default: the arm)")
    t.add_argument("--enc-layers", type=int, default=0, help="arm D: syllable encoder layers")
    t.add_argument("--data", default=str(DATA))
    t.add_argument("--loss-all", action="store_true", help="arm D: also learn where nothing is typed yet")
    t.add_argument("--d", type=int, default=384)
    t.add_argument("--layers", type=int, default=6)
    t.add_argument("--heads", type=int, default=6)
    t.add_argument("--ctx", type=int, default=128)
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--eval-every", type=int, default=500)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--init", default="", help="start from this model folder (its shape wins)")
    t.add_argument("--region", type=float, default=0, help="train only on the first n characters")
    t.add_argument("--kd", type=float, default=0.0, help="weight of the teacher target where labelled")
    t.add_argument("--alpha", type=float, default=0.7, help="teacher weight inside the target")
    t.add_argument("--labels", nargs="*", default=[], help="npz files from the label command")
    t.add_argument("--focus", type=float, default=0, help="labelled part: the first n characters")
    t.add_argument("--focus-share", type=float, default=1 / 3, help="share of windows from the focus")
    t.add_argument("--warmup", type=int, default=300)
    t.add_argument("--homophone", action="store_true", help="loss over the typed syllable's homophones")
    t.add_argument("--modern", action="store_true", help="rotary positions, QK-Norm, squared ReLU")
    t.add_argument("--muon", type=float, default=0.0, help="Muon lr for hidden matrices (0: AdamW)")
    t.add_argument("--read-aug", type=float, default=0.0, help="share of polyphonic chars re-read")
    t.add_argument("--read-alpha", type=float, default=0.3, help="reading sampling weight: share ** alpha")
    t.add_argument("--save-every", type=int, default=0, help="also keep a checkpoint every n steps")
    e = sub.add_parser("eval")
    e.add_argument("--arms", nargs="+", default=["A", "B", "C"])
    e.add_argument("--beam", type=int, default=8)
    e.add_argument("--tune", type=int, default=200, help="rows per set used to choose the reading weight")
    e.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    e.add_argument("--out", default="eval.json")
    e.add_argument("--context", type=int, default=64, help="characters of preceding text given")
    e.add_argument("--set-dir", default="data/dict-dev", help="data/ctx-eval: g2pW readings, long context")
    e.add_argument("--sets", nargs="+", default=["news", "cv"])
    m = sub.add_parser("memory")
    m.add_argument("--arms", nargs="+", required=True)
    m.add_argument("--beam", type=int, default=8)
    m.add_argument("--cases", type=int, default=120)
    c = sub.add_parser("cache")
    c.add_argument("--arm", required=True, help="model folder name")
    c.add_argument("--beam", type=int, default=8)
    c.add_argument("--cases", type=int, default=120)
    c.add_argument("--dev-step", type=int, default=4, help="every n-th ordinary test clause")
    lb = sub.add_parser("label")
    lb.add_argument("--arm", default="Cbig", help="model folder that gives the vocabulary")
    lb.add_argument("--data", default="data/readlm_big")
    lb.add_argument("--chars", type=float, default=1e6, help="label n characters")
    lb.add_argument("--start", type=float, default=0, help="from this position of train.npz")
    lb.add_argument("--chunk", type=int, default=512, help="characters per teacher pass")
    lb.add_argument("--skip", type=int, default=64, help="leading characters only given as context")
    lb.add_argument("--batch", type=int, default=8)
    lb.add_argument("--topk", type=int, default=8)
    lb.add_argument("--out", required=True)
    q = sub.add_parser("teacher")
    q.add_argument("--arm", default="Cbig", help="model folder name")
    q.add_argument("--weak", default="C", help="second small model, the ensembling control")
    q.add_argument("--rows", type=int, default=200, help="tuning rows per set")
    q.add_argument("--out", default="teacher_probe.json")
    args = ap.parse_args()
    {
        "label": label,
        "teacher": teacher_probe,
        "prep": prep,
        "mix": mix,
        "ctxset": ctxset,
        "train": train,
        "eval": evaluate_arms,
        "memory": memory_cases,
        "cache": cache_eval,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
