"""Conversion server: owns the engine and serves IME front ends over a Unix socket.

Protocol: JSON lines. A front end sends requests with an integer "id"
  {"op": "key", "id": 1, "char": "q", "name": "", "shift": false, "ctrl": false, "alt": false,
   "english": false}
  {"op": "reset", "id": 2}  {"op": "focus_out", "id": 3}  {"op": "ping", "id": 4}
  {"op": "memory", "id": 5, "action": "on"}   (off, pause, resume, clear, status)
and gets one reply with the same id: {"op": "state", "id": 1, ...State fields}.
When the LM reranker finds a better candidate for a segment of the current
input, the server pushes {"op": "state", "id": null, "push": true, ...} on
its own. Segments (runs between punctuation marks) are reranked in order.

Each connection is one input context with its own Session. The server
blocks in recv when idle and the reranker worker blocks on a condition
variable, so nothing spins (see the resource-benchmark skill).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
import traceback
from collections import Counter, deque
from pathlib import Path

import numpy as np

from zhuyin_ime.memory import COPY_BONUS, TextMemory, copy_bonus
from zhuyin_ime.pool import FUSION_PRESETS, Fusion, PoolBuilder, fuse
from zhuyin_ime.session import Engine, Key, Session, State
from zhuyin_ime.userstore import UserStore
from zhuyin_rescore.beam import Lock, Weights, keeps_locks, side_score

COMPACT_NGRAM = "outputs/ngram/zhtw-o4-q16"
COUNTS_NGRAM = "outputs/ngram/zhtw-o4"
USER_STORE = "outputs/user/picks.json"
MEMORY = "outputs/user/memory.json"


def trim_heap() -> None:
    """Return freed heap memory to the OS (glibc keeps it resident after
    large temporary allocations such as model loading)."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class Reranker:
    """Debounced LM reranking shared by all sessions.

    For each request it builds the candidate pool (zhuyin_ime.pool), scores
    every candidate with the n-gram and the LM, fuses them with the dev tuned
    weights for that pool type, and pushes the winner if that segment of the
    input is still the same.
    """

    def __init__(
        self,
        scorer,
        engine: Engine,
        pool: PoolBuilder | None = None,
        fusion: dict[str, Fusion] | None = None,
        debounce_ms: float = 100.0,
        homophone: bool = False,
        lead=None,
        copy: tuple[float, float] = COPY_BONUS,
    ):
        """homophone: call scorer.score_homophone with the typed syllables
        (character LM with homophone normalization) instead of score_cached.
        lead: LMDecoder for the model led mode, in which the model also searches
        for candidates itself, after reading the engine's text memory; or
        zhuyin_rescore.readlm.ReadLMLead, whose best text is shown as is.
        copy: weights of copy_bonus in that mode."""
        self.scorer = scorer
        self.engine = engine
        self.pool = pool or PoolBuilder()
        self.fusion = fusion or FUSION_PRESETS["qwen"]
        self.homophone = homophone
        self.lead = lead
        self.copy = copy
        self.debounce = debounce_ms / 1000.0
        self.cond = threading.Condition()
        self.pending: dict[int, tuple[float, Connection]] = {}
        self.warm_context: str | None = None
        self.recent_ms: deque[float] = deque(maxlen=1000)
        self.pool_types: Counter[str] = Counter()
        self.skipped = self.changed = 0
        threading.Thread(target=self._run, daemon=True, name="reranker").start()

    def request(self, conn: Connection, delay: float | None = None) -> None:
        """Rerank after the debounce, or after delay (follow up requests);
        a pending request from a key keeps its debounce."""
        with self.cond:
            if delay is not None and id(conn) in self.pending:
                return
            due = time.monotonic() + (self.debounce if delay is None else delay)
            self.pending[id(conn)] = (due, conn)
            self.cond.notify()

    def warm(self, context: str) -> None:
        """Build the context cache for freshly committed text in the background,
        so the next clause's rerank does not pay for it."""
        with self.cond:
            self.warm_context = context
            self.cond.notify()

    def _warm_now(self, context: str) -> None:
        if self._model_led():
            try:
                self.lead.prefix.load(self.engine.memory.prompt(context))
            except Exception as exc:
                print(f"reranker warm up error: {exc}", flush=True)
            return
        build = getattr(self.scorer, "set_context", None) or self.scorer.context_cache
        try:
            build(context)
        except Exception as exc:
            print(f"reranker warm up error: {exc}", flush=True)

    def _model_led(self) -> bool:
        return self.lead is not None and self.engine.model_led()

    def stats(self) -> dict:
        ms = sorted(self.recent_ms)
        pick = (lambda q: round(ms[min(len(ms) - 1, int(q * len(ms)))], 2)) if ms else (lambda q: None)
        out = {"calls": len(ms), "p50_ms": pick(0.5), "p95_ms": pick(0.95)}
        out |= {"skipped": self.skipped, "changed": self.changed}
        return out | {"pool_types": dict(self.pool_types)}

    def choose(
        self,
        history: str,
        decoder_texts: list[str],
        syllables: list[str],
        locks: tuple[Lock, ...] = (),
        toned: bool = False,
    ) -> tuple[str, str]:
        """Pool type and the fused best candidate that keeps the phrases the
        user picked (libchewing does not know about them)."""
        led, user = self._model_led(), self.engine.user
        if led and getattr(self.lead, "alone", False):
            # The small model alone: its best text, no n-gram or fusion.
            prompt = self.engine.memory.prompt(history[-self.lead.context_chars :])
            own = self.lead.decode(prompt, syllables, locks, user=user, history=history)
            best = next((t for t, _ in own if keeps_locks(t, locks)), None)
            return "readlm", best or (decoder_texts[0] if decoder_texts else "")
        context = history[-self.engine.context_chars :]
        kind, texts = self.pool.build(decoder_texts, syllables, toned)
        texts = [t for t in texts if keeps_locks(t, locks)]
        known = len(texts)
        if led:
            prompt = self.engine.memory.prompt(context)
            own = self.lead.decode(prompt, syllables, locks, user=user, history=history)
            texts += [t for t, _ in own if t not in texts and keeps_locks(t, locks)]
        if len(texts) < 2:
            return kind, texts[0] if texts else ""
        ngram = self.engine.ngram.score_batch(texts, history=context)
        w = self.engine.weights
        if w.fresh is not None:  # as in the decoder: the text may start a new clause
            ngram = np.maximum(ngram, self.engine.ngram.score_batch(texts) - w.fresh)
        side = None
        if w.reading or user is not None:
            unseen = Weights(edge=0.0, reading=w.reading, tone1=w.tone1)
            side = [
                side_score(self.engine.lexicon, unseen, t, syllables, toned, user, history) for t in texts
            ]
        if led:
            lm = self.lead.score(texts)
            if any(self.copy):
                bonus = [copy_bonus(prompt, context, t, self.copy) for t in texts]
                side = [a + b for a, b in zip(side or [0.0] * len(texts), bonus, strict=True)]
        elif self.homophone:
            lm = self.scorer.score_homophone(context, texts, syllables)
        else:
            lm = self.scorer.score_cached(context, texts)
        return kind, texts[fuse(lm, ngram.tolist(), self.fusion[kind], side, known if led else None)]

    def _run(self) -> None:
        # One throw away call so the first real rerank does not pay for lazy
        # initialization (CUDA graph capture, int8 kernels, allocator warm up).
        try:
            self.scorer.score_cached("", ["我們", "我門"])
        except Exception as exc:
            print(f"reranker warm up error: {exc}", flush=True)
        trim_heap()
        while True:
            with self.cond:
                warm, self.warm_context = self.warm_context, None
            if warm is not None:
                self._warm_now(warm)
                continue
            with self.cond:
                while True:
                    if self.warm_context is not None:
                        conn = None
                        break
                    if self.pending:
                        key, (due, conn) = min(self.pending.items(), key=lambda kv: kv[1][0])
                        wait = due - time.monotonic()
                        if wait <= 0:
                            del self.pending[key]
                            break
                        self.cond.wait(wait)
                    else:
                        self.cond.wait()
            if conn is None:
                continue  # a warm up request arrived; handle it first
            with conn.lock:
                self.skipped += conn.session.skip_confident()
                req = conn.session.rerank_request()
                toned = req is not None and conn.session.segments[req[0]].toned
            if req is None:
                continue
            seg_key, history, kbest, syllables = req
            t0 = time.perf_counter()
            try:
                kind, best = self.choose(history, [d.text for d in kbest], syllables, seg_key[2], toned)
            except Exception as exc:  # never take the IME down because of the reranker
                print(f"reranker error: {exc}", flush=True)
                continue
            self.recent_ms.append((time.perf_counter() - t0) * 1000)
            self.pool_types[kind] += 1
            with conn.lock:
                st = conn.session.apply_choice(seg_key, best)
                if st is not None:
                    conn.stamp(st)
                more = conn.session.rerank_request() is not None
            if st is not None:
                self.changed += 1
                conn.send({"op": "state", "id": None, "push": True, **st.to_json()})
            if more:
                # The next segment, or a later one decoded again with new context.
                self.request(conn, delay=0.0)


class Connection:
    def __init__(self, sock: socket.socket, engine: Engine, reranker: Reranker | None):
        self.sock = sock
        self.session: Session = engine.new_session()
        self.reranker = reranker
        self.lock = threading.Lock()
        self.send_lock = threading.Lock()
        self.seq = 0

    def stamp(self, st: State) -> None:
        """Number a state (with the lock held): a push can be sent after the
        reply to a later key, and the front end must not draw it then."""
        self.seq += 1
        st.seq = self.seq

    def send(self, msg: dict) -> None:
        data = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")
        with self.send_lock:
            try:
                self.sock.sendall(data)
            except OSError:
                pass

    def handle(self, msg: dict) -> State | dict:
        op = msg.get("op")
        with self.lock:
            history = self.session.history
            if op == "key":
                key = Key(
                    char=msg.get("char", ""),
                    name=msg.get("name", ""),
                    shift=bool(msg.get("shift")),
                    ctrl=bool(msg.get("ctrl")),
                    alt=bool(msg.get("alt")),
                    english=bool(msg.get("english")),
                )
                self.session.set_private(bool(msg.get("private")))
                before = self.session.version
                st = self.session.process_key(key)
                changed = self.session.version != before
            elif op == "reset":
                st, changed = self.session.reset(), False
            elif op == "focus_out":
                st, changed = self.session.focus_out(), False
            elif op == "memory":
                return self._memory(str(msg.get("action", "")))
            elif op == "stats":
                return {"reranker": self.reranker.stats() if self.reranker else None}
            else:
                st, changed = State(handled=False, version=self.session.version), False
            self.stamp(st)
        if self.reranker is not None:
            new = self.session.history
            # A commit or a line end; a deleted character (BackSpace in the
            # application, often held down) leaves the cache to the next rerank.
            if new != history and not history.startswith(new):
                self.reranker.warm(new[-self.session.engine.context_chars :])
            if changed and self.session.syllables:
                self.reranker.request(self)
        return st

    def _memory(self, action: str) -> dict:
        """Switch or report the model led mode and its text memory."""
        memory = self.session.engine.memory
        if memory is None or self.reranker is None or self.reranker.lead is None:
            return {"available": False}
        status = memory.control(action)
        if action in ("on", "clear") and memory.enabled:
            # Also drops cleared text from the GPU.
            self.reranker.warm(self.session.history[-self.session.engine.context_chars :])
        return {"available": True, **status}

    def serve(self) -> None:
        buf = b""
        with self.sock:
            while True:
                try:
                    data = self.sock.recv(65536)
                except OSError:
                    return
                if not data:
                    return
                buf += data
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        msg = json.loads(line)
                    except ValueError:
                        continue
                    try:
                        st = self.handle(msg)
                    except Exception:
                        # Keep the connection: without a reply the front end
                        # would hand the key (an Enter, say) to the application.
                        traceback.print_exc()
                        with self.lock:
                            st = self.session.reset()
                            self.stamp(st)
                    if isinstance(st, dict):
                        self.send({"op": msg.get("op"), "id": msg.get("id"), **st})
                    else:
                        self.send({"op": "state", "id": msg.get("id"), **st.to_json()})


def serve(socket_path: str, engine: Engine, reranker: Reranker | None = None, ready=None) -> None:
    path = Path(socket_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(path))
    os.chmod(path, 0o600)
    srv.listen(8)
    if ready is not None:
        ready.set()
    while True:
        conn, _ = srv.accept()
        c = Connection(conn, engine, reranker)
        threading.Thread(target=c.serve, daemon=True).start()


def build_engine(ngram: str, dict_dir: str, beam: int, user: UserStore | None = None, **options) -> Engine:
    from zhuyin_rescore.lexicon import Lexicon, load_entries
    from zhuyin_rescore.ngram import CharNgram

    return Engine(
        Lexicon(load_entries(dict_dir), "mixed"), CharNgram.load(ngram), beam=beam, user=user, **options
    )


def build_scorer(model: str, device: str, dtype: str, threads: int, graph: bool = False):
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    import torch

    from zhuyin_rescore.scorer import LMScorer

    scorer = LMScorer(model, device=device, dtype=dtype)
    torch.set_num_threads(threads)
    if graph:
        from zhuyin_rescore.graph_scorer import GraphScorer

        return GraphScorer(scorer)
    return scorer


def build_charlm_scorer(path: str, engine: Engine, threads: int, int8: bool = False, backend: str = "onnx"):
    if backend == "onnx":
        from zhuyin_rescore.charlm_ort import OrtCharLMScorer

        return OrtCharLMScorer(path, int8=int8, threads=threads)
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    import torch

    from zhuyin_rescore.charlm import CharLMScorer

    torch.set_num_threads(threads)
    lexicon = engine.lexicon

    def homophones(syl: str) -> list[str]:
        return [p for p, _ in lexicon.lookup_span((syl,))]

    scorer = CharLMScorer(path, device="cpu", homophones=homophones)
    if int8:
        scorer.quantize_dynamic_int8()
    return scorer


def main() -> None:
    ap = argparse.ArgumentParser(description="Zhuyin IME conversion server")
    ap.add_argument("--socket", default="outputs/run/zhuyin-ime.sock")
    ap.add_argument(
        "--ngram",
        default=COMPACT_NGRAM,
        help=f"char n-gram (default: the compact model of scripts/compact_ngram.py, else {COUNTS_NGRAM})",
    )
    ap.add_argument("--dict-dir", default="outputs/dict", help="libchewing dictionary dump (CSV) cache dir")
    ap.add_argument("--beam", type=int, default=32)
    ap.add_argument("--reranker", default=None, help="causal LM path or HF id; omit for decoder only")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads for the reranker")
    ap.add_argument("--graph", action="store_true", help="replay the scoring forward as a CUDA graph")
    ap.add_argument("--reranker-type", default="qwen", choices=["qwen", "charlm"], help="charlm: CPU")
    ap.add_argument("--normalizer", default="full", choices=["homophone", "full"], help="charlm only")
    ap.add_argument("--int8", action="store_true", help="charlm only: int8 dynamic quantization")
    ap.add_argument(
        "--charlm-backend",
        default="onnx",
        choices=["onnx", "torch"],
        help="charlm only; onnx: ONNX Runtime, faster and without importing torch (full softmax)",
    )
    ap.add_argument("--debounce-ms", type=float, default=100.0)
    ap.add_argument(
        "--fusion-preset",
        default="auto",
        choices=["auto", "qwen", "charlm"],
        help="dev tuned fusion weights per pool type; auto follows --reranker-type",
    )
    ap.add_argument(
        "--chewing-lib",
        default=os.environ.get("CHEWING14_LIB"),
        help="libchewing 0.14 shared library; adds its n-best to the pool for toned input",
    )
    ap.add_argument("--chewing-syspath", default=os.environ.get("CHEWING14_PATH"), help="its dictionary dir")
    ap.add_argument("--pool-k", type=int, default=30, help="decoder candidates reranked when not toned")
    ap.add_argument(
        "--user-store",
        default=USER_STORE,
        help="file of the phrases learned from picks (delete it to forget them); empty: do not learn",
    )
    ap.add_argument(
        "--tones",
        default="always",
        choices=["always", "auto"],
        help="always: the user types tones and Space is tone 1; auto: guess, for toneless typing",
    )
    ap.add_argument(
        "--gate-margin",
        type=float,
        default=5.0,
        help="rerank only if the decoder's best leads its second by less than this; 0: always rerank",
    )
    ap.add_argument(
        "--memory",
        default=MEMORY,
        help="file of the recent text for the model led mode, which is off until switched on "
        "from the input method menu; empty: mode not available",
    )
    ap.add_argument(
        "--copy-bonus",
        type=float,
        nargs=2,
        default=COPY_BONUS,
        metavar=("U", "V"),
        help="model led mode: bonus for characters that occur in the memory, and per further "
        "character of a string of it they continue; 0 0 turns it off",
    )
    ap.add_argument(
        "--readlm",
        default=None,
        help="model led mode with this reading LM folder alone (outputs/readlm/<name>) instead of "
        "the reranker searching with the n-gram; needs --reranker and --memory",
    )
    ap.add_argument(
        "--readlm-ngram",
        type=float,
        default=0.0,
        help="weight of the char n-gram inside the reading LM's beam search; 0: the model alone. "
        "0.75 (tuned on data/ctx-eval): CER 1.73 -> 1.34 there, dict-dev cv 3.67 -> 2.18, ~5 ms more",
    )
    ap.add_argument(
        "--readlm-copy",
        type=float,
        nargs=2,
        default=(0.0, 0.0),
        metavar=("U", "V"),
        help="--readlm only: bonus for characters that occur in the text memory (U) and per further "
        "character of a string of it they continue (V); 0.5 3 (with --readlm-ngram 0.75): repeated "
        "rare strings 7.7%% -> 1.0%% CER, data/ctx-eval -0.10 pts",
    )
    ap.add_argument(
        "--context-chars",
        type=int,
        default=200,
        help="characters of preceding text given to the decoder and the reranker (at most 200); "
        "200 rather than 64: -0.10 pts CER in the model led mode for about 12 ms more",
    )
    ap.add_argument("--nice", type=int, default=5, help="lower the process priority")
    args = ap.parse_args()

    os.nice(args.nice)
    if args.ngram == COMPACT_NGRAM and not os.path.isdir(COMPACT_NGRAM) and os.path.isdir(COUNTS_NGRAM):
        print(f"{COMPACT_NGRAM} not found, using {COUNTS_NGRAM} (scripts/compact_ngram.py saves memory)")
        args.ngram = COUNTS_NGRAM
    engine = build_engine(
        args.ngram,
        args.dict_dir,
        args.beam,
        UserStore(args.user_store) if args.user_store else None,
        always_toned=args.tones == "always",
        gate_margin=args.gate_margin or None,
        memory=TextMemory(args.memory) if args.memory else None,
        context_chars=args.context_chars,
    )
    reranker = None
    if args.reranker:
        preset = args.reranker_type if args.fusion_preset == "auto" else args.fusion_preset
        if args.chewing_lib and not os.path.exists(args.chewing_lib):
            print(f"libchewing 0.14 not found at {args.chewing_lib}; decoder pool only", flush=True)
            args.chewing_lib = None
        pool = PoolBuilder(args.chewing_lib, args.chewing_syspath, k=args.pool_k)
        if args.reranker_type == "charlm":
            if args.charlm_backend == "onnx" and args.normalizer == "homophone":
                ap.error("--normalizer homophone needs --charlm-backend torch")
            scorer = build_charlm_scorer(args.reranker, engine, args.threads, args.int8, args.charlm_backend)
        else:
            scorer = build_scorer(args.reranker, args.device, args.dtype, args.threads, args.graph)
        lead = None
        if args.readlm and args.memory:
            from zhuyin_rescore.readlm import ReadLMLead

            ngram = (engine.ngram, args.readlm_ngram) if args.readlm_ngram else None
            lead = ReadLMLead(
                args.readlm, engine.lexicon, args.device, ngram=ngram, copy=tuple(args.readlm_copy)
            )
        elif args.memory and args.reranker_type == "qwen" and not args.graph:
            from zhuyin_rescore.lm_decoder import LMDecoder

            lead = LMDecoder(scorer, engine.lexicon, engine.weights, toned=engine.always_toned)
        homophone = args.reranker_type == "charlm" and args.normalizer == "homophone"
        reranker = Reranker(
            scorer,
            engine,
            pool,
            FUSION_PRESETS[preset],
            args.debounce_ms,
            homophone,
            lead,
            tuple(args.copy_bonus),
        )
        if lead is not None and engine.model_led():
            reranker.warm("")
    if reranker is None or reranker.lead is None:
        engine.memory = None  # no model to lead: record nothing, whatever the file says
    trim_heap()
    chewing = "with libchewing n-best" if reranker and reranker.pool.chewing else "decoder pool only"
    print(f"zhuyin-ime server on {args.socket} (reranker: {args.reranker or 'off'}, {chewing})", flush=True)
    serve(args.socket, engine, reranker)


if __name__ == "__main__":
    main()
