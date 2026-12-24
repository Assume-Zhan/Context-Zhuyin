import threading
import time
from pathlib import Path

import pytest

_NGRAMS = Path(__file__).parents[1] / "outputs" / "ngram"
# The server default (compact) model if built, else the counts model.
NGRAM = next((p for p in (_NGRAMS / "zhtw-o4-q16", _NGRAMS / "zhtw-o4") if p.exists()), _NGRAMS / "zhtw-o4")


class PreferSecond:
    """Stub LM: always prefers the second candidate by a wide margin."""

    def score_cached(self, context, texts):
        return [1000.0 if i == 1 else 0.0 for i in range(len(texts))]

    def context_cache(self, context):
        """Warm up after a commit; without it the reranker thread would die
        before the later tests in this module."""


@pytest.fixture(scope="module")
def engine():
    if not NGRAM.exists():
        pytest.skip("n-gram model not built (scripts/train_ngram.py)")
    try:
        from zhuyin_rescore.lexicon import load_entries

        load_entries()
    except Exception as exc:
        pytest.skip(f"lexicon unavailable: {exc}")
    from zhuyin_ime.server import build_engine

    return build_engine(str(NGRAM), "outputs/dict", beam=32)


@pytest.fixture(scope="module")
def server(tmp_path_factory, engine):
    from zhuyin_ime.server import Reranker, serve

    path = str(tmp_path_factory.mktemp("ime") / "ime.sock")
    ready = threading.Event()
    reranker = Reranker(PreferSecond(), engine, debounce_ms=20)
    threading.Thread(target=serve, args=(path, engine, reranker, ready), daemon=True).start()
    assert ready.wait(30)
    return path


@pytest.fixture(autouse=True)
def learning(request):
    """Every test runs with learning on, as the server does, from an empty store."""
    if "engine" in request.fixturenames:
        from zhuyin_ime.userstore import UserStore

        request.getfixturevalue("engine").user = UserStore()


def test_typing_over_socket_and_push(server):
    from zhuyin_ime.client import ServerClient

    c = ServerClient(server, timeout=5)
    st = None
    for ch in "ji3au/6wu0 ":
        st = c.key(char=ch)
    assert st["handled"] and st["preedit"] == "我明天"
    # The stub reranker prefers candidate 2 and pushes a new preedit.
    deadline = time.time() + 5
    pushes = []
    while not pushes and time.time() < deadline:
        time.sleep(0.05)
        c.read_available()
        pushes = c.take_pushes()
    assert pushes and pushes[-1]["preedit"] != "我明天"
    assert pushes[-1]["version"] == st["version"]
    st = c.key(name="Return")
    assert st["commit"] == pushes[-1]["preedit"]


def test_unhandled_keys_pass_through(server):
    from zhuyin_ime.client import ServerClient

    c = ServerClient(server, timeout=5)
    assert not c.key(name="Return")["handled"]
    assert not c.key(char=" ")["handled"]
    assert not c.key(char="c", ctrl=True)["handled"]


def test_segments_are_reranked_in_turn(server):
    from zhuyin_ime.client import ServerClient

    c = ServerClient(server, timeout=5)
    st = None
    for ch in "ji au/ wu0 <y9 fm ":
        st = c.key(char=ch)
    assert "，" in st["preedit"]
    deadline = time.time() + 5
    pushes = []
    while len(pushes) < 2 and time.time() < deadline:
        time.sleep(0.05)
        c.read_available()
        pushes += c.take_pushes()
    # The stub prefers candidate 2 of each segment: one push per segment.
    assert len(pushes) == 2
    first, second = pushes[-1]["preedit"].split("，")
    assert first != st["preedit"].split("，")[0]
    c.key(name="Escape")


class RecordingReranker:
    def __init__(self):
        self.warmed: list[str] = []

    def warm(self, context):
        self.warmed.append(context)

    def request(self, conn, delay=None):
        pass


def test_context_cache_follows_every_history_change(engine):
    """The context cache is built in the background when a commit or a line
    end changes the history, so the next rerank does not build it inline."""
    from zhuyin_ime.server import Connection

    rec = RecordingReranker()
    conn = Connection(None, engine, rec)
    for ch in "ji3":
        conn.handle({"op": "key", "char": ch})
    assert rec.warmed == []
    conn.handle({"op": "key", "name": "Return"})  # commit
    assert rec.warmed == ["我"]
    conn.handle({"op": "key", "name": "Return"})  # nothing to commit: line end
    assert rec.warmed == ["我", "我\n"]
    conn.handle({"op": "key", "name": "Return"})  # history unchanged
    assert rec.warmed == ["我", "我\n"]
    for ch in "ji3":
        conn.handle({"op": "key", "char": ch})
    conn.handle({"op": "key", "name": "Return"})
    assert rec.warmed[-1] == "我\n我"
    n = len(rec.warmed)
    conn.handle({"op": "key", "name": "BackSpace"})  # deleted in the application: no warm up
    assert conn.session.history == "我\n" and len(rec.warmed) == n


def test_pool_candidates_keep_the_picked_phrases(engine):
    from zhuyin_ime.pool import FUSION_PRESETS, PoolBuilder
    from zhuyin_ime.server import Reranker

    class ChewingPool(PoolBuilder):
        def build(self, decoder_texts, syllables, toned=False):
            return "toned+chewing", decoder_texts + ["但我", "彈喔"]  # n-best that ignores the pick

    rr = Reranker(PreferSecond(), engine, ChewingPool(), FUSION_PRESETS["qwen"])
    syllables = ["ㄉㄢˋ", "ㄨㄛˇ"]
    assert rr.choose("", ["彈我"], syllables, ((0, 1, "彈"),))[1] == "彈喔"
    assert rr.choose("", ["彈我"], syllables)[1] == "但我"


def test_an_error_keeps_the_connection(server, monkeypatch):
    """Without a reply the front end would pass the key to the application."""
    from zhuyin_ime.client import ServerClient
    from zhuyin_ime.session import Session

    c = ServerClient(server, timeout=5)
    c.key(char="s")
    with monkeypatch.context() as m:
        m.setattr(Session, "process_key", lambda *a: 1 / 0)
        assert c.key(name="Return")["handled"]
    for ch in "su3cl3":
        st = c.key(char=ch)
    assert st["preedit"] == "你好"
