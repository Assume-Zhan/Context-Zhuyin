"""ReadLM decoding with a tiny random model: what holds whatever the model
says (locks, learned phrases, the server's model led mode with it)."""

import json
import shutil

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def lexicon():
    try:
        from zhuyin_rescore.lexicon import Lexicon, load_entries

        return Lexicon(load_entries(), "mixed")
    except Exception as exc:
        pytest.skip(f"lexicon unavailable: {exc}")


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory, lexicon):
    from zhuyin_rescore.charvocab import CharVocab
    from zhuyin_rescore.readlm import VOCAB, build_model, syllable_vocab

    if not VOCAB.exists():
        pytest.skip("character vocabulary not built")
    out = tmp_path_factory.mktemp("readlm")
    syls = syllable_vocab(lexicon)
    n_chars = len(CharVocab.load(VOCAB))
    cfg = {"arm": "C", "d": 32, "layers": 1, "heads": 2, "ctx": 64, "modern": True}
    torch.manual_seed(0)
    model = build_model(
        cfg["arm"], n_chars, len(syls), cfg["d"], cfg["layers"], cfg["heads"], cfg["ctx"], 0, True
    )
    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps(cfg | {"n_chars": n_chars, "n_syls": len(syls)}))
    (out / "syllables.json").write_text(json.dumps(syls, ensure_ascii=False))
    shutil.copy(VOCAB, out / "vocab.json")
    return out


@pytest.fixture(scope="module")
def lead(model_dir, lexicon):
    from zhuyin_rescore.readlm import ReadLMLead

    return ReadLMLead(model_dir, lexicon, device="cuda" if torch.cuda.is_available() else "cpu")


DAN_WO = ["ㄉㄢˋ", "ㄨㄛˇ"]


def test_decode_reads_every_syllable(lead):
    out = lead.decode("今天", DAN_WO)
    assert out and all(len(t) == 2 for t, _ in out)
    assert [x for _, x in out] == sorted((x for _, x in out), reverse=True)


def test_locked_phrase_stays(lead):
    out = lead.decode("", DAN_WO, locks=((0, 1, "彈"),))
    assert out and all(t.startswith("彈") for t, _ in out)


def test_learned_phrase_wins(lead):
    from zhuyin_ime.userstore import UserStore

    user = UserStore()
    for _ in range(3):
        user.learn([("彈我", tuple(DAN_WO), "")])
    assert lead.decode("", DAN_WO, user=user)[0][0] == "彈我"


def test_model_led_mode_shows_the_model_text(lead, lexicon):
    from zhuyin_ime.memory import TextMemory
    from zhuyin_ime.server import Reranker

    class Engine:
        user = None
        memory = TextMemory()

        def model_led(self):
            return True

    class WarmOnly:
        """Only the reranker thread's warm up call; the engine has no n-gram,
        so the fused path would fail."""

        def score_cached(self, context, texts):
            return [0.0] * len(texts)

    rr = Reranker(WarmOnly(), Engine(), lead=lead)
    kind, best = rr.choose("今天", ["但我"], DAN_WO, ((0, 1, "彈"),))
    assert kind == "readlm" and best.startswith("彈") and len(best) == 2


def test_score_matches_the_beam(lead):
    m = lead.model
    beam = m.decode("今天的天氣", DAN_WO + ["ㄏㄠˇ"], 8, 0.0)
    texts = [t for t, _ in beam]
    scores = m.score("今天的天氣", texts, DAN_WO + ["ㄏㄠˇ"])
    for (_, want), got in zip(beam, scores, strict=True):
        assert abs(want - got) < 0.05


def test_ngram_fusion_steers_the_beam(lead):
    from zhuyin_rescore.ngram import CharNgram

    ng = CharNgram.train(["但我們走了", "但我還在", "但我知道"] * 5, order=4, min_char_count=1, min_count={})
    out = lead.model.decode("", DAN_WO, 8, 0.0, ngram=(ng, 50.0))
    texts = [t for t, _ in out]
    assert texts[0] == "但我"
    assert len(texts) == len(set(texts)) and all(len(t) == 2 for t in texts)


def test_lead_passes_its_ngram(model_dir, lexicon):
    from zhuyin_rescore.ngram import CharNgram
    from zhuyin_rescore.readlm import ReadLMLead

    ng = CharNgram.train(["但我們走了", "但我還在", "但我知道"] * 5, order=4, min_char_count=1, min_count={})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    lead = ReadLMLead(model_dir, lexicon, device=device, ngram=(ng, 50.0))
    assert lead.decode("", DAN_WO)[0][0] == "但我"


def test_learned_phrase_beats_the_ngram(lead):
    from zhuyin_ime.userstore import UserStore
    from zhuyin_rescore.ngram import CharNgram

    ng = CharNgram.train(["但我們走了", "但我還在", "但我知道"] * 5, order=4, min_char_count=1, min_count={})
    user = UserStore()
    for _ in range(3):
        user.learn([("彈我", tuple(DAN_WO), "")])
    assert lead.model.decode("", DAN_WO, 8, 0.0, ngram=(ng, 50.0), user=user)[0][0] == "彈我"


def test_lead_copies_from_the_whole_memory(model_dir, lexicon):
    from zhuyin_rescore.readlm import ReadLMLead

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lead = ReadLMLead(model_dir, lexicon, device=device, context_chars=4, copy=(50.0, 0.0))
    # The phrase lies beyond the last 4 characters the model reads; the bonus
    # still sees it in the whole prompt.
    assert lead.decode("彈我一下吧。今天天氣", DAN_WO)[0][0] == "彈我"
