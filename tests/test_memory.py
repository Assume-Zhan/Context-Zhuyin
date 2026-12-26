import json
import os

import pytest

from zhuyin_ime.memory import KEEP_CHARS, MAX_CHARS, TextMemory


def test_nothing_is_recorded_until_switched_on(tmp_path):
    path = tmp_path / "user" / "memory.json"
    m = TextMemory(path)
    m.add("你好", "")
    assert m.text == "" and not path.exists()
    assert m.control("on") == {"enabled": True, "paused": False, "chars": 0}
    m.add("你好", "")
    m.control("pause")
    m.add("不要記", "你好")
    assert TextMemory(path).text == "你好" and TextMemory(path).paused  # survives a restart
    assert path.stat().st_mode & 0o077 == 0
    m.control("clear")
    assert "你好" not in path.read_text() and m.enabled


def test_lines_windows_and_backspace():
    m = TextMemory()
    m.control("on")
    m.add("我們明天", "")
    m.add("去學校", "我們明天")
    assert m.text == "我們明天去學校"
    m.add("另一個視窗", "")  # no history: not a continuation
    assert m.text == "我們明天去學校\n另一個視窗"
    m.backspace("另一個視窗")
    assert m.text.endswith("另一個視")
    m.backspace("別處的字")  # typed elsewhere: not ours to delete
    assert m.text.endswith("另一個視")
    m.end_line()
    m.end_line()
    assert m.text.endswith("視\n") and not m.text.endswith("\n\n")


def test_typing_while_paused_leaves_the_memory_alone():
    m = TextMemory()
    m.control("on")
    m.add("記住這一句", "")
    m.control("pause")
    m.add("不要記", "記住這一句")
    m.control("resume")
    m.backspace("記住這一句不要記")  # deletes a character that was never recorded
    assert m.text == "記住這一句"
    m.add("繼續", "記住這一句不要")
    assert m.text == "記住這一句\n繼續"  # not joined over the gap
    m.add("打字", "記住這一句不要繼續")
    assert m.text == "記住這一句\n繼續打字"


def test_prompt_does_not_repeat_the_context():
    m = TextMemory()
    assert m.prompt("你好") == "你好"
    m.control("on")
    m.add("第一句", "")
    m.end_line()
    m.add("今天天氣", "")
    assert m.prompt("今天天氣") == "第一句\n今天天氣"
    assert m.prompt("今天天氣很好，") == "第一句\n今天天氣很好，"  # preedit after the commit
    assert m.prompt("別的視窗") == "第一句\n今天天氣\n別的視窗"
    assert m.prompt("氣象") == "第一句\n今天天氣\n氣象"  # one shared character is chance


def test_memory_is_bounded():
    m = TextMemory()
    m.control("on")
    for i in range(1000):
        m.add(f"第{i}句話", "")
        m.end_line()
        assert len(m.text) <= MAX_CHARS + 1
    assert len(m.text) > KEEP_CHARS - 300 and m.text.endswith("第999句話\n") and m.text.startswith("第")


@pytest.fixture(scope="module")
def shared():
    from test_ime_session import NGRAM

    if not NGRAM.exists():
        pytest.skip("n-gram model not built (scripts/train_ngram.py)")
    try:
        from zhuyin_rescore.lexicon import Lexicon, load_entries

        lexicon = Lexicon(load_entries(), "mixed")
    except Exception as exc:
        pytest.skip(f"lexicon unavailable: {exc}")
    from zhuyin_rescore.ngram import CharNgram

    return lexicon, CharNgram.load(NGRAM)


def test_private_fields_leave_no_trace(shared):
    from test_ime_session import type_keys
    from zhuyin_ime.session import Engine, Key
    from zhuyin_ime.userstore import UserStore

    engine = Engine(*shared, user=UserStore(), memory=TextMemory())
    engine.memory.control("on")
    s = engine.new_session()
    s.set_private(True)
    type_keys(s, "su3cl3")
    s.process_key(Key(name="Down"))
    s.process_key(Key(char="1"))
    assert s.process_key(Key(name="Return")).commit
    s.process_key(Key(name="Return"))
    assert engine.memory.text == "" and not engine.user.counts
    s.set_private(False)  # the same input context moves to another field
    assert s.history == ""
    type_keys(s, "su3cl3")
    s.process_key(Key(name="Return"))
    s.process_key(Key(name="BackSpace"))
    assert engine.memory.text == "你"


class FakeLead:
    """Stands in for LMDecoder: finds one text that no other pool has."""

    def __init__(self):
        self.prefix = self
        self.prompts = []

    def load(self, text):
        self.prompts.append(text)

    def decode(self, prompt, syllables, locks, user=None, history=""):
        self.prompts.append(prompt)
        return [("妳郝", 0.0)] if len(syllables) == 2 else []

    def score(self, texts):
        return [50.0 if t == "妳郝" else 0.0 for t in texts]


def test_the_model_leads_only_when_switched_on(shared, tmp_path, monkeypatch):
    from zhuyin_ime.server import Connection, Reranker
    from zhuyin_ime.session import Engine

    monkeypatch.setattr(Reranker, "_run", lambda self: None)
    engine = Engine(*shared, always_toned=True, gate_margin=5.0, memory=TextMemory(tmp_path / "m.json"))

    class Plain:
        def score_cached(self, context, texts):
            return [0.0] * len(texts)

    lead = FakeLead()
    rr = Reranker(Plain(), engine, lead=lead)
    conn = Connection(None, engine, rr)
    syllables = ["ㄋㄧˇ", "ㄏㄠˇ"]
    assert rr.choose("", ["你好", "妳好"], syllables, (), True)[1] == "你好" and not lead.prompts
    assert conn.handle({"op": "memory", "action": "status"})["enabled"] is False
    assert conn.handle({"op": "memory", "action": "on"})["enabled"] is True
    engine.memory.add("先前的句子", "")
    assert rr.choose("", ["你好", "妳好"], syllables, (), True)[1] == "妳郝"
    assert lead.prompts[-1] == "先前的句子\n"
    assert rr.choose("", ["你好", "妳好"], syllables, ((0, 1, "你"),), True)[1] == "你好"  # picks stay
    assert Connection(None, engine, Reranker(Plain(), engine)).handle({"op": "memory"}) == {
        "available": False
    }


def test_lm_decoder_against_plain_scoring(shared):
    """Trie scoring, the reused prefix and the incremental search give what
    a computation from scratch gives; locks hold."""
    torch = pytest.importorskip("torch")
    path = "outputs/lm/qwen2.5-0.5b-zhtw"
    if not torch.cuda.is_available() or not os.path.isdir(path):
        pytest.skip("needs CUDA and the reranker model")
    from zhuyin_rescore.lm_decoder import LMDecoder
    from zhuyin_rescore.scorer import LMScorer

    scorer = LMScorer(path, max_context_tokens=-1)
    d = LMDecoder(scorer, shared[0])
    texts = ["帶隊巡佐呂適宇", "大隊巡佐呂士宇", "鴠"]
    for prefix in ("巡佐呂適宇今天", "巡佐呂適宇今天\n還有", "巡佐", ""):
        d.prefix.load(prefix)
        assert d.score(texts) == pytest.approx(scorer.score_reference(prefix, texts), abs=0.1)
    syllables = ["ㄉㄞˋ", "ㄉㄨㄟˋ", "ㄒㄩㄣˊ", "ㄗㄨㄛˇ", "ㄌㄩˇ", "ㄕˋ", "ㄩˇ"]
    memory = "巡佐呂適宇說明案情。\n"
    for n in range(1, len(syllables) + 1):
        out = d.decode(memory, syllables[:n])
    assert out[0][0].endswith("呂適宇")
    assert out == [
        (t, pytest.approx(x, abs=0.1)) for t, x in LMDecoder(scorer, shared[0]).decode(memory, syllables)
    ]
    locked = d.decode(memory, syllables, ((5, 6, "士"),))
    assert locked and all(t[5] == "士" for t, _ in locked)


def test_copy_bonus_rewards_strings_of_the_memory():
    from zhuyin_ime.memory import copy_bonus

    memory = "巡佐呂適宇說明案情"
    assert copy_bonus(memory, "帶隊巡佐", "呂適宇", (0.5, 4.0)) == 8.5 + 12.5 + 12.5
    assert copy_bonus(memory, "帶隊巡佐", "旅是與", (0.5, 4.0)) == 0.0
    assert copy_bonus(memory, "", "明", (0.5, 4.0)) == 0.5  # one character in common is weak
    assert copy_bonus(memory, "", "呂適宇", (0.0, 0.0)) == 0.0
    assert copy_bonus("", "", "呂適宇") == 0.0


def test_copy_bonus_decides_between_equal_candidates(shared, tmp_path, monkeypatch):
    from zhuyin_ime.server import Reranker
    from zhuyin_ime.session import Engine

    monkeypatch.setattr(Reranker, "_run", lambda self: None)
    engine = Engine(*shared, always_toned=True, memory=TextMemory(tmp_path / "m.json"))
    engine.memory.control("on")

    class Even(FakeLead):
        def decode(self, prompt, syllables, locks, user=None, history=""):
            return []

        def score(self, texts):
            return [0.0] * len(texts)

    class Plain:
        def score_cached(self, context, texts):
            return [0.0] * len(texts)

    syllables = ["ㄋㄧˇ", "ㄏㄠˇ"]
    for copy, memory, want in (((0.5, 4.0), "妳好嗎", "妳好"), ((0.0, 0.0), "妳好嗎", "你好")):
        engine.memory.text = memory + "\n"
        rr = Reranker(Plain(), engine, lead=Even(), copy=copy)
        assert rr.choose("", ["你好", "妳好"], syllables, (), True)[1] == want


def test_file_holds_only_what_the_docs_say(tmp_path):
    m = TextMemory(tmp_path / "m.json")
    m.control("on")
    m.add("你好", "")
    assert json.loads((tmp_path / "m.json").read_text()) == {
        "version": 1,
        "enabled": True,
        "paused": False,
        "text": "你好",
    }
