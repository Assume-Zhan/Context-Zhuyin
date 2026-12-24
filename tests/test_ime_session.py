from pathlib import Path

import pytest

from zhuyin_ime.composer import Composer

_NGRAMS = Path(__file__).parents[1] / "outputs" / "ngram"
# The server default (compact) model if built, else the counts model.
NGRAM = next((p for p in (_NGRAMS / "zhtw-o4-q16", _NGRAMS / "zhtw-o4") if p.exists()), _NGRAMS / "zhtw-o4")


def test_composer_slots_and_tones():
    c = Composer()
    for ch in "ji":  # medial u, then rime o
        assert c.feed_symbol(ch)
    assert c.text() == "ㄨㄛ"
    c.feed_symbol("u")  # medial i replaces medial u
    assert c.text() == "ㄧㄛ"
    assert c.backspace() and c.text() == "ㄧ"
    c.clear()
    for ch in "ji":
        c.feed_symbol(ch)
    assert c.finish("ˇ") == "ㄨㄛˇ" and c.empty()
    assert not c.feed_symbol("3")  # tone keys are not symbols


def test_composer_rejects_unknown_syllables():
    c = Composer(is_valid=lambda s: s != "ㄅㄨㄛ")
    for ch in "1ji":
        c.feed_symbol(ch)
    assert c.finish() is None and c.text() == "ㄅㄨㄛ"


@pytest.fixture(scope="module")
def engine():
    if not NGRAM.exists():
        pytest.skip("n-gram model not built (scripts/train_ngram.py)")
    try:
        from zhuyin_rescore.lexicon import Lexicon, load_entries

        entries = load_entries()
    except Exception as exc:
        pytest.skip(f"lexicon unavailable: {exc}")
    from zhuyin_ime.session import Engine
    from zhuyin_rescore.ngram import CharNgram

    return Engine(Lexicon(entries, "mixed"), CharNgram.load(NGRAM))


@pytest.fixture(autouse=True)
def learning(request):
    """Every test runs with learning on, as the server does, from an empty store."""
    if "engine" in request.fixturenames:
        from zhuyin_ime.userstore import UserStore

        request.getfixturevalue("engine").user = UserStore()


def type_keys(session, keys: str):
    from zhuyin_ime.session import Key

    st = None
    for ch in keys:
        st = session.process_key(Key(char=ch))
    return st


def test_typing_and_commit(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    # wo3 ming2 tian1 zai4 qu4 xue2 xiao4 on the Dai Chien layout
    st = type_keys(s, "ji3au/6wu0 y94fm4vm,6vul4")
    assert st.preedit == "我明天再去學校"
    st = s.process_key(Key(name="Return"))
    assert st.commit == "我明天再去學校" and st.preedit == ""
    assert s.history.endswith("我明天再去學校")  # no boundary: the next clause continues it


def type_syllables(session, syllables: list[str]):
    from zhuyin_rescore.zhuyin import syllable_keys

    keys = ""
    for syl in syllables:
        k, needs_space = syllable_keys(syl)
        keys += k + (" " if needs_space else "")
    return type_keys(session, keys)


def test_context_continues_after_enter(engine):
    """Text committed early with Enter is the context of the next syllables."""
    from zhuyin_ime.session import Key

    s = engine.new_session()
    st = type_syllables(s, ["ㄏㄨㄚˊ"])
    if st.preedit != "滑":
        st = s.process_key(Key(char=" "))  # pick it from the candidate window
        st = s.process_key(Key(char=str(st.candidates.index("滑") + 1)))
    assert s.process_key(Key(name="Return")).commit == "滑"
    assert type_syllables(s, ["ㄕㄨˇ"]).preedit == "鼠"


def test_line_boundaries_in_history(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_keys(s, "ji3")
    s.process_key(Key(name="Return"))
    assert s.history == "我"
    st = s.process_key(Key(name="Return"))  # nothing to commit: a new line or a sent message
    assert not st.handled and s.history == "我\n"
    s.process_key(Key(name="Return"))
    assert s.history == "我\n"  # one boundary is enough
    assert not s.process_key(Key(name="BackSpace")).handled
    assert s.history == "我\n"  # BackSpace in an empty message box deletes nothing


def test_backspace_and_cursor_keys_after_commit(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_keys(s, "ji3au/6wu0 ")
    s.process_key(Key(name="Return"))
    assert s.history == "我明天"
    assert not s.process_key(Key(name="BackSpace")).handled  # the application deletes it
    assert s.history == "我明"
    for name in ("Left", "Home", "Up", "Page_Down"):
        assert not s.process_key(Key(name=name)).handled
    assert s.history == "我明\n"  # the cursor moved away from the committed text


@pytest.mark.parametrize(
    "context, syllables, expected",
    [
        ("從", ["ㄋㄚˇ", "ㄌㄧˇ"], "哪裡"),
        ("我們約在", ["ㄋㄚˇ", "ㄌㄧˇ"], "哪裡"),
        ("", ["ㄋㄚˇ", "ㄅㄧㄢ"], "哪邊"),
        ("要坐", ["ㄋㄚˇ", "ㄅㄧㄢ"], "哪邊"),
        ("", ["ㄋㄚˇ", "ㄍㄜ˙"], "哪個"),
        ("有", ["ㄋㄚˇ", "ㄒㄧㄝ"], "哪些"),
        ("", ["ㄊㄚ", "ㄗㄞˋ", "ㄋㄚˇ", "ㄅㄧㄢ"], "他在哪邊"),
    ],
)
def test_tone_three_na_is_the_interrogative(engine, context, syllables, expected):
    s = engine.new_session()
    s.history = context
    assert type_syllables(s, syllables).preedit == expected


def test_na_without_tone_three_is_still_the_demonstrative(engine):
    s = engine.new_session()
    assert type_syllables(s, ["ㄋㄚˋ", "ㄌㄧˇ"]).preedit == "那裡"
    s = engine.new_session()
    s.history = "從"
    assert type_syllables(s, ["ㄋㄚ", "ㄌㄧˇ"]).preedit == "那裡"  # no tone typed: both match
    lex = engine.lexicon
    assert "那" in [p for p, _ in lex.lookup_span(("ㄋㄚ",))]
    assert "那" not in [p for p, _ in lex.lookup_span(("ㄋㄚˇ",))]
    assert lex.reading_matches("那裡", ("ㄋㄚˇ", "ㄌㄧˇ")) is False  # a mismatch window in the decoder
    # A word listed only with the excluded reading still matches without a tone.
    assert "哈瓦那" in [p for p, _ in lex.lookup_span(("ㄏㄚ", "ㄨㄚ", "ㄋㄚ"))]
    assert "哈瓦那" not in [p for p, _ in lex.lookup_span(("ㄏㄚ", "ㄨㄚ", "ㄋㄚˇ"))]


def test_toneless_typing(engine):
    s = engine.new_session()
    st = type_keys(s, "ji au/ wu0 y9 fm vm, vul ")
    assert st.preedit == "我明天再去學校"


def test_composing_shows_bopomofo_and_backspace(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    st = type_keys(s, "ji3a")
    assert st.preedit == "我ㄇ"
    st = s.process_key(Key(name="BackSpace"))
    assert st.preedit == "我"
    st = s.process_key(Key(name="BackSpace"))
    assert st.preedit == "" and st.handled
    st = s.process_key(Key(name="BackSpace"))
    assert not st.handled  # nothing left: let the application handle it


def test_typing_inserts_at_the_cursor(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_keys(s, "ji3au/6wu0 ")  # wo3 ming2 tian
    s.process_key(Key(name="Left"))
    s.process_key(Key(name="Left"))  # between wo and ming
    st = type_keys(s, "y9")  # zai, still being composed at the cursor
    assert st.preedit == "我ㄗㄞ明天" and st.cursor == 3
    st = s.process_key(Key(name="Left"))  # arrows wait until the syllable is finished
    assert st.handled and st.preedit == "我ㄗㄞ明天" and st.cursor == 3
    st = s.process_key(Key(char="4"))
    assert s.syllables == ["ㄨㄛˇ", "ㄗㄞˋ", "ㄇㄧㄥˊ", "ㄊㄧㄢ"]
    assert len(st.preedit) == 4 and st.cursor == 2
    st = s.process_key(Key(char=",", ctrl=True))  # punctuation lands at the cursor too
    assert s.syllables[2] == "，" and st.preedit[2] == "，" and st.cursor == 3
    st = s.process_key(Key(char="k", english=True))  # and English letters
    assert s.syllables[3] == "k" and st.preedit[3] == "k" and st.cursor == 4
    st = s.process_key(Key(name="BackSpace"))  # removes what was just inserted
    assert s.syllables == ["ㄨㄛˇ", "ㄗㄞˋ", "，", "ㄇㄧㄥˊ", "ㄊㄧㄢ"] and st.cursor == 3
    st = s.process_key(Key(name="Return"))
    assert len(st.commit) == 5 and st.commit[2] == "，" and st.preedit == ""


def test_insert_shifts_locks_after_the_cursor(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_keys(s, "au/6wu0 ")  # ming2 tian
    st = s.process_key(Key(name="Down"))  # phrases ending at the end
    assert "明天" in st.candidates
    s.process_key(Key(char=str(st.candidates.index("明天") + 1)))
    assert s.locks == {(0, 2): "明天"}
    s.process_key(Key(name="Home"))
    st = type_keys(s, "ji3")  # wo3 before the locked phrase
    assert s.locks == {(1, 3): "明天"} and st.preedit.endswith("明天") and st.cursor == 1
    s.process_key(Key(name="Right"))  # inside the locked phrase
    type_keys(s, "y94")
    # The picked characters stay picked on both sides of the new one.
    assert s.locks == {(1, 2): "明", (3, 4): "天"} and len(s.syllables) == 4 and s.cursor == 3


def test_candidate_window_locks_choice(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_keys(s, "ji3au/6wu0 y94")  # wo ming tian zai
    st = s.process_key(Key(name="Down"))  # cursor at end: phrases ending there
    assert st.candidates
    target = "在" if "在" in st.candidates else st.candidates[-1]
    while target not in st.candidates:
        st = s.process_key(Key(name="Down"))
    st = s.process_key(Key(char=str(st.candidates.index(target) + 1)))
    assert st.preedit.endswith(target) and not st.candidates


def test_punctuation_stays_in_preedit_until_enter(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_keys(s, "ji3")
    st = s.process_key(Key(char="<", shift=True))
    assert st.commit == "" and st.preedit == "我，"
    st = type_keys(s, "au/6wu0 ")
    assert st.preedit == "我，明天"
    st = s.process_key(Key(name="Return"))
    assert st.commit == "我，明天" and s.history.endswith("我，明天")


def test_ctrl_punctuation(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_keys(s, "ji3")
    st = s.process_key(Key(char=",", ctrl=True))
    assert st.handled and st.preedit == "我，"
    st = s.process_key(Key(char=".", ctrl=True))
    assert st.preedit == "我，。"
    assert not s.process_key(Key(char="c", ctrl=True)).handled  # other Ctrl chords pass through


def test_punctuation_finishes_the_syllable_being_composed(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_keys(s, "ji")  # wo, no tone key yet
    st = s.process_key(Key(char=",", ctrl=True))
    assert s.syllables == ["ㄨㄛ", "，"] and len(st.preedit) == 2 and st.preedit.endswith("，")


def test_candidates_before_trailing_punctuation(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_keys(s, "ji3au/6wu0 ")
    s.process_key(Key(char=",", ctrl=True))
    st = s.process_key(Key(name="Down"))  # phrases ending before the comma
    assert "明天" in st.candidates and st.highlight == 0
    # Walk the highlight to a one character alternative for the last syllable.
    target = next(p for _, _, p in s.cand_items if len(p) == 1 and p != "天")
    while st.candidates[st.highlight] != target:
        st = s.process_key(Key(name="Down"))
    st = s.process_key(Key(name="Return"))
    assert st.preedit == "我明" + target + "，" and not st.candidates and st.commit == ""


def test_candidate_highlight_moves_and_turns_pages(engine):
    from zhuyin_ime.session import PAGE_SIZE, Key

    s = engine.new_session()
    type_keys(s, "ji3au/6wu0 g ")  # wo ming tian shi, the last one without a tone
    st = s.process_key(Key(name="Down"))
    assert st.pages > 2 and st.highlight == 0
    st = s.process_key(Key(name="Down"))
    assert (st.page, st.highlight) == (0, 1)
    st = s.process_key(Key(name="Up"))
    st = s.process_key(Key(name="Up"))  # past the top: last item of the last page
    assert st.page == st.pages - 1 and st.highlight == len(st.candidates) - 1
    st = s.process_key(Key(name="Down"))  # past the bottom: first item of the first page
    assert (st.page, st.highlight) == (0, 0)
    for _ in range(PAGE_SIZE):
        st = s.process_key(Key(name="Down"))
    assert (st.page, st.highlight) == (1, 0)
    st = s.process_key(Key(char=" "))
    assert st.page == 2 % st.pages and st.highlight == 0
    picked = st.candidates[0]
    st = s.process_key(Key(name="Return"))
    assert st.preedit.endswith(picked) and not st.candidates and st.commit == ""


def test_rerank_applies_only_to_current_input(engine):
    s = engine.new_session()
    type_keys(s, "ji au/ wu0 ")
    req = s.rerank_request()
    assert req is not None
    key, _, kbest, syllables = req
    assert len(syllables) == 3 and len(kbest) > 10  # the decoder now keeps a deep list
    st = s.apply_choice(key, kbest[1].text)
    assert st is not None and st.preedit == kbest[1].text
    type_keys(s, "y9 ")
    assert s.apply_choice(key, kbest[1].text) is None  # stale


def test_pool_policy():
    from zhuyin_ime.pool import OPEN, TONED, PoolBuilder, typed_with_tones

    assert typed_with_tones(["ㄨㄛˇ", "ㄇㄧㄥˊ", "ㄊㄧㄢ"])
    assert not typed_with_tones(["ㄨㄛ", "ㄇㄧㄥ", "ㄊㄧㄢ"])
    texts = [f"t{i}" for i in range(40)]
    builder = PoolBuilder()
    assert builder.build(texts, ["ㄨㄛ", "ㄇㄧㄥ"]) == (OPEN, texts[:30])
    assert builder.build(texts, ["ㄨㄛˇ", "ㄇㄧㄥˊ"]) == (TONED, texts[:30])
    # Boundary: half the syllables marked counts as typed with tones.
    assert typed_with_tones(["ㄨㄛˇ", "ㄇㄧㄥ"])
    assert not typed_with_tones(["ㄨㄛ"])
    # libchewing candidates may not read a character with an excluded reading.
    assert builder.uses_excluded("那裡", ["ㄋㄚˇ", "ㄌㄧˇ"])
    assert not builder.uses_excluded("哪裡", ["ㄋㄚˇ", "ㄌㄧˇ"])
    assert not builder.uses_excluded("那裡", ["ㄋㄚˋ", "ㄌㄧˇ"])
    assert not builder.uses_excluded("那裡", ["ㄋㄚ", "ㄌㄧˇ"])


def test_rerank_per_segment_survives_typing_after_punctuation(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_keys(s, "ji au/ wu0 ")
    s.process_key(Key(char=",", ctrl=True))
    key, _, kbest, syllables = s.rerank_request()
    assert len(syllables) == 3
    st = s.apply_choice(key, kbest[1].text)
    assert st.preedit == kbest[1].text + "，"
    assert s.apply_choice(key, kbest[2].text) is None  # already scored
    st = type_keys(s, "y9 ")
    assert st.preedit.startswith(kbest[1].text + "，")  # the first segment keeps its choice
    key2, context, _, syllables2 = s.rerank_request()
    assert syllables2 == ["ㄗㄞ"] and context.endswith(kbest[1].text + "，")


def test_arrow_and_page_keys_never_commit(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    assert not s.process_key(Key(name="Up")).handled  # nothing typed: the application gets it
    type_keys(s, "ji3au/6wu0 ")
    for name in ("Up", "Page_Up", "Page_Down"):
        st = s.process_key(Key(name=name))
        assert st.handled and st.commit == "" and st.preedit == "我明天" and not st.candidates
    st = type_keys(s, "a")  # a syllable still being composed
    for name in ("Down", "Up"):
        st = s.process_key(Key(name=name))
        assert st.handled and st.commit == "" and st.preedit == "我明天ㄇ" and not st.candidates


def test_english_mode(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    assert not s.process_key(Key(char="a", english=True)).handled  # empty preedit: the application types it
    type_keys(s, "ji3")
    for ch in "OK ":
        st = s.process_key(Key(char=ch, shift=ch != " ", english=True))
    assert st.handled and st.preedit == "我OK " and st.commit == ""  # joins the preedit
    assert not s.process_key(Key(char=",", ctrl=True, english=True)).handled  # Ctrl chords pass through
    st = s.process_key(Key(name="BackSpace", english=True))
    assert st.preedit == "我OK"
    st = type_keys(s, "au/6")  # back in Chinese mode: ming2 after the English text
    assert st.preedit.startswith("我OK") and len(st.preedit) == 4
    preedit = st.preedit
    st = s.process_key(Key(name="Return", english=True))
    assert st.commit == preedit and st.preedit == ""


def test_rerank_choice_outside_kbest_and_rejected_choices(engine):
    s = engine.new_session()
    type_keys(s, "ji au/ wu0 ")
    key, _, kbest, _ = s.rerank_request()
    assert s.apply_choice(key, "XY") is None  # wrong length: rejected
    assert s.rerank_request() is None  # but marked as scored, so it is not requested again
    type_keys(s, "y9 ")
    key, _, kbest, _ = s.rerank_request()
    other = "ABCD"  # e.g. a libchewing candidate that is not in the decoder k-best
    assert other not in {d.text for d in kbest}
    st = s.apply_choice(key, other)
    assert st is not None and st.preedit == other


def test_reranker_never_changes_a_picked_phrase(engine):
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_syllables(s, ["ㄉㄢˋ", "ㄨㄛˇ"])
    for picked in ("彈", "蛋", "彈"):  # also when picked again
        s.process_key(Key(name="Home"))
        st = s.process_key(Key(name="Down"))
        while picked not in st.candidates:
            st = s.process_key(Key(name="Page_Down"))
        st = s.process_key(Key(char=str(st.candidates.index(picked) + 1)))
        assert st.preedit[0] == picked
        key = s.rerank_request()[0]
        assert s.apply_choice(key, "但我") is None
        assert s.text[0] == picked


@pytest.mark.parametrize("pick", [False, True])
@pytest.mark.parametrize(
    "keys, mark",
    [
        ([{"char": "<", "shift": True}], "，"),
        ([{"char": ",", "ctrl": True}], "，"),
        ([{"char": ",", "english": True}], ","),
        ([{"char": c, "english": True} for c in "ok"], "ok"),
    ],
)
@pytest.mark.parametrize("ctrl", [False, True])
def test_enter_after_a_mark_commits(engine, pick, keys, mark, ctrl):
    """Enter after punctuation or English text is ours, also while Ctrl is
    still down from Ctrl+comma: passed on, it would send the message."""
    from zhuyin_ime.session import Key

    engine.user.learn([("你好", ("ㄋㄧˇ", "ㄏㄠˇ"), "")])
    s = engine.new_session()
    type_keys(s, "su3cl3")
    if pick:
        s.process_key(Key(name="Down"))
        s.process_key(Key(char="1"))
    for k in keys:
        s.process_key(Key(**k))
    st = s.process_key(Key(name="Return", ctrl=ctrl))
    assert st.handled and st.commit == "你好" + mark and not st.preedit
    s.process_key(Key(**keys[0]))  # a mark on its own; English goes straight to the application
    assert s.process_key(Key(name="Return")).handled is (mark == "，")
    assert not s.process_key(Key(name="Return", ctrl=ctrl)).handled  # nothing left: for the application


def test_a_learning_error_does_not_lose_the_text(engine, monkeypatch):
    from zhuyin_ime.session import Key

    monkeypatch.setattr(engine.user, "used", lambda *a: 1 / 0)
    s = engine.new_session()
    type_keys(s, "su3cl3")
    assert s.process_key(Key(name="Return")).commit == "你好"
