import pytest

from zhuyin_ime.userstore import UserStore


def test_store_survives_a_restart_and_is_private(tmp_path):
    path = tmp_path / "user" / "picks.json"
    store = UserStore(path)
    store.learn([("但", ("ㄉㄢˋ",))])
    again = UserStore(path)
    assert again.bonuses(("ㄉㄢˋ",)) == store.bonuses(("ㄉㄢˋ",)) != {}
    assert again.bonuses(("ㄉㄢ",)) and not again.bonuses(("ㄉㄢˇ",))  # no tone typed: any tone
    assert path.stat().st_mode & 0o077 == 0


def test_repeated_picks_grow_and_a_changed_mind_wins():
    store = UserStore()
    r = ("ㄍㄨㄥ", "ㄕˋ")
    store.learn([("公式", r)])
    once = store.bonuses(r)["公式"]
    store.learn([("公式", r)])
    assert store.bonuses(r)["公式"] > once
    store.learn([("公事", r)])
    store.learn([("公事", r)])
    assert store.bonuses(r)["公事"] > store.bonuses(r)["公式"]


def test_unreadable_store_is_kept_aside(tmp_path):
    path = tmp_path / "picks.json"
    path.write_text("not json")
    store = UserStore(path)
    assert store.counts == {} and (tmp_path / "picks.bad").read_text() == "not json"
    store.learn([("但", ("ㄉㄢˋ",))])
    assert UserStore(path).counts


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


@pytest.fixture
def engine(shared):
    from zhuyin_ime.session import Engine

    return Engine(*shared, user=UserStore())


def type_and_pick(s, syllables, start, phrase):
    """Type, move the cursor to start and pick phrase there."""
    from test_ime_session import type_syllables
    from zhuyin_ime.session import Key

    type_syllables(s, syllables)
    s.process_key(Key(name="Home"))
    for _ in range(start):
        s.process_key(Key(name="Right"))
    st = s.process_key(Key(name="Down"))
    for _ in range(st.pages):
        if phrase in st.candidates:
            return s.process_key(Key(char=str(st.candidates.index(phrase) + 1)))
        st = s.process_key(Key(name="Page_Down"))
    raise AssertionError(f"{phrase} is not a candidate")


@pytest.mark.parametrize(
    "syllables, start, phrase",
    [(["ㄍㄨㄥ", "ㄕˋ"], 0, "攻勢"), (["ㄧˋ", "ㄧˋ"], 0, "異議"), (["ㄕˋ", "ㄌㄧˋ"], 0, "視力")],
)
def test_picks_are_learned_on_commit_only(engine, syllables, start, phrase):
    from test_ime_session import type_syllables
    from zhuyin_ime.session import Key

    s = engine.new_session()
    before = type_syllables(s, syllables).preedit
    s.process_key(Key(name="Escape"))
    assert before != phrase
    type_and_pick(s, syllables, start, phrase)
    s.process_key(Key(name="Escape"))  # dropped: nothing learned
    assert not engine.user.counts
    for _ in range(3):
        type_and_pick(s, syllables, start, phrase)
        s.process_key(Key(name="Return"))
        s.process_key(Key(name="Return"))
    assert type_syllables(engine.new_session(), syllables).preedit == phrase


def test_a_name_picked_by_character_becomes_a_phrase(engine):
    from test_ime_session import type_syllables
    from zhuyin_ime.session import Key

    syllables = ["ㄔㄣˊ", "ㄩˋ", "ㄐㄧㄝˊ"]
    s = engine.new_session()
    for _ in range(3):
        type_and_pick(s, syllables, 0, "陳")
        for ch in "鈺婕":
            st = s.process_key(Key(name="Down"))
            while ch not in st.candidates:
                st = s.process_key(Key(name="Page_Down"))
            st = s.process_key(Key(char=str(st.candidates.index(ch) + 1)))
        assert st.preedit == "陳鈺婕"
        s.process_key(Key(name="Return"))
        s.process_key(Key(name="Return"))
    assert type_syllables(engine.new_session(), syllables).preedit == "陳鈺婕"


def test_rare_readings_do_not_borrow_the_common_ones(shared):
    """General property over the dictionary, not a list of cases: characters
    almost never read as typed must not lead for any frequent syllable."""
    from zhuyin_ime.session import Engine

    lexicon, ngram = shared
    engine = Engine(lexicon, ngram)
    chars = sorted(lexicon.char_readings, key=lambda c: -ngram.score_text(c, end=False))[:400]
    syllables = {max(r, key=r.get) for r in (lexicon.char_readings[c] for c in chars)}
    decoder = engine.new_session().decoder
    bad = []
    for syl in sorted(syllables):
        best = decoder.decode([syl], history="十", k=1)[0].text
        if lexicon.reading_logp(best, (syl,)) < -3.5:
            bad.append((syl, best))
    assert not bad


def test_reranked_text_stays_while_typing_and_picking(engine):
    from test_ime_session import type_keys, type_syllables
    from zhuyin_ime.session import Key

    s = engine.new_session()
    type_syllables(s, ["ㄊㄚ", "ㄗㄞˋ", "ㄐㄧㄚ"])
    key, _, kbest, _ = s.rerank_request()
    chosen = next(d.text for d in kbest if d.text != s.text and d.score > kbest[0].score - 2)
    s.apply_choice(key, chosen)
    assert s._state().preedit == chosen
    st = type_and_pick_last(s, Key)
    assert st.preedit[:2] == chosen[:2]
    assert type_keys(s, "a").preedit.startswith(chosen[:2])


def type_and_pick_last(s, key_type):
    s.process_key(key_type(name="Down"))
    index = next(i for i, x in enumerate(s.cand_items) if len(x[2]) == 1)
    for _ in range(index):
        s.process_key(key_type(name="Down"))
    return s.process_key(key_type(name="Return"))
