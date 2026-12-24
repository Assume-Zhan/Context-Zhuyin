import pytest

from zhuyin_ime.userstore import UserStore

DAN = ("ㄉㄢˋ",)


def bonus(store, phrase, reading, left=""):
    learned = store.matches(reading).get(phrase)
    return learned.bonus(left) if learned else 0.0


def test_store_survives_a_restart_and_is_private(tmp_path):
    path = tmp_path / "user" / "picks.json"
    store = UserStore(path)
    store.learn([("但", DAN, "這是一個不錯的東西")])
    again = UserStore(path)
    assert (
        bonus(again, "但", DAN, "東西") == pytest.approx(bonus(store, "但", DAN, "東西"), 0.01)
        and again.counts
    )
    assert again.matches(("ㄉㄢ",)) and not again.matches(("ㄉㄢˇ",))  # no tone typed: any tone
    assert path.stat().st_mode & 0o077 == 0
    assert "東西" in path.read_text() and "的東" not in path.read_text()  # two characters, no more


def test_repeated_picks_grow_and_a_changed_mind_wins():
    store = UserStore()
    r = ("ㄍㄨㄥ", "ㄕˋ")
    store.learn([("公式", r, "")])
    once = bonus(store, "公式", r)
    store.learn([("公式", r, "")])
    assert bonus(store, "公式", r) > once
    store.learn([("公事", r, "")])
    store.learn([("公事", r, "")])
    assert bonus(store, "公事", r) > bonus(store, "公式", r)


def test_a_character_is_learned_for_its_place():
    store = UserStore()
    for _ in range(5):
        store.learn([("淡", DAN, "顏色")])
    assert bonus(store, "淡", DAN, "這顏色") > bonus(store, "淡", DAN, "角色") > 0  # same two, same one
    assert bonus(store, "淡", DAN, "雞") == bonus(store, "淡", DAN, "") == 0
    store.learn([("但", DAN, "顏色")])  # one pick changes a mind, but only here
    assert bonus(store, "但", DAN, "顏色") > bonus(store, "淡", DAN, "顏色")
    # Picked in several places: a habit, unless another character is as common.
    for left in ("天空", "味道", "口味"):
        store.learn([("淡", DAN, left)])
    assert bonus(store, "淡", DAN, "雞") > 0
    for left in ("可是", "不錯", "很好"):
        store.learn([("但", DAN, left)])
    assert bonus(store, "淡", DAN, "雞") == 0


def test_picks_fade_unless_still_used():
    now = [0.0]
    store = UserStore(clock=lambda: now[0])
    r = ("ㄧˋ", "ㄧˋ")
    store.learn([("異議", r, "")])
    first = bonus(store, "異議", r)
    now[0] = 30 * 86400.0
    assert 0.6 * first < bonus(store, "異議", r) < first
    store.used("有異議", ["ㄧㄡˇ", *r])
    assert bonus(store, "異議", r) == first
    now[0] += 400 * 86400.0
    store.learn([("但", DAN, "")])
    assert not store.matches(r)


def test_version_one_file_is_read(tmp_path):
    path = tmp_path / "picks.json"
    path.write_text('{"version": 1, "entries": [["但", ["ㄉㄢˋ"], 1.0], ["異議", ["ㄧˋ", "ㄧˋ"], 1.0]]}')
    store = UserStore(path)
    assert bonus(store, "但", DAN, "雞") > 0 and bonus(store, "異議", ("ㄧˋ", "ㄧˋ")) > 0
    assert path.exists()


def test_unreadable_store_is_kept_aside(tmp_path):
    path = tmp_path / "picks.json"
    path.write_text("not json")
    store = UserStore(path)
    assert store.counts == {} and (tmp_path / "picks.bad").read_text() == "not json"
    store.learn([("但", DAN, "")])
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


def test_a_picked_character_returns_in_its_place_only(engine):
    """Also when the place was committed before: the text before comes from the history."""
    from test_ime_session import type_syllables
    from zhuyin_ime.session import Key

    def typed_after(left):
        s = engine.new_session()
        s.history = left
        return s, type_syllables(s, ["ㄗㄞˋ"]).preedit

    plain = {left: typed_after(left)[1] for left in ("我們明天", "他說")}
    s, shown = typed_after("我們明天")
    other = "再" if shown == "在" else "在"
    s.process_key(Key(name="Down"))
    index = next(i for i, x in enumerate(s.cand_items) if x[2] == other)
    for _ in range(index):
        s.process_key(Key(name="Down"))
    s.process_key(Key(name="Return"))
    assert s.process_key(Key(name="Return")).commit == other
    assert typed_after("我們明天")[1] == other
    assert typed_after("他說")[1] == plain["他說"]


def test_reranker_is_asked_only_when_unsure(shared):
    from test_ime_session import type_syllables
    from zhuyin_ime.session import Engine

    engine = Engine(*shared, user=UserStore(), always_toned=True, gate_margin=5.0)
    s = engine.new_session()
    sure = ["ㄨㄛˇ", "ㄇㄣ˙", "ㄇㄧㄥˊ", "ㄊㄧㄢ"]
    type_syllables(s, sure)
    kbest = s.segments[s.segment_keys[0]].kbest
    assert kbest[0].score - kbest[1].score >= 5.0
    assert s.skip_confident() == 1 and s.rerank_request() is None
    engine.user.learn([(kbest[0].text, tuple(sure), "")])  # the lead may now come from learning
    s = engine.new_session()
    type_syllables(s, sure)
    assert s.skip_confident() == 0 and s.rerank_request() is not None
    s = engine.new_session()
    type_syllables(s, ["ㄊㄚ", "ㄗㄞˋ"])
    assert s.skip_confident() == 0 and s.rerank_request() is not None


def test_always_toned_reads_space_as_tone_one(shared):
    from zhuyin_ime.pool import TONED, PoolBuilder
    from zhuyin_ime.session import Engine

    s = Engine(*shared, always_toned=True).new_session()
    assert s._types_tones(["ㄊㄚ", "ㄕㄨㄛ", "ㄊㄚ", "ㄔ"])
    assert PoolBuilder().build(["他說"], ["ㄊㄚ", "ㄕㄨㄛ"], toned=True)[0] == TONED
