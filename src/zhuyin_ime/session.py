"""IME session state machine, independent of any input method framework.

A session holds the syllables typed so far, the syllable being composed,
the cursor, the phrases the user picked (locked spans), the candidate window
and the committed history used as LM context. Punctuation, and letters typed
in English mode while there is a preedit, stay in the preedit like syllables
until Enter, so earlier choices remain editable; they split the input into
segments that are decoded separately, each with the text before it as
context. New syllables and literals are inserted at the cursor, so earlier
text can be fixed before Enter. After every change the beam decoder updates
the segment being typed and the 1-best is shown right away; an optional LM
reranker can later pick a better candidate for a segment (apply_choice), as
long as that segment has not changed in the meantime.
"""

from __future__ import annotations

import traceback
from collections import deque
from dataclasses import asdict, dataclass, field

from zhuyin_ime.composer import TONE_KEYS, Composer
from zhuyin_ime.memory import TextMemory
from zhuyin_ime.userstore import MAX_PHRASE, UserStore
from zhuyin_rescore.beam import BeamDecoder, Decoded, Weights, keeps_locks
from zhuyin_rescore.lexicon import Lexicon
from zhuyin_rescore.ngram import CharNgram
from zhuyin_rescore.zhuyin import SYMBOLS, has_tone

# Shifted or unused keys that type full width punctuation.
PUNCTUATION = {
    "<": "，", ">": "。", "?": "？", "!": "！", ":": "：", '"': "；", "'": "、",
    "[": "「", "]": "」", "{": "『", "}": "』", "\\": "、", "(": "（", ")": "）", "~": "～",
}  # fmt: skip
# With Ctrl held, keys that are bopomofo symbols on the Dai Chien layout type
# punctuation too (Ctrl+, for a comma without reaching for Shift).
CTRL_PUNCTUATION = {",": "，", ".": "。", ";": "；", **PUNCTUATION}
PAGE_SIZE = 9
HISTORY_CHARS = 200
MAX_SYLLABLES = 40
# A segment that extends one with a reranked text keeps that text as its
# prefix unless the decoder now prefers another by more than this.
KEEP_MARGIN = 3.0
# Tuned with scripts/tune_ime_decoder.py (docs/ime.md, Readings).
IME_WEIGHTS = Weights(prior=0.3, edge=-1.0, mismatch=-3.0, reading=1.0, tone1=5.0, fresh=2.0)


@dataclass
class Key:
    char: str = ""  # the character the key produces, "" for special keys
    name: str = ""  # special keys: Return, BackSpace, Delete, Escape, Left, Right, Up, Down, ...
    shift: bool = False
    ctrl: bool = False
    alt: bool = False
    english: bool = False  # typed in English mode (the front end toggles it with Shift)


@dataclass
class State:
    """What a front end needs to draw after a key."""

    handled: bool
    commit: str = ""
    preedit: str = ""
    cursor: int = 0
    candidates: list[str] = field(default_factory=list)
    highlight: int = 0
    page: int = 0
    pages: int = 0
    version: int = 0
    seq: int = 0  # set by the server: order in which the states were made

    def to_json(self) -> dict:
        return asdict(self)


@dataclass
class Segment:
    """Decoder k-best of one run of syllables between punctuation marks."""

    kbest: list[Decoded]
    chosen: str | None = None  # the reranker's choice, may come from outside kbest
    seen: bool = False  # already scored by the reranker
    toned: bool = False  # decoded as typed with tone marks

    def text(self) -> str:
        """The candidate shown in the preedit."""
        if self.chosen is not None:
            return self.chosen
        return self.kbest[0].text if self.kbest else ""


def is_literal(token: str) -> bool:
    """True for punctuation or English text in the preedit, False for a syllable."""
    return token[0] not in SYMBOLS


class Engine:
    """Shared, read only resources; one Session per input context."""

    def __init__(
        self,
        lexicon: Lexicon,
        ngram: CharNgram,
        weights: Weights | None = None,
        beam: int = 32,
        k: int = 30,
        user: UserStore | None = None,
        always_toned: bool = False,
        gate_margin: float | None = None,
        memory: TextMemory | None = None,
        context_chars: int = 64,
    ):
        """user: phrases learned from picks; None turns learning off.
        always_toned: the user always types tones, so Space is tone 1;
        otherwise this is guessed from what was typed.
        gate_margin: do not ask the reranker about a segment whose best
        decoder candidate leads the second by this much; None: always ask.
        memory: recent text for the model led mode.
        context_chars: characters of the text before a segment that the
        decoder and the reranker are given (the session keeps HISTORY_CHARS)."""
        if lexicon.condition != "mixed":
            raise ValueError("the IME needs a lexicon built with condition='mixed'")
        self.lexicon = lexicon
        self.ngram = ngram
        self.weights = weights or IME_WEIGHTS
        self.beam = beam
        self.k = k
        self.user = user
        self.always_toned = always_toned
        self.gate_margin = gate_margin
        self.memory = memory
        self.context_chars = min(context_chars, HISTORY_CHARS)

    def model_led(self) -> bool:
        return self.memory is not None and self.memory.enabled

    def valid_syllable(self, syllable: str) -> bool:
        return bool(self.lexicon.lookup_span((syllable,), 1))

    def new_session(self) -> Session:
        return Session(self)


class Session:
    def __init__(self, engine: Engine):
        self.engine = engine
        self.decoder = BeamDecoder(
            engine.lexicon, engine.ngram, beam=engine.beam, weights=engine.weights, user=engine.user
        )
        # Whether the last syllables were typed with a tone mark.
        self.tone_habit: deque[bool] = deque(maxlen=40)
        self.composer = Composer(is_valid=engine.valid_syllable)
        # Syllables, plus the punctuation marks typed between them (one
        # preedit character each, so positions index both).
        self.syllables: list[str] = []
        self.locks: dict[tuple[int, int], str] = {}
        self.cursor = 0
        self.history = ""
        self.private = False  # a password field or similar: learn and record nothing
        self.version = 0
        # Segments of the current input by (context, syllables, relative
        # locks); kept across keys so only the segment being typed is decoded.
        self.segments: dict[tuple, Segment] = {}
        self.segment_keys: list[tuple] = []
        self.text = ""
        self.cand_items: list[tuple[int, int, str]] = []
        self.cand_page = 0
        self.cand_cursor = 0

    # ------------------------------------------------------------------ helpers
    def _text(self) -> str:
        return self.text

    def _decode(self) -> None:
        self.version += 1
        self._rebuild()

    def _rebuild(self) -> None:
        """Decode each segment with the text before it as context; segments
        whose context, syllables and locks are unchanged are reused."""
        segments, keys, text = {}, [], ""
        n = len(self.syllables)
        start = 0
        for i in range(n + 1):
            if i < n and not is_literal(self.syllables[i]):
                continue
            if i > start:
                locks = tuple(
                    sorted(
                        (s - start, e - start, p) for (s, e), p in self.locks.items() if start <= s < e <= i
                    )
                )
                context = (self.history + text)[-self.engine.context_chars :]
                syls = self.syllables[start:i]
                key = (context, tuple(syls), locks)
                seg = self.segments.get(key)
                if seg is None:
                    toned = self._types_tones(syls)
                    kbest = self.decoder.decode(
                        syls, history=context, k=self.engine.k, locks=list(locks), toned=toned
                    )
                    seg = Segment(kbest, chosen=self._carry(syls, locks, kbest, len(keys)), toned=toned)
                segments[key] = seg
                keys.append(key)
                text += seg.text() or "".join(key[1])
            if i < n:
                text += self.syllables[i]
            start = i + 1
        self.segments, self.segment_keys, self.text = segments, keys, text

    def _types_tones(self, syllables: list[str]) -> bool:
        """Whether unmarked syllables here mean tone 1: the segment has its
        share of tone marks, or is too short to tell and the user typed them
        so far (about a quarter of all syllables are tone 1)."""
        if self.engine.always_toned:
            return True
        marks = sum(has_tone(s) for s in syllables)
        if marks or len(syllables) > 3:
            return marks * 3 >= len(syllables)
        return len(self.tone_habit) >= 8 and sum(self.tone_habit) * 2 >= len(self.tone_habit)

    def _carry(self, syllables: list[str], locks: tuple, kbest: list[Decoded], index: int) -> str | None:
        """Text to keep from the segment that was here before the last key,
        so that a reranked choice does not flip back to the decoder's until
        the reranker has run again."""
        if index >= len(self.segment_keys) or not kbest:
            return None
        old_key = self.segment_keys[index]
        old = self.segments.get(old_key)
        n = len(old_key[1])
        if old is None or old.chosen is None or list(old_key[1]) != syllables[:n]:
            return None
        text = old.chosen
        for s, e, phrase in locks:
            if e <= n:
                text = text[:s] + phrase + text[e:]
        if n == len(syllables):
            return text  # only a pick or the text before it changed
        for d in kbest:
            if d.score < kbest[0].score - KEEP_MARGIN:
                break
            if d.text.startswith(text):
                return d.text
        return None

    def _state(self, handled: bool = True, commit: str = "") -> State:
        text = self._text() if self.syllables else ""
        composing = self.composer.text()
        pos = min(self.cursor, len(text))  # one preedit character per syllable or literal
        preedit = text[:pos] + composing + text[pos:]
        st = State(
            handled=handled, commit=commit, preedit=preedit, cursor=pos + len(composing), version=self.version
        )
        if self.cand_items:
            st.candidates = [p for _, _, p in self._page_items(self.cand_page)]
            st.highlight, st.page, st.pages = self.cand_cursor, self.cand_page, self._pages()
        return st

    def _commit_all(self) -> str:
        """Commit the preedit. The history continues across commits, Enter
        included: text committed early is the context of what follows."""
        text = self._text() if self.syllables else ""
        try:
            if not self.private:
                self._learn(text)
                if self.engine.memory is not None:
                    self.engine.memory.add(text, self.history)
        except Exception:  # learning must never cost the user the text
            traceback.print_exc()
        self.history = (self.history + text)[-HISTORY_CHARS:]
        self.syllables, self.locks, self.cursor = [], {}, 0
        self.composer.clear()
        self.cand_items = []
        self._decode()
        return text

    def set_private(self, private: bool) -> None:
        """Entering or leaving a private field: text of one side must not
        become the context, or the learned place, of the other."""
        if private != self.private:
            self.private, self.history = private, ""

    def _learn(self, text: str) -> None:
        """Remember the picks in the committed text. Adjacent picks (a name
        picked character by character) are one phrase; its single characters
        say nothing on their own."""
        if self.engine.user is None or not text:
            return
        self.engine.user.used(text, self.syllables, self.history)
        if not self.locks:
            return
        runs: list[list[tuple[int, int]]] = []
        for span in sorted(self.locks):
            if runs and runs[-1][-1][1] == span[0]:
                runs[-1].append(span)
            else:
                runs.append([span])
        found = set()
        for run in runs:
            start, end = run[0][0], run[-1][1]
            if len(run) == 1 or end - start > MAX_PHRASE:
                found.update(run)
            else:
                found.add((start, end))
                found.update((s, e) for s, e in run if e - s > 1)
        self.engine.user.learn(
            [(text[s:e], tuple(self.syllables[s:e]), self.history + text[:s]) for s, e in sorted(found)]
        )

    def _end_line(self) -> None:
        """Record a boundary in the history: Enter with nothing to commit
        ends a line or sends a message, and a cursor key moves the cursor
        away from the end of the committed text, so neither should be read
        as the start of what is typed next."""
        if self.history and not self.history.endswith("\n"):
            self.history = (self.history + "\n")[-HISTORY_CHARS:]
            if self.engine.memory is not None and not self.private:
                self.engine.memory.end_line()

    def _busy(self) -> bool:
        return bool(self.syllables) or not self.composer.empty()

    # ---------------------------------------------------------------- candidates
    def _pages(self) -> int:
        return max((len(self.cand_items) + PAGE_SIZE - 1) // PAGE_SIZE, 1)

    def _page_items(self, page: int) -> list[tuple[int, int, str]]:
        return self.cand_items[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]

    def _open_candidates(self) -> State:
        """Phrases starting at the cursor, or ending at the end of the input
        (before any trailing punctuation), within one segment."""
        n = len(self.syllables)
        if self.cursor < n:
            if is_literal(self.syllables[self.cursor]):
                return self._state()
            end = self.cursor
            while end < n and not is_literal(self.syllables[end]):
                end += 1
            spans = [(self.cursor, self.cursor + n_syl) for n_syl in range(min(6, end - self.cursor), 0, -1)]
        else:
            end = n
            while end > 0 and is_literal(self.syllables[end - 1]):
                end -= 1
            start = end
            while start > 0 and not is_literal(self.syllables[start - 1]):
                start -= 1
            spans = [(end - length, end) for length in range(min(6, end - start), 0, -1)]
        items, seen = [], set()
        for s, e in spans:
            for phrase in self._span_candidates(tuple(self.syllables[s:e]), self.history + self.text[:s]):
                if (s, e, phrase) not in seen:
                    seen.add((s, e, phrase))
                    items.append((s, e, phrase))
        self.cand_items, self.cand_page, self.cand_cursor = items, 0, 0
        return self._state()

    def _span_candidates(self, span: tuple[str, ...], left: str = "") -> list[str]:
        """Phrases learned for this place (left: the text before it) first,
        then the dictionary by frequency and reading."""
        w = self.engine.weights
        lex = self.engine.lexicon
        matches = self.engine.user.matches(span) if self.engine.user is not None else {}
        learned = {p: b for p, m in matches.items() if (b := m.bonus(left)) > 0}
        tone1 = w.tone1 if self._types_tones(list(span)) else 0.0

        def rank(item: tuple[str, int]) -> float:
            return -lex.log_prior(item[1]) - w.reading * lex.reading_logp(item[0], span, tone1)

        hits = lex.lookup_span(span)
        if w.reading:
            hits = sorted(hits, key=rank)
        first = sorted(learned, key=lambda p: -learned[p])
        return first + [p for p, _ in hits if p not in learned]

    def _drop_from_locks(self, start: int, end: int) -> None:
        """Release start to end; what is left of a cut phrase stays picked."""
        kept = {}
        for (s, e), p in self.locks.items():
            if s < min(e, start):
                kept[(s, min(e, start))] = p[: min(e, start) - s]
            if max(s, end) < e:
                kept[(max(s, end), e)] = p[max(s, end) - s :]
        self.locks = kept

    def _pick(self, index: int) -> State:
        pos = self.cand_page * PAGE_SIZE + index
        if pos >= len(self.cand_items):
            return self._state()
        s, e, phrase = self.cand_items[pos]
        self._drop_from_locks(s, e)
        self.locks[(s, e)] = phrase
        self.cursor = min(e, len(self.syllables))
        self.cand_items = []
        self._decode()
        return self._state()

    def _candidate_key(self, key: Key) -> State:
        """Digits pick from the page; Up and Down move the highlight (and
        turn the page at its ends), Enter picks the highlighted candidate."""
        pages = self._pages()
        if key.char and key.char in "123456789":
            return self._pick(int(key.char) - 1)
        if key.name == "Return":
            return self._pick(self.cand_cursor)
        if key.name == "Down":
            if self.cand_cursor + 1 < len(self._page_items(self.cand_page)):
                self.cand_cursor += 1
            else:
                self.cand_page, self.cand_cursor = (self.cand_page + 1) % pages, 0
        elif key.name == "Up":
            if self.cand_cursor > 0:
                self.cand_cursor -= 1
            else:
                self.cand_page = (self.cand_page - 1) % pages
                self.cand_cursor = len(self._page_items(self.cand_page)) - 1
        elif key.name == "Page_Down" or key.char == " ":
            self.cand_page, self.cand_cursor = (self.cand_page + 1) % pages, 0
        elif key.name == "Page_Up":
            self.cand_page, self.cand_cursor = (self.cand_page - 1) % pages, 0
        elif key.name == "Escape":
            self.cand_items = []
        return self._state()

    # ---------------------------------------------------------------- key input
    def process_key(self, key: Key) -> State:
        table = CTRL_PUNCTUATION if key.ctrl else PUNCTUATION
        mark = "" if key.alt or key.english else table.get(key.char, "")
        # Ctrl may still be down from Ctrl+, when Enter follows quickly; the
        # application would take Ctrl+Enter as "send" and miss the preedit.
        enter = key.name == "Return" and not key.alt and self._busy()
        if (key.ctrl or key.alt) and not mark and not enter:
            return State(handled=False, preedit=self._state().preedit, version=self.version)
        if self.cand_items:
            return self._candidate_key(key)

        ch, name = key.char, key.name
        if key.english and ch:
            # English mode: text goes to the application, or into the preedit while it has text.
            if not self._busy():
                return State(handled=False, version=self.version)
            return self._add_literal(ch)
        if mark:  # before the symbol keys: Ctrl+, is a comma, not the symbol on that key
            return self._add_literal(mark)
        if ch and Composer.handles(ch) and not key.shift:
            if ch in TONE_KEYS:
                return self._finish_syllable(TONE_KEYS[ch])
            self.composer.feed_symbol(ch)  # composed at the cursor
            return self._state()
        if ch == " ":
            if not self.composer.empty():
                return self._finish_syllable("")
            if self.syllables:
                return self._open_candidates()
            return State(handled=False, version=self.version)
        if name == "Return":
            if not self._busy():
                self._end_line()
                return State(handled=False, version=self.version)
            return self._state(commit=self._commit_all())
        if name == "BackSpace":
            return self._backspace()
        if name == "Delete":
            if self.cursor < len(self.syllables) and self.composer.empty():
                self._remove_syllable(self.cursor)
                return self._state()
            return self._state(handled=self._busy())
        if name == "Escape":
            if not self._busy():
                return State(handled=False, version=self.version)
            if not self.composer.empty():
                self.composer.clear()
            else:
                self.syllables, self.locks, self.cursor = [], {}, 0
                self._decode()
            return self._state()
        if name in ("Left", "Right", "Home", "End"):
            if not self.composer.empty():
                return self._state()  # finish or drop the syllable being composed first
            if not self.syllables:
                self._end_line()
                return State(handled=False, version=self.version)
            n = len(self.syllables)
            self.cursor = {
                "Left": max(0, self.cursor - 1),
                "Right": min(n, self.cursor + 1),
                "Home": 0,
                "End": n,
            }[name]
            return self._state()
        if name in ("Up", "Down", "Page_Up", "Page_Down") and self._busy():
            if name == "Down" and self.syllables and self.composer.empty():
                return self._open_candidates()
            return self._state()  # a stray arrow or page key must not commit the preedit
        if name in ("Up", "Down", "Page_Up", "Page_Down"):
            self._end_line()
            return State(handled=False, version=self.version)
        if self._busy():
            # Any other printable key: commit what we have and let it through.
            commit = self._commit_all()
            st = self._state(handled=False, commit=commit)
            return st
        return State(handled=False, version=self.version)

    def _finish_syllable(self, tone: str) -> State:
        if self.composer.empty():
            return self._state(handled=self._busy())
        syl = self.composer.finish(tone)
        if syl is None:
            return self._state()  # not a valid syllable: keep composing
        self._insert(syl)
        self.tone_habit.append(has_tone(syl))
        commit = ""
        if len(self.syllables) > MAX_SYLLABLES:
            commit = self._commit_all()
        else:
            self._decode()
        return self._state(commit=commit)

    def _add_literal(self, text: str) -> State:
        """Punctuation or an English character joins the preedit; a syllable
        still being composed is finished without a tone first (dropped if it
        is not a syllable)."""
        if not self.composer.empty():
            syl = self.composer.finish("")
            self.composer.clear()
            if syl is not None:
                self._insert(syl)
        self._insert(text)
        if len(self.syllables) > MAX_SYLLABLES:
            return self._state(commit=self._commit_all())
        self._decode()
        return self._state()

    def _insert(self, token: str) -> None:
        """Insert a syllable or literal at the cursor and move the cursor past
        it. Locked phrases after it shift; one it splits stays locked in two parts."""
        index = self.cursor
        self.syllables.insert(index, token)
        self._drop_from_locks(index, index)
        shifted = {}
        for (s, e), p in self.locks.items():
            if e <= index:
                shifted[(s, e)] = p
            elif s >= index:
                shifted[(s + 1, e + 1)] = p
        self.locks = shifted
        self.cursor = index + 1

    def _remove_syllable(self, index: int) -> None:
        del self.syllables[index]
        self._drop_from_locks(index, index + 1)
        shifted = {}
        for (s, e), p in self.locks.items():
            if e <= index:
                shifted[(s, e)] = p
            elif s > index:
                shifted[(s - 1, e - 1)] = p
        self.locks = shifted
        self._decode()

    def _backspace(self) -> State:
        if not self.composer.empty():
            self.composer.backspace()
            return self._state()
        if self.cursor > 0:
            self._remove_syllable(self.cursor - 1)
            self.cursor -= 1
            return self._state()
        if not self._busy():
            # The application deletes the last committed character; keep the
            # history in step so a retyped syllable sees what is left. A line
            # boundary stays (BackSpace in an empty message box deletes nothing).
            if self.history and not self.history.endswith("\n"):
                if self.engine.memory is not None and not self.private:
                    self.engine.memory.backspace(self.history)
                self.history = self.history[:-1]
            return State(handled=False, version=self.version)
        return self._state()  # at the start of the preedit: nothing to delete

    # ---------------------------------------------------------------- lifecycle
    def reset(self) -> State:
        self.syllables, self.locks, self.cursor = [], {}, 0
        self.composer.clear()
        self.cand_items = []
        self._decode()
        return self._state()

    def focus_out(self) -> State:
        """Commit pending text when the input context loses focus."""
        commit = self._commit_all() if self.syllables else ""
        self.composer.clear()
        return self._state(commit=commit)

    # ---------------------------------------------------------------- reranking
    def skip_confident(self) -> int:
        """Mark the segments the decoder is sure about as scored, so the
        reranker is not asked; returns how many."""
        margin, skipped = self.engine.gate_margin, 0
        if margin is None or self.engine.model_led():
            return 0  # the model may know better from its memory, however sure the decoder is
        for key in self.segment_keys:
            seg = self.segments[key]
            if seg.seen or len(seg.kbest) < 2 or seg.kbest[0].score - seg.kbest[1].score < margin:
                continue
            # Not when a reranked text is shown instead, nor when the lead
            # may come from a learned phrase rather than from the text.
            if seg.text() == seg.kbest[0].text and not self._uses_learned(key, seg.text()):
                seg.seen = True
                skipped += 1
        return skipped

    def _uses_learned(self, key: tuple, text: str) -> bool:
        if self.engine.user is None:
            return False
        context, syllables = key[0], key[1]
        for i in range(len(text)):
            for j in range(i + 1, min(len(text), i + MAX_PHRASE) + 1):
                learned = self.engine.user.matches(syllables[i:j]).get(text[i:j])
                if learned is not None and learned.bonus(context + text[:i]) > 0:
                    return True
        return False

    def rerank_request(self) -> tuple[tuple, str, list[Decoded], list[str]] | None:
        """(segment key, context, k-best, typed syllables) of the first
        segment the reranker has not scored yet, or None."""
        for key in self.segment_keys:
            seg = self.segments[key]
            if not seg.seen and len(seg.kbest) >= 2:
                kbest = list(seg.kbest)
                if seg.chosen is not None:  # kept from before: the text to beat
                    kbest = [Decoded(seg.chosen, kbest[0].score, [])] + [
                        d for d in kbest if d.text != seg.chosen
                    ]
                return key, key[0], kbest, list(key[1])
        return None

    def apply_choice(self, key: tuple, text: str) -> State | None:
        """Show the reranker's choice for the segment with this key; None if
        it is stale, already scored, changes a phrase the user picked, or the
        shown text did not change. Later
        segments are decoded again with the new text as context, but the
        version stays: the typed input is the same."""
        seg = self.segments.get(key)
        if seg is None or seg.seen:
            return None
        seg.seen = True  # also on a rejected choice, or rerank_request would return it again
        if len(text) != len(key[1]) or text == seg.text() or not keeps_locks(text, key[2]):
            return None
        seg.chosen = text
        self._rebuild()
        return self._state()
