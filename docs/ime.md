# Zhuyin LM Input Method (Linux, IBus)

Status: first working version. Typing, conversion, candidate selection,
commit and asynchronous LM reranking work end to end through IBus
(`tests/test_ibus_e2e.py` drives a real `ibus-daemon` headless).

## Architecture

```
host desktop session                      dev container (or any machine with the models)
+------------------------------+          +-------------------------------------------+
| application (GTK, Qt, ...)   |          | python -m zhuyin_ime.server               |
|        |  IBus protocol      |          |   Session per input context:              |
| ibus-daemon                  |          |     composer (Dai Chien bopomofo)         |
|        |                     |  JSON    |     incremental lattice beam decoder      |
| zhuyin_ime.ibus_engine       |<-------->|       (libchewing dictionary + char       |
|   thin client, stdlib + gi   |  lines   |        4-gram, CPU)                       |
+------------------------------+  over a  |   Reranker thread (optional): Qwen2.5     |
                                 Unix     |     0.5B zh-TW, debounced, pushes a       |
                                 socket   |     better preedit when it finds one      |
                                          +-------------------------------------------+
```

- The IBus engine must run in the desktop session (where `ibus-daemon`
  runs), so it is kept tiny: it forwards key events and draws the preedit and
  the candidate window. All conversion state lives in the server.
- They meet at `outputs/run/zhuyin-ime.sock`, which the bind mount makes
  visible on the host at the same path in the repo.
- If the server is not running, the engine lets every key through.
- libchewing is used for its dictionary (readings and phrase frequencies),
  read through `chewing-cli dump`; no libchewing source code is copied, so
  the project stays Apache-2.0 (calling or loading an LGPL library is fine).

## Running

As a service that restarts with Docker (Qwen reranker on the GPU; options
in `ZHUYIN_IME_ARGS` in `docker/.env`):

```bash
docker compose -f docker/docker-compose.yml up -d phonetic-candidate-ime
```

Or by hand in the dev container (from the repo root):

```bash
python -m zhuyin_ime.server                                                 # decoder only, CPU
python -m zhuyin_ime.server --reranker outputs/charlm/small --reranker-type charlm --int8  # CPU reranker
python -m zhuyin_ime.server --reranker outputs/lm/qwen2.5-0.5b-zhtw --graph  # GPU reranker
```

- `--graph` replays the Qwen reranker as a CUDA graph. Leave it off on an
  RTX 3060: there it was slower than eager (31 ms instead of 18 ms per call,
  10 candidates, measured with the earlier 16 x 24 token graph), since the
  padding costs that GPU more compute than the kernel launches save. The
  current graph pads to 32 x 24 tokens and has not been measured on the 3060.
- Fusion weights come from dev tuning, per reranker and pool type
  (`--fusion-preset`, default follows `--reranker-type`).
- libchewing 0.14 adds its n-best to the pool for input typed with tones.
  The dev image sets `CHEWING14_LIB` and `CHEWING14_PATH`, which the server
  uses by default; in a container built before that stage, pass
  `--chewing-lib outputs/libchewing-0.14/lib/libchewing.so.3
  --chewing-syspath outputs/libchewing-0.14/share/libchewing`.
- `--pool-k 10` keeps the CPU reranker under 50 ms p95 on this host at a
  small cost in toneless accuracy (see below).

## Candidate pool

The reranker does not only reorder the decoder's 1-best alternatives; it
picks from a pool that depends on how the user types (built for each
segment between punctuation marks on its own):

- **typed with tones** (at least half of the syllables have a tone mark):
  the decoder's 10-best followed by libchewing 0.14's whole sentence n-best
  (its word bigram decoder makes different mistakes). libchewing gets the
  same keys, where Space is tone 1;
- **otherwise**: the decoder's 30-best (libchewing's toneless n-best is weak
  and hurts here).

Offline test CER over the five domains for the reranked pools:

| pool | Qwen zh-TW, tones | Qwen zh-TW, toneless | char LM 16M, tones | char LM 16M, toneless |
| --- | --- | --- | --- | --- |
| decoder 10-best | 2.03% | 5.08% | 2.48% | 5.78% |
| decoder 30-best | 1.94% | **4.84%** | 2.48% | **5.69%** |
| decoder 10-best + libchewing n-best | **1.64%** | 5.07% | **2.17%** | 6.15% |

## Measurements

Typing 200 Common Voice dev sentences through the server
(`scripts/bench_ime_keys.py --settle-ms 400`, reranker results awaited
before Enter, libchewing 0.14 n-best in the toned pool), default settings
(compact n-gram, ONNX Runtime for the character LM):

| server | sentences correct, with tones | toneless | rerank call p50 / p95 (tones; toneless) | key latency p95 (tones; toneless) | resident memory (anonymous) | GPU memory |
| --- | --- | --- | --- | --- | --- | --- |
| decoder only (CPU) | 80.0% | 72.0% | - | 4.9; 5.8 ms | 0.82 GB (0.12) | - |
| + char LM 16M, ONNX Runtime int8 (CPU, 1 thread) | 82.5% | 76.5% | 36 / 66 ms; 42 / 65 ms | 5.0; 5.7 ms | 0.94 GB (0.22) | - |
| + char LM 16M, ONNX Runtime fp32 (no `--int8`) | 82.5% | 76.5% | 38 / 67 ms; 43 / 69 ms | 4.7; 5.8 ms | 1.05 GB (0.33) | - |
| + char LM 16M, torch int8 (`--charlm-backend torch`) | 82.5% | 77.0% | 41 / 72 ms; 47 / 73 ms | 5.0; 5.9 ms | 1.45 GB (0.52) | - |
| + Qwen2.5-0.5B zh-TW, CUDA graph (RTX 5090) | 85.0% | 78.0% | 19 / 33 ms; 15 / 17 ms | 5.3; 6.4 ms | 2.62 GB (1.44) | 1.92 GB |

With `--pool-k 10` the ONNX int8 reranker takes 25 / 44 ms toneless (76.5%
correct). 200 sentences: standard error about 2.8 points. CPU numbers are from the
dev host's Threadripper 3955WX; GPU memory is the server process's own
(the GPU was shared with an unrelated job during these runs). The reranker
runs in its own thread and pushes its result about 100 ms (debounce) after
the last syllable, so keystrokes never wait for it; after a commit or a line
end it builds the context cache for the new context in the background. The
benchmark presses Enter twice after each sentence (commit, then end the
line; see Context below), so every sentence starts fresh. Rerun on Dec 7,
2026 after the context and tone changes below, next to the old code (same
protocol, RTX 5090 for Qwen): the same sentences correct in all four rows
measured (decoder only and Qwen with CUDA graph, with and without tones),
and no rise in key or rerank latency or memory.

## Memory

Same benchmark, before and after the memory work (Oct 9, 2026):

| server | resident memory | anonymous | GPU memory | rerank p50 / p95 (tones; toneless) | sentences correct |
| --- | --- | --- | --- | --- | --- |
| decoder only | 1.05 -> 0.82 GB | 171 -> 122 MB | - | - | 80.0 / 72.0 -> 80.0 / 72.0 |
| + char LM 16M int8 | 1.71 -> 0.94 GB | 599 -> 222 MB | - | 43 / 73; 49 / 74 -> 36 / 66; 42 / 65 ms | 82.5 / 77.0 -> 82.5 / 76.5 |
| + Qwen2.5-0.5B, CUDA graph | 3.48 -> 2.62 GB | 2127 -> 1443 MB | 2.93 -> 1.92 GB (1) | 21 / 37; 17 / 23 -> 19 / 33; 15 / 17 ms | 85.0 / 78.0 -> 85.0 / 78.0 |

(1) Measured with the scorer alone (`LMScorer` plus `GraphScorer`, 50
calls), before and after; the server number after is 1.92 GB.

What changed:

- **Compact n-gram** (`scripts/compact_ngram.py`, the server's default
  `outputs/ngram/zhtw-o4-q16`): the stupid backoff score of every n-gram is
  precomputed and stored as a 16 bit code into a per order codebook instead
  of two int32 counts, and bigram keys are uint32. 901 -> 732 MiB, one
  lookup per order instead of two, so decoding is also faster (dev decode
  p50 24.6 -> 20.9 ms toned). Decoding is unchanged: dev 1-best CER 3.04% /
  7.04% either way, the 1-best is identical for 99.95% / 99.80% of the 6,000
  dev clauses. 8 bit codes (656 MiB) cost +0.02 / +0.05 CER points;
  dropping 3- and 4-grams seen fewer than 3 times (395 MiB) costs +0.13 /
  +0.36, so neither is the default.
- **Character LM on ONNX Runtime** (`src/zhuyin_rescore/charlm_ort.py`,
  `scripts/export_charlm_onnx.py`): the same tree attention scoring as two
  exported graphs (context cache; candidates with the output projection and
  log softmax), int8 dynamic quantization, one thread, spinning disabled.
  The server no longer imports torch (about 450 MB), and the calls are
  faster: on the decoder 10-best of news dev, p50 / p95 13.4 / 29.5 ms vs
  17.6 / 32.8 ms for torch int8; its pick agrees with the fp32 model's on
  99.3% of pools (torch int8: 98.0%). Test CER on the five domains against
  the fp32 model: with tones (decoder 10-best + libchewing n-best, at most
  20) 2.17% -> 2.16%, toneless (decoder 30-best) 5.69% -> 5.76% (95% CI of
  the change +0.01 to +0.13 points). Without `--int8` the ONNX scores are
  the fp32 model's, at about the same speed in the IME and 0.1 GB more
  memory (table above).
- **Qwen reranker**: the CUDA graph computed the log softmax over all 32 x
  24 candidate positions at once (152k vocabulary, fp32, about 1 GB of
  buffers); it now does 4 candidates at a time (graph and scores unchanged).
  The weights load straight onto the GPU, and the server returns freed heap
  memory to the OS after loading (glibc kept the 0.7 GB of a CPU side copy
  resident).
- **Lexicon**: syllable and phrase strings are interned (-38 MB), and the
  span lookup cache is capped at 20k entries instead of 200k.

What did not help: `madvise(MADV_RANDOM)` on the n-gram maps (typing touches
nearly every page anyway); a numpy forward of the character LM (no torch,
but fp32 BLAS is 25% slower than int8); splitting the 4-gram keys into
uint32 halves (another -170 MB, but lookups in numpy were 3 to 6 times
slower).

What is left: the memory mapped n-gram (about 0.7 GB, page cache the kernel
can reclaim, at the cost of slower lookups when it faults back in); for
the GPU reranker, torch itself (about 0.5 GB), CUDA kernels loaded into host
memory on first use (about 0.33 GB), the CUDA context (0.58 GB of GPU
memory) and the fp16 weights (0.99 GB).

The server lowers its own priority (`--nice 5`), uses one CPU thread for
the reranker, and sleeps in `recv` when idle.

On the host (needs `ibus`, `python3-gi`, `gir1.2-ibus-1.0`):

```bash
scripts/ibus/install.sh            # writes ~/.local/bin/zhuyin-ime-ibus
~/.local/bin/zhuyin-ime-ibus &     # registers the engine on the running bus
ibus engine zhuyin-lm              # switch to it (back: ibus engine xkb:us::eng)
```

`scripts/ibus/install.sh --system` additionally installs
`/usr/share/ibus/component/zhuyin-lm.xml` (sudo) so the engine appears in the
desktop input source settings and ibus-daemon starts it on demand.

## Keys (Dai Chien layout)

| key | action |
| --- | --- |
| bopomofo keys | compose a syllable; a symbol of a filled slot replaces it |
| `6` `3` `4` `7` | finish the syllable with tone 2, 3, 4, neutral |
| Space | finish the syllable in tone 1 (with `--tones auto` and toneless typing: any tone); with nothing being composed, open the candidate window |
| Down | open the candidate window at the cursor (at the end: phrases ending there, before any trailing punctuation) |
| `1` to `9` | pick a candidate; nothing but another pick or an edit changes it, and it is learned on commit |
| Down / Up (window open) | move the highlight; past the last or first item, turn the page |
| Enter (window open) | pick the highlighted candidate |
| Space, Page Down / Page Up | next / previous candidate page |
| Up, Page keys (window closed), Down while composing a syllable | ignored while there is a preedit, so a stray key never commits it |
| Enter | commit the preedit (what is typed next still sees it as context) |
| Enter with nothing to commit | passed to the application; ends the line in the context |
| BackSpace / Delete | delete a symbol or a syllable |
| Left / Right / Home / End | move the cursor between syllables (finish or drop the syllable being composed first); new syllables, punctuation and English letters are inserted at the cursor |
| Esc | close the candidate window, drop the syllable being composed, or clear |
| Shift + `,` `.` `/` `1` `;` and `[` `]` `'` `\` | full width punctuation |
| Ctrl + `,` `.` `;` (and Ctrl with the keys above) | full width comma, period, semicolon (and the same as above) |
| Shift, tapped alone | switch between Chinese and English input and drop the text not committed yet (the top bar shows the mode) |

Punctuation goes into the preedit like a syllable and is committed with it
on Enter, so phrases before it can still be picked. It splits the input
into segments that are decoded separately, each with the text before it as
context; the reranker scores the segments in order, and a segment keeps its
reranked choice while typing continues after it. A syllable still being
composed when punctuation is typed is finished without a tone.

Tapping Shift also drops whatever is not committed yet (the preedit, the
syllable being composed and the candidate window), so noticing a wrong start
and switching to English needs no BackSpace. In English mode keys go
straight to the application, Ctrl chords included. The mode is shared by all
windows; a Shift held longer than half a second or used with another key
does not switch it. (The server still accepts English characters into an
existing preedit for front ends that switch without dropping it.)

## Context

Committed text becomes the context for the next conversion (the n-gram sees
its tail, the reranker the last 64 tokens). It carries across Enter: text
committed early, say the first character of a word before fixing the
second, or the first half of a sentence, still steers what is typed next.
The context ends a line (the next input starts like a new sentence) when

- Enter is pressed with nothing to commit (a new line, or a sent message),
- a cursor key (arrows, Home, End, Page keys) is pressed with nothing to
  commit, since the cursor then leaves the end of the committed text.

BackSpace with nothing to commit deletes the last committed character in the
application, and also in the context (within the current line).
Punctuation always ends the n-gram context; the reranker still sees it.

## Tones

A syllable typed with a tone mark only matches readings with that tone, but
two details used to make that loose in practice:

- **Variant readings.** The libchewing dictionary keeps some readings from
  an old usage in which one character was written for another: the
  demonstrative "na4" (that) also has the reading na3 of the interrogative
  "na3" (which), and so do its words for "there", "that one" and "those".
  The n-gram and the reranker do not see readings and prefer the far more
  frequent demonstrative, so typing na3 li3 ("where") often gave "there",
  and na3 bian1 gave "over there". A syllable typed with a tone no longer
  matches a reading listed in `VARIANT_READINGS`
  (`src/zhuyin_rescore/lexicon.py`), and the reranker pool drops
  libchewing candidates that use one (libchewing's own 1-best for na3 ge5
  is "that one"). Typed without a tone, or with tone 4, na still gives the
  demonstrative, and words listed only with the variant reading (a few
  transliterated place names) still match without a tone. The table is
  curated on purpose: g2pW, which made the benchmark readings, never uses
  many readings that typists in Taiwan do (for example bao2 for "thin" or
  jiao3 for "compare"), so rarity in its output is no evidence that a
  reading is wrong.
- **Frequency of the typed reading.** A toned span used to rank a phrase by
  its most frequent reading over all tones; it now uses the frequency of
  the readings that match (the candidate window order follows it too).

Decoder 1-best on the 6,000 dev clauses of the five domains (IME lexicon,
compact n-gram, CPU):

| | toned CER | toneless |
| --- | --- | --- |
| before | 4.02% | 7.38% |
| after both changes | 3.90% (95% CI of the change -0.18 to -0.07 points; 67 clauses better, 23 worse) | identical output |

One changed clause involves the variant reading (an interrogative now typed
right); the frequency change gives the rest. The benchmark's own readings
come from g2pW, so it cannot show a cost for readings g2pW never produces;
that is why the variant table only lists what has been seen to go wrong.
Lexicon memory is unchanged (67 MB).

## Readings

The n-gram and the reranker only see characters, so a character typed with
one of its rare readings used to score like its common one. Three general
terms (no word lists) correct this, in the decoder and in the reranker's
fusion (`IME_WEIGHTS` in `src/zhuyin_ime/session.py`):

- `reading`: log P(typed reading | phrase), from the dictionary's phrase
  frequencies (for a character: over all phrases that contain it);
- `tone1`: a penalty for reading an unmarked syllable with a marked tone when
  the user types tones (Space then means tone 1). The server assumes this by
  default (`--tones always`); `--tones auto` guesses it from what was typed, for
  users who leave tones out;
- `fresh`: text typed right after a commit may start a new clause instead of
  continuing the last one, at this cost.

Dev CER of the decoder 1-best (`scripts/tune_ime_decoder.py`, 1,000 clauses
of news and Common Voice not used for tuning, counts n-gram, tone1 3):

| | toned | toneless | after a commit without punctuation | rest of a clause after a commit |
| --- | --- | --- | --- | --- |
| before | 3.15% | 6.03% | 3.41% | 2.96% |
| reading 1, tone1 3, fresh 1 to 3 | 2.13% | 5.62% | 2.01 to 2.17% | 2.18 to 2.25% |

The default is `fresh` 2, and `tone1` was later raised to 5 (600 of these
clauses, toned: 1.91% -> 1.79%). With the Qwen reranker (140 of these clauses, on
the CPU): 1.08% -> 0.50% toned, 4.08% -> 3.75% toneless. Key latency did not
change. These sets (`scripts/build_dict_dev.py`) take their readings from the
same dictionary as the IME, since the g2pW model could not be downloaded, so
the gains are optimistic and not comparable with the tables above; the
6,000 clause benchmark has not been rerun with these terms.

## Learning

Phrases picked by hand are learned when they are committed: the phrase, or a
run of adjacent picks as one phrase (names). They get a bonus in the decoder
and the fusion and come first in the candidate window. Text that was only
accepted is not learned.

- **Phrases** apply everywhere, and usually stick after one pick. Picking
  another phrase for the same reading halves the old one.
- **Single characters** have many homophones, so they are stored with the two
  characters before them and apply after the same two (or, weaker, the same
  one). Another pick in the same place replaces the old one. A character picked
  in several different places also gets a small bonus everywhere.
- **Fading**: a pick loses half its weight every 60 days (`HALF_LIFE_DAYS`),
  counted from the last time it was picked or committed.

Collateral check (decoder CER on 600 other clauses, 1.79% with nothing
learned): seven common characters learned without their place cost 0.15
points after one pick each and 0.30 after three; with the place, nothing after
one pick and 0.15 after picks in three places. Three learned phrases cost
nothing either way.

The store is `outputs/user/picks.json` (`--user-store`; empty turns learning
off): phrases with readings, counts and dates, and for single characters the
at most two characters before them; never sentences, readable by the owner
only. Delete it with the server stopped to forget everything. Files written
before the place was stored are still read.

## When the reranker runs

The reranker is only asked about a segment if the decoder's best candidate
leads its second by less than 5 (`--gate-margin`, in log probability; 0: always
ask), or if the shown text comes from an earlier rerank or uses a learned
phrase. `{"op": "stats"}` counts the calls, the segments skipped and the
calls that changed the text.

Qwen zh-TW on the RTX 3060, clauses with tones and readings from the
dictionary (so the CER is optimistic):

| clauses | decoder only | always rerank | margin 5 | calls saved |
| --- | --- | --- | --- | --- |
| 700, used to choose the margin | 1.98% | 1.03% | 1.00% | 53% |
| 300 others | 2.52% | 1.31% | 1.35% | 60% |
| the same 300, cut at one and two thirds | 6.20% | 3.16% | 3.28% | 44% |

## Model led mode (trial, off by default)

Normally the decoder proposes and the LM only chooses among its candidates.
In this mode the LM also searches by itself (`zhuyin_rescore/lm_decoder.py`):
the dictionary only says which characters a syllable can be. Its candidates
join the pool and the usual fusion decides. The decoder still draws the first
preedit at once; the LM's answer arrives a moment later, for every segment
(the margin above is not used).

Before each conversion the LM reads the text committed recently, so names and
words used once come back without being picked. That text is kept in the KV
cache and only new tokens are computed. Hand picks are learned as before.

Switch it in the input method menu of the IBus panel, together with pausing
and clearing the memory; or send `{"op": "memory", "action": "on"}` (`off`,
`pause`, `resume`, `clear`, `status`). It needs the Qwen reranker without
`--graph`.

What is stored: whole sentences, unlike the store of picks, in
`outputs/user/memory.json` (`--memory`; empty removes the mode). Nothing is
recorded until the mode is on. The file is readable by its owner only and
holds the last 3,000 characters at most. Switching the mode off stops the
recording but keeps the text; clear removes it. Fields that the application
marks as password, PIN or private are neither recorded nor learned from, but
an application that does not mark them cannot be recognized. Mistakes that
are committed without correcting them are remembered too.

Offline check on the RTX 3060, dictionary readings, unrelated articles (and in
the second column the earlier text, too) in the memory. The second column is
120 news clauses chosen because they repeat a rare string from earlier in the
same article, so it shows the best case; nobody's real typing was measured.

| CER | 400 ordinary clauses | 120 clauses with repeated rare strings |
| --- | --- | --- |
| decoder only | 1.70% | 7.85% |
| LM search alone | 2.23% | 0.70% |
| LM choosing from the decoder's pool | 1.01% | 2.41% |
| model led mode (both pools) | 1.01% | 0.62% |

With a full memory (2,900 characters) a rerank took 65 ms p50 and 77 ms p95
on the RTX 3060 with a second server loaded; keys do not wait for it.
`scripts/exp_model_only.py` and `scripts/exp_kv_memory.py` are the
experiments that led here.

`--copy-bonus U V` adds a bonus for characters that continue a string of the
memory: U if the character occurs in it, plus V for every further character
of a matching string (up to four). It is off by default. With Qwen it did not
help: tuned on 120 cases of repeated rare strings (half with unrelated earlier
text), no setting beat 0 0; the 120 test cases were already at 0.39% CER
without it, and 0.5 4 cost 0.38 points after unrelated text and 0.09 on 400
ordinary clauses (RTX 3060). A small converter model gains much more from it
(`scripts/exp_reading_lm.py cache`: 18M parameters, 11.34% to 0.85% on the
same test cases).

## Limitations (next steps)

- Only the Dai Chien layout.
- No initials only (abbreviated) input mode.
- Fcitx5 front end not written; the server protocol is framework independent.
