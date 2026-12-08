# Accuracy benchmark

`asr_bench.py` sends audio to a running server's `POST /transcribe` and scores what comes back.
It replaces the one-off comparisons under `ground_truth/` (one sentence against Snapsight, three
lectures against Plaud) with sets that have human-checked references, plus the two local
recordings that matter most.

```bash
uv run bench/asr_bench.py fetch                      # ~1 GB into bench/data/ (gitignored), plus streamed samples
uv run bench/asr_bench.py run --tag mytag --url http://127.0.0.1:9002
uv run bench/asr_bench.py gemini --tag mytag --pipeline refine --drafts-tag mytag   # or --pipeline alone [--window 1]
uv run bench/asr_bench.py score --tag mytag --vs 20261122 --worst 5
```

`uv` reads the dependencies from the script header, so nothing is installed into the server's
environment. Run against a second server instance on another GPU (see "Test server" below) rather
than the live one: a full pass is ~2 hours of requests. `run` resumes where it stopped.

## Sets

| Set              | Items | Audio   | Reference            | What it is                                                              |
|------------------|-------|---------|----------------------|-------------------------------------------------------------------------|
| `libri_clean`    | 300   | 39 min  | human                | LibriSpeech test-clean, read audiobooks; 100-word biasing lists          |
| `libri_other`    | 300   | 33 min  | human                | LibriSpeech test-other, harder speakers; same lists                      |
| `ami`            | 300   | 12 min  | human                | AMI meetings, headset mics, spontaneous English                          |
| `earnings22`     | 300   | 18 min  | human                | earnings calls, accented English, company and finance terms              |
| `voxpopuli`      | 300   | 17 min  | human                | European Parliament, mostly non-native English                           |
| `aishell1`       | 300   | 26 min  | human                | AISHELL-1 test, read Mandarin                                            |
| `ascend`         | 400   | 27 min  | human                | ASCEND test, spontaneous Chinese-English code-switching (all mixed lines first) |
| `ctx_zh`         | 200   | 165 min | text the audio was made from | ContextASR-Bench Speech, Mandarin, entity-dense, with entity lists; synthetic speech |
| `ctx_en`         | 200   | 155 min | same                 | the same, English                                                        |
| `ctx_zh_dialog`  | 19    | 51 min  | same                 | ContextASR-Bench Dialogue, ~3 min multi-speaker Mandarin conversations   |
| `noise`          | 60    | 8 min   | empty                | near-silence, white/pink/brown noise, mains hum, clicks, 2-15 s          |
| `lecture_0819`   | 1     | 10 min  | human-checked        | a real lecture recorded in class (local only)                            |
| `lecture_0819_chunks` | 71 | 10 min | same               | the same lecture cut into 6-12 s chunks, as live audio is sent (local only) |
| `lectures_plaud` | 3     | 133 min | Plaud (another ASR)  | three full real lectures, ~45 min each (local only)                      |

Samples are fixed (seed 0). The ContextASR-Bench tars are streamed once and only the sampled files
are kept; the Dialogue sample came from its last, smallest tar, which held 19 of them.

`lecture_0819` and `lectures_plaud` are read from `ground_truth/` and only exist on this machine
(course material, not in git). Their audio is sent whole, one request per file, so the server's own
segmentation (`transcribe_utterance()`) is part of what is measured. Everything else is one
utterance per request.

## Modes

Each item is sent up to three times:

| Mode       | `context` sent                                                                 | Answers                                       |
|------------|--------------------------------------------------------------------------------|-----------------------------------------------|
| `none`     | nothing                                                                         | plain accuracy                                |
| `ctx`      | the item's own list: LibriSpeech's 100-word biasing list (the rare words in the sentence plus distractors), or ContextASR-Bench's entity list | does a list fix names and terms               |
| `distract` | three entity lists from other ContextASR-Bench items (~150-300 characters, the size the meeting assistant sends), none of it in the audio | does an unrelated list hurt or leak           |

## Metrics

- **Error %**: WER for English (Whisper's English normaliser on both sides: case, punctuation,
  contractions, spelled-out numbers). CER for Chinese (simplified, punctuation dropped, free-standing
  digits written as Chinese numerals as the references do: 40% -> 百分之四十; digits inside a term such
  as BM25 are kept). MER for ASCEND's mixed lines: each Chinese character and each English word is
  one token.
- **B-WER / U-WER** (LibriSpeech only, as in Le et al. 2021): error on the rare words that are in the
  biasing list, and on all other words. Insertions count towards B-WER when the inserted word is a
  rare word.
- **Terms right** (ContextASR-Bench, `ctx`): entities that occur in the reference and appear verbatim
  (after normalisation) in the output.
- **List words inserted**: terms from the sent list that are in the output but not in the reference.
  This is the leak the context guard exists for.
- **noise**: the reference is empty; `Error %` is the share of clips that produced any text, and
  "List words inserted" counts clips whose text contains a list term.
- **Speed**: audio seconds per wall-clock second over the whole pass (one inference at a time,
  `MAX_CONCURRENT_INFER=1`).

## Results

Run `20261122c` (server with the guard changes below; `TRANSCRIBE_CONTEXT_MAX=2000`, no language
sent). Full table, with timings: `runs/20261122c/summary.md`.

```markdown
| Set              | Metric | No list | Own list | Unrelated list | Notes                                                      |
|------------------|--------|---------|----------|----------------|------------------------------------------------------------|
| libri_clean      | WER    | 1.4     | 1.3      | 1.5            | rare words (B-WER) 6.4 -> 4.4 with the list                |
| libri_other      | WER    | 3.5     | 3.2      | 3.9            | rare words 15.5 -> 11.7                                    |
| ami              | WER    | 12.2    | -        | 12.3           |                                                            |
| earnings22       | WER    | 11.4    | -        | 12.5           |                                                            |
| voxpopuli        | WER    | 5.8     | -        | 5.5            |                                                            |
| aishell1         | CER    | 3.2     | -        | 3.3            |                                                            |
| ascend           | MER    | 10.2    | -        | 11.6           | the list tips some mixed lines into English translation    |
| ctx_zh           | CER    | 2.1     | 1.4      | 2.3            | entities right 81% -> 97%                                  |
| ctx_en           | WER    | 7.5     | 5.6      | 7.0            | entities right 73% -> 86%                                  |
| ctx_zh_dialog    | CER    | 2.4     | 1.4      | 2.5            | entities right 79% -> 97%                                  |
| noise            | output | 0 of 60 | -        | 0 of 60        | no text, no list words                                     |
| lecture_0819     | WER    | 11.7    | -        | 13.5           |                                                            |
| lectures_plaud   | WER    | 64.1    | -        | 61.6           | segmentation loses most of one lecture, see below          |
```

What this says:

- **A list of the right names works.** It fixes most misheard names and terms (81% -> 97% of entities
  in Mandarin, 73% -> 86% in English, rare-word error on LibriSpeech down by a quarter to a third), and
  in 1,019 items sent their own list it put no list word into the output that the speaker had not said.
- **An unrelated list costs 0-2 points**, most on hard audio (the real lecture +1.8, earnings calls
  +1.1) and on code-switched speech (ASCEND +1.4, where a few mixed lines come out translated into
  English). Send the meeting's own names, not a generic glossary. Setting the language avoids the
  translation; ASCEND has no single language to set.
- **No leaks on noise**: 60 clips of silence, noise and hum, with and without a list, produced no text.
- With an unrelated list, the model 5 times wrote a list term where the speaker said something close
  to it (a near-miss pulled to the list's spelling, not a recital).
- **Speed**: 15-30x real time on one Quadro RTX 8000, one request at a time.
- **`lectures_plaud` is a segmentation problem, not a recognition one.** On `08_25_3` Silero marks only
  26% of the 44 minutes as speech (32% even at threshold 0.2; the other files 67-93%), so three
  quarters of that lecture is never decoded. Gain does not help (its peaks are already loud). The live
  mic path segments differently and is not measured here. Without a language set the output also drifts
  into Cantonese and Dutch on unclear stretches.

### Against Gemini: local only, local + Gemini refine, Gemini alone

`asr_bench.py gemini` runs the same items through `gemini-flash-latest` (temperature 0, JSON out) in the two ways
a client of this server can use it:

- **refine**: up to 26 consecutive items (at most 100 s of audio) in one request, each with this server's text as
  a draft, plus the end of what came before and the list if any. The prompt is the one the meeting assistant that
  uses this server sends.
- **alone**: the same request without drafts, so Gemini is the only recogniser. `--window 1` sends one item
  per request instead of 26.

Error % below is the **joined** score: the text of each block of 26 consecutive items is joined before scoring,
so a word Gemini moved to the neighbouring item is not counted twice (2-4% of items, mostly at item boundaries;
plain per-item scores are in `summary.md`). ctx rows send each item's own list. Cost is Gemini's list price
(audio $1.00/M tokens, other input $0.30/M, output and thinking $2.50/M) per hour of audio.

```markdown
| Set                   | Metric        | Local only | Local + refine | Gemini alone, 26 per request | Gemini alone, 1 per request |
|-----------------------|---------------|------------|----------------|------------------------------|-----------------------------|
| libri_clean           | WER           | 1.4        | 1.4            | 5.7                          | 2.1                         |
| libri_other           | WER           | 3.5        | 2.8            | 8.1                          | 4.0                         |
| libri_other, ctx      | WER           | 3.2        | 2.0            | 15.3                         | 2.4                         |
| ami                   | WER           | 12.2       | 11.3           | 14.9                         | 15.8                        |
| earnings22            | WER           | 11.3       | 11.0           | 13.1                         | 14.7                        |
| voxpopuli             | WER           | 5.7        | 6.8            | 7.2                          | 10.4                        |
| aishell1              | CER           | 3.2        | 3.3            | 3.8                          | 4.8                         |
| ascend                | MER           | 10.1       | 8.5            | 15.6                         | 14.1                        |
| ctx_zh                | CER           | 2.1        | 1.2            | 6.9                          | 5.2                         |
| ctx_zh, ctx           | CER           | 1.4        | 0.7            | 2.3                          | 1.3                         |
| ctx_en                | WER           | 7.5        | 8.7            | 13.6                         | 9.3                         |
| ctx_en, ctx           | WER           | 5.6        | 4.5            | 6.9                          | 6.2                         |
| ctx_zh_dialog         | CER           | 2.4        | 0.7            | 1.4                          | 1.4                         |
| lecture_0819_chunks   | WER           | 12.9       | 8.8            | 11.8                         | 12.7                        |
| noise                 | clips w/ text | 0 of 60    | 57 of 60       | 44 of 60                     | 55 of 60                    |
| cost per audio hour   |               | own GPU    | $0.14-0.28     | $0.14-0.35                   | $0.47-1.33                  |
```

`lecture_0819_chunks` is `lecture_0819` cut into 71 chunks of 6-12 s at the quietest 100 ms, the way the
meeting assistant sends live audio, scored joined against the whole reference.

What this says:

- **Refine is the best or within a point on every set**, and clearly better on code-switching (ASCEND 10.1 ->
  8.5), the real lecture (12.9 -> 8.8) and entity-dense Mandarin (2.1 -> 1.2, 0.7 with the list). It is slightly
  worse on European Parliament English (5.7 -> 6.8, mostly rewording) and on synthetic English entity speech without
  a list.
- **Gemini alone is worse than this server alone on almost every set**, at either window size. Batching 26 items
  is cheap but drifts most; one item per request is 3-5x the cost (the prompt is resent each time).
- **Gemini writes text on noise.** With empty drafts, refine made up a coherent lecture over the noise clips in
  its first window and the previous-text field carried it on. This server wrote nothing on any of them. A client
  should only send refine segments this server found speech in (the meeting assistant does).
- **Gemini invents chunk ids**: without drafts, or on items longer than a minute, it often spreads one item's text
  across ids that were not in the request (most w1 requests; 4 of ~700 refine windows, all on 1-3 minute items).
  The harness appends such text to the nearest item at or before that id; keeping only known ids lost whole items.
- **Other Gemini failures seen**: half a 3-minute dialog missing (the 3.3 for `ctx_zh_dialog` refine with a list
  is that one item); a 35 s audiobook item replaced by a different passage of the same book, apparently from memory
  (the 6.0 for `libri_clean` w1 with a list is that item); with a list and no drafts, 111 list terms written into
  `ctx_en` output that the speaker had not said.

### What the benchmark changed in the context guard

The first run (`runs/20261122/`) found three problems in `scrub_context()`, all fixed in `server.py`:

| Problem                                                                                   | Measured                                  | Fix                                                         | After        |
|-------------------------------------------------------------------------------------------|-------------------------------------------|-------------------------------------------------------------|--------------|
| With any list, every doubled phrase was collapsed: real "I'm I'm", "it's not, it's not" lost | AMI 12.2 -> 13.9 with an unrelated list    | `collapse_repeats(max_rep=2, context=...)`: one copy only when the repeated phrase is a list term | AMI 12.3     |
| The model sometimes recites the list *in place of* the rest of the sentence; the guard removed the recital but the speech was gone | 1 of 200 `ctx_zh` items (and one live meeting chunk) | `CONTEXT_RETRY`: when the guard cut something and text is left, decode again without the list and keep that if it is clearly longer | `ctx_zh` 1.7 -> 1.4 |
| A recital whose last term came out mangled ("Basel I framework" for "Basel I I I framework") stopped the edge trim at the first word, so a 10-term recital stayed in | 1 of 200 `ctx_en` items | `_cut_recitals()`: a run of 3+ list terms separated by , 、 or ; is cut wherever it sits (to the end of the line when at most 4 tokens follow; a run of 4+ mid-line on its own) | `ctx_en` 7.4 -> 7.0 |

The retry costs one extra decode, only on segments where the guard fired. On 3 recorded meetings
(1,817 chunks, mostly Chinese) the new guard kept every line the previous one kept and recovered the
chunk whose second half had been replaced by a recital; CER against the reviewed transcript went
18.2% -> 18.0%.

Known gap: the English edge trim works on trigrams and stops two words short, so a recital the
model writes *without* separators ("... Alice Tan Bob Lim Alice Tan Bob Lim") comes out as "...
Alice Tan Bob Lim Alice Tan". With commas, as the model nearly always writes a list, `_cut_recitals()`
removes it whole.

### Other models (4 Dec 2026): none replaces Qwen3-ASR-1.7B

Four models from the Open ASR leaderboard, run through this benchmark on the same sets (runs `20261204-*`;
`20261204-base` is Qwen3-ASR-1.7B again on the same llama.cpp build, within 0.2 of `20261122c`):

| Model                                   | What it is                                                      | How it was run                                  |
|-----------------------------------------|-----------------------------------------------------------------|-------------------------------------------------|
| `oruk/oruk-fourier-2b`                  | Qwen3-ASR-1.7B fine-tune, English only; CC BY-NC 4.0             | its own Q8_0 GGUF pair, in this server          |
| `Musci-research/Musci-ASR-qwen-1019-hf` | Qwen3-ASR-1.7B RL fine-tune, English data; Apache-2.0            | converted to Q8_0 GGUF, in this server          |
| `oruk/orukqwen-asr-1.7b`                | Qwen3-ASR-1.7B RL fine-tune blended 50/50 with base; Apache-2.0  | converted to Q8_0 GGUF, in this server          |
| `TheStageAI/thewhisper-large-v3-turbo`  | Whisper large-v3-turbo fine-tune; CC-BY-4.0                      | transformers fp16, the list as Whisper's prompt |

Error %, no list unless marked:

```markdown
| Set                       | Qwen3-ASR | Fourier | Musci | orukqwen | Whisper turbo |
|---------------------------|-----------|---------|-------|----------|---------------|
| libri_other               |       3.5 |     3.0 |   3.1 |      3.5 |           3.8 |
| libri_other, own list     |       3.3 |     2.8 |   3.0 |      3.1 |          41.9 |
| ami                       |      12.0 |     9.8 |  11.7 |     11.0 |           8.8 |
| earnings22                |      11.4 |    10.7 |   8.4 |     12.0 |           9.7 |
| voxpopuli                 |       5.8 |     7.1 |   6.8 |      6.1 |           6.5 |
| aishell1                  |       3.2 |     3.5 |   3.3 |      3.2 |           5.7 |
| ascend                    |      10.2 |     9.8 |   9.4 |     10.1 |          13.4 |
| ctx_zh                    |       2.1 |     4.8 |  15.0 |      2.1 |           8.2 |
| ctx_zh, own list          |       1.4 |    11.1 |   9.2 |      1.3 |           4.8 |
| ctx_en, own list          |       5.6 |    11.3 |  10.3 |      5.1 |           6.4 |
| ctx_zh_dialog             |       2.4 |     2.7 |  16.8 |      2.4 |           7.0 |
| noise (clips with text)   |      0/60 |    0/60 |  0/60 |     0/60 |         18/60 |
| lecture_0819_chunks       |      12.9 |    14.8 |  12.4 |     12.8 |          13.0 |
```

- The English fine-tunes help English meeting and call audio (AMI 12.0 -> 9.8 Fourier, earnings 11.4 -> 8.4
  Musci) and hurt Mandarin, most on items over ~30 s: Musci returns 27 of 200 `ctx_zh` items at under 70% of the
  base's length, some with a stray "indeed". With them a list stops helping (Fourier `ctx_zh` 4.8 -> 11.1 with
  its own list).
- orukqwen stays within 0.5 of the base everywhere; the gain is too small to switch.
- Whisper turbo writes text on silence and noise (18 of 60 clips, 39 with an unrelated list), and a 100-word list
  as its prompt breaks it (`libri_other` 41.9).
- On recorded meetings of the client that uses this server (Mandarin and English, ~2,800 chunks, scored by that
  client), Qwen3-ASR-1.7B had the lowest error of the five on every meeting.
- Converting the two HF-native checkpoints: `convert_hf_to_gguf.py --outtype q8_0` writes the decoder but no
  `qwen3vl.rope.dimension_sections`; copy the base's `[24, 20, 20, 0]` into it (equal to plain rope for speech).
  Their audio encoders are the base's (max difference 2e-4), so the base mmproj works; `--mmproj` on them fails
  (`thinker_config`).
- The Speed column in these runs is not comparable: five servers shared one GPU and memory ran short (each test
  `llama-server` holds ~9.4 GB of RAM; run two at most on a 64 GB machine).

### Cohere Transcribe 2.0 (8 Dec 2026): better English, worse Mandarin

`CohereLabs/cohere-transcribe-2.0` (2B, trained from scratch, 14 languages including Mandarin, Apache-2.0) in
transformers (git main, bf16) behind a `/transcribe` shim, run `20261208-cohere2`. It takes no vocabulary list, so
only the `none` mode was run; the language is detected when none is sent. Error %, against the 4 Dec base run:

```markdown
| Set                 | Qwen3-ASR, no list | Qwen3-ASR, own list | Cohere 2.0 |
|---------------------|--------------------|---------------------|------------|
| libri_other         |                3.5 |                 3.3 |        2.9 |
| ami                 |               12.0 |                   - |        8.6 |
| earnings22          |               11.4 |                   - |        8.5 |
| voxpopuli           |                5.8 |                   - |        5.6 |
| aishell1            |                3.2 |                   - |        4.9 |
| ascend              |               10.2 |                   - |       12.6 |
| ctx_zh              |                2.1 |                 1.4 |        7.1 |
| ctx_zh, terms right |          1059/1301 |           1261/1301 |   475/1301 |
| ctx_en              |                7.5 |                 5.6 |        9.9 |
| ctx_zh_dialog       |                2.4 |                 1.4 |        6.6 |
| noise               |               0/60 |                   - |       0/60 |
| lecture_0819_chunks |               12.9 |                   - |        9.4 |
```

- The best English of any model tried (AMI 8.6, earnings 8.5, the lecture 9.4), and no text on noise.
- Mandarin is clearly worse: rare terms come out as homophones (冷煤 for 冷媒, 天篮 for 天蓝), and on
  code-switched speech it is 2.4 points behind. Without a list there is no way to fix names.
- On the client's recorded meetings it was best on the English one and 6-8 points worse on both Mandarin ones.
  About 2 points of that are decode loops (one word repeated dozens of times, which this server's
  `collapse_repeats` would cut); the rest is dropped words, often around English terms in Mandarin speech.

## Test server

```bash
CUDA_VISIBLE_DEVICES=0 CAPTURE_AUDIO=false ASR_INTERNAL_PORT=9013 VL_PORT=9014 TRANSCRIBE_CONTEXT_MAX=2000 \
    python server.py --port 9012
```

`TRANSCRIBE_CONTEXT_MAX=2000` because LibriSpeech's 100-word lists are ~1000 characters (median 992,
longest 1121) and the default cap of 1000 would cut some of them; every other list is far shorter.

## Files

| Path                              | What                                                        | In git |
|-----------------------------------|-------------------------------------------------------------|--------|
| `bench/asr_bench.py`              | fetch, run, score                                           | yes    |
| `bench/data/<set>/manifest.jsonl` | one line per item: audio path, reference, list              | no     |
| `bench/data/_pools.json`          | distractor lists                                            | no     |
| `bench/runs/<tag>/<set>.<mode>.jsonl` | one line per item: output, seconds, the list sent       | no     |
| `bench/runs/<tag>/summary.md`     | the table above for that run                                | yes    |
