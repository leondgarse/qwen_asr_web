# Qwen3-ASR Transcription Server

Speech-to-text service using the local Qwen3-ASR-1.7B model via llama.cpp.

## Start

```bash
python server.py                             # ASR, binds 0.0.0.0:9002
python server.py --port 9000                 # custom port
python server.py --qwenvl                    # + Qwen3-VL-4B-Instruct on VL_PORT (default 9004)
python server.py --qwenvl path/to/model.gguf # custom VL model
python server.py --qwenvl --vl-device 1      # VL on GPU 1 (2nd GPU), ASR on GPU 0
python server.py --asr-device 0 --qwenvl --vl-device 1  # explicit GPU assignment
python web_server.py                         # Web UI, binds 0.0.0.0:8001
python web_server.py --https                 # same over HTTPS (self-signed) — needed for mic off-localhost
```

Server loads models in the background; poll `GET /health` until `"status": "ready"`.

**As a daemon** (systemd *user* units, no sudo): `./systemd/install.sh` symlinks
`systemd/qwen-asr.service` (≙ `CAPTURE_AUDIO=true CUDA_VISIBLE_DEVICES=1 python server.py --qwenvl`)
and `systemd/qwen-asr-web.service` into `~/.config/systemd/user`, enables linger so they run
at boot and after logout, and starts them. API keys go in `~/.config/qwen-asr/env`
(`KEY=value`, mode 600) — systemd does not read `~/.bashrc`. Manage with
`systemctl --user {status,restart,stop} qwen-asr qwen-asr-web` and
`journalctl --user -u qwen-asr -f`. Edit the unit, then `systemctl --user daemon-reload`.

**Requires `llama-server` (llama.cpp ≥ b9173) on `PATH`.** Earlier builds load the model and
encode audio but transcribe everything as empty output. Build it with:

```bash
./install_llama_cpp.sh          # clone/pull, build with CUDA, install to ~/.local
CUDA_ARCH=86 ./install_llama_cpp.sh    # override autodetected compute capability
```

The script detects the GPU compute capability from `nvidia-smi`, bakes an
`INSTALL_RPATH` so the binaries resolve their own libraries, and refuses to finish if the
resulting build is older than b9173. The RPATH matters: a plain `cmake --install` leaves
binaries that only work when `LD_LIBRARY_PATH` happens to contain the install prefix, so they
run from an interactive shell but fail under systemd, cron, or any launcher with a clean
environment.

**Model files are optional.** If the local GGUF pair is missing, the server falls back to
`llama-server -hf <repo>`, which downloads the decoder *and* its mmproj into the shared HF
cache (`~/.cache/huggingface/hub`) and reuses them on later runs:

| | default repo | override |
|---|---|---|
| ASR | `ggml-org/Qwen3-ASR-1.7B-GGUF` | `--asr-hf` / `ASR_HF_REPO` |
| VL | `unsloth/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M` | `--vl-hf` / `VL_HF_REPO` |

Local files always win, so an existing setup downloads nothing. Set the repo to `""` to
require local files and fail with an explicit error instead. First run pulls ~2.5 GB (ASR) or
~3.3 GB (VL), hence `STARTUP_TIMEOUT` defaults to 1800 s.

## Core Files

| File | Purpose |
|---|---|
| `server.py` | FastAPI server — `/transcribe`, `/transcribe-streaming` (WebSocket), `/vl/health`, `/vl/proxy/{path}`; spawns `llama-server` subprocesses |
| `web_server.py` | Web UI server (port 8001) — serves `web/index.html`, `/api/chat`, `/api/translate`, `/api/extract-context`, `/api/session/*`, `/api/models`, `/api/config` |
| `web/index.html` | Instructor UI — sessions, AI chat (with image input), live mic transcription, auto-translation |
| `web/viewer.html` | Viewer UI — live transcription + translations via SSE, AI chat |
| `client_file.py` | **Primary client** — accepts a local audio path or URL (Bilibili, YouTube, etc.); URL inputs are downloaded via yt-dlp, then vocal extraction → resample → VAD → streaming ASR (outputs TXT format) |
| `client_mic.py` | Live microphone streaming client with VAD-based utterance detection |
| `process_video.py` | Extract audio from video, start server, transcribe, save JSON |
| `replay_capture.py` | Rebuild a `CAPTURE_AUDIO` session into a WAV + transcript; `--rerun` diffs current code against the live run |
| `bench/asr_bench.py` | Accuracy benchmark: `fetch` public sets + local lectures, `run` against a server, `score` (WER/CER, B-WER, entity recall, list leaks); `bench/README.md` |
| `Qwen/*.gguf` | GGUF weights — each model needs a decoder **and** a matching `mmproj-*` encoder |

## Web UI (`web/index.html`)

Three-panel layout served from `web_server.py` at `http://localhost:8001`:

- **Left**: Session list — auto-saved to `localStorage`, double-click to rename, ✕ to delete
- **Middle**: AI chat — Claude / Gemini / Mistral / Local VL; image attachment (🖼) visible only when `Local VL` selected; image thumbnails shown in history, clickable to enlarge (lightbox)
- **Right**: Live mic transcription — VAD-based, language selector, **auto-translate** target selector (shown next to source language when VL available), PDF/MD/TXT context upload (📎), export (⇩)

**Continuous capture** (`CONTINUOUS_CAPTURE`, on by default): every frame is streamed and the
*server* segments with Silero, rather than the browser's energy gate deciding what the model
sees. Measured on a real panel, the energy gate discarded 5.9 min of a 9.3 min recording
between utterances (19 of 48 gaps over 3 s, one of 60 s) — more speech thrown away than
transcribed, while Snapsight lost none of it in the same room. The browser VAD still runs, but
only to drive caption cadence and the auto-answer timer. Disable by setting
`localStorage.continuous_capture = '0'`.

**VAD pre-roll**: the browser VAD needs `SPEECH_TRIGGER` (5) frames of speech before it opens an
utterance, and those frames used to be discarded — so every utterance began ~150 ms into the
first word. Measured on a real session, 9 of 20 utterances started at ≥80% of their body energy,
i.e. already mid-word. A rolling `PREROLL_FRAMES` (10, ~300 ms) buffer is now replayed when
speech starts, and again across a force-flush boundary so words spoken at the cut are not lost
between two sockets.

**Panel divider**: Draggable 4px divider between chat and transcription panels; width saved to `localStorage`.

**Auto-translation**: each new segment is auto-translated if target language ≠ source language and VL is available. Result stored in `entry.translated`, broadcast to viewers via `pushToServer()`. Manual `⇄ Translate` / `✕ Delete` buttons appear at bottom-right of each entry on hover.

**Auto-answer + manual Ask-AI**: when a transcription segment ends with `?` (matched by `isQuestion()` — trailing `?` only, so self-answered segments like *"How much do you remember? Not much."* are skipped), `scheduleAutoAnswer()` arms a 10 s timer. The timer is cancelled if (a) a new VAD utterance starts at the mic level (`processVADFrame` → `cancelAutoAnswer()`), (b) the next final segment isn't itself a question, or (c) the user manually sends a chat message. On fire, it calls `askAIAboutSegment(-1, null, questionText)` which streams a response into the chat. Every segment also shows a **💬 Answer** button (questions) or **💬 Explain** button (statements) on hover; clicking routes through the same `askAIAboutSegment(idx, btn)` and bypasses the 10 s wait. Silence is measured from the mic VAD, not from ASR `final` arrivals, so ASR decoding lag does not eat into the 10 s window.

**Meeting Summary**: button next to Send, shown only when `/api/models` reports
`"summary": true` (server has `GEMINI_API_KEY` or `GOOGLE_API_KEY`). Sends the **whole**
session transcript — original `entry.text` only, never `entry.translated` — to
`POST /api/summary`, which always uses Gemini regardless of the chat model picker. Unlike
`/api/chat` it does not trim the transcript to the last 12k chars, since a summary of only the
tail would silently drop the start of the meeting. Result is streamed into the chat as a
normal assistant message.

**Chat backend**: `POST /api/chat` on `web_server.py`. The transcript sent with each message
is trimmed to the most recent 12k chars, except for Gemini, which gets it whole; the model
picker therefore defaults to Gemini when it is available (else the first listed, Local VL).
The 🖼 image button is still Local-VL-only. Server URL configurable via ⚙ settings button (persisted to `localStorage` and `POST /api/config`).

**Microphone**: browsers only allow `getUserMedia` in a **secure context** (HTTPS or
`localhost`) — the same reason hosted tools like Otter work anywhere. To record from another
machine, run `web_server.py --https` (self-signed cert generated once in `certs/`, covering
localhost, the hostname and its IPs; accept the warning once) or pass `--ssl-certfile`/
`--ssl-keyfile`. Over HTTPS the page cannot open `ws://` (mixed content), so it routes all ASR
traffic through the `/asr/*` relay on `web_server.py` (WebSocket + `/health` + `/capture/raw`),
which forwards to the host/port saved via `/api/config`; over HTTP it still connects to the
ASR server directly.

**Audio source selector**: 🎙 Mic (echo/noise cancellation on) vs 🔊 Speaker (all processing off for line-in). Changes VAD thresholds: Mic uses `silenceTrigger=20`, `energyThreshold=0.018`, `maxUttFrames=400` (~12 s force-flush); Speaker uses `silenceTrigger=30`, `energyThreshold=0.006`, `maxUttFrames=400` (~12 s force-flush).

**Streaming**: WebSocket opened at VAD speech-start; partial results shown as the model decodes. Partials broadcast to viewers via `pushPartial`.

**VL proxy**: all VL requests go through `GET|POST /vl/proxy/{path}` on the main server — no separate tunnel needed for `VL_PORT`.

**Pop-out button** (⧉): opens `/viewer?popout=1` in a 400×620 px window — live transcription feed that can be pinned on top via OS window manager.

**Mermaid rendering**: `scheduleRenderMermaid()` renders ` ```mermaid ``` ` fenced blocks. `normalizeMermaid()` (called inside `renderMd`) auto-wraps bare mermaid diagrams (lines starting with `graph TD/LR`, `flowchart`, `sequenceDiagram`, etc.) that VL models output as plain text.

## Viewer Page (`web/viewer.html`)

Served at `http://localhost:8001/viewer`.

- **Left**: AI chat (instructor's API keys — students need no keys; viewer stores its own keys in `localStorage` via ⚙ settings panel)
- **Right**: Live transcription via SSE — segments, partials, and translations all displayed; `entry.translated` patched into existing DOM entries when broadcast arrives after initial render; ⇄ Trans toggle shows/hides translations
- Export button (⇩) downloads TXT; auto-reconnects on SSE drop
- When opened as pop-out (`?popout=1`), shows transcription panel only

## Viewer Broadcast System

Session state held in-memory in `web_server.py`:

- `POST /api/session/push` — instructor page posts full session (name + segments + seq)
- `POST /api/session/partial` — live partial text pushed per frame
- `GET /api/session/stream` — SSE stream consumed by all viewer tabs; heartbeat every 20 s
- Sequence numbers deduplicate updates; restarting `web_server.py` clears state; viewers reconnect automatically

## VL Model (`--qwenvl`)

Started as a separate `llama-server` subprocess on `VL_PORT` (default 9004), serving an
OpenAI-compatible API.

- Needs a decoder GGUF **and** its `mmproj-*` vision encoder (`--qwenvl` / `--vl-mmproj`).
  Without the mmproj the server starts fine but reports `"vision": false` and rejects images —
  startup fails loudly rather than serving a text-only model.
- Uses ~3.5 GB VRAM for `Qwen3-VL-4B-Instruct-Q4_K_M` (vs 8-20 GB budgeted by the old vLLM
  path), so it comfortably shares a GPU with ASR; `--vl-device` pins it to a second GPU.
- Accessed via `/vl/proxy/...` on the main server — `web_server.py` never connects to
  `VL_PORT` directly.

## client_file.py Pipeline

```
input (local path OR URL)
  → yt-dlp download to downloads/<id>.<ext>   # only if input is a URL; cached by video id, skipped on re-run
  → demucs (htdemucs --two-stems vocals)      # optional, with --vocal-extraction
  → resample to 16kHz mono                    # scipy.signal.resample_poly
  → WebRTC VAD aggressiveness=2               # split into speech segments
  → stream each segment over WebSocket        # with optional vocabulary context
  → <stem>.txt                               # one text line per segment with timestamp
```

```bash
python client_file.py openclaw.mp3 --context foo.md --language en
python client_file.py 'https://www.bilibili.com/video/BV1jEnuz9ESc/' --language Chinese
```

**URL inputs** (`is_url()` → `download_url()` in `client_file.py`):
- Detected by `http://` / `https://` prefix; routed through `yt-dlp -f bestaudio/best --no-playlist -o 'downloads/%(id)s.%(ext)s'`
- `yt-dlp --get-id` resolves the video id first; if `downloads/<id>.*` already exists, the download step is skipped (re-runs are effectively instant)
- `detect_browser_for_cookies()` scans common profile dirs (Firefox, Chrome, Chromium, Edge, Brave) and auto-attaches `--cookies-from-browser <name>`; override via `--cookies-from-browser`
- Override the cache directory with `--download-dir`
- Requires `yt-dlp` (already in environment); not in `requirements.txt`

## client_mic.py

VAD-based real-time microphone transcription. Each detected utterance is sent as a separate WebSocket session.

```bash
python client_mic.py                   # English, localhost:9002
python client_mic.py -l zh             # Chinese
python client_mic.py -v                # verbose VAD debug output
python client_mic.py -e ws://host:port/transcribe-streaming
```

**VAD settings** (tunable at top of file):
- `VAD_AGGRESSIVENESS = 3` — level 3 filters background noise best
- `SILENCE_END_FRAMES = 33` — ~1 s of silence ends an utterance
- `ENERGY_THRESHOLD = 0.018` — RMS threshold; raise if background noise triggers false starts

## Server Internals (`server.py`)

Rather than loading models in-process, the server spawns `llama-server` subprocesses and proxies
to them (ASR on `ASR_INTERNAL_PORT`, default 9003; VL on `VL_PORT`).

**Requires llama.cpp ≥ b9173.** Earlier builds load the model and encode audio but transcribe
everything as empty output (`language None<asr_text>`) — see llama.cpp issue #22357.

**GGUF models ship as two files**: a decoder plus an `mmproj-*` encoder. This differs from the
HF safetensors layout that vLLM uses, where the vision/audio encoder lives inside the same file.
Passing only the decoder starts the server successfully but *silently* disables audio/image
input, so `load_models()` verifies `/props` reports the expected modality and fails startup if
not.

**Language forcing** uses an assistant-prefill message (`_asr_request_body`):

```python
{"role": "assistant", "content": f"language {language}<asr_text>"}
```

llama-server's `--prefill-assistant` (on by default) continues this message rather than starting
a new turn — the same mechanism as vLLM's `_build_text_prompt`. Without it the model
auto-detects language per segment and drifts to Chinese/Thai/Spanish on short filler utterances
(24 drifted lines over a 57-min lecture; 0 with prefill). Setting the language via the `system`
field does **not** work — that slot is the vocabulary context.

**Streaming is re-transcription, not incremental.** llama.cpp has no equivalent of
`init_streaming_state`/`streaming_transcribe`, so partials come from re-transcribing a growing
window of the utterance every `STREAM_PARTIAL_EVERY_S`. Partials run as cancellable background
tasks so audio intake never blocks; the `final` is one clean pass over the whole utterance and
matches `/transcribe` exactly.

**Server-side VAD re-segmentation.** Both `/transcribe` and the streaming `final` re-segment
audio via `vad_split()` before decoding: whole-file uploads and long utterances otherwise
overflow the model context (llama-server returns 400, and quality collapses past ~120 s well
before that). Segments are merged toward `STREAM_VAD_TARGET_S` and boundaries are placed
**only in the gaps between speech regions**, never inside one — the rule Qwen3-ASR-Toolkit
uses to avoid mid-sentence cuts. Defaults to Silero VAD (`STREAM_VAD_BACKEND=silero`), falling
back to `webrtcvad` if `silero-vad` is not installed. The browser's own VAD in
`web/index.html` is untouched: its ~12 s force-flush (`maxUttFrames`, lowered in commit
`d2e5300`) exists for caption latency and drives the auto-answer timer.

**Audio capture (`CAPTURE_AUDIO`).** Off by default. When enabled, two things are stored under
`captures/<session>/`, alongside a `transcript.jsonl` row per file:

- `*_RAW.wav` — the browser's **continuous pre-VAD, pre-gain stream** for the whole recording,
  uploaded once on stop via `POST /capture/raw`. Stored as int16 verbatim, bit-identical to
  what the browser captured.
- `*_NNN.wav` — the individual utterances the VAD sent, with the text the server produced live.

The raw file exists because the utterance WAVs are *not* the session: they contain only what
the VAD chose to send. On a measured session that discarded **21% of wall time**, and
utterances overlapped, so the original stream cannot be reconstructed from them. Note audio
never passes through `web_server.py` — the browser opens its WebSocket straight to the ASR
server — so capture necessarily lives here. Audio is
saved *before* auto-gain, so a capture reflects what the browser actually sent. The client
passes its session name in the `start` message, so a whole lecture groups into one directory
even though each utterance is a separate WebSocket. `CAPTURE_MAX_MB` (default 20480) stops the
directory growing without bound, but only throttles utterance WAVs: the raw stream is always
written, since at the old 2048 MB default the cap silently discarded a whole 40-min meeting
while `/capture/raw` still reported success. It now returns `saved: false` on failure, the
browser then downloads the recording as a WAV, and `/health` → `capture` reports directory
size, cap and free disk. Every failure is logged and swallowed — capture must never break a
live lecture. Clients that send no session name get one timestamped directory per WebSocket,
i.e. one per utterance; those are test leftovers and safe to prune.

`replay_capture.py` turns a capture back into a fixture:

```bash
python replay_capture.py captures/CS5432_week_3           # stitch to <session>.wav + .txt
python replay_capture.py captures/CS5432_week_3 --rerun   # re-transcribe, diff vs the live run
```

This is the practical way to get real in-class audio for testing the mic path, which is
otherwise the hardest input to reproduce. Note it records real lecture audio including student
voices — enable it deliberately.

**Auto-gain (`normalize_gain`).** Lecture-hall recordings arrive far quieter than a close mic
— measured RMS 0.0085-0.014 vs ~0.05. At those levels the model mis-decodes (`consent` →
`science`/`Tencent`) and, when a vocabulary context is set, falls back to regurgitating it.
Every request is normalized to `AUDIO_TARGET_RMS` (peak-limited, amplify-only, capped at
`AUDIO_MAX_GAIN`). This is the single highest-impact fix measured: mic-pipeline WER on a quiet
lecture went **96.4% → 31.6%**. `web/index.html` does the same adaptively on the browser side
before its VAD test, because a fixed `energyThreshold` assumes a fixed input level — at 0.018
the browser VAD captured 89% of a close-mic lecture but only **5-9%** of three hall recordings,
so >90% of speech never reached the model at all.

**Context leakage guard.** With a vocabulary context set, a segment containing no speech makes
the highest-probability continuation a copy of the system prompt — the model emits the context
verbatim as if it were transcribed speech. This is *not* fixable by prompt wording:
Qwen3-ASR is an audio→text model, not instruction-following, so "Reference only — do NOT
transcribe this" and the `[ASR_CONTEXT_START]`/`[ASR_CONTEXT_END]` sentinels are echoed along
with the terms (`server.py`'s `strip_prompt()` removes them after the fact instead). Three
layers *prevent* the generation, verified 6/6 leaks blocked with 5/5 real speech preserved:

1. `speech_ratio()` — webrtcvad frame ratio. Non-speech measures ≤0.02, real speech ≥0.30, so
   a low ratio skips the request entirely (free).
2. Language probe — re-asks *without* the language prefill and drops the segment if the model
   answers `language None`. The prefill that forces language suppresses this signal, which is
   why it must be probed separately. Only runs for borderline audio (one extra request).
3. `scrub_context()` — cleans the decoded text. The earlier 4-gram whole-line check failed
   in production: it split on whitespace only, so `"Consent Obligation."` (model) never
   matched `"Consent Obligation"` (slide), scoring **0.00 on real leaks**. It also only ever
   dropped entire segments, while the common form is a leak *appended to real speech*. The
   replacement is punctuation-insensitive, collapses repetition loops first (`X. X. X.` shares
   its n-gram profile with a single `X`), drops the line if ≥`CONTEXT_GUARD_OVERLAP` of it is
   context, then trims context spans from the edges only — a term mid-sentence is usually the
   lecturer genuinely saying it. With a context, a doubled phrase is kept unless it is a list
   term (real "I'm I'm"); `_cut_recitals()` cuts a run of 3+ list terms separated by , 、 ;
   anywhere in the line; and when anything was cut, `CONTEXT_RETRY` decodes the segment again
   without the context and keeps that if clearly longer (the model can recite the list *in
   place of* the rest of the sentence). Lines with CJK trim edges by whole terms (`_trim_terms()`).

Set `CONTEXT_GUARD=false` to disable. Measure any change here with `bench/` (`bench/README.md`):
its `ctx` and `distract` modes send a matching and an unrelated list to public sets with human
references, plus no-speech clips.

**Speech gate (`SPEECH_GATE`).** Layers 1-2 above, plus `collapse_repeats(max_rep=2)`, also
run when *no* context is set. `vad_split()` sends a buffer whole when it finds no speech, and
the model invents text on room noise: a real meeting opened with 9 min of "The first is the
first of the three." ×8, song lyrics and "oh, oh, oh…" loops. Over 2829 captured utterances,
all 6 below the 0.05 ratio were hallucinations and none lay between 0.05 and 0.15.

**llama-server watchdog.** `llama_watchdog()` restarts a child that exits after a successful
startup (backoff to 5 min). The Python process survives its children, so systemd never
restarts anything: a VL CUDA fault (`illegal instruction` in `mul_mat_q`) once left
translation returning 500 for the rest of a meeting.

Measured against a human-checked transcript (`data/08_19_1_10min.txt`, 1279 words):
**12.4% WER** through `/transcribe`. For reference, on the same audio the browser's live RMS
VAD scores 25.6% and `client_file.py`'s webrtcvad scores 26.0%.

Measured on `data/08_14_3.wav` (57 min) vs the vLLM reference transcript: 4.6% word divergence,
0 language-drift lines, ~84 s wall (vs ~597 s for vLLM). Q8_0 and bf16 differ by only 0.9% from
each other, while bf16 is 2.2× slower and 1.9× the disk — Q8_0 is the better default.

### Server Env Vars

| Variable | Default | Notes |
|---|---|---|
| `ASR_MODEL_PATH` | `Qwen/Qwen3-ASR-1.7B-Q8_0.gguf` | decoder GGUF (`--asr-model`) |
| `ASR_MMPROJ_PATH` | `Qwen/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` | audio encoder (`--asr-mmproj`) |
| `VL_MODEL_PATH` | `Qwen/Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | VL decoder (`--qwenvl MODEL`) |
| `VL_MMPROJ_PATH` | `Qwen/mmproj-Qwen3-VL-4B-Instruct-F16.gguf` | vision encoder (`--vl-mmproj`) |
| `LLAMA_SERVER_BIN` | `llama-server` | full path if not on `PATH` |
| `ASR_HF_REPO` | `ggml-org/Qwen3-ASR-1.7B-GGUF` | HF GGUF repo used when local ASR files are absent (`--asr-hf`) |
| `VL_HF_REPO` | `unsloth/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M` | HF GGUF repo used when local VL files are absent (`--vl-hf`) |
| `ASR_INTERNAL_PORT` | `9003` | internal ASR llama-server port |
| `ASR_CTX_SIZE` / `VL_CTX_SIZE` | `8192` | `-c` context size |
| `ASR_NGL` / `VL_NGL` | `99` | layers to offload to GPU |
| `ASR_PARALLEL` | `2` | llama-server `--parallel` slots |
| `ASR_SLEEP_IDLE_S` / `VL_SLEEP_IDLE_S` | `300` | llama-server `--sleep-idle-seconds`: unload weights after idle (ASR 3.8 GB → 0.2 GB VRAM), ~3 s reload on next request; `/health`/`/props` don't wake it; `-1` keeps resident |
| `STREAM_VAD_BACKEND` | `silero` | `silero` or `webrtc` for server-side re-segmentation |
| `STREAM_VAD_TARGET_S` | `8.0` | merge speech regions toward this length |
| `STREAM_VAD_MAX_S` | `15.0` | hard cap per segment |
| `STREAM_VAD_MIN_S` | `8.0` | utterances shorter than this are sent unsegmented |
| `CONTEXT_GUARD` | `true` | prevent context regurgitation on non-speech |
| `CONTEXT_GUARD_VAD_RATIO` | `0.05` | below this speech ratio, skip the request |
| `CONTEXT_GUARD_PROBE_RATIO` | `0.15` | below this, run the language probe |
| `CONTEXT_GUARD_OVERLAP` | `0.75` | drop output with this 3-gram overlap vs context (leaks score 1.00, real speech ≤0.50) |
| `CONTEXT_RETRY` | `true` | after the guard cut something, decode again without context; keep it if clearly longer |
| `TRANSCRIBE_CONTEXT_MAX` | `1000` | longest `context` accepted by `POST /transcribe` |
| `CAPTURE_AUDIO` | `false` | save received utterances to `CAPTURE_DIR` for testing |
| `CAPTURE_DIR` | `captures` | where captures are written |
| `CAPTURE_MAX_MB` | `20480` | stop saving utterance WAVs past this; raw stream always saved |
| `SPEECH_GATE` | `true` | VAD-ratio skip + language probe + repeat collapse even without a context |
| `LLAMA_WATCHDOG_S` | `10` | interval for checking/restarting crashed llama-server children |
| `AUDIO_TARGET_RMS` | `0.08` | normalize input to this RMS; `0` disables |
| `AUDIO_MAX_GAIN` | `20.0` | cap on auto-gain |
| `STREAM_PARTIAL_EVERY_S` | `1.5` | seconds between streaming partials |
| `STREAM_PARTIAL_MIN_S` | `1.0` | min audio before first partial |
| `STREAM_MAX_UTTERANCE_S` | `30.0` | cap on re-transcribed window |
| `STARTUP_TIMEOUT` | `1800` | seconds to wait for llama-server ready (first run may download GBs) |

`MAX_NEW_TOKENS` (default `512` here), `ASR_PORT`, `VL_PORT`, `ASR_DEVICE`, `VL_DEVICE`, and
`ENABLE_ASR_MODEL` behave as in `server.py`.

## Web Server CLI Args

| Arg | Default | Description |
|---|---|---|
| `--asr-host` | `localhost` | ASR server host |
| `--asr-port` | `9002` | ASR server port |
| `--port` | `8001` | Web server port |
| `--https` | off | Serve HTTPS with an auto-generated self-signed cert in `certs/` |
| `--ssl-certfile` / `--ssl-keyfile` | — | Use your own cert/key (env `SSL_CERTFILE`/`SSL_KEYFILE`) |

## Web Server API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Serve `web/index.html` (no-cache) |
| `/viewer` | GET | Serve `web/viewer.html` (no-cache) |
| `/api/chat` | POST | SSE chat stream — routes to Claude/Gemini/Mistral/local-vl |
| `/api/translate` | POST | Translate a text segment via VL model |
| `/api/summary` | POST | SSE meeting summary of the full transcript via Gemini |
| `/api/extract-context` | POST | Parse PDF/MD/TXT; returns first 4000 chars |
| `/api/models` | GET | List available models; `?all=true` includes disabled ones |
| `/api/config` | POST | Save ASR host/port to persistent JSON |
| `/api/session/push` | POST | Instructor pushes full session state to broadcast |
| `/api/session/partial` | POST | Instructor pushes live partial text |
| `/api/session/stream` | GET | SSE stream for viewers |
| `/asr/transcribe-streaming` | WS | Relay to the ASR server's streaming socket (used over HTTPS) |
| `/asr/{path}` | GET/POST | Relay to ASR HTTP endpoints, e.g. `/health`, `/capture/raw` |

## Key Notes

- **Audio format for streaming**: PCM 16-bit signed little-endian, 16kHz mono. Send `{"type":"start","format":"pcm_s16le","sample_rate_hz":16000}` before audio bytes, then `{"type":"stop"}`.
- **Event recordings**: always run demucs vocal extraction first — background music causes hallucination.
- **GGUF needs an mmproj**: a decoder-only GGUF starts fine but silently reports `"audio": false` / `"vision": false` and rejects media. Always pass `--mmproj`.
- **llama.cpp build matters**: < b9173 transcribes audio as empty output. Check with `llama-server --version`.
- **Server restart required** after any change to `server.py` endpoints.
- **Viewer broadcast relay**: session state held in-memory in `web_server.py`; restarting clears it. Viewers reconnect automatically via SSE.
- **Translation history**: `entry.translated` stored in session alongside `entry.text`; persisted to `localStorage` and broadcast via SSE so viewers receive translations.
- **HTML caching**: `web/index.html` and `web/viewer.html` served with `Cache-Control: no-cache` headers.
- **Context stripping** (`strip_prompt()` in `server.py`): removes instruction prompts from ASR output when a vocabulary context is provided. Uses sentinel tags, instruction markers, exact-line matching, and prefix detection as cascading fallbacks.
- **Gemini**: key from `GEMINI_API_KEY` or `GOOGLE_API_KEY`; model defaults to the
  `gemini-flash-latest` alias (override with `GEMINI_MODEL`). The old pinned
  `gemini-2.0-flash` was retired and returned 404.
- **API keys**: server reads from env vars; clients can override per-request via `api_keys` field in `/api/chat`. Viewer stores its own keys in `localStorage` only.
