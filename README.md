# Qwen3-ASR Transcription Server

Local speech-to-text service powered by [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR), with a FastAPI backend and clients for files, microphone, and video.

![Web UI overview](qwen_asr_web.jpg)

## Features

- **File transcription** — MP3/WAV/M4A/video audio, or a Bilibili / YouTube URL → timestamped TXT
- **Vocal extraction** — isolates human voice from background music before ASR (via [demucs](https://github.com/facebookresearch/demucs))
- **VAD segmentation** — WebRTC VAD splits audio into speech segments
- **Vocabulary context** — feed a PDF or Markdown document to improve domain-specific terminology
- **Streaming** — real-time transcription over WebSocket; audio sent as captured, partial results shown immediately
- **Microphone input** — live transcription from system mic
- **Web UI** — instructor interface with session management, live mic transcription, AI chat, segment translation, and export
- **Viewer page** — read-only live view for students; receives real-time transcription, partials, and translations via SSE; includes AI chat using the instructor's API keys
- **Pop-out window** — ⧉ button opens a floating transcription-only viewer that can be pinned on top via the OS window manager
- **Mermaid diagrams** — AI responses with diagram syntax are rendered as SVG (both fenced blocks and bare VL output)
- **Qwen-VL** — optional vision-language model (`--qwenvl`) for image-aware chat and per-segment auto-translation
- **Auto-answer + Ask-AI button** — questions ending in `?` auto-trigger a chat answer after ~10 s of mic silence; every segment also has a **💬 Answer** / **💬 Explain** button to query the AI on demand

## Models

| Model | Size | Purpose |
|---|---|---|
| `Qwen3-ASR-1.7B-Q8_0.gguf` + `mmproj-*` | ~2.5 GB | Speech recognition |
| `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` + `mmproj-*` *(optional)* | ~3.3 GB | Vision-language chat + translation |

Both models run as `llama-server` subprocesses (ASR on an internal port, VL on `VL_PORT`,
default 9004), which `server.py` spawns and proxies to.

**GGUF models ship as two files** — a decoder plus an `mmproj-*` encoder — unlike the HF
safetensors layout where the encoder lives inside the same file. Passing only the decoder
starts the server successfully but silently disables audio/image input, so startup verifies
the reported modality and fails loudly instead.

**Requires llama.cpp ≥ b9173** providing `llama-server` on `PATH` — build it with
`./install_llama_cpp.sh` (detects your GPU's compute capability, bakes an RPATH so the
binaries work outside an interactive shell, and verifies the build number). Earlier builds load the
model and encode audio but transcribe everything as empty output.

**Weights download themselves.** If the local GGUF pair is missing, the server falls back to
`llama-server -hf`, pulling the decoder and its mmproj into `~/.cache/huggingface/hub`
(`ggml-org/Qwen3-ASR-1.7B-GGUF`, `unsloth/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M` by default;
override with `--asr-hf` / `--vl-hf`). Local files always take precedence.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

### 1. Start the ASR server

```bash
CUDA_VISIBLE_DEVICES=0 python server.py
CUDA_VISIBLE_DEVICES=0 python server.py --port 9000                             # custom port
CUDA_VISIBLE_DEVICES=0 python server.py --qwenvl                                # + Qwen3-VL-4B-Instruct
CUDA_VISIBLE_DEVICES=0 python server.py --qwenvl path/to/model.gguf             # custom VL model
CUDA_VISIBLE_DEVICES=0,1 python server.py --qwenvl --vl-device 1                # VL on GPU 1, ASR on GPU 0
CUDA_VISIBLE_DEVICES=0,1 python server.py --asr-device 0 --qwenvl --vl-device 1 # explicit GPU assignment
```

Poll `GET /health` until `"status": "ready"` before sending requests.

**GPU requirements:**

| Config | GPU needed |
|---|---|
| ASR only | ~8 GB (3.87 GB weights + ~2 GB encoder profiling + ~2 GB KV cache at `max_model_len=4096`) |
| ASR + VL, same GPU | ~20 GB free at startup; VL context limited to 2048 tokens |
| ASR + VL, separate GPUs (`--vl-device`) | ~10 GB each; VL context 4096 tokens — tested on 2× 11 GB |

**Key env vars:**

| Variable | Default | Description |
|---|---|---|
| `ASR_MODEL_PATH` | `Qwen/Qwen3-ASR-1.7B-Q8_0.gguf` | Decoder GGUF |
| `ASR_MMPROJ_PATH` | `Qwen/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf` | Audio encoder GGUF |
| `VL_MODEL_PATH` | `Qwen/Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | VL decoder GGUF |
| `VL_MMPROJ_PATH` | `Qwen/mmproj-Qwen3-VL-4B-Instruct-F16.gguf` | VL vision encoder GGUF |
| `LLAMA_SERVER_BIN` | `llama-server` | Full path if not on `PATH` |
| `ASR_HF_REPO` | `ggml-org/Qwen3-ASR-1.7B-GGUF` | Fallback HF repo when local ASR GGUFs are absent |
| `VL_HF_REPO` | `unsloth/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M` | Fallback HF repo when local VL GGUFs are absent |
| `STREAM_VAD_BACKEND` | `silero` | `silero` or `webrtc` for server-side re-segmentation |
| `CONTEXT_GUARD` | `true` | Prevent context regurgitation on non-speech segments |
| `TRANSCRIBE_CONTEXT_MAX` | `1000` | Longest `context` accepted by `POST /transcribe`, in characters |
| `CONTEXT_RETRY` | `true` | When the context guard cut something from a segment, decode it again without the context and keep that if clearly longer (the recital replaced speech) |
| `VL_PORT` | `9004` | Internal port for VL subprocess |
| `ASR_PORT` | `9002` | Default port; overridden by `--port` CLI arg |
| `ASR_DEVICE` | `""` | GPU index for ASR model (overridden by `--asr-device`) |
| `VL_DEVICE` | `""` | GPU index for VL subprocess (overridden by `--vl-device`); empty = share GPU with ASR |
| `ENABLE_ASR_MODEL` | `true` | |
| `SPEECH_GATE` | `true` | Skip non-speech audio and collapse repetition loops even without a context — otherwise room noise decodes as invented text |
| `CAPTURE_AUDIO` | `false` | Save session audio under `captures/` for testing (see below) |
| `CAPTURE_MAX_MB` | `20480` | Stop saving per-utterance WAVs past this size; the raw session stream is always saved |
| `LLAMA_WATCHDOG_S` | `10` | How often to check that the llama-server children are alive; a crashed one is restarted |

### Run as a service (systemd)

Two systemd **user** units — no sudo — keep the ASR server and the Web UI running at boot,
after logout, and across crashes:

| Unit | Runs |
|---|---|
| `qwen-asr` | `CAPTURE_AUDIO=true CUDA_VISIBLE_DEVICES=1 python server.py --qwenvl` (ASR + VL) |
| `qwen-asr-web` | `python web_server.py` (port 8001) |

```bash
./systemd/install.sh    # symlink units into ~/.config/systemd/user, enable linger, start both
```

**API keys** go in `~/.config/qwen-asr/env` (`KEY=value` per line, mode 600, created empty
by the installer). systemd does not read `~/.bashrc`, so keys exported there are invisible to
the services:

```bash
echo 'GEMINI_API_KEY=...' >> ~/.config/qwen-asr/env
systemctl --user restart qwen-asr-web
```

**Day to day:**

```bash
systemctl --user status qwen-asr qwen-asr-web       # running? since when?
systemctl --user restart qwen-asr                   # after pulling changes to server.py
systemctl --user restart qwen-asr-web               # after changes to web_server.py (HTML needs no restart)
systemctl --user stop qwen-asr qwen-asr-web
journalctl --user -u qwen-asr -f                    # follow the ASR log (includes llama-server output)
journalctl --user -u qwen-asr-web --since today     # Web UI access log
curl -s localhost:9002/health | python -m json.tool # capture state, llama-server restart counts
```

To change flags or env vars, edit `systemd/qwen-asr.service` (the installed unit is a symlink
to it), then `systemctl --user daemon-reload && systemctl --user restart qwen-asr`. Settings
that are machine-specific and not worth committing belong in `~/.config/qwen-asr/env`
instead; both units read it.

**Crash recovery.** `Restart=always` covers the Python processes. The llama-server children
(ASR on 9003, VL on 9004) are supervised by `server.py` itself: if one exits — e.g. a CUDA
fault — it is restarted within ~`LLAMA_WATCHDOG_S`, and `/health` counts it in
`llama_restarts`. Without this, a VL crash would leave translation failing for the rest of a
session while everything else looked healthy.

**Captured audio** lands in `captures/<session name>/`: a `*_RAW.wav` of the whole recording,
written when you press stop, plus per-utterance WAVs and `transcript.jsonl`. Check
`/health` → `capture` before an important session: `utterances_ok: false` means the
directory is over `CAPTURE_MAX_MB` (prune old sessions). If the server ever fails to save the
raw stream, the browser downloads it as a WAV instead.

**Who used it.** The Web UI log records the client IP of every request (no user identity):

```bash
journalctl --user -u qwen-asr-web --since today --no-pager \
  | grep -oE 'INFO: +[0-9.]+' | awk '{print $2}' | sort | uniq -c
```

Instructor pages post to `/api/session/push`; viewers hold `/api/session/stream` open.

### 2. Transcribe a file or URL

```bash
python client_file.py audio.mp3 --language English
python client_file.py 'https://www.bilibili.com/video/BV1jEnuz9ESc/' --language Chinese    # Bilibili
python client_file.py 'https://www.youtube.com/watch?v=...' --language English             # YouTube
```

URL inputs are downloaded via `yt-dlp -f bestaudio/best` into `downloads/<video-id>.<ext>` and then fed through the same pipeline. The download step auto-attaches `--cookies-from-browser` from the first installed browser it detects (Firefox / Chrome / Chromium / Edge / Brave), which is usually required for Bilibili. Re-running with the same URL reuses the cached download — only the ID-resolution call is re-issued.

| URL-related flag | Default | Effect |
|---|---|---|
| `--download-dir` | `downloads` | Where downloaded media is cached (keyed by video id) |
| `--cookies-from-browser` | auto-detect | Override which browser yt-dlp pulls cookies from (`firefox`, `chrome`, `chromium`, `edge`, `brave`) |

For event recordings with background music, add `--vocal-extraction` to run demucs first:

```bash
python client_file.py event_recording.mp3 --vocal-extraction --context slides.md --language English
```

Timestamps can be offset (e.g. recordings starting mid-event):

```bash
python client_file.py event_recording.mp3 --offset 1:30:00   # hh:mm:ss
python client_file.py event_recording.mp3 --offset 18:00     # hh:mm
python client_file.py event_recording.mp3 --offset 18        # hh (hours)
```

Output: `<stem>.txt` — one line per speech segment:

```
[0:01:23] So clustering is an unsupervised learning task.
```

**How it works internally:**

```
input (local path OR URL)
  → [yt-dlp download]        only when input is a URL; cached by video id
  → [demucs htdemucs]        only with --vocal-extraction
  → resample to 16kHz mono
  → WebRTC VAD (level 2)     split into speech segments
  → stream over WebSocket    with optional vocabulary context
  → <stem>.txt
```

> **When to use `--vocal-extraction`:** event recordings (conferences, meetups) with background music and PA noise — and the same applies to many Bilibili / YouTube clips with BGM. Without it the ASR model hallucinates repetitive generic phrases when fed music. For clean lecture/interview audio it is unnecessary overhead (adds several minutes of CPU time). Separated tracks are cached in `separated/` next to the audio file and reused on subsequent runs. Requires `pip install demucs`.

> **`yt-dlp`** is required only for URL inputs and is not in `requirements.txt` — install with `pip install yt-dlp`. If a Bilibili download fails with an auth error, log into Bilibili in your browser first (the cookies are picked up automatically) or pass `--cookies-from-browser firefox` explicitly.

### 3. Live microphone transcription

```bash
python client_mic.py                       # English, localhost:9002
python client_mic.py -l zh                 # Chinese
python client_mic.py -l English            # full name also works
python client_mic.py -v                    # verbose VAD debug output
python client_mic.py -e ws://host:9002/transcribe-streaming  # remote server
```

Speak into the mic; each detected utterance is transcribed and printed with a timestamp. Press `Ctrl+C` to stop.

**Tunable VAD constants** (top of `client_mic.py`):

| Constant | Default | Effect |
|---|---|---|
| `VAD_AGGRESSIVENESS` | `3` | 0–3; higher = stricter speech detection |
| `SILENCE_END_FRAMES` | `~33` | frames of silence to end an utterance (~1 s) |
| `ENERGY_THRESHOLD` | `0.018` | RMS floor; raise to suppress background noise |

If stuck on `[Recording...]`, background noise is triggering speech detection — increase `VAD_AGGRESSIVENESS` or `ENERGY_THRESHOLD`.

**Client file options** (`client_file.py`):

| Option | Default | Effect |
|---|---|---|
| `--offset` | `0:00:00` | Add time offset to all timestamps. Format: `hh:mm:ss`, `hh:mm`, or `hh` (e.g. `18:00` = 18 h, `1:30:00` = 1.5 h) |
| `--output` | `<stem>.txt` | Custom output file path |
| `--download-dir` | `downloads` | Cache directory for URL inputs (keyed by video id) |
| `--cookies-from-browser` | auto-detect | Which browser yt-dlp pulls cookies from (`firefox`, `chrome`, `chromium`, `edge`, `brave`) |

### 4. Transcribe a video file

```bash
python process_video.py lecture.mp4 --text-out transcription.json
```

Extracts audio via ffmpeg, starts the server, transcribes, saves JSON.

### 5. Web UI

Start the web UI server alongside the ASR server:

```bash
# Set at least one AI provider API key
ANTHROPIC_API_KEY=sk-...  python web_server.py   # Claude
GEMINI_API_KEY=...         python web_server.py   # Gemini (GOOGLE_API_KEY also works); enables Meeting Summary
MISTRAL_API_KEY=...        python web_server.py   # Mistral
```

Optionally override server ports via CLI args:

```bash
# Connect to remote ASR server
python web_server.py --asr-host 192.168.1.100 --asr-port 9003

# Run on custom ports
python web_server.py --port 8002
```

Then open `http://localhost:8001` (or custom port) in a browser.

**Instructor page** (`/`) — three-panel layout:
- **Left** — session list, auto-saved to `localStorage`; double-click to rename, ✕ to delete
- **Middle** — AI chat about the current session's transcription; supports image attachment (🖼) when using Local VL
- **Right** — live mic transcription with VAD; language selector; auto-translation target selector (shown next to language when VL is available); PDF/MD/TXT context upload (📎); export (⇩)

The left/right panel boundary is a draggable divider; width is saved to `localStorage`.

**Audio source**: toggle between 🎙 Mic (echo/noise cancellation on) and 🔊 Speaker/Line-in (all processing off). Speaker mode uses a shorter max-utterance window (~18 s force-flush) suited for recording desktop audio.

**Auto-translation**: when a target language different from the source is selected, each new transcription segment is automatically translated after it arrives. The `⇄ Translate` / `✕ Delete` buttons appear at the bottom-right of each entry on hover. Translations are broadcast to viewers.

**Auto-answer + Ask-AI**: when a transcription segment ends with a question mark (`?`), a 10-second silence timer starts. If no new speech is detected at the mic during that window, the AI auto-answers the question in the chat panel. The timer is cancelled the moment the speaker resumes talking — silence is measured at the microphone (VAD), not after ASR finishes decoding, so it stays accurate even with ASR lag. Every segment also exposes a **💬 Answer** button (for questions) or **💬 Explain** button (for statements) on hover; clicking it asks the AI immediately and bypasses the 10 s wait.

**Image chat**: select `Local VL` in the model dropdown, attach an image (🖼), and ask a question. The image thumbnail is shown in the chat history and can be clicked to enlarge.

**Mermaid diagrams**: AI responses containing Mermaid diagrams are rendered as SVG. Both fenced ` ```mermaid ``` ` blocks and bare diagram syntax output by VL models (e.g. `graph TD`, `flowchart`, `sequenceDiagram`) are supported.

**Pop-out transcription window**: click ⧉ in the transcription panel header to open a floating 400×620 px viewer window. It receives live updates via SSE and can be pinned always-on-top using the OS window manager — useful for monitoring transcription while working in another app.

**Settings** (⚙): collapsible panel in the transcription header to configure ASR server host/port. Settings are saved to `localStorage` and synced to `web_server.py` via `POST /api/config`.

> **Microphone** requires a secure context (HTTPS or localhost). For access from another machine, run `python web_server.py --https` and open `https://<host>:8001` (accept the self-signed certificate once), or supply your own with `--ssl-certfile`/`--ssl-keyfile`. ASR traffic is then relayed through the web server, so only port 8001 needs to be reachable.

**Remote access via SSH tunnel** (single port, no VL port needed):

```bash
ssh -p <port> -L 9002:localhost:9002 user@remote-host
```

All VL traffic is proxied through the main server (`/vl/proxy/...`), so only one tunnel is needed.

### 6. Viewer page (live lecture feed)

Students open `http://[your-ip]:8001/viewer` on the same network.

- **Left** — AI chat (uses the instructor's API keys; students need no accounts; viewers can also set their own API keys via the ⚙ settings panel, stored in `localStorage` only)
- **Right** — live transcription updated in real-time via SSE, including partial text and translations; ⇄ Trans button toggles translation visibility; ⇩ export downloads TXT

The instructor's page automatically pushes each new segment (with translation if enabled) to `web_server.py`, which relays them to all connected viewers. Session state is held in memory — restarting `web_server.py` clears it; viewers reconnect automatically.

#### Same-network access (simple)

Students browse to `http://[instructor-local-ip]:8001/viewer`. Find your local IP with `ip route get 1` or `hostname -I`.

> Many public/university WiFi networks enable **AP isolation**, which blocks device-to-device traffic. If students can't reach the page, use the SSH tunnel approach below.

#### Remote access via SSH reverse tunnel (recommended for classroom WiFi)

```bash
ssh -R 0.0.0.0:8001:localhost:8001 -i ~/.ssh/your-key.pem ubuntu@<relay-server-ip>
```

Students open `http://<relay-server-ip>:8001/viewer`. For a resilient tunnel that auto-reconnects:

```bash
autossh -M 0 -o "ServerAliveInterval 30" -o "ServerAliveCountMax 3" \
  -o "ExitOnForwardFailure=yes" \
  -R 0.0.0.0:8001:localhost:8001 -i ~/.ssh/your-key.pem ubuntu@<relay-server-ip> -N
```

**One-time relay server setup** (AWS EC2 or any VPS):

```bash
sudo ufw allow 8001
echo 'GatewayPorts clientspecified' | sudo tee -a /etc/ssh/sshd_config
sudo systemctl restart ssh
```

For AWS EC2: also open port 8001 in the instance's **Security Group inbound rules**.

## HTTP API

### `POST /transcribe`

```bash
curl -F "files=@audio.wav" "http://localhost:9002/transcribe?language=English"
curl -F "files=@audio.wav" -F "context=Alice Tan, Bob Lim, Acme Labs, MiniCPM, DocOwl" "http://localhost:9002/transcribe?language=zh"
```

`context` (optional form field) is a vocabulary hint, the same as the WebSocket's: names and terms the model
should spell. It goes through the same context guard, and is capped at `TRANSCRIBE_CONTEXT_MAX` characters. Keep
it a short comma-separated list of names and terms, names first. Prose or "heard X" notes make it worse: the model
weighs the first terms most, and on audio it cannot decode it recites whatever the context holds.

Measured on 3 recorded meetings (1,817 chunks, mostly Chinese with English terms, room microphone), sending
the meeting assistant's 200-300 character list (21 Nov 2026):

| Team meeting, 742 chunks             | Characters wrong | Names and terms right | Lines lost to the guard | Leaks shown |
|--------------------------------------|------------------|-----------------------|-------------------------|-------------|
| no context                           | 17.8%            | 45 of 110             | 0                       | 0           |
| with the list                        | 18.0%            | 69 of 110             | 0                       | 0           |

The reference is a second pass that heard the audio with the same list. Costs seen with the list: the model
slips into English a little more on mixed lines, and with no `language` given it translated 2 Chinese lines per
meeting into English and returned nothing for 1-2 short real ones. Once, after someone said the list's first
name, it recited the rest of the list in place of the second half of the sentence; the guard cuts the recital
and `CONTEXT_RETRY` decodes the segment again without the list, which brings the sentence back.

**Accuracy benchmark**: `bench/` scores `/transcribe` on public sets with human references (LibriSpeech with
its biasing lists, AMI, Earnings-22, VoxPopuli, AISHELL-1, ASCEND code-switching, ContextASR-Bench), no-speech
clips and two local lecture recordings, each with no list, its own list and an unrelated list. A list of the
right names takes entities right from 81% to 97% (Mandarin) and 73% to 86% (English) with no list words
written that were not said; an unrelated list costs 0-2 points. See `bench/README.md`.

The guard handles CJK since 21 Nov (one token per CJK character). Before, every Chinese leak scored 0.00, a
Chinese line holding one English context term was dropped as a leak ("我们试了 RAG 和 BM25" was lost), and
`collapse_repeats()` (also used without a context) treated any two Chinese stretches as a repeat and cut the
text between them. For lines with CJK, edges are trimmed by whole context terms (two or more in a row), so a
sentence ending in one term keeps it. English results are unchanged (old and new code compared on 3,000 lecture
lines with synthetic leaks, and 6,000 `collapse_repeats` calls).

Since 22 Nov (found by `bench/`): with a context, a phrase said twice ("I'm I'm") is kept unless it is a list term
(collapsing every double cost 1.7 WER points on AMI); a recited run of 3+ comma-separated list terms is cut
wherever it sits in the line, not only at its edges (`_cut_recitals()`); and `CONTEXT_RETRY` above.

### `WS /transcribe-streaming`

```
→ {"type": "start", "format": "pcm_s16le", "sample_rate_hz": 16000, "context": "...optional..."}
→ <binary PCM int16 mono 16kHz frames>
→ {"type": "stop"}
← {"type": "partial", "text": "...", "language": "English"}
← {"type": "final",   "text": "...", "language": "English"}
```

### `GET /health`

```json
{
  "status": "ready",
  "capture_audio": true,
  "capture": {"enabled": true, "dir_mb": 1606, "max_mb": 20480, "disk_free_mb": 540084, "utterances_ok": true},
  "llama_restarts": {"ASR": 0, "VL": 0},
  "limits": {"max_concurrent_decode": 4, "max_concurrent_infer": 1},
  "memory": {"ram_total_mb": N, "ram_available_mb": N, "gpu_allocated_mb": N, "gpu_reserved_mb": N}
}
```

### `GET /vl/health`

Returns VL server status: `{"enabled": true, "model": "Qwen/Qwen3-VL-2B-Instruct", "port": 9004}`.

### `POST /vl/proxy/{path}`

Proxies requests to the internal VL server. Used by `web_server.py` so clients only need one open port.

## Supported Languages

English, Chinese, Cantonese, Japanese, Korean, Arabic, German, French, Spanish, Portuguese, Indonesian, Italian, Russian, Thai, Vietnamese, Turkish, Hindi, Malay, Dutch, Swedish, Danish, Finnish, Polish, Persian, Greek, Romanian, Hungarian, Macedonian.

Pass the **full name** (e.g. `--language Chinese`) for `client_file.py`. Both short codes and full names work for `client_mic.py`.
