"""
Web UI server for Qwen3-ASR Studio.
Serves the frontend and provides /api/chat (Claude / Gemini / Mistral) + /api/extract-context (PDF/MD).
Over plain HTTP the transcription WebSocket connects directly to the ASR server. Over
HTTPS it is relayed through /asr/* here instead, because an HTTPS page may not open a ws://
socket (mixed content) and the ASR server has no certificate of its own.

Usage:
    # Set one or more API keys, then start:
    ANTHROPIC_API_KEY=sk-...  python web_server.py
    GOOGLE_API_KEY=...        python web_server.py   # or GEMINI_API_KEY
    MISTRAL_API_KEY=...       python web_server.py

    # CLI arguments (override env vars):
    python web_server.py --asr-host 192.168.1.100 --asr-port 9003
    python web_server.py --port 8002

    Then open http://localhost:8001

    # Microphone access from another machine (phone, laptop on the LAN):
    python web_server.py --https                # self-signed cert, generated in certs/
    python web_server.py --ssl-certfile cert.pem --ssl-keyfile key.pem

    Then open https://<this-host>:8001 and accept the certificate warning once.
"""

import argparse
import asyncio
import os
import io
import json
import logging
import time
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Request, UploadFile, File, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel
from typing import List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Qwen3-ASR Studio")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Broadcast state (in-memory live session relay) ───────────
_broadcast: dict[str, Any] = {"name": "", "segments": [], "seq": 0}
_viewers: list[asyncio.Queue] = []
_broadcast_lock = asyncio.Lock()


async def _notify_viewers(payload: str) -> None:
    for q in _viewers:
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            pass  # slow viewer; they'll catch up on reconnect


# ── Config file (persists ASR host/port set via the web UI) ──
_CONFIG_FILE = Path(__file__).parent / "asr_config.json"

def _load_config() -> dict:
    try:
        return json.loads(_CONFIG_FILE.read_text())
    except Exception:
        return {}

def _save_config(data: dict) -> None:
    try:
        existing = _load_config()
        existing.update(data)
        _CONFIG_FILE.write_text(json.dumps(existing, indent=2))
    except Exception as e:
        logger.warning(f"Failed to save config: {e}")

# ── Parse CLI args ────────────────────────────────────────────
def _parse_args():
    cfg = _load_config()
    parser = argparse.ArgumentParser(description="Qwen3-ASR Studio web server")
    parser.add_argument("--asr-host", default=os.getenv("ASR_HOST", cfg.get("asr_host", "localhost")),
                        help="ASR server host (env: ASR_HOST, default: localhost)")
    parser.add_argument("--asr-port", type=int, default=int(os.getenv("ASR_PORT", cfg.get("asr_port", 9002))),
                        help="ASR server port (env: ASR_PORT, default: 9002)")
    parser.add_argument("--port", type=int, default=8001,
                        help="Web server port (default: 8001)")
    parser.add_argument("--https", action="store_true",
                        help="Serve over HTTPS with a self-signed cert (generated in certs/). "
                             "Browsers only allow the microphone on HTTPS or localhost.")
    parser.add_argument("--ssl-certfile", default=os.getenv("SSL_CERTFILE"),
                        help="TLS certificate (PEM); implies --https (env: SSL_CERTFILE)")
    parser.add_argument("--ssl-keyfile", default=os.getenv("SSL_KEYFILE"),
                        help="TLS private key (PEM); implies --https (env: SSL_KEYFILE)")
    return parser.parse_args()

# Parse args at module import time for globals
_args = _parse_args()
ASR_HOST = _args.asr_host
ASR_PORT = _args.asr_port
_WEB_PORT = _args.port

_vl_checked = False  # True once we got a definitive "enabled" answer
_vl_available = False
_vl_info: dict = {}  # {"model": ..., "port": ...}


async def _check_vl(override_host: str | None = None, override_port: int | None = None) -> bool:
    """Lazy check whether the VL server on ASR host is up. Caches positive result.
    If override_host/port are provided and VL is found there, update globals so all
    subsequent calls (translate, chat) use the new address."""
    global _vl_checked, _vl_available, _vl_info, ASR_HOST, ASR_PORT
    host = override_host or ASR_HOST
    port = override_port or ASR_PORT
    is_override = (override_host and override_host != ASR_HOST) or (override_port and override_port != ASR_PORT)
    if not is_override and _vl_checked and _vl_available:
        return True
    try:
        import httpx

        async with httpx.AsyncClient(timeout=3) as client:
            r = await client.get(f"http://{host}:{port}/vl/health")
            info = r.json()
            available = info.get("enabled", False)
            _vl_available = available
            if available:
                _vl_info = info
                _vl_checked = True
                # Update globals so translate/chat use the correct address
                ASR_HOST = host
                ASR_PORT = port
            logger.info(f"VL health check -> {info} | host={host}:{port}")
            return available
    except Exception as e:
        logger.warning(f"VL health check failed: {e}")
        _vl_available = False
        _vl_checked = False
        return False


def _vl_oai_url() -> str:
    # Route through the main server proxy so no extra tunnel is needed for VL_PORT
    return f"http://{ASR_HOST}:{ASR_PORT}/vl/proxy/v1/chat/completions"


_VL_MAX_SYSTEM_CHARS = 3000  # ~750–1500 tokens depending on language density
_VL_MAX_HISTORY_CHARS = 2000  # remaining budget for conversation turns


def _build_vl_messages(system: str, msgs: list, image: str, image_mime: str = "image/jpeg") -> list:
    # Truncate system prompt (transcription can be very long for extended sessions).
    if len(system) > _VL_MAX_SYSTEM_CHARS:
        system = system[:_VL_MAX_SYSTEM_CHARS] + "\n…[transcription truncated]"

    # Trim history from the front (keep latest turns) to avoid exceeding context length.
    # Always keep the last user message; drop older pairs until total chars fit.
    trimmed = list(msgs)
    while len(trimmed) > 1:
        total = sum(len(str(m.get("content", ""))) for m in trimmed) + len(system)
        if total <= _VL_MAX_HISTORY_CHARS:
            break
        trimmed.pop(0)  # drop oldest message

    oai_msgs = []
    if system:
        oai_msgs.append({"role": "system", "content": system})
    for i, m in enumerate(trimmed):
        content = m["content"]
        if image and m["role"] == "user" and i == len(trimmed) - 1:
            content = [
                {"type": "image_url", "image_url": {"url": f"data:{image_mime};base64,{image}"}},
                {"type": "text", "text": content},
            ]
        oai_msgs.append({"role": m["role"], "content": content})
    return oai_msgs


# ── Model registry ───────────────────────────────────────────
MODELS = {
    "mistral": {
        "label": "Mistral",
        "env_key": "MISTRAL_API_KEY",
        "default_model": "mistral-small-latest",
    },
    "claude": {
        "label": "Claude (Anthropic)",
        "env_key": "ANTHROPIC_API_KEY",
        "default_model": "claude-haiku-4-5-20251001",
    },
    "gemini": {
        "label": "Gemini (Google)",
        "env_key": "GOOGLE_API_KEY",
        "alt_env_keys": ["GEMINI_API_KEY"],  # the name Google's own docs and SDK use
        # An alias, not a pinned version: gemini-2.0-flash was retired and started
        # returning 404, silently breaking chat. Pin via GEMINI_MODEL if needed.
        "default_model": os.getenv("GEMINI_MODEL", "gemini-flash-latest"),
    },
}


def _env_api_key(model_id: str) -> str:
    """API key for model_id from the environment, checking alternate variable names."""
    info = MODELS.get(model_id, {})
    for name in [info.get("env_key", "")] + info.get("alt_env_keys", []):
        if name and os.getenv(name):
            return os.environ[name]
    return ""


def available_models() -> list[dict]:
    """Return models whose API key is set in the environment."""
    result = []
    for key, info in MODELS.items():
        if _env_api_key(key):
            result.append({"id": key, "label": info["label"]})
    return result


# ── Request schemas ──────────────────────────────────────────
class Msg(BaseModel):
    role: str
    content: str


class ChatReq(BaseModel):
    messages: List[Msg]
    transcription: str = ""
    context: str = ""
    model: str = "auto"  # "auto" picks first available
    image: str = ""  # base64-encoded image; used only with local-vl model
    image_mime: str = "image/jpeg"
    api_keys: dict = {}  # client-provided keys keyed by model id (e.g. {"claude": "sk-..."})


class TranslateReq(BaseModel):
    text: str
    target_language: str = "English"


# ── Routes ───────────────────────────────────────────────────
_NO_CACHE = {"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache"}


@app.get("/")
async def root():
    return FileResponse(Path(__file__).parent / "web" / "index.html", headers=_NO_CACHE)


@app.get("/viewer")
async def viewer_page():
    return FileResponse(Path(__file__).parent / "web" / "viewer.html", headers=_NO_CACHE)


# ── Broadcast endpoints ───────────────────────────────────────
class BroadcastPush(BaseModel):
    name: str = ""
    segments: list = []


class PartialPush(BaseModel):
    text: str = ""


@app.post("/api/session/partial")
async def push_partial(data: PartialPush):
    """Transcriber pushes live partial ASR text; forwarded to viewers immediately."""
    payload = json.dumps({"type": "partial", "text": data.text})
    await _notify_viewers(payload)
    return {"ok": True}


@app.post("/api/session/push")
async def push_session(data: BroadcastPush):
    """Transcriber posts current session state; all viewers are notified via SSE."""
    async with _broadcast_lock:
        _broadcast["name"] = data.name
        _broadcast["segments"] = data.segments
        _broadcast["seq"] += 1
        payload = json.dumps({"type": "update", "name": data.name, "segments": data.segments, "seq": _broadcast["seq"]})
    await _notify_viewers(payload)
    return {"ok": True, "viewers": len(_viewers)}


@app.get("/api/session/stream")
async def stream_session(request: Request):
    """SSE stream — sends full session state on connect, then incremental pushes."""
    queue: asyncio.Queue = asyncio.Queue(maxsize=200)
    _viewers.append(queue)

    async def event_gen():
        # Send current state immediately so viewer isn't blank
        async with _broadcast_lock:
            snapshot = json.dumps({"type": "update", "name": _broadcast["name"], "segments": _broadcast["segments"], "seq": _broadcast["seq"]})
        yield f"data: {snapshot}\n\n"

        try:
            while True:
                if await request.is_disconnected():
                    break
                try:
                    msg = await asyncio.wait_for(queue.get(), timeout=20)
                    yield f"data: {msg}\n\n"
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"  # prevents proxy/browser timeout
        finally:
            if queue in _viewers:
                _viewers.remove(queue)

    return StreamingResponse(event_gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/config")
async def save_config(req: Request):
    global ASR_HOST, ASR_PORT
    data = await req.json()
    _save_config(data)
    # Apply immediately: the /asr relay targets these, so a settings change in the
    # UI must take effect without restarting this server.
    ASR_HOST = data.get("asr_host") or ASR_HOST
    ASR_PORT = int(data.get("asr_port") or ASR_PORT)
    return {"ok": True}


@app.get("/api/models")
async def list_models(all: bool = False, asr_host: str = "", asr_port: int = 0):
    if all:
        result = [{"id": k, "label": v["label"]} for k, v in MODELS.items()]
    else:
        result = available_models()
    vl_ok = await _check_vl(override_host=asr_host or None, override_port=asr_port or None)
    if vl_ok:
        label = (_vl_info.get("model") or "").split("/")[-1] or "Qwen-VL"
        result.insert(0, {"id": "local-vl", "label": f"Local VL ({label})"})
    # Meeting summaries need the whole transcript in one request, which only
    # Gemini's context comfortably holds; the UI shows its button only if this is set.
    return {"models": result, "summary": bool(_env_api_key("gemini"))}


@app.post("/api/chat")
async def chat(req: ChatReq):
    vl_ok = await _check_vl()

    def resolve_key(model_id: str) -> str:
        """Return client-provided key if set, else fall back to env var."""
        client_key = req.api_keys.get(model_id, "").strip()
        if client_key:
            return client_key
        return _env_api_key(model_id)

    avail_ids = [k for k in MODELS if resolve_key(k)] + (["local-vl"] if vl_ok else [])
    if not avail_ids:
        raise HTTPException(503, detail="No LLM available. Set an API key or start server.py with --qwenvl.")

    model_id = req.model if req.model != "auto" else avail_ids[0]

    system_parts = [
        "You are a helpful assistant. Help the user understand and review a speech transcription. "
        "When summarizing or explaining structure, timelines, relationships, or processes, include a "
        "Mermaid diagram in a ```mermaid code block if it would help clarify the content."
    ]
    if req.transcription:
        # Keep the most recent content by truncating from the front, not the end,
        # so queries like "what was recently discussed" always reference the latest segments.
        # Gemini is exempt: its context holds a whole lecture many times over, so
        # questions about the start of a session can actually be answered.
        _MAX_TRANSCRIPTION_CHARS = 12000
        tr = req.transcription
        if model_id != "gemini" and len(tr) > _MAX_TRANSCRIPTION_CHARS:
            # Find the first newline after the cut point so we don't split mid-line
            cut = len(tr) - _MAX_TRANSCRIPTION_CHARS
            newline_pos = tr.find('\n', cut)
            tr = "[…earlier content omitted…]\n" + tr[newline_pos + 1 if newline_pos != -1 else cut:]
        system_parts.append(f"Current transcription:\n{tr}")
    if req.context:
        system_parts.append(f"Reference context document:\n{req.context}")
    system_text = "\n\n".join(system_parts)
    msgs = [{"role": m.role, "content": m.content} for m in req.messages]

    if model_id == "local-vl":
        if not vl_ok:
            raise HTTPException(503, detail="VL model not available. Start server.py with --qwenvl.")
        return StreamingResponse(
            _stream_local_vl(system_text, msgs, req.image, req.image_mime), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    if model_id not in MODELS:
        raise HTTPException(400, detail=f"Unknown model: {model_id}")
    api_key = resolve_key(model_id)
    if not api_key:
        raise HTTPException(503, detail=f"No API key for {model_id}. Set {MODELS[model_id]['env_key']} or enter it in settings.")

    if model_id == "claude":
        return StreamingResponse(_stream_claude(system_text, msgs, api_key), media_type="text/event-stream")
    elif model_id == "gemini":
        return StreamingResponse(_stream_gemini(system_text, msgs, api_key), media_type="text/event-stream")
    elif model_id == "mistral":
        return StreamingResponse(_stream_mistral(system_text, msgs, api_key), media_type="text/event-stream")


_SUMMARY_PROMPT = """You are given the full transcript of a meeting or lecture, produced by speech \
recognition. Each line is `[time] text`. Expect recognition errors: misheard words, missing \
punctuation, and no speaker labels. Infer the intended meaning, but never invent facts, \
names, numbers or commitments that the transcript does not support.

Write a meeting summary in Markdown with these sections, omitting any that would be empty:

## Overview
Two to four sentences: what the meeting was about and its outcome.

## Key Points
The main topics discussed, as grouped bullets, in the order they came up.

## Decisions
What was agreed or concluded.

## Action Items
Tasks, with owner and deadline when stated (`- [ ] task — owner, due date`).

## Open Questions
Unresolved issues or questions raised without an answer.

Write in the same language as the transcript."""


class SummaryReq(BaseModel):
    transcription: str
    context: str = ""
    api_key: str = ""  # client-provided Gemini key; falls back to the env var


@app.post("/api/summary")
async def meeting_summary(req: SummaryReq):
    api_key = req.api_key.strip() or _env_api_key("gemini")
    if not api_key:
        raise HTTPException(503, detail="Meeting summary needs a Gemini key. Set GEMINI_API_KEY or GOOGLE_API_KEY.")
    if not req.transcription.strip():
        raise HTTPException(400, detail="The transcript is empty.")
    # Unlike /api/chat, the transcript is sent whole: a summary of only the most
    # recent 12k chars would silently drop the start of the meeting.
    system = _SUMMARY_PROMPT
    if req.context:
        system += f"\n\nReference document (for spelling of names and terms only):\n{req.context}"
    msgs = [{"role": "user", "content": f"Transcript:\n{req.transcription}"}]
    logger.info(f"Meeting summary: {len(req.transcription)} chars via {MODELS['gemini']['default_model']}")
    return StreamingResponse(_stream_gemini(system, msgs, api_key), media_type="text/event-stream")


@app.post("/api/translate")
async def translate(req: TranslateReq):
    if not await _check_vl():
        raise HTTPException(503, detail="VL model not available. Start server.py with --qwenvl.")
    import httpx

    body = {
        "model": _vl_info.get("model", ""),
        "messages": [
            {"role": "system", "content": f"Translate the following text to {req.target_language}. Output only the translated text, nothing else."},
            {"role": "user", "content": req.text},
        ],
        "stream": False,
        "max_tokens": 512,
    }
    try:
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post(_vl_oai_url(), json=body)
            r.raise_for_status()
            translated = r.json()["choices"][0]["message"]["content"].strip()
            return {"translated": translated}
    except Exception as e:
        raise HTTPException(500, detail=str(e))


# ── Local VL (direct OpenAI-compatible call to vLLM) ─────────
async def _stream_local_vl(system: str, msgs: list, image: str = "", image_mime: str = "image/jpeg"):
    import httpx

    url = _vl_oai_url()
    built_msgs = _build_vl_messages(system, msgs, image, image_mime)
    body = {
        "model": _vl_info.get("model", ""),
        "messages": built_msgs,
        "stream": True,
        "max_tokens": 1024,
    }
    logger.info(f"VL request -> {url} model={body['model']} msgs={len(built_msgs)}")
    try:
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("POST", url, json=body) as resp:
                logger.info(f"VL response status: {resp.status_code}")
                if resp.status_code != 200:
                    err_body = await resp.aread()
                    logger.error(f"VL error body: {err_body.decode()}")
                    yield f"data: {json.dumps({'error': f'VL server {resp.status_code}: {err_body.decode()}'})}\n\n"
                    yield "data: [DONE]\n\n"
                    return
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        break
                    try:
                        d = json.loads(payload)
                        delta = d["choices"][0]["delta"].get("content") or ""
                        if delta:
                            yield f"data: {json.dumps({'text': delta})}\n\n"
                    except Exception:
                        pass
    except Exception as e:
        logger.exception("Local VL stream error")
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
    yield "data: [DONE]\n\n"


# ── Claude ───────────────────────────────────────────────────
def _stream_claude(system: str, msgs: list, api_key: str = ""):
    try:
        import anthropic
    except ImportError:
        yield f"data: {json.dumps({'error': 'Run: pip install anthropic'})}\n\n"
        yield "data: [DONE]\n\n"
        return

    try:
        client = anthropic.Anthropic(api_key=api_key or os.environ.get("ANTHROPIC_API_KEY", ""))
        with client.messages.stream(
            model=MODELS["claude"]["default_model"],
            max_tokens=8096,
            system=system,
            messages=msgs,
        ) as stream:
            for text in stream.text_stream:
                yield f"data: {json.dumps({'text': text})}\n\n"
    except Exception as e:
        logger.exception("Claude error")
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
    yield "data: [DONE]\n\n"


# ── Gemini ───────────────────────────────────────────────────
def _stream_gemini(system: str, msgs: list, api_key: str = ""):
    try:
        from google import genai
    except ImportError:
        yield f"data: {json.dumps({'error': 'Run: pip install google-genai'})}\n\n"
        yield "data: [DONE]\n\n"
        return

    try:
        client = genai.Client(api_key=api_key or _env_api_key("gemini"))

        # Build contents: system instruction + conversation history
        contents = []
        for m in msgs:
            role = "user" if m["role"] == "user" else "model"
            contents.append(genai.types.Content(role=role, parts=[genai.types.Part(text=m["content"])]))

        response = client.models.generate_content_stream(
            model=MODELS["gemini"]["default_model"],
            contents=contents,
            config=genai.types.GenerateContentConfig(
                system_instruction=system,
                max_output_tokens=8096,
            ),
        )
        for chunk in response:
            if chunk.text:
                yield f"data: {json.dumps({'text': chunk.text})}\n\n"
    except Exception as e:
        logger.exception("Gemini error")
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
    yield "data: [DONE]\n\n"


# ── Mistral ──────────────────────────────────────────────────
def _stream_mistral(system: str, msgs: list, api_key: str = ""):
    try:
        from mistralai import Mistral
    except ImportError:
        yield f"data: {json.dumps({'error': 'Run: pip install mistralai'})}\n\n"
        yield "data: [DONE]\n\n"
        return

    try:
        client = Mistral(api_key=api_key or os.environ.get("MISTRAL_API_KEY", ""))
        # Mistral rejects assistant messages with None or empty content
        clean_msgs = [m for m in msgs if m.get("content")]
        full_msgs = [{"role": "system", "content": system}] + clean_msgs

        response = client.chat.stream(
            model=MODELS["mistral"]["default_model"],
            max_tokens=8096,
            messages=full_msgs,
        )
        for event in response:
            delta = event.data.choices[0].delta
            if delta.content:
                yield f"data: {json.dumps({'text': delta.content})}\n\n"
    except Exception as e:
        logger.exception("Mistral error")
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
    yield "data: [DONE]\n\n"


# ── Context extraction ───────────────────────────────────────
@app.post("/api/extract-context")
async def extract_context(file: UploadFile = File(...)):
    data = await file.read()
    ext = Path(file.filename or "").suffix.lower()

    if ext == ".pdf":
        try:
            from pypdf import PdfReader

            text = "".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)[:4000]
        except ImportError:
            raise HTTPException(503, detail="Run: pip install pypdf")
    elif ext in (".md", ".markdown", ".txt"):
        text = data.decode("utf-8", errors="ignore")[:4000]
    else:
        raise HTTPException(400, detail=f"Unsupported file type: {ext}. Use .pdf, .md, or .txt")

    return {"text": text, "chars": len(text)}


# ── ASR relay (used by the page when served over HTTPS) ──────
# An HTTPS page can only reach wss:// and https:// endpoints, and the ASR server
# speaks plain ws/http. Relaying through this origin means one certificate covers
# everything, and the ASR port need not be reachable from the browser at all.

@app.websocket("/asr/transcribe-streaming")
async def asr_ws_relay(ws: WebSocket):
    import websockets

    await ws.accept()
    query = ws.url.query
    url = f"ws://{ASR_HOST}:{ASR_PORT}/transcribe-streaming" + (f"?{query}" if query else "")
    try:
        async with websockets.connect(url, max_size=None) as upstream:
            async def to_asr():
                while True:
                    msg = await ws.receive()
                    if msg["type"] == "websocket.disconnect":
                        await upstream.close()
                        return
                    if msg.get("bytes") is not None:
                        await upstream.send(msg["bytes"])
                    elif msg.get("text") is not None:
                        await upstream.send(msg["text"])

            async def to_browser():
                async for data in upstream:
                    if isinstance(data, bytes):
                        await ws.send_bytes(data)
                    else:
                        await ws.send_text(data)

            tasks = [asyncio.create_task(to_asr()), asyncio.create_task(to_browser())]
            # The ASR side closes after sending `final`; the browser side closes on
            # tab close. Either ending ends the relay.
            _, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
    except (WebSocketDisconnect, OSError, websockets.exceptions.WebSocketException) as e:
        logger.warning(f"ASR relay to {url} ended: {e!r}")
    finally:
        try:
            await ws.close()
        except RuntimeError:
            pass  # already closed


@app.api_route("/asr/{path:path}", methods=["GET", "POST"])
async def asr_http_relay(path: str, req: Request):
    import httpx

    url = f"http://{ASR_HOST}:{ASR_PORT}/{path}"
    try:
        # Long timeout: /capture/raw uploads a whole session (tens of MB).
        async with httpx.AsyncClient(timeout=300) as client:
            r = await client.request(
                req.method, url, params=req.query_params, content=await req.body(),
                headers={"Content-Type": req.headers.get("content-type", "application/octet-stream")},
            )
    except httpx.HTTPError as e:
        raise HTTPException(502, detail=f"ASR server unreachable at {ASR_HOST}:{ASR_PORT}: {e}")
    return Response(r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type"))


def _ensure_self_signed_cert() -> tuple[str, str]:
    """Create (once) a self-signed cert covering localhost, this hostname and its IPs."""
    import datetime
    import ipaddress
    import socket

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    cert_dir = Path(__file__).parent / "certs"
    cert_path, key_path = cert_dir / "cert.pem", cert_dir / "key.pem"
    if cert_path.exists() and key_path.exists():
        return str(cert_path), str(key_path)

    hostname = socket.gethostname()
    ips = {"127.0.0.1", "::1"}
    try:
        ips.update(info[4][0] for info in socket.getaddrinfo(hostname, None))
    except OSError:
        pass
    try:  # the address used for the default route, which getaddrinfo often misses
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            ips.add(s.getsockname()[0])
    except OSError:
        pass
    sans = [x509.DNSName("localhost"), x509.DNSName(hostname)]
    sans += [x509.IPAddress(ipaddress.ip_address(ip.split("%")[0])) for ip in sorted(ips)]

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"Qwen3-ASR Studio ({hostname})")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name).issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=825))
        .add_extension(x509.SubjectAlternativeName(sans), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert_dir.mkdir(exist_ok=True)
    key_path.write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                           serialization.PrivateFormat.TraditionalOpenSSL,
                                           serialization.NoEncryption()))
    key_path.chmod(0o600)
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    logger.info(f"Generated self-signed certificate in {cert_dir} for {', '.join(str(s.value) for s in sans)}")
    return str(cert_path), str(key_path)


if __name__ == "__main__":
    certfile, keyfile = _args.ssl_certfile, _args.ssl_keyfile
    if _args.https and not (certfile and keyfile):
        certfile, keyfile = _ensure_self_signed_cert()
    scheme = "https" if certfile else "http"
    print(f"Qwen3-ASR Studio  →  {scheme}://localhost:{_WEB_PORT}")
    if not certfile:
        print("  Mic works only on localhost over HTTP; use --https to record from other machines.")
    print(f"ASR server must be running on {ASR_HOST}:{ASR_PORT}")
    avail = available_models()
    if avail:
        print(f"Chat models available: {', '.join(m['label'] for m in avail)}")
    else:
        print("⚠ No LLM API keys set. Chat will not work.")
        print("  Set one or more: ANTHROPIC_API_KEY, GEMINI_API_KEY (or GOOGLE_API_KEY), MISTRAL_API_KEY")
    # Viewer SSE streams (/api/session/stream) never end on their own, so without a
    # cap a SIGTERM leaves the process stopped listening but waiting forever.
    uvicorn.run(app, host="0.0.0.0", port=_WEB_PORT,
                ssl_certfile=certfile, ssl_keyfile=keyfile,
                timeout_graceful_shutdown=5)
