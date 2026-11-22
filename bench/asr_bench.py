# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow", "soundfile", "numpy", "huggingface_hub", "whisper-normalizer", "zhconv", "cn2an", "rapidfuzz"]
# ///
"""Accuracy benchmark for the /transcribe endpoint.

    uv run bench/asr_bench.py fetch [SET ...]                 # download / build bench/data/<set>/
    uv run bench/asr_bench.py run --tag T [--url U] [--modes none,ctx,distract] [SET ...]
    uv run bench/asr_bench.py score --tag T [--vs OTHER_TAG]  # table -> bench/runs/T/summary.md

Modes: `none` sends no context; `ctx` sends the item's own list (sets that have one:
LibriSpeech biasing lists, ContextASR-Bench entity lists); `distract` sends a list of
names/terms from a *different* item, the case where the vocabulary does not occur in the
audio. See bench/README.md for the sets and the metrics.
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import random
import re
import statistics
import sys
import tarfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
DATA = ROOT / "data"
RAW = DATA / "_raw"
RUNS = ROOT / "runs"
ESB = "hf-audio/esb-datasets-test-only-sorted"
CTXB = "MrSupW/ContextASR-Bench"
BIAS = "https://raw.githubusercontent.com/facebookresearch/fbai-speech/main/is21_deep_bias/ref/"

# lang: en (WER, Whisper English normaliser), zh (CER), mix (MER: CJK characters + English words)
SETS = {
    "libri_clean":  dict(src="esb", file="librispeech/test.clean-00000-of-00001.parquet", lang="en", n=300, bias="test-clean.biasing_100.tsv",
                         about="LibriSpeech test-clean, read audiobooks; biasing lists of 100 words (Le et al. 2021)"),
    "libri_other":  dict(src="esb", file="librispeech/test.other-00000-of-00001.parquet", lang="en", n=300, bias="test-other.biasing_100.tsv",
                         about="LibriSpeech test-other, harder speakers; same biasing lists"),
    "ami":          dict(src="esb", file="ami/test-00005-of-00015.parquet", lang="en", n=300,
                         about="AMI meetings, headset mics, spontaneous English"),
    "earnings22":   dict(src="esb", file="earnings22/test-00003-of-00005.parquet", lang="en", n=300,
                         about="Earnings calls, accented English, company and finance terms"),
    "voxpopuli":    dict(src="esb", file="voxpopuli/test-00003-of-00004.parquet", lang="en", n=300,
                         about="European Parliament, mostly non-native English"),
    "aishell1":     dict(src="hf", repo="AudioLLMs/aishell_1_zh_test", file="data/test-00000-of-00003.parquet",
                         audio="context", text="answer", lang="zh", n=300,
                         about="AISHELL-1 test, read Mandarin"),
    "ascend":       dict(src="hf", repo="CAiRE/ASCEND", file="main/test-00000-of-00001.parquet",
                         text="transcription", lang="mix", n=400,
                         about="ASCEND test, spontaneous Chinese-English code-switching conversation"),
    "ctx_zh":       dict(src="ctxb", jsonl="ContextASR-Speech_Mandarin.jsonl", tar="audio/ContextASR-Speech/Mandarin/ContextASR-Speech_Mandarin_1.tar",
                         lang="zh", n=200, about="ContextASR-Bench Speech, Mandarin, entity-dense (synthetic speech)"),
    "ctx_en":       dict(src="ctxb", jsonl="ContextASR-Speech_English.jsonl", tar="audio/ContextASR-Speech/English/ContextASR-Speech_English_1.tar",
                         lang="en", n=200, about="ContextASR-Bench Speech, English, entity-dense (synthetic speech)"),
    "ctx_zh_dialog": dict(src="ctxb", jsonl="ContextASR-Dialogue_Mandarin.jsonl", tar="audio/ContextASR-Dialogue/Mandarin/ContextASR-Dialogue_Mandarin_6.tar",
                         lang="zh", n=40, about="ContextASR-Bench Dialogue, Mandarin, ~3 min multi-speaker (synthetic speech)"),
    "noise":        dict(src="synth", lang="en", n=60,
                         about="No speech: near-silence, white/pink/brown noise, mains hum, clicks, 2-15 s; reference is empty"),
    # Local recordings, never committed (course material). Long-form: one request per file.
    "lecture_0819": dict(src="local", lang="en", files=[("08_19_1_10min", "ground_truth/08_19_1_10min.wav", "ground_truth/08_19_1_10min.txt")],
                         about="10 min of a real lecture, human-checked transcript (local only)"),
    "lecture_0819_chunks": dict(src="local_chunks", lang="en", of="lecture_0819",
                         about="the same 10 min cut at pauses into 6-12 s chunks, as the meeting tool sends them; scored joined (local only)"),
    "lectures_plaud": dict(src="local", lang="en", files=[(f"08_25_{i}", f"ground_truth/08_25_{i}.wav", f"ground_truth/08_25_{i}_plaud.txt") for i in (1, 2, 3)],
                         about="3 full real lectures (~45 min each) vs Plaud's transcript, a peer ASR system (local only)"),
}
LOCAL = {k for k, v in SETS.items() if v["src"] in ("local", "local_chunks")}


# ----------------------------------------------------------------------------- fetch
def hf_file(repo: str, file: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, file, repo_type="dataset", local_dir=RAW / repo.replace("/", "__")))


def write_manifest(name: str, rows: list[dict]):
    d = DATA / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "manifest.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    dur = sum(r.get("dur", 0) for r in rows)
    print(f"{name}: {len(rows)} items, {dur/60:.1f} min of audio")


def save_audio(name: str, uid: str, data: bytes) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", uid)[:120]
    p = DATA / name / "audio" / f"{safe}.wav"
    p.parent.mkdir(parents=True, exist_ok=True)
    a, sr = sf.read(io.BytesIO(data), dtype="float32")
    if a.ndim > 1:
        a = a.mean(axis=1)
    sf.write(p, a, sr, subtype="PCM_16")
    return str(p.relative_to(DATA)), len(a) / sr


def fetch_parquet(name: str, cfg: dict):
    import pyarrow.parquet as pq
    repo = ESB if cfg["src"] == "esb" else cfg["repo"]
    t = pq.read_table(hf_file(repo, cfg["file"])).to_pylist()
    acol, tcol = cfg.get("audio", "audio"), cfg.get("text", "text")
    idx = list(range(len(t)))
    rnd = random.Random(0)
    if name == "ascend":   # keep every code-switched line first, then fill with monolingual ones
        mixed = [i for i in idx if t[i]["language"] == "mixed"]
        rest = [i for i in idx if t[i]["language"] != "mixed"]
        rnd.shuffle(mixed), rnd.shuffle(rest)
        idx = (mixed + rest)[: cfg["n"]]
    else:
        idx = rnd.sample(idx, min(cfg["n"], len(idx)))
    bias = {}
    if cfg.get("bias"):
        p = RAW / cfg["bias"]
        if not p.exists():
            urllib.request.urlretrieve(BIAS + cfg["bias"], p)
        for line in open(p):
            uid, _ref, rare, lst = line.rstrip("\n").split("\t")
            bias[uid] = (json.loads(rare), json.loads(lst))
    rows = []
    for i in sorted(idx):
        r = t[i]
        uid = str(r.get("id") or f"{name}_{i:05d}")
        ref = (r[tcol] or "").strip()
        if not ref or ref in ("ignore_time_segment_in_scoring",):
            continue
        path, dur = save_audio(name, uid, r[acol]["bytes"])
        row = dict(id=uid, audio=path, ref=ref, lang=cfg["lang"], dur=round(dur, 2))
        if uid in bias:
            row["bias_words"], row["terms"] = bias[uid]
        if name == "ascend":
            row["sub"] = r["language"]
        rows.append(row)
    write_manifest(name, rows)


def fetch_ctxb(name: str, cfg: dict):
    items = [json.loads(l) for l in open(hf_file(CTXB, cfg["jsonl"]))]
    by_base = {Path(it["audio"]).name: it for it in items}
    rnd = random.Random(0)
    want = set(rnd.sample(sorted(by_base), min(len(by_base), cfg["n"] * 12)))  # ~1/8 of them sit in this tar
    from huggingface_hub import hf_hub_url
    url = hf_hub_url(CTXB, cfg["tar"], repo_type="dataset")
    rows, seen = [], 0
    print(f"{name}: streaming {cfg['tar']} (nothing but the sample is kept)")
    with urllib.request.urlopen(url) as resp:
        tf = tarfile.open(fileobj=resp, mode="r|")
        for m in tf:
            seen += 1
            base = Path(m.name).name
            if not m.isfile() or base not in want:
                continue
            it = by_base[base]
            path, dur = save_audio(name, base[:-4], tf.extractfile(m).read())
            terms = it["entity_list"]
            terms = ast.literal_eval(terms) if isinstance(terms, str) else terms
            rows.append(dict(id=base[:-4], audio=path, ref=it["text"].strip(), lang=cfg["lang"], dur=round(dur, 2),
                             terms=[str(x) for x in terms], domain=it.get("domain_label") or it.get("movie_name", "")))
    rnd.shuffle(rows)
    rows = sorted(rows[: cfg["n"]], key=lambda r: r["id"])
    keep = {Path(r["audio"]).name for r in rows}
    for p in (DATA / name / "audio").glob("*.wav"):
        if p.name not in keep:
            p.unlink()
    write_manifest(name, rows)


def fetch_noise(name: str, cfg: dict):
    rng = np.random.default_rng(0)
    sr, rows = 16000, []
    kinds = ["silence", "white", "pink", "brown", "hum", "clicks"]
    for i in range(cfg["n"]):
        kind, dur = kinds[i % len(kinds)], float(rng.uniform(2, 15))
        n = int(sr * dur)
        if kind == "silence":
            x = rng.normal(0, 1, n) * 10 ** (-70 / 20)
        elif kind in ("white", "pink", "brown"):
            w = rng.normal(0, 1, n)
            if kind != "white":
                f = np.fft.rfftfreq(n, 1 / sr); f[0] = f[1]
                w = np.fft.irfft(np.fft.rfft(w) / (f ** (0.5 if kind == "pink" else 1.0)), n)
            x = w / (np.abs(w).max() + 1e-9) * 10 ** (rng.uniform(-45, -15) / 20)
        elif kind == "hum":
            tt = np.arange(n) / sr
            x = sum(np.sin(2 * np.pi * 50 * h * tt) / h for h in (1, 2, 3, 5)) * 10 ** (rng.uniform(-40, -20) / 20)
        else:
            x = rng.normal(0, 1, n) * 1e-3
            for p in rng.integers(0, n - 200, int(dur * rng.uniform(1, 6))):
                x[p:p + 200] += np.hanning(200) * rng.uniform(0.1, 0.5) * rng.choice([-1, 1])
        p = DATA / name / "audio" / f"{kind}_{i:03d}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, x.astype(np.float32), sr, subtype="PCM_16")
        rows.append(dict(id=p.stem, audio=str(p.relative_to(DATA)), ref="", lang=cfg["lang"], dur=round(dur, 2), sub=kind))
    write_manifest(name, rows)


def strip_ref(text: str) -> str:
    out = []
    for line in text.splitlines():
        line = line.strip()
        if not line or re.match(r"^\*?\s*\[\d", line) or re.match(r"^\d{1,2}:\d{2}:\d{2}\s+Speaker", line):
            continue
        line = re.sub(r"^\[[^\]]*\]:\s*", "", line)           # "[Professor]: ..."
        out.append(line)
    return " ".join(out)


def fetch_local(name: str, cfg: dict):
    rows = []
    for uid, wav, ref in cfg["files"]:
        w, r = REPO / wav, REPO / ref
        if not (w.exists() and r.exists()):
            print(f"{name}: missing {w if not w.exists() else r}, skipped"); continue
        info = sf.info(w)
        rows.append(dict(id=uid, audio=str(w), ref=strip_ref(r.read_text()), lang=cfg["lang"],
                         dur=round(info.duration, 2), longform=True))
    write_manifest(name, rows)


def fetch_local_chunks(name: str, cfg: dict):
    """Cut a local long recording at its quietest 100 ms between 6 and 12 s, the way a live meeting's
    chunks are cut. The reference stays whole (groups.json); `score` joins the chunks' text."""
    rows, groups = [], {}
    for src in load_manifest(cfg["of"]):
        a, sr = sf.read(src["audio"], dtype="float32")
        if a.ndim > 1:
            a = a.mean(axis=1)
        hop = sr // 10
        rms = np.sqrt(np.convolve(a ** 2, np.ones(hop) / hop, mode="same")[::hop] + 1e-12)
        start, k = 0, 0
        while start < len(a):
            if len(a) - start <= 12 * sr:
                end = len(a)
            else:
                lo, hi = (start + 6 * sr) // hop, (start + 12 * sr) // hop
                end = (lo + int(np.argmin(rms[lo:hi]))) * hop
            p = DATA / name / "audio" / f"{src['id']}_{k:03d}.wav"
            p.parent.mkdir(parents=True, exist_ok=True)
            sf.write(p, a[start:end], sr, subtype="PCM_16")
            rows.append(dict(id=p.stem, audio=str(p.relative_to(DATA)), ref="", lang=cfg["lang"],
                             dur=round((end - start) / sr, 2), group=src["id"]))
            start, k = end, k + 1
        groups[src["id"]] = src["ref"]
    (DATA / name / "groups.json").write_text(json.dumps(groups, ensure_ascii=False))
    write_manifest(name, rows)


def build_pools():
    """Distractor lists: entity lists of ContextASR-Bench items that are NOT in any sampled set,
    three joined per list (~150-300 characters, the size the meeting assistant sends)."""
    used = set()
    for s in ("ctx_zh", "ctx_en", "ctx_zh_dialog"):
        m = DATA / s / "manifest.jsonl"
        if m.exists():
            used |= {json.loads(l)["id"] for l in open(m)}
    pools = {}
    for lang, f in (("zh", "ContextASR-Speech_Mandarin.jsonl"), ("en", "ContextASR-Speech_English.jsonl")):
        lists = []
        for l in open(hf_file(CTXB, f)):
            it = json.loads(l)
            if Path(it["audio"]).stem in used:
                continue
            e = it["entity_list"]
            lists.append([str(x) for x in (ast.literal_eval(e) if isinstance(e, str) else e)])
        rnd = random.Random(1)
        rnd.shuffle(lists)
        pools[lang] = [sum(lists[i:i + 3], []) for i in range(0, 3000, 3)]
    (DATA / "_pools.json").write_text(json.dumps(pools, ensure_ascii=False))
    print(f"distractor pools: {len(pools['zh'])} zh, {len(pools['en'])} en lists")


def cmd_fetch(a):
    RAW.mkdir(parents=True, exist_ok=True)
    names = a.sets or list(SETS)
    for name in names:
        cfg = SETS[name]
        fn = {"esb": fetch_parquet, "hf": fetch_parquet, "ctxb": fetch_ctxb, "synth": fetch_noise, "local": fetch_local,
              "local_chunks": fetch_local_chunks}[cfg["src"]]
        fn(name, cfg)
    build_pools()


# ----------------------------------------------------------------------------- run
def post(url: str, audio: Path, language: str | None, context: str, timeout: float) -> tuple[str, float]:
    b = uuid.uuid4().hex
    body = io.BytesIO()
    body.write(f"--{b}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{audio.name}\"\r\n"
               f"Content-Type: audio/wav\r\n\r\n".encode())
    body.write(audio.read_bytes())
    body.write(f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"context\"\r\n\r\n".encode())
    body.write(context.encode() + f"\r\n--{b}--\r\n".encode())
    q = "?" + urllib.parse.urlencode({"language": language}) if language else ""
    req = urllib.request.Request(url.rstrip("/") + "/transcribe" + q, data=body.getvalue(),
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    return out[0]["text"], time.time() - t0


def load_manifest(name: str) -> list[dict]:
    p = DATA / name / "manifest.jsonl"
    if not p.exists():
        sys.exit(f"{name}: not fetched (uv run bench/asr_bench.py fetch {name})")
    return [json.loads(l) for l in open(p)]


def context_for(item: dict, mode: str, i: int, pools: dict) -> str | None:
    if mode == "none":
        return ""
    if mode == "ctx":
        return ", ".join(item["terms"]) if item.get("terms") else None
    pool = pools["en" if item["lang"] == "en" else "zh"]
    return ", ".join(pool[(i * 7 + len(item["id"])) % len(pool)])


def cmd_run(a):
    pf = DATA / "_pools.json"
    pools = json.loads(pf.read_text()) if pf.exists() else None
    if "distract" in a.modes and pools is None:
        sys.exit("distract mode needs bench/data/_pools.json (built at the end of fetch)")
    out_dir = RUNS / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = out_dir / "meta.json"
    if not meta.exists():
        meta.write_text(json.dumps(dict(url=a.url, language=a.language, started=time.strftime("%Y-%m-%d %H:%M"),
                                        note=a.note), indent=1))
    for name in a.sets or [s for s in SETS if (DATA / s / "manifest.jsonl").exists()]:
        items = load_manifest(name)
        for mode in a.modes.split(","):
            todo = []
            for i, it in enumerate(items):
                ctx = context_for(it, mode, i, pools)
                if ctx is not None:
                    todo.append((it, ctx))
            if not todo:
                continue
            path = out_dir / f"{name}.{mode}.jsonl"
            done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
            todo = [t for t in todo if t[0]["id"] not in done]
            if not todo:
                print(f"{name}.{mode}: done"); continue
            lock, t0, n = threading.Lock(), time.time(), [0]

            def one(t):
                it, ctx = t
                lang = it["lang"] if a.language == "set" and it["lang"] != "mix" else None
                audio = Path(it["audio"]) if Path(it["audio"]).is_absolute() else DATA / it["audio"]
                for attempt in range(3):
                    try:
                        hyp, sec = post(a.url, audio, lang, ctx, 3600 if it.get("longform") else 300)
                        break
                    except Exception as e:
                        if attempt == 2:
                            print(f"  {it['id']}: {e}"); return
                        time.sleep(5)
                rec = dict(id=it["id"], hyp=hyp, sec=round(sec, 3), context=ctx)
                with lock:
                    with open(path, "a") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n[0] += 1
                    if n[0] % 50 == 0:
                        print(f"  {name}.{mode}: {n[0]}/{len(todo)} ({time.time()-t0:.0f}s)", flush=True)

            print(f"{name}.{mode}: {len(todo)} items", flush=True)
            with ThreadPoolExecutor(1 if items[0].get("longform") else a.workers) as ex:
                list(ex.map(one, todo))
            wall = time.time() - t0
            tp = out_dir / "timing.json"
            timing = json.loads(tp.read_text()) if tp.exists() else {}
            prev = timing.get(f"{name}.{mode}", [0, 0])
            timing[f"{name}.{mode}"] = [prev[0] + n[0], prev[1] + wall]   # items, wall seconds
            tp.write_text(json.dumps(timing, indent=1))
            print(f"{name}.{mode}: finished in {wall:.0f}s", flush=True)


# ----------------------------------------------------------------------------- gemini
# The meeting assistant's second pass (case-demos toolbox/meeting, refine()): consecutive chunks go
# together with the first recogniser's draft of each and the meeting's vocabulary. Copied verbatim
# so the numbers describe what runs; "alone" is the same prompt with the drafts taken out.
REFINE_PROMPT = """Transcribe a stretch of a meeting ({lang}; English technical terms kept in English as people say \
them). The audio comes as consecutive chunks; each has a draft from another speech recogniser, which often mishears \
names, technical terms and numbers. Use the whole stretch for context (a sentence may run across chunks), but write \
for each chunk only what is said in its own audio, trusting the audio over the draft. Return every chunk id with its \
text ("" when no one speaks). Do not add anything that was not said. Spell names and terms as the list below \
spells them when the audio fits one; never swap in a better-known name that sounds alike.
Words that may come up: {vocab}
What was said just before: {prev}"""
ALONE_PROMPT = """Transcribe a stretch of a meeting ({lang}; English technical terms kept in English as people say \
them). The audio comes as consecutive chunks. Use the whole stretch for context (a sentence may run across chunks), \
but write for each chunk only what is said in its own audio. Return every chunk id with its text ("" when no one \
speaks). Do not add anything that was not said. Spell names and terms as the list below spells them when the audio \
fits one; never swap in a better-known name that sounds alike.
Words that may come up: {vocab}
What was said just before: {prev}"""
SCHEMA = {"type": "object", "properties": {"chunks": {"type": "array", "items": {"type": "object", "properties": {
    "i": {"type": "integer"}, "text": {"type": "string"}}, "required": ["i", "text"]}}}, "required": ["chunks"]}
GEMINI = "https://generativelanguage.googleapis.com/v1beta/models"
WIN_ITEMS, WIN_SECONDS = 26, 100   # the meeting tool's whole-meeting window: 26 chunks, ~106 s of speech


def gemini_key() -> str:
    import os
    if os.environ.get("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    for line in (Path.home() / ".config/qwen-asr/env").read_text().splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"')
    sys.exit("GEMINI_API_KEY not set")


def gemini_call(model: str, key: str, parts: list) -> tuple[dict, dict]:
    body = {"contents": [{"parts": parts}], "generationConfig": {
        "temperature": 0, "responseMimeType": "application/json", "responseSchema": SCHEMA}}
    req = urllib.request.Request(f"{GEMINI}/{model}:generateContent", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "x-goog-api-key": key})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                out = json.load(r)
            text = "".join(p.get("text", "") for p in out["candidates"][0]["content"].get("parts", []) if not p.get("thought"))
            return [(int(c["i"]), str(c["text"])) for c in json.loads(text).get("chunks", [])], out.get("usageMetadata", {})
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
        except (TimeoutError, urllib.error.URLError, ConnectionError):
            if attempt == 5:
                raise
        except (json.JSONDecodeError, KeyError, IndexError):
            if attempt == 5:
                return [], {}
        time.sleep(min(60, 5 * 2 ** attempt))


def cmd_gemini(a):
    key = gemini_key()
    out_dir = RUNS / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    names = a.sets or [s for s in SETS if (DATA / s / "manifest.jsonl").exists() and s not in ("lecture_0819", "lectures_plaud")]
    jobs = []
    for name in names:
        items = load_manifest(name)
        if items[0].get("longform"):
            continue
        for lst in a.lists.split(","):
            if lst == "ctx" and not any(it.get("terms") for it in items):
                continue
            jobs.append((name, items, lst))
    usage_path, ulock = out_dir / "gemini_usage.jsonl", threading.Lock()

    def one_set(job):
        name, items, lst = job
        mode = f"gemini_{a.pipeline}" + (f"_w{a.window}" if a.window != WIN_ITEMS else "") + ("_ctx" if lst == "ctx" else "")
        path = out_dir / f"{name}.{mode}.jsonl"
        done = {json.loads(l)["id"] for l in open(path)} if path.exists() else set()
        drafts = {}
        if a.pipeline == "refine":
            dp = RUNS / a.drafts_tag / f"{name}.{lst}.jsonl"
            if not dp.exists():
                print(f"{name}.{mode}: no drafts at {dp}, skipped"); return
            drafts = {json.loads(l)["id"]: json.loads(l)["hyp"] for l in open(dp)}
        windows, cur, dur = [], [], 0.0
        for it in items:
            if cur and (len(cur) >= a.window or dur + it["dur"] > WIN_SECONDS):
                windows.append(cur); cur, dur = [], 0.0
            cur.append(it); dur += it["dur"]
        if cur:
            windows.append(cur)
        lang = {"zh": "mostly Mandarin Chinese", "en": "English"}.get(items[0]["lang"], "Mandarin Chinese or English")
        prev, t0, n = "", time.time(), 0
        for w in windows:
            if all(it["id"] in done for it in w):
                continue
            terms, seen = [], set()
            for it in w:
                for t in (it.get("terms") or []) if lst == "ctx" else []:
                    if t.lower() not in seen:
                        seen.add(t.lower()); terms.append(t)
            tmpl = REFINE_PROMPT if a.pipeline == "refine" else ALONE_PROMPT
            parts = [{"text": tmpl.format(lang=lang, vocab="; ".join(terms) or "(none)", prev=prev[-600:] or "(start)")}]
            for k, it in enumerate(w):
                head = f"Chunk {k} (draft: {drafts.get(it['id'], '')})" if a.pipeline == "refine" else f"Chunk {k}"
                parts += [{"text": head}, {"inline_data": {"mime_type": "audio/wav",
                                                           "data": __import__("base64").b64encode((DATA / it["audio"]).read_bytes()).decode()}}]
            t1 = time.time()
            got, usage = gemini_call(a.model, key, parts)
            sec = time.time() - t1
            # Gemini sometimes splits one chunk's speech over ids it makes up (one 6 s chunk came back as
            # ids 0, 5, 7, 9, 12, ...). Text under an id outside the window goes to the nearest real chunk
            # before it; keeping only the window's ids lost most of a long chunk's words.
            texts, extra = [""] * len(w), 0
            for i, t in got:
                k = min(max(i, 0), len(w) - 1)
                extra += len(t) if i != k else 0
                texts[k] = (texts[k] + " " + re.sub(r"\s*\n\s*", " ", t)).strip()
            with ulock:
                with open(path, "a") as f:
                    for it, t in zip(w, texts):
                        f.write(json.dumps(dict(id=it["id"], hyp=t, sec=round(sec / len(w), 3),
                                                context="; ".join(terms)), ensure_ascii=False) + "\n")
                with open(usage_path, "a") as f:
                    f.write(json.dumps(dict(set=name, mode=mode, items=len(w), audio_s=round(sum(i["dur"] for i in w), 1),
                                            extra_chars=extra, ids=[i for i, _ in got],
                                            sec=round(sec, 1), model=a.model, usage=usage)) + "\n")
            prev = (prev + " " + " ".join(texts)).strip()
            n += len(w)
        print(f"{name}.{mode}: {n} items in {time.time()-t0:.0f}s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one_set, jobs))


def gemini_cost(out_dir: Path) -> dict:
    """US dollars per mode from usageMetadata, at the published 2.5 Flash prices (audio $1.00/M,
    other input $0.30/M, output and thinking $2.50/M), the prices case-demos' ai_usage applies."""
    cost = {}
    p = out_dir / "gemini_usage.jsonl"
    if not p.exists():
        return cost
    for l in open(p):
        r = json.loads(l); u = r["usage"]
        audio = sum(int(d.get("tokenCount") or 0) for d in u.get("promptTokensDetails") or [] if d.get("modality") == "AUDIO")
        tin, tout = int(u.get("promptTokenCount") or 0), int(u.get("candidatesTokenCount") or 0) + int(u.get("thoughtsTokenCount") or 0)
        c = ((tin - audio) * 0.30 + audio * 1.00 + tout * 2.50) / 1e6
        k = cost.setdefault(f"{r['set']}.{r['mode']}", [0.0, 0.0])
        k[0] += c; k[1] += r["audio_s"]
    return cost


# ----------------------------------------------------------------------------- score
_EN = None
_CJK = r"぀-ヿ㐀-䶿一-鿿豈-﫿가-힯"
_TOK = re.compile(rf"[{_CJK}]|[a-z0-9]+(?:'[a-z]+)?")


def en_norm(text: str) -> str:
    global _EN
    if _EN is None:
        from whisper_normalizer.english import EnglishTextNormalizer
        _EN = EnglishTextNormalizer()
    return _EN(text)


_NUM = re.compile(r"(?<![A-Za-z0-9.\-])\d+(?:\.\d+)?%?(?![A-Za-z0-9])")


def zh_numbers(t: str) -> str:
    """Free-standing digits to Chinese numerals, the way AISHELL and ContextASR-Bench references
    write them (40% -> 百分之四十, 2023年 -> 二零二三年). Digits inside a term (BM25, GPT-4) stay."""
    import cn2an

    def rep(m):
        s = m.group(0)
        try:
            if t[m.end():m.end() + 1] == "年":
                return cn2an.transform(s + "年", "an2cn")[:-1]
            return cn2an.transform(s, "an2cn")
        except Exception:
            return s
    return _NUM.sub(rep, t)


def tokens(text: str, lang: str) -> list[str]:
    if lang == "en":
        return en_norm(text).split()
    import zhconv
    t = zh_numbers(zhconv.convert(text, "zh-cn")).lower()
    t = "".join(chr(ord(c) - 0xFEE0) if "！" <= c <= "～" else c for c in t)
    out, prev_letter = [], False
    for tok in _TOK.findall(t):
        letter = len(tok) == 1 and tok.isascii() and tok.isalpha()
        if letter and prev_letter:
            out[-1] += tok
        else:
            out.append(tok)
        prev_letter = letter
    return out


def align(r: list[str], h: list[str], ops: bool = False):
    """Word (or character) edit distance -> (errors, ops). ops, a backtrace of (code, ref_i, hyp_j),
    only when asked (B-WER needs it); otherwise rapidfuzz computes the distance in C."""
    n, m = len(r), len(h)
    if not ops:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(r, h), None
    D = np.zeros((n + 1, m + 1), dtype=np.int32)
    D[:, 0] = np.arange(n + 1); D[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        ri = r[i - 1]
        row, up = D[i], D[i - 1]
        for j in range(1, m + 1):
            row[j] = min(up[j - 1] + (ri != h[j - 1]), up[j] + 1, row[j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]):
            ops.append(("C" if r[i - 1] == h[j - 1] else "S", i - 1, j - 1)); i -= 1; j -= 1
        elif i and D[i, j] == D[i - 1, j] + 1:
            ops.append(("D", i - 1, None)); i -= 1
        else:
            ops.append(("I", None, j - 1)); j -= 1
    return int(D[n, m]), ops[::-1]


def contains(seq: list[str], sub: list[str]) -> bool:
    k = len(sub)
    return k > 0 and any(seq[i:i + k] == sub for i in range(len(seq) - k + 1))


def has_term(seq: list[str], t: list[str]) -> bool:
    """Term occurs in seq; a possessive counts (the English normaliser makes "Jike's" "jikes")."""
    return contains(seq, t) or (bool(t) and t[-1].isascii() and contains(seq, t[:-1] + [t[-1] + "s"]))


def score_file(name: str, mode: str, path: Path) -> dict | None:
    items = {it["id"]: it for it in load_manifest(name)}
    recs = [json.loads(l) for l in open(path)]
    recs = [r for r in recs if r["id"] in items]
    if not recs:
        return None
    lang = items[recs[0]["id"]]["lang"]
    gp = DATA / name / "groups.json"
    if gp.exists():   # chunks of a long recording: join their text, score against the whole reference
        groups = json.loads(gp.read_text())
        by = {r["id"]: r for r in recs}
        st = dict(n=len(recs), err=0, ref=0, empty=0, nonempty_noise=0, leak=0, ins_terms=0, terms=0, terms_hit=0,
                  b_err=0, b_ref=0, u_err=0, u_ref=0, sec=[r["sec"] for r in recs], dur=sum(items[r["id"]]["dur"] for r in recs), per=[])
        for g, ref in groups.items():
            hyp = " ".join(by[i]["hyp"] for i in sorted(by) if items[i].get("group") == g)
            r, h = tokens(ref, lang), tokens(hyp, lang)
            e, _ = align(r, h)
            st["err"] += e; st["ref"] += len(r); st["per"].append((e / max(1, len(r)), g))
        return st
    st = dict(n=len(recs), err=0, ref=0, empty=0, nonempty_noise=0, leak=0, ins_terms=0,
              terms=0, terms_hit=0, b_err=0, b_ref=0, u_err=0, u_ref=0, sec=[], dur=0.0, per=[])
    for rec in recs:
        it = items[rec["id"]]
        r, h = tokens(it["ref"], lang), tokens(rec["hyp"], lang)
        st["sec"].append(rec["sec"]); st["dur"] += it["dur"]
        ctx_terms = [t.strip() for t in re.split(r"[,，;；、\n]+", rec.get("context") or "") if t.strip()]
        ctx_toks = [tokens(t, lang) for t in ctx_terms]
        if not r:   # no-speech item
            st["nonempty_noise"] += bool(h)
            st["leak"] += any(has_term(h, t) for t in ctx_toks)
            continue
        e, ops = align(r, h, ops=it.get("bias_words") is not None)
        st["err"] += e; st["ref"] += len(r); st["empty"] += not h
        st["per"].append((e / len(r), rec["id"]))
        # list terms the model wrote that the speaker did not say
        st["ins_terms"] += sum(1 for t in ctx_toks if has_term(h, t) and not has_term(r, t))
        if it.get("terms") and "bias_words" not in it:   # every mode, so ctx has a baseline
            for t in it["terms"]:
                tt = tokens(t, lang)
                if tt and has_term(r, tt):
                    st["terms"] += 1; st["terms_hit"] += has_term(h, tt)
        if it.get("bias_words") is not None and ops is not None:
            bw = {w for b in it["bias_words"] for w in tokens(b, lang)}
            for code, ri, hj in ops:
                isb = (r[ri] in bw) if ri is not None else (h[hj] in bw)
                k = "b" if isb else "u"
                if ri is not None:
                    st[k + "_ref"] += 1
                st[k + "_err"] += code != "C"
    # Joined: blocks of 26 consecutive items (manifest order), text joined, so a line that lands on its
    # neighbour's chunk (a windowed model does this now and then) counts once, not as two wrong lines.
    order = [i for i in items if i in {r["id"] for r in recs}]
    by = {r["id"]: r["hyp"] for r in recs}
    st["j_err"] = st["j_ref"] = 0
    for k in range(0, len(order), WIN_ITEMS):
        blk = [i for i in order[k:k + WIN_ITEMS] if items[i]["ref"]]
        r = tokens(" ".join(items[i]["ref"] for i in blk), lang)
        h = tokens(" ".join(by[i] for i in blk), lang)
        if r:
            e, _ = align(r, h)
            st["j_err"] += e; st["j_ref"] += len(r)
    return st


def fmt_pct(a, b):
    return f"{100*a/b:.1f}" if b else "-"


def cmd_score(a):
    out_dir = RUNS / a.tag
    rows = []
    order = {"none": 0, "ctx": 1, "distract": 2}
    for name in SETS:
        modes = sorted({q.name[len(name) + 1:-6] for q in out_dir.glob(f"{name}.*.jsonl")
                        if "." not in q.name[len(name) + 1:-6]}, key=lambda m: (order.get(m, 3), m))
        for mode in modes:
            p = out_dir / f"{name}.{mode}.jsonl"
            if p.exists():
                st = score_file(name, mode, p)
                if st:
                    rows.append((name, mode, st))
    unit = {"en": "WER", "zh": "CER", "mix": "MER"}
    tp = out_dir / "timing.json"
    timing = json.loads(tp.read_text()) if tp.exists() else {}
    gcost = gemini_cost(out_dir)
    lines = ["| Set                 | Mode                |    n | Metric | Error % | Joined % | B-WER % | U-WER % | Terms right | List words inserted | Empty | s/item | Speed (x real time) | $ per audio hour |",
             "|---------------------|---------------------|------|--------|---------|----------|---------|---------|-------------|---------------------|-------|--------|---------------------|-------------|"]
    summary = {}
    for name, mode, st in rows:
        lang = SETS[name]["lang"]
        if name == "noise":
            metric, err = "output", fmt_pct(st["nonempty_noise"], st["n"])
            empty = "-"
            ins = f"{st['leak']} items"
        else:
            metric, err = unit[lang], fmt_pct(st["err"], st["ref"])
            empty = str(st["empty"])
            ins = f"{st['ins_terms']}"
        terms = f"{st['terms_hit']}/{st['terms']}" if st["terms"] else "-"
        bw, uw = fmt_pct(st["b_err"], st["b_ref"]), fmt_pct(st["u_err"], st["u_ref"])
        joined = fmt_pct(st.get("j_err", 0), st.get("j_ref", 0)) if st.get("j_ref") else err
        sec = statistics.median(st["sec"])
        items, wall = timing.get(f"{name}.{mode}", [0, 0])
        # audio seconds per wall second, from complete passes only (resumed runs mix in queue time)
        speed = st["dur"] / wall if wall and items >= st["n"] else 0
        gc = gcost.get(f"{name}.{mode}")
        per_hour = gc[0] / gc[1] * 3600 if gc and gc[1] else None   # hosted: US$ per hour of audio
        cost = f"${per_hour:.2f}" if per_hour is not None else "-"
        lines.append(f"| {name:19s} | {mode:19s} | {st['n']:4d} | {metric:6s} | {err:>7s} | {joined:>8s} | {bw:>7s} | {uw:>7s} | {terms:>11s} | {ins:>19s} | {empty:>5s} | {sec:6.2f} | {(f'{speed:.0f}' if speed else '-'):>19s} | {cost:>11s} |")
        summary[f"{name}.{mode}"] = dict(n=st["n"], metric=metric, err=err, joined=joined, b_wer=bw, u_wer=uw, terms=terms, inserted=ins,
                                         empty=empty, median_s=round(sec, 3), speed=round(speed, 1),
                                         usd_per_audio_hour=None if per_hour is None else round(per_hour, 3))
    table = "\n".join(lines)
    print(table)
    (out_dir / "summary.md").write_text(table + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    if a.vs:
        other = json.loads((RUNS / a.vs / "summary.json").read_text())
        print(f"\nvs {a.vs}:")
        for k, v in summary.items():
            if k in other and other[k]["err"] != v["err"]:
                print(f"  {k:28s} {other[k]['err']:>6s} -> {v['err']:>6s}")
    if a.worst:
        for name, mode, st in rows:
            if st["per"]:
                worst = sorted(st["per"], reverse=True)[: a.worst]
                print(f"{name}.{mode} worst: " + ", ".join(f"{i} {100*e:.0f}%" for e, i in worst))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch"); f.add_argument("sets", nargs="*")
    r = sp.add_parser("run")
    r.add_argument("sets", nargs="*")
    r.add_argument("--tag", required=True)
    r.add_argument("--url", default="http://127.0.0.1:9002")
    r.add_argument("--modes", default="none,ctx,distract")
    r.add_argument("--language", choices=["auto", "set"], default="auto",
                   help="auto: no language sent (as the meeting tool does when none is set); set: send the set's language")
    r.add_argument("--workers", type=int, default=2)
    r.add_argument("--note", default="")
    g = sp.add_parser("gemini", help="the meeting tool's second pass (refine) or the same prompt without drafts (alone)")
    g.add_argument("sets", nargs="*")
    g.add_argument("--tag", required=True)
    g.add_argument("--pipeline", choices=["refine", "alone"], required=True)
    g.add_argument("--drafts-tag", default="", help="refine: the run whose qwen outputs are the drafts")
    g.add_argument("--lists", default="none,ctx", help="none: no vocabulary; ctx: the items' own lists")
    g.add_argument("--model", default="gemini-flash-latest")
    g.add_argument("--window", type=int, default=WIN_ITEMS,
                   help="items per request (default 26, the meeting tool's; 1 = one chunk per request)")
    g.add_argument("--workers", type=int, default=4, help="sets in parallel; windows within a set run in order")
    s = sp.add_parser("score")
    s.add_argument("--tag", required=True)
    s.add_argument("--vs")
    s.add_argument("--worst", type=int, default=0)
    a = ap.parse_args()
    {"fetch": cmd_fetch, "run": cmd_run, "gemini": cmd_gemini, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
