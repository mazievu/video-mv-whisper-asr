"""
Prebaked Runpod Serverless worker for Whisper large-v3-turbo (faster-whisper, word timestamps).
Wire-compatible with the live inline `video-mv-whisper-asr` worker it replaces.

Input (any of):
  - one clip: {audio_b64 | audio_url, filename?, language?, vad_filter?}
  - a batch:  {items: [{id?, audio_b64 | audio_url, filename?, language?, vad_filter?}, ...]}
  - {diag: true}
Output for a batch: {model, load_s, exec_s, results: [{index, id, ...single-clip output}]}
"""
from __future__ import annotations

import base64
import os
import tempfile
import time
import urllib.request

import runpod
from faster_whisper import WhisperModel

MODEL_NAME = os.environ.get("WHISPER_MODEL", "large-v3-turbo")
MODEL_DIR = os.environ.get("WHISPER_DIR", "/opt/whisper-large-v3-turbo")
COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "float16")
MAX_ITEMS = 64

_t = time.time()
model = WhisperModel(MODEL_DIR if os.path.isdir(MODEL_DIR) else MODEL_NAME, device="cuda", compute_type=COMPUTE_TYPE)
LOAD_S = round(time.time() - _t, 2)
print(f"WHISPER_READY model={MODEL_NAME} compute={COMPUTE_TYPE} load_s={LOAD_S}", flush=True)


def fmt_ts(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def transcribe_one(inp: dict) -> dict:
    audio_b64 = inp.get("audio_b64") or inp.get("audio_base64")
    audio_url = inp.get("audio_url")
    if not audio_b64 and not audio_url:
        return {"error": "Provide audio_b64 or audio_url"}
    language = inp.get("language", "en")
    if language in ("", "auto", None):
        language = None
    suffix = os.path.splitext(inp.get("filename") or "audio.wav")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        if audio_b64:
            if audio_b64.startswith("data:") and "," in audio_b64:
                audio_b64 = audio_b64.split(",", 1)[1]
            tf.write(base64.b64decode(audio_b64))
        else:
            tf.write(urllib.request.urlopen(audio_url, timeout=60).read())
        tmp_path = tf.name
    try:
        t0 = time.time()
        segs, info = model.transcribe(
            tmp_path, language=language, word_timestamps=True, vad_filter=bool(inp.get("vad_filter", False))
        )
        words, transcription, full_text = [], [], []
        for s in segs:
            txt = (s.text or "").strip()
            if txt:
                full_text.append(txt)
            for w in s.words or []:
                wt = (w.word or "").strip()
                if not wt:
                    continue
                t0_w, t1_w = round(float(w.start), 3), round(float(w.end), 3)
                words.append({"word": wt, "t0": t0_w, "t1": t1_w, "prob": round(float(getattr(w, "probability", 1.0)), 4)})
                transcription.append({
                    "timestamps": {"from": fmt_ts(t0_w), "to": fmt_ts(t1_w)},
                    "offsets": {"from": int(round(t0_w * 1000)), "to": int(round(t1_w * 1000))},
                    "text": f" {wt}",
                })
        return {
            "model": f"openai/whisper-{MODEL_NAME}",
            "language": info.language,
            "duration_s": round(float(info.duration), 2),
            "load_s": LOAD_S,
            "inference_s": round(time.time() - t0, 3),
            "text": " ".join(full_text).strip(),
            "words": words,
            "transcription": transcription,
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass


def handler(job):
    inp = job.get("input") or {}
    if inp.get("diag"):
        return {"model": MODEL_NAME, "compute_type": COMPUTE_TYPE, "load_s": LOAD_S}
    items = inp.get("items")
    if items is None:
        return transcribe_one(inp)
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS:
        return {"error": f"items must contain 1 to {MAX_ITEMS} entries"}
    t0 = time.time()
    # ponytail: sequential per clip; the GPU is already saturated per clip and cold start, not
    # inference (~1 s per 13 s clip), dominates wall time. BatchedInferencePipeline if songs get long.
    results = [{"index": i, "id": it.get("id"), **transcribe_one(it)} for i, it in enumerate(items)]
    return {"model": f"openai/whisper-{MODEL_NAME}", "load_s": LOAD_S, "exec_s": round(time.time() - t0, 3), "results": results}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
