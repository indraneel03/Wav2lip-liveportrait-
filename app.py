"""
app.py - FastAPI Realtime Avatar Server
=======================================

Flow per request:
  1. idle_clip     -> browser immediately
  2. OpenAI Realtime -> STT + LLM + TTS PCM -> StreamingPCMBuffer
  3. Pipeline: RenderThread (GPU) -> Queue(2) -> MuxThread (FFmpeg)
  4. text_response -> browser (with total_chunks for progress)
  5. video_chunk   -> browser (sequential playback)

Supports: WebSocket, HTTP fallback, WebRTC (optional)
"""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import subprocess
import tempfile
import uuid
import wave
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import cv2
import httpx
import numpy as np
import soundfile as sf
import torch
import torchaudio
import websockets
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.requests import Request
from starlette.websockets import WebSocketDisconnect, WebSocketState

from config import (
    AVATAR_VIDEO_PATH,
    OPENAI_API_KEY,
    OUTPUTS_DIR,
    SYSTEM_PROMPT,
    TEMP_AUDIO_DIR,
)
from lipsync_service import (
    BATCH_FRAMES,
    FPS,
    StreamingPCMBuffer,
    _any_to_pcm24,
    _transcribe_fast,
    cleanup_old_outputs,
    generate_lipsync_stream_from_buffer,
    generate_lipsync_video,
    get_idle_clip_path,
    get_preload_status,
    preload_models,
)

# WebRTC import (optional)
try:
    from aiortc import MediaStreamTrack, RTCPeerConnection, RTCSessionDescription
    from aiortc.contrib.media import MediaRelay
    _AIORTC = True
except Exception:
    _AIORTC = False
    RTCPeerConnection     = None   # type: ignore[assignment,misc]
    RTCSessionDescription = None   # type: ignore[assignment]
    MediaStreamTrack      = object # type: ignore[assignment,misc]
    MediaRelay            = None   # type: ignore[assignment]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
log = logging.getLogger(__name__)

# -- OpenAI config ------------------------------------------------------------
RT_MODEL = os.getenv("OPENAI_REALTIME_MODEL", "gpt-4o-realtime-preview-2024-12-17")
RT_VOICE = os.getenv("OPENAI_REALTIME_VOICE", "alloy")
RT_URL   = f"wss://api.openai.com/v1/realtime?model={RT_MODEL}"
FB_CHAT  = os.getenv("OPENAI_FALLBACK_TEXT_MODEL", "gpt-4o-mini")
FB_TTS   = os.getenv("OPENAI_FALLBACK_TTS_MODEL", "tts-1")
MIN_REALTIME_AUDIO_MS = 100
MIN_REALTIME_AUDIO_BYTES = int(24000 * 2 * (MIN_REALTIME_AUDIO_MS / 1000.0))

_pcs:   set = set()
_relay: Any = MediaRelay() if (_AIORTC and MediaRelay is not None) else None

os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


# -----------------------------------------------------------------------------
# LIFESPAN
# -----------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not OPENAI_API_KEY:
        log.warning("OPENAI_API_KEY not set.")
    t1 = asyncio.create_task(_bg_preload())
    t2 = asyncio.create_task(_warm_ws())
    yield
    for t in (t1, t2):
        if not t.done():
            t.cancel()
    if _AIORTC:
        await asyncio.gather(*[pc.close() for pc in _pcs], return_exceptions=True)
        _pcs.clear()


async def _bg_preload() -> None:
    try:
        await asyncio.get_running_loop().run_in_executor(None, preload_models)
        log.info("[App] Models ready.")
    except Exception as e:
        log.error("[App] Preload failed: %s", e, exc_info=True)


async def _warm_ws() -> None:
    if not OPENAI_API_KEY:
        return
    try:
        async with websockets.connect(
            RT_URL,
            additional_headers={
                "Authorization": f"Bearer {OPENAI_API_KEY}",
                "OpenAI-Beta": "realtime=v1",
            },
            ping_interval=None,
            open_timeout=5,
            close_timeout=3,
        ) as _:
            await asyncio.sleep(0.1)
        log.info("[App] Realtime WS TLS pre-warmed.")
    except Exception as e:
        log.debug("[App] WS warmup non-fatal: %s", e)


# -----------------------------------------------------------------------------
# APP
# -----------------------------------------------------------------------------

app = FastAPI(title="Realtime Avatar Chat", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/outputs", StaticFiles(directory=OUTPUTS_DIR), name="outputs")


@app.get("/", response_class=HTMLResponse)
async def index():
    with open(os.path.join("static", "index.html"), encoding="utf-8") as f:
        return HTMLResponse(f.read())


@app.get("/api/avatar-video")
async def get_avatar_video():
    if not os.path.exists(AVATAR_VIDEO_PATH):
        raise HTTPException(404, "Avatar video not found")
    return FileResponse(AVATAR_VIDEO_PATH, media_type="video/mp4")


@app.get("/api/avatar-image")
async def get_avatar_image():
    if not os.path.exists(AVATAR_VIDEO_PATH):
        raise HTTPException(404, "Avatar not found")
    cap = cv2.VideoCapture(AVATAR_VIDEO_PATH)
    best: Any = None
    best_s = -1.0
    for _ in range(30):
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        s = float(fr.mean())
        if s > best_s:
            best_s, best = s, fr
        if s > 35.0:
            break
    cap.release()
    if best is None:
        raise HTTPException(500, "Cannot extract frame")
    ok2, enc = cv2.imencode(".jpg", best, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok2:
        raise HTTPException(500, "Cannot encode")
    return Response(enc.tobytes(), media_type="image/jpeg")


@app.get("/api/preload-status")
async def preload_status():
    return JSONResponse(get_preload_status())


@app.get("/api/idle-clip")
async def idle_clip_api():
    p = get_idle_clip_path()
    if p and os.path.exists(p):
        rel = os.path.relpath(p, OUTPUTS_DIR).replace(os.sep, "/")
        return JSONResponse({"url": f"/outputs/{rel}"})
    return JSONResponse({"url": None})


# -----------------------------------------------------------------------------
# AUDIO UTILITIES
# -----------------------------------------------------------------------------

def _pcm24_to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(pcm)
    return buf.getvalue()


async def _ensure_wav(audio: bytes) -> bytes:
    if not audio:
        return audio
    if audio[:4] == b"RIFF":
        return audio
    with tempfile.NamedTemporaryFile(delete=False, suffix=".bin", dir=TEMP_AUDIO_DIR) as fi:
        fi.write(audio)
        ip = fi.name
    op = os.path.join(TEMP_AUDIO_DIR, f"c_{uuid.uuid4().hex[:6]}.wav")
    try:
        loop = asyncio.get_running_loop()
        r = await loop.run_in_executor(None, lambda: subprocess.run(
            ["ffmpeg", "-y", "-i", ip, "-ar", "24000", "-ac", "1", "-f", "wav", op],
            capture_output=True, timeout=20))
        if r.returncode != 0:
            return audio
        if not os.path.exists(op):
            return audio
        data = await loop.run_in_executor(None, lambda: open(op, "rb").read())
        return data or audio
    except Exception:
        return audio
    finally:
        for p in (ip, op):
            try:
                os.remove(p)
            except OSError:
                pass


# -----------------------------------------------------------------------------
# OPENAI REALTIME STREAMING
# -----------------------------------------------------------------------------

async def _realtime_stream(text: str = "", wav_bytes: bytes = b"") -> AsyncIterator[dict]:
    """
    Stream through OpenAI Realtime API.
    Yields: {type: "text"/"audio"/"transcription", content/buffer}
    """
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set")

    hdr = {"Authorization": f"Bearer {OPENAI_API_KEY}", "OpenAI-Beta": "realtime=v1"}
    async with websockets.connect(
        RT_URL,
        additional_headers=hdr,
        ping_interval=20,
        ping_timeout=30,
        close_timeout=10,
    ) as ws:
        await ws.send(json.dumps({"type": "session.update", "session": {
            "instructions": SYSTEM_PROMPT, "voice": RT_VOICE,
            "modalities": ["text", "audio"],
            "input_audio_format": "pcm16", "output_audio_format": "pcm16",
            "input_audio_transcription": {"model": "whisper-1"},
        }}))

        if text.strip():
            await ws.send(json.dumps({"type": "conversation.item.create", "item": {
                "type": "message", "role": "user",
                "content": [{"type": "input_text", "text": text.strip()}],
            }}))
        else:
            pcm = _any_to_pcm24(wav_bytes)
            if not pcm:
                raise RuntimeError("Empty PCM")
            if len(pcm) < MIN_REALTIME_AUDIO_BYTES:
                pcm += b"\x00" * (MIN_REALTIME_AUDIO_BYTES - len(pcm))
            for i in range(0, len(pcm), 48000):
                await ws.send(json.dumps({"type": "input_audio_buffer.append",
                                          "audio": base64.b64encode(pcm[i:i+48000]).decode()}))
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))

        await ws.send(json.dumps({"type": "response.create",
                                  "response": {"modalities": ["text", "audio"]}}))

        async for raw in ws:
            ev = json.loads(raw)
            et = ev.get("type", "")
            if et == "error":
                raise RuntimeError(f"Realtime: {ev}")
            elif et in ("response.output_text.delta", "response.text.delta"):
                d = ev.get("delta", "")
                if d:
                    yield {"type": "text", "content": d}
            elif et in ("response.audio.delta", "response.output_audio.delta"):
                b = ev.get("delta", "")
                if b:
                    yield {"type": "audio", "buffer": base64.b64decode(b)}
            elif et == "conversation.item.input_audio_transcription.completed":
                t = (ev.get("transcript", "") or "").strip()
                if t:
                    yield {"type": "transcription", "content": t}
            elif et in ("response.done", "response.completed"):
                break


async def _http_fallback(text: str = "", wav_bytes: bytes = b"") -> tuple[str, str, bytes]:
    """Fallback: OpenAI Chat + TTS HTTP endpoints."""
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY not set")
    hdr = {"Authorization": f"Bearer {OPENAI_API_KEY}"}
    user = text.strip()
    async with httpx.AsyncClient(timeout=60.0) as c:
        if not user:
            if not wav_bytes:
                raise RuntimeError("No input")
            loop = asyncio.get_running_loop()
            user = await loop.run_in_executor(None, _transcribe_fast, wav_bytes) or ""
            if not user:
                r = await c.post("https://api.openai.com/v1/audio/transcriptions",
                                 headers=hdr, files={"file": ("a.wav", wav_bytes, "audio/wav")},
                                 data={"model": "whisper-1"})
                r.raise_for_status()
                user = (r.json().get("text", "") or "").strip()
            if not user:
                raise RuntimeError("Transcription empty")

        cr = await c.post("https://api.openai.com/v1/chat/completions",
                          headers={**hdr, "Content-Type": "application/json"},
                          json={"model": FB_CHAT,
                                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                             {"role": "user", "content": user}],
                                "temperature": 0.7, "max_tokens": 220})
        cr.raise_for_status()
        reply = (cr.json()["choices"][0]["message"]["content"] or "").strip()

        sr = await c.post("https://api.openai.com/v1/audio/speech",
                          headers={**hdr, "Content-Type": "application/json"},
                          json={"model": FB_TTS, "voice": RT_VOICE,
                                "input": reply, "format": "wav"})
        sr.raise_for_status()
        return user, reply, sr.content


# -----------------------------------------------------------------------------
# MAIN PIPELINE (WebSocket streaming)
# -----------------------------------------------------------------------------

async def _pipeline_stream(audio_bytes: bytes, text_override: str = "") -> AsyncIterator[dict]:
    """
    Full pipeline: TTS -> mel -> GPU render -> FFmpeg mux -> stream chunks.
    Yields WS messages: idle_clip, text_response, video_chunk, error.
    """
    # 1. Idle clip immediately
    idle = get_idle_clip_path()
    if idle and os.path.exists(idle):
        rel = os.path.relpath(idle, OUTPUTS_DIR).replace(os.sep, "/")
        yield {"type": "idle_clip", "url": f"/outputs/{rel}"}

    wav: bytes = b""
    if not text_override.strip() and audio_bytes:
        wav = await _ensure_wav(audio_bytes)

    initial_transcript = text_override.strip()

    job_dir = os.path.join(OUTPUTS_DIR, uuid.uuid4().hex[:8])
    os.makedirs(job_dir, exist_ok=True)

    realtime_buf = StreamingPCMBuffer()
    active_buf = realtime_buf
    text_parts: list[str] = []
    final_transcript = initial_transcript
    reply = ""
    event_q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    async def _pump_video() -> None:
        try:
            async for chunk_path in generate_lipsync_stream_from_buffer(active_buf, job_dir):
                await event_q.put(("chunk", chunk_path))
        except Exception as exc:
            await event_q.put(("video_error", exc))
        finally:
            await event_q.put(("video_done", None))

    async def _run_provider() -> None:
        nonlocal final_transcript, reply
        try:
            async for ev in _realtime_stream(text=initial_transcript, wav_bytes=wav):
                if ev["type"] == "transcription":
                    final_transcript = ev["content"]
                elif ev["type"] == "text":
                    text_parts.append(ev["content"])
                elif ev["type"] == "audio":
                    realtime_buf.write(ev["buffer"])

            realtime_buf.mark_done()
            reply = "".join(text_parts)
            if realtime_buf.nbytes == 0:
                raise RuntimeError("Realtime API returned 0 bytes of audio (noise or glitch). Forcing HTTP fallback.")
            log.info("[Pipeline] Realtime OK. PCM=%d bytes", realtime_buf.nbytes)
            await event_q.put(("provider_done", None))

        except Exception as rt_err:
            log.warning("[Pipeline] Realtime failed (%s).", rt_err)

            # If we already have TTS audio in-flight, keep that same audio to avoid
            # mixing sources or switching to unrelated fallback audio mid-response.
            if realtime_buf.nbytes > 0:
                realtime_buf.mark_done()
                reply = "".join(text_parts)
                log.warning("[Pipeline] Realtime produced partial PCM; finishing with available TTS only.")
                await event_q.put(("provider_done", None))
                return

            try:
                u, r, tts_wav = await _http_fallback(
                    text=final_transcript or text_override, wav_bytes=wav)
                final_transcript = u
                reply = r
                wf, sr2 = sf.read(io.BytesIO(tts_wav), dtype="float32", always_2d=False)
                if wf.ndim > 1:
                    wf = wf.mean(axis=1)
                if sr2 != 24000:
                    wf = torchaudio.functional.resample(
                        torch.from_numpy(wf).float(), sr2, 24000).numpy()
                pcm_bytes = (np.clip(wf, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

                realtime_buf.write(pcm_bytes)
                realtime_buf.mark_done()
                log.info("[Pipeline] Fallback OK. PCM=%d bytes", realtime_buf.nbytes)
                await event_q.put(("provider_done", None))

            except Exception as fb_err:
                realtime_buf.mark_done()
                log.error("[Pipeline] Fallback failed: %s", fb_err, exc_info=True)
                await event_q.put(("provider_error", fb_err))

    provider_task = asyncio.create_task(_run_provider())
    video_task = asyncio.create_task(_pump_video())
    provider_done = False
    video_done = False
    text_sent = False
    seg_num = 0
    est_chunks = 1

    try:
        while not (provider_done and video_done):
            kind, payload = await event_q.get()

            if kind == "chunk":
                rel = os.path.relpath(payload, OUTPUTS_DIR).replace(os.sep, "/")
                yield {
                    "type": "video_chunk",
                    "url": f"/outputs/{rel}",
                    "seg_index": seg_num,
                    "total": est_chunks,
                }
                log.info("[Pipeline] video_chunk seg_%03d -> browser", seg_num)
                seg_num += 1
                continue

            if kind == "provider_done":
                provider_done = True
                pcm_dur_s = realtime_buf.nbytes / (24_000 * 2)
                est_chunks = max(1, int(np.ceil(pcm_dur_s * FPS / BATCH_FRAMES)))
                if not text_sent:
                    yield {
                        "type": "text_response",
                        "user_text": final_transcript,
                        "reply_text": reply,
                        "total_chunks": est_chunks,
                        "_text_input": bool(text_override.strip()),
                    }
                    text_sent = True
                continue

            if kind == "provider_error":
                yield {"type": "error", "error": str(payload)}
                break

            if kind == "video_error":
                log.error("[Pipeline] video error: %s", payload, exc_info=True)
                yield {"type": "error", "error": str(payload)}
                break

            if kind == "video_done":
                video_done = True
        yield {"type": "response_done", "total_chunks": est_chunks, "sent_chunks": seg_num}
    finally:
        provider_task.cancel()
        video_task.cancel()
        await asyncio.gather(provider_task, video_task, return_exceptions=True)
        cleanup_old_outputs()


async def _pipeline_http(audio: bytes, text: str = "") -> dict:
    """HTTP fallback pipeline (non-streaming)."""
    user = text.strip()
    reply = ""
    tts: bytes = b""
    try:
        parts: list[str] = []
        acc = bytearray()
        tr = ""
        async for ev in _realtime_stream(text=user, wav_bytes=await _ensure_wav(audio)):
            if ev["type"] == "text":
                parts.append(ev["content"])
            elif ev["type"] == "audio":
                acc.extend(ev["buffer"])
            elif ev["type"] == "transcription":
                tr = ev["content"]
        if not user:
            user = tr
        reply = "".join(parts)
        if acc:
            tts = _pcm24_to_wav(bytes(acc))
    except Exception as e:
        log.warning("[HTTP] Realtime failed: %s", e)
        try:
            user, reply, tts = await _http_fallback(text=text, wav_bytes=await _ensure_wav(audio))
        except Exception as fb_e:
            log.error("[HTTP] Fallback failed: %s", fb_e, exc_info=True)
            return {"type": "error", "error": str(fb_e), "_text_input": bool(text.strip())}

    vid = None
    try:
        p = await generate_lipsync_video(tts)
        vid = f"/outputs/{os.path.relpath(p, OUTPUTS_DIR).replace(os.sep, '/')}"
    except Exception as e:
        log.error("[HTTP] lipsync: %s", e, exc_info=True)
    finally:
        cleanup_old_outputs()

    return {"type": "response", "user_text": user, "reply_text": reply,
            "audio_b64": base64.b64encode(tts).decode(), "video_url": vid,
            "_text_input": bool(text.strip())}


# -----------------------------------------------------------------------------
# ENDPOINTS
# -----------------------------------------------------------------------------

@app.post("/api/chat")
async def chat_http(request: Request, audio: UploadFile = File(None)):
    try:
        txt = request.query_params.get("text", "").strip()
        ab = await audio.read() if audio else b""
        return JSONResponse(await _pipeline_http(ab, txt))
    except Exception as e:
        log.error("[HTTP] %s", e, exc_info=True)
        raise HTTPException(500, str(e))


@app.websocket("/ws/chat")
async def ws_chat(ws: WebSocket):
    await ws.accept()
    log.info("[WS] connected")

    async def send(d: dict) -> bool:
        try:
            if ws.client_state != WebSocketState.CONNECTED:
                return False
            await ws.send_json(d)
            return True
        except (WebSocketDisconnect, RuntimeError):
            return False

    try:
        while True:
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break
            txt: str = ""
            ab: bytes = b""
            if "text" in msg:
                try:
                    d = json.loads(msg["text"])
                    if d.get("type") == "text":
                        txt = (d.get("text", "") or "").strip()
                except Exception:
                    pass
            elif "bytes" in msg:
                ab = msg["bytes"] or b""
            if not txt and not ab:
                continue
            log.info("[WS] text=%s audio=%d bytes", bool(txt), len(ab))
            try:
                async for m in _pipeline_stream(ab, txt):
                    if not await send(m):
                        log.info("[WS] client disconnected")
                        return
            except (WebSocketDisconnect, RuntimeError):
                return
            except Exception as e:
                log.error("[WS] %s", e, exc_info=True)
                await send({"type": "error", "error": str(e)})
    except WebSocketDisconnect:
        pass
    finally:
        log.info("[WS] disconnected")


# -----------------------------------------------------------------------------
# WebRTC (optional - requires aiortc)
# -----------------------------------------------------------------------------

if _AIORTC:
    class _AudioRec:
        def __init__(self, track: Any) -> None:
            self.track = track
            self.frames: list[Any] = []
            self.task: Any = None

        async def start(self) -> None:
            self.task = asyncio.create_task(self._rec())

        async def _rec(self) -> None:
            try:
                while True:
                    f = await self.track.recv()
                    self.frames.append(f.to_ndarray().flatten())
            except Exception:
                pass

        def stop(self) -> None:
            if self.task:
                self.task.cancel()

        def wav(self, sr: int = 48000) -> bytes:
            if not self.frames:
                return b""
            pcm = np.concatenate(self.frames)
            if pcm.dtype in (np.float32, np.float64):
                pcm = np.clip(pcm * 32767, -32768, 32767).astype(np.int16)
            elif pcm.dtype != np.int16:
                pcm = pcm.astype(np.int16)
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())
            return buf.getvalue()

    @app.post("/api/webrtc/offer")
    async def webrtc_offer(request: Request):
        assert RTCPeerConnection is not None and RTCSessionDescription is not None
        r_local = _relay
        body = await request.json()
        offer = RTCSessionDescription(sdp=body["sdp"], type=body["type"])
        pc = RTCPeerConnection()
        rec: Any = None
        _pcs.add(pc)

        @pc.on("track")
        def on_track(track: Any) -> None:
            nonlocal rec
            if track.kind == "audio" and r_local is not None:
                rec = _AudioRec(r_local.subscribe(track))
                asyncio.ensure_future(rec.start())

        @pc.on("connectionstatechange")
        async def on_state() -> None:
            if pc.connectionState in ("failed", "closed"):
                await pc.close()
                _pcs.discard(pc)

        pc.createDataChannel("results")

        @pc.on("datachannel")
        def on_dc(dc: Any) -> None:
            @dc.on("message")
            async def on_msg(m: str) -> None:
                if m == "process" and rec:
                    rec.stop()
                    async for chunk in _pipeline_stream(rec.wav(), ""):
                        dc.send(json.dumps(chunk))

        await pc.setRemoteDescription(offer)
        ans = await pc.createAnswer()
        await pc.setLocalDescription(ans)
        return JSONResponse({
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type,
        })

else:
    @app.post("/api/webrtc/offer")
    async def webrtc_unavailable():
        raise HTTPException(501, "aiortc not installed")


# -----------------------------------------------------------------------------
# ENTRY POINT
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import uvicorn
    _root = os.path.dirname(os.path.abspath(__file__))
    if _root not in sys.path:
        sys.path.insert(0, _root)
    print("http://127.0.0.1:8000")
    uvicorn.run("app:app", host="0.0.0.0", port=8000,
                reload=False, access_log=False, log_level="info")
