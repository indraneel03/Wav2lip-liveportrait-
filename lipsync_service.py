"""
lipsync_service.py — Fused Wav2Lip + LivePortrait Pipeline
==========================================================

Pipeline (single GPU — RTX 3080):

    GPU:   [Render B0 ~90ms][Render B1 ~90ms][Render B2] ...
    CPU:              [Mux B0 ~300ms]  [Mux B1 ~300ms]  ...
    Browser:                    [chunk_000]─[chunk_001]─ ...

Design rules:
  1. GPU renders ONE batch at a time (no memory contention)
  2. CPU encodes previous batch simultaneously (FFmpeg)
  3. Queue(maxsize=2) between GPU and CPU (back-pressure)
  4. batch_size=6, FPS=20, chunk ≈ 300ms
  5. Only lips change — avatar body/hands stay from source video

Quality Enhancements:
  - Bilateral filter for edge-preserving lip blending
  - CLAHE contrast enhancement
  - Unsharp mask sharpening
  - Temporal smoothing (30% blend) to reduce flicker
  - FFmpeg slow preset with CRF 20 for high-quality encoding
  - H.264 main profile with advanced x264 params

Fusion formula per frame:
  1. Wav2Lip: face_crop → mask lower half → model(mel, masked) → lip prediction
  2. Paste lip prediction back onto full avatar frame
  3. Warp frame through LivePortrait crop space (M_o2c)
  4. LivePortrait: extract driving kp → relative motion → warp_decode → paste_back
"""

from __future__ import annotations

import asyncio
import io
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import uuid
import warnings
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import cpu_count
from queue import Queue
from typing import Any, AsyncIterator, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import soundfile as sf
import torch
import torchaudio
import torchaudio.functional as F_torchaudio
from scipy import signal

from config import (
    AVATAR_VIDEO_PATH,
    LIVEPORTRAIT_DIR,
    OUTPUTS_DIR,
    TEMP_AUDIO_DIR,
    WAV2LIP_CHECKPOINT,
    WAV2LIP_DIR,
)

# ── Add model source dirs to path ────────────────────────────────────────────
for _d in (WAV2LIP_DIR, LIVEPORTRAIT_DIR):
    if _d not in sys.path:
        sys.path.append(_d)

from models import Wav2Lip as _W2LModel                   # type: ignore[import]
import face_detection                                      # type: ignore[import]
from src.config.crop_config import CropConfig              # type: ignore[import]
from src.config.inference_config import InferenceConfig    # type: ignore[import]
from src.live_portrait_wrapper import LivePortraitWrapper  # type: ignore[import]
from src.utils.camera import get_rotation_matrix           # type: ignore[import]
from src.utils.crop import paste_back as lp_paste_back, prepare_paste_back  # type: ignore[import]
from src.utils.cropper import Cropper                      # type: ignore[import]
from src.utils.io import resize_to_limit                   # type: ignore[import]

log = logging.getLogger(__name__)


def paste_back(img_crop, M_c2o, img_ori, mask_ori):
    """
    Paste the animated face back onto the original frame.
    Modified to preserve body and hands by using a tighter face mask.
    """
    dsize = (img_ori.shape[1], img_ori.shape[0])
    result = _transform_img(img_crop, M_c2o, dsize=dsize)
    
    # Create a body-preserving mask that keeps hands visible
    mask_preserved = _create_body_preserving_mask(mask_ori, img_ori.shape)
    
    # Blend animated face with original body/hands
    result = np.clip(mask_preserved * result + (1 - mask_preserved) * img_ori, 0, 255).astype(np.uint8)
    
    return result


def _transform_img(img, M, dsize, borderMode=None):
    """Helper to transform image using affine matrix."""
    if borderMode is None:
        borderMode = cv2.BORDER_CONSTANT
    return cv2.warpAffine(img, M, dsize, borderMode=borderMode)


def _create_body_preserving_mask(mask_ori, img_shape):
    """
    Create a mask that preserves body and hands by reducing face coverage.
    This ensures hand actions from the original video remain visible.
    """
    h, w = img_shape[:2]
    
    # Start with original mask
    if mask_ori is None:
        # Create default face mask if none provided
        mask = np.zeros((h, w), dtype=np.float32)
        # Approximate face region (center of image)
        center_y, center_x = h // 2, w // 2
        face_h, face_w = int(h * 0.4), int(w * 0.3)
        cv2.ellipse(
            mask, 
            (center_x, center_y - int(h * 0.1)), 
            (face_w // 2, face_h // 2), 
            0, 0, 360, 
            1.0, -1
        )
        return cv2.GaussianBlur(mask, (21, 21), 0)[..., None]
    
    # Reduce mask coverage to preserve more of the body
    # Original mask covers face + some neck, we want to minimize this
    mask_reduced = mask_ori.copy()
    
    # Apply morphological operations to shrink the mask slightly
    # This preserves more of the original body/hand regions
    kernel = np.ones((5, 5), np.uint8)
    mask_uint8 = (mask_ori * 255).astype(np.uint8)
    eroded = cv2.erode(mask_uint8, kernel, iterations=1)
    dilated = cv2.dilate(eroded, kernel, iterations=1)
    mask_reduced = (dilated.astype(np.float32) / 255.0)
    
    # Further reduce opacity to blend better with original frame
    mask_reduced = mask_reduced * 0.8  # 80% coverage
    
    return mask_reduced


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def pcm_bytes_to_wav_tensor(
    pcm: bytes | np.ndarray,
    sr_in: Optional[int] = None,
    sr_out: Optional[int] = None,
) -> torch.Tensor:
    """Convert mono PCM to a float32 torch waveform and resample if needed."""
    if sr_in is None:
        sr_in = PCM_SR
    if sr_out is None:
        sr_out = W2L_SR
    if isinstance(pcm, bytes):
        arr = np.frombuffer(pcm, np.int16)
    else:
        arr = pcm
    if arr.dtype == np.int16:
        wav = torch.from_numpy(arr.astype(np.float32) / 32768.0).unsqueeze(0)
    else:
        wav = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)
    if sr_in != sr_out:
        wav = F_torchaudio.resample(wav, orig_freq=sr_in, new_freq=sr_out)
    return wav

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────

FPS                = 20.0
FIRST_BATCH_FRAMES = 6     # ~300ms startup chunk for lower first-frame latency
BATCH_FRAMES       = 6     # ~300ms steady-state chunk
RENDER_QUEUE_MAX   = 3
USE_LIVEPORTRAIT   = os.getenv("USE_LIVEPORTRAIT", "0").strip().lower() not in ("0", "false", "no")

# Quality enhancement settings
ENHANCE_QUALITY    = os.getenv("ENHANCE_VIDEO_QUALITY", "1").strip().lower() in ("1", "true", "yes")
USE_SUPER_RES      = os.getenv("USE_SUPER_RESOLUTION", "0").strip().lower() in ("1", "true", "yes")  # Experimental

# Wav2Lip mel params
W2L_SR       = 16_000
W2L_HOP      = 200
W2L_WIN      = 800
W2L_NFFT     = 800
W2L_NMELS    = 80
W2L_FMIN     = 55
W2L_FMAX     = 7_600
W2L_REF_DB   = 20.0
W2L_MIN_DB   = -100.0
W2L_PREEMPH  = 0.97
W2L_MAXABS   = 4.0
W2L_FACE_SZ  = 96   # Must remain 96 - Wav2Lip model trained on this size
W2L_MEL_STEP = 16
MEL_PER_FRAME = (W2L_SR / W2L_HOP) / FPS  # 3.2

# LivePortrait
LP_SIZE      = 256

# PCM format (24kHz int16)
PCM_SR       = 24_000
PCM_BPS      = 2

# Idle clip
IDLE_CLIP    = os.path.join(OUTPUTS_DIR, "_idle_loop.mp4")
IDLE_DUR_S   = 2.0
MIN_PCM_BYTES = PCM_SR * PCM_BPS // 2

# Windows FFmpeg subprocess flags
_WIN_FLAGS = (
    subprocess.CREATE_NO_WINDOW   # type: ignore[attr-defined]
    if hasattr(subprocess, "CREATE_NO_WINDOW") else 0
)

# Thread pool for paste_back operations
_PASTE_POOL = ThreadPoolExecutor(max_workers=min(8, max(2, cpu_count() - 1)))

# CUDA optimizations
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision("high")
    except AttributeError:
        pass


# ─────────────────────────────────────────────────────────────────────────────
# STREAMING PCM BUFFER
# ─────────────────────────────────────────────────────────────────────────────

class StreamingPCMBuffer:
    """Thread-safe accumulator for 24kHz int16 PCM from OpenAI TTS."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._buf  = bytearray()
        self._done = False

    def write(self, data: bytes) -> None:
        with self._cond:
            self._buf.extend(data)
            self._cond.notify_all()

    def mark_done(self) -> None:
        with self._cond:
            self._done = True
            self._cond.notify_all()

    def read_all(self) -> bytes:
        with self._cond:
            return bytes(self._buf)

    def is_done(self) -> bool:
        with self._cond:
            return self._done

    def wait(self, timeout: float = 0.02) -> None:
        with self._cond:
            self._cond.wait(timeout=timeout)

    def wait_for_bytes(self, min_bytes: int, timeout: Optional[float] = None) -> bool:
        """Block until enough bytes are available or the buffer is done."""
        with self._cond:
            while len(self._buf) < min_bytes and not self._done:
                if not self._cond.wait(timeout=timeout):
                    return False
            return len(self._buf) >= min_bytes or self._done

    @property
    def nbytes(self) -> int:
        with self._cond:
            return len(self._buf)


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL MODEL STATE
# ─────────────────────────────────────────────────────────────────────────────

# Wav2Lip
_w2l:        Optional[_W2LModel]              = None
_avatar:     Optional[np.ndarray]             = None  # First frame (for compatibility)
_avatar_frames: List[np.ndarray] = []  # All frames for hand actions
_fcoords:    Optional[Tuple[int,int,int,int]] = None

# LivePortrait
_lp_wrap:    Optional[LivePortraitWrapper]    = None
_lp_crop:    Optional[Cropper]                = None
_lp_cfg:     Optional[InferenceConfig]        = None
_lp_ccfg:    Optional[CropConfig]             = None
_lp_fs:      Optional[torch.Tensor]           = None
_lp_xs:      Optional[torch.Tensor]           = None
_lp_xsi:     Optional[Dict[str, Any]]         = None
_lp_Rs:      Optional[torch.Tensor]           = None
_lp_src:     Optional[np.ndarray]             = None
_lp_ci:      Optional[Dict[str, Any]]         = None
_lp_mask:    Optional[np.ndarray]             = None
_lp_xcs:     Optional[torch.Tensor]           = None

# Mel spectrogram transform
_mel_tf:     Optional[torchaudio.transforms.MelSpectrogram] = None

# Cached device info
_dev:        Optional[torch.device] = None
_fp16:       bool                   = False

# Cached face crop (identical every batch)
_face_cached: Optional[np.ndarray] = None
_face_blend_mask: Optional[np.ndarray] = None
_face_y1 = _face_y2 = _face_x1 = _face_x2 = 0
_face_fh = _face_fw = 0

# Temporal smoothing buffer for reducing flicker
_temporal_smooth_buffer: List[np.ndarray] = []
_TEMPORAL_SMOOTH_ALPHA = 0.3  # Blend factor: higher = more smoothing

# Per-request reference pose
_ref_Rd0:    Optional[torch.Tensor]   = None
_ref_xd0:    Optional[Dict[str, Any]] = None
_ref_lock  = threading.Lock()
_load_lock = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────────
# QUALITY ENHANCEMENT
# ─────────────────────────────────────────────────────────────────────────────

def _enhance_frame_quality(frame: np.ndarray) -> np.ndarray:
    """
    Apply quality enhancement to a rendered frame.
    Includes: sharpening, contrast enhancement, and noise reduction.
    """
    if not ENHANCE_QUALITY:
        return frame
    
    # Convert to LAB color space for better processing
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to L channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    
    # Merge channels back
    lab_enhanced = cv2.merge([l_enhanced, a, b])
    frame_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    
    # Apply mild sharpening using unsharp mask
    gaussian = cv2.GaussianBlur(frame_enhanced, (0, 0), 1.0)
    sharpened = cv2.addWeighted(frame_enhanced, 1.5, gaussian, -0.5, 0)
    
    # Apply light bilateral filter for edge-preserving smoothing (reduces noise)
    enhanced = cv2.bilateralFilter(sharpened, 5, 25, 25)
    
    return enhanced


# ─────────────────────────────────────────────────────────────────────────────
# PRELOAD
# ─────────────────────────────────────────────────────────────────────────────

def preload_models() -> None:
    """Load Wav2Lip + LivePortrait models, cache tensors, build idle clip."""
    with _load_lock:
        if _is_ready():
            return
        log.info("[LipSync] Loading models ...")
        _init_mel()
        _load_wav2lip()
        _load_liveportrait()
        _warmup()
        _build_idle_clip()
        log.info("[LipSync] Ready. BATCH=%d frames (%.0fms/chunk) liveportrait=%s",
                 BATCH_FRAMES, BATCH_FRAMES / FPS * 1000, USE_LIVEPORTRAIT)


def _is_ready() -> bool:
    return all(x is not None for x in (_w2l, _avatar, _lp_wrap, _lp_fs, _lp_xsi))


def get_preload_status() -> Dict[str, Any]:
    return {
        "wav2lip_loaded":      _w2l     is not None,
        "liveportrait_loaded": _lp_wrap is not None,
        "avatar_cached":       _lp_fs   is not None,
        "idle_clip_ready":     os.path.exists(IDLE_CLIP),
        "ready":               _is_ready(),
    }


def get_idle_clip_path() -> Optional[str]:
    return IDLE_CLIP if os.path.exists(IDLE_CLIP) else None


# ── Mel Spectrogram ──────────────────────────────────────────────────────────

def _init_mel() -> None:
    global _mel_tf
    _mel_tf = torchaudio.transforms.MelSpectrogram(
        sample_rate=W2L_SR, n_fft=W2L_NFFT,
        win_length=W2L_WIN, hop_length=W2L_HOP,
        f_min=W2L_FMIN, f_max=W2L_FMAX,
        n_mels=W2L_NMELS, power=1.0,
        center=True, norm="slaney", mel_scale="slaney",
    )
    log.info("[W2L] MelSpectrogram ready.")


# ── Wav2Lip ──────────────────────────────────────────────────────────────────

def _load_wav2lip() -> None:
    global _w2l, _avatar, _fcoords
    global _dev, _fp16
    global _face_cached, _face_blend_mask, _face_y1, _face_y2, _face_x1, _face_x2, _face_fh, _face_fw

    dev_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev_str)
    m = _W2LModel()
    ck = _load_ckpt(WAV2LIP_CHECKPOINT, dev_str)
    st = {k.replace("module.", ""): v
          for k, v in (ck if isinstance(ck, dict) else ck.state_dict()).items()
          if isinstance(k, str)}
    m.load_state_dict(st)
    # Keep Wav2Lip in FP32 — it was never trained in FP16 and
    # half-precision ruins batch-norm stats / small conv weights,
    # producing blurry/incorrect mouth shapes.
    _w2l = m.to(device).eval()
    for p in _w2l.parameters():
        p.requires_grad_(False)

    # Cache device/fp16 flags
    _dev  = next(_w2l.parameters()).device
    _fp16 = next(_w2l.parameters()).dtype == torch.float16

    # Read ALL frames from avatar video to preserve hand actions
    cap = cv2.VideoCapture(AVATAR_VIDEO_PATH)
    _avatar_frames: List[np.ndarray] = []
    while True:
        ok, fr = cap.read()
        if not ok or fr is None:
            break
        _avatar_frames.append(fr)
    cap.release()
    
    if len(_avatar_frames) == 0:
        raise RuntimeError(f"Cannot read avatar: {AVATAR_VIDEO_PATH}")
    
    # Use first frame for face detection and caching
    first_frame = _avatar_frames[0]
    
    # Detect face region from first frame
    fd = face_detection.FaceAlignment(
        face_detection.LandmarksType._2D, flip_input=False, device=dev_str)
    dets = fd.get_detections_for_batch(np.array([first_frame]))
    r = dets[0] if dets is not None else None
    if r is not None:
        y1 = max(0, int(r[1]))
        y2 = min(first_frame.shape[0], int(r[3]) + 10)
        x1 = max(0, int(r[0]))
        x2 = min(first_frame.shape[1], int(r[2]))
    else:
        h, w = first_frame.shape[:2]
        y1, y2, x1, x2 = int(h * .2), int(h * .8), int(w * .2), int(w * .8)
        log.warning("[W2L] No face detected — centre-crop fallback")

    _fcoords = (y1, y2, x1, x2)
    _face_y1, _face_y2 = y1, y2
    _face_x1, _face_x2 = x1, x2
    _face_fh = y2 - y1
    _face_fw = x2 - x1

    # Cache resized face crop (same for every batch)
    _face_cached = cv2.resize(first_frame[y1:y2, x1:x2], (W2L_FACE_SZ, W2L_FACE_SZ))
    
    # Store all frames for hand action preservation
    _avatar = first_frame  # Keep first frame for backward compatibility
    log.info("[W2L] Loaded %d frames from avatar video (hand actions preserved)", len(_avatar_frames))
    face_mask = np.zeros((_face_fh, _face_fw), dtype=np.uint8)
    center = (_face_fw // 2, int(_face_fh * 0.69))
    axes = (max(1, int(_face_fw * 0.38)), max(1, int(_face_fh * 0.27)))
    cv2.ellipse(face_mask, center, axes, 0.0, 0.0, 360.0, (220,), -1)
    cv2.ellipse(
        face_mask,
        (_face_fw // 2, int(_face_fh * 0.76)),
        (max(1, int(_face_fw * 0.24)), max(1, int(_face_fh * 0.12))),
        0.0, 0.0, 360.0, (255,), -1,
    )
    cv2.rectangle(
        face_mask,
        (max(0, int(_face_fw * 0.18)), int(_face_fh * 0.56)),
        (min(_face_fw - 1, int(_face_fw * 0.82)), _face_fh - 1),
        (200,),
        -1,
    )
    blur_k = max(11, ((min(_face_fh, _face_fw) // 10) * 2) + 1)
    face_mask = cv2.GaussianBlur(face_mask, (blur_k, blur_k), 0)
    _face_blend_mask = (face_mask.astype(np.float32) / 255.0)[..., None]
    log.info("[W2L] Loaded. fp16=%s face=(%d,%d,%d,%d)", _fp16, y1, y2, x1, x2)


def _load_ckpt(path: str, dev: str) -> Any:
    loc = torch.device(dev)
    try:
        return torch.jit.load(path, map_location=loc)
    except Exception:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return torch.load(path, map_location=loc, weights_only=False)


# ── LivePortrait ─────────────────────────────────────────────────────────────

def _load_liveportrait() -> None:
    global _lp_wrap, _lp_crop, _lp_cfg, _lp_ccfg
    global _lp_fs, _lp_xs, _lp_xsi, _lp_Rs, _lp_src, _lp_ci, _lp_mask
    global _lp_xcs

    _lp_cfg = InferenceConfig()
    _lp_cfg.flag_force_cpu = False
    _lp_cfg.flag_pasteback = True
    _lp_cfg.flag_do_crop = True
    _lp_cfg.flag_stitching = True
    _lp_cfg.flag_relative_motion = True
    _lp_cfg.flag_use_half_precision = True
    _lp_cfg.device_id = 0
    _lp_ccfg = CropConfig()
    _lp_wrap = LivePortraitWrapper(inference_cfg=_lp_cfg)
    _lp_crop = Cropper(crop_cfg=_lp_ccfg)

    assert _avatar is not None
    src = cv2.cvtColor(_avatar, cv2.COLOR_BGR2RGB)
    src = resize_to_limit(src, _lp_cfg.source_max_dim, _lp_cfg.source_division)
    _lp_src = src

    ci = _lp_crop.crop_source_image(src, _lp_ccfg)
    if ci is None:
        raise RuntimeError("LivePortrait: no face in avatar image")

    # Normalize M_c2o → (2,3)
    if "M_c2o" in ci:
        M: np.ndarray = ci["M_c2o"]
        if M.shape != (2, 3):
            log.warning("[LP] Fixing M_c2o shape %s -> (2,3)", M.shape)
            if M.shape == (3, 3):
                M = M[:2, :]
            elif M.shape == (6,):
                M = M.reshape(2, 3)
            else:
                raise ValueError(f"Cannot fix M_c2o shape: {M.shape}")
        ci["M_c2o"] = np.asarray(M, dtype=np.float32)
    else:
        log.warning("[LP] M_c2o missing")

    # M_o2c = inverse of M_c2o (maps original frame → crop space)
    if "M_c2o" in ci:
        ci["M_o2c"] = np.asarray(
            cv2.invertAffineTransform(ci["M_c2o"]), dtype=np.float32)
    else:
        raise RuntimeError("Cannot compute M_o2c: M_c2o missing")

    _lp_ci = ci

    Is      = _lp_wrap.prepare_source(ci["img_crop_256x256"])
    _lp_xsi = _lp_wrap.get_kp_info(Is)
    _lp_Rs  = get_rotation_matrix(_lp_xsi["pitch"], _lp_xsi["yaw"], _lp_xsi["roll"])
    _lp_fs  = _lp_wrap.extract_feature_3d(Is)
    _lp_xs  = _lp_wrap.transform_keypoint(_lp_xsi)
    # Create initial mask from LivePortrait
    _lp_mask_base = prepare_paste_back(
        _lp_cfg.mask_crop, ci["M_c2o"],
        dsize=(src.shape[1], src.shape[0]))
    
    # Enhance mask to preserve body and hands
    _lp_mask = _create_body_preserving_mask(_lp_mask_base, src.shape)

    # Cache source keypoints tensor
    _lp_xcs = torch.as_tensor(_lp_xsi["kp"])

    log.info("[LP] Loaded. Source features cached.")


# ── Warmup ───────────────────────────────────────────────────────────────────

def _warmup() -> None:
    if _w2l is None or _avatar is None:
        return
    try:
        t0 = time.perf_counter()
        mel = _pcm_to_mel(np.zeros(W2L_SR, np.float32))
        wins = [mel[:, :W2L_MEL_STEP]] * min(4, BATCH_FRAMES)
        with torch.inference_mode():
            _render_batch(wins)
        log.info("[LipSync] GPU warmup done (%.1f ms).",
                 (time.perf_counter() - t0) * 1000.0)
    except Exception as e:
        log.warning("[LipSync] Warmup non-fatal: %s", e)


def _build_idle_clip() -> None:
    if _avatar is None:
        return
    try:
        t0 = time.perf_counter()
        os.makedirs(OUTPUTS_DIR, exist_ok=True)
        n = int(IDLE_DUR_S * FPS)
        raw = IDLE_CLIP.replace(".mp4", "_raw.mp4")
        _cv2_write([_avatar] * n, raw)
        sil = np.zeros(int(IDLE_DUR_S * PCM_SR), np.float32)
        _ffmpeg_mux_file(raw, sil, IDLE_CLIP)
        try:
            os.remove(raw)
        except OSError:
            pass
        log.info("[LipSync] Idle clip ready (%.1f ms).",
                 (time.perf_counter() - t0) * 1000.0)
    except Exception as e:
        log.warning("[LipSync] Idle clip non-fatal: %s", e)


# ─────────────────────────────────────────────────────────────────────────────
# AUDIO HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _pcm_to_mel(wav16k: np.ndarray) -> np.ndarray:
    """Convert 16kHz float32 waveform → Wav2Lip mel spectrogram."""
    assert _mel_tf is not None
    w = np.asarray(signal.lfilter([1, -W2L_PREEMPH], [1], wav16k), dtype=np.float32)
    mel = _mel_tf(torch.from_numpy(w).float()).cpu().numpy()
    eps = np.exp(W2L_MIN_DB / 20.0 * np.log(10.0))
    S = 20.0 * np.log10(np.maximum(eps, mel)) - W2L_REF_DB
    return np.clip(
        (2.0 * W2L_MAXABS) * ((S - W2L_MIN_DB) / (-W2L_MIN_DB)) - W2L_MAXABS,
        -W2L_MAXABS, W2L_MAXABS,
    )


def _pcm24_to_wav16k(pcm: bytes) -> np.ndarray:
    """24kHz int16 PCM → 16kHz float32 for Wav2Lip."""
    return pcm_bytes_to_wav_tensor(pcm, sr_in=PCM_SR, sr_out=W2L_SR).squeeze(0).numpy()


def _pcm24_to_f32(pcm: bytes) -> np.ndarray:
    """24kHz int16 PCM → float32 for FFmpeg."""
    return np.frombuffer(pcm, np.int16).astype(np.float32) / 32767.0


def _min_pcm_bytes_for_frames(n_frames: int) -> int:
    """Minimum 24k PCM bytes needed to derive `n_frames` mel windows."""
    needed_mel_steps = int((max(0, n_frames - 1) * MEL_PER_FRAME) + W2L_MEL_STEP)
    needed_sec_16k = needed_mel_steps / (W2L_SR / W2L_HOP)
    needed_sec_24k = max(needed_sec_16k, n_frames / FPS)
    return int(np.ceil(needed_sec_24k * PCM_SR * PCM_BPS))


def _extract_mel_windows(
    mel: np.ndarray,
    start_frame: int,
    max_frames: int,
) -> List[np.ndarray]:
    """Extract up to `max_frames` mel windows starting from `start_frame`."""
    total_steps = mel.shape[1]
    wins: List[np.ndarray] = []
    frame_idx = start_frame
    while len(wins) < max_frames:
        ms = int(frame_idx * MEL_PER_FRAME)
        if ms + W2L_MEL_STEP > total_steps:
            break
        wins.append(mel[:, ms:ms + W2L_MEL_STEP])
        frame_idx += 1
    return wins


def _any_to_pcm24(audio: bytes) -> bytes:
    """Convert any audio format → 24kHz int16 PCM bytes."""
    if not audio:
        return b""
    try:
        w, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=False)
        if w.ndim > 1:
            w = w.mean(axis=1)
        if sr != PCM_SR:
            w = torchaudio.functional.resample(
                torch.from_numpy(w).float(), sr, PCM_SR).numpy()
        return (np.clip(w, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
    except Exception:
        return audio if len(audio) % 2 == 0 else audio[:-1]


# ─────────────────────────────────────────────────────────────────────────────
# CORE GPU RENDER — Fused Wav2Lip + LivePortrait
# ─────────────────────────────────────────────────────────────────────────────

def _render_batch(mel_wins: List[np.ndarray], batch_idx: int = 0) -> List[np.ndarray]:
    """
    Render one batch through fused Wav2Lip + LivePortrait.

    Fusion formula per frame:
      1. Wav2Lip generates lip prediction from mel window
      2. Lip prediction pasted onto full avatar frame (with hand actions from original video)
      3. Frame warped into LivePortrait 256×256 crop space
      4. LivePortrait extracts driving keypoints
      5. Relative motion applied: source pose + driving delta
      6. warp_decode → paste_back onto original frame

    GPU renders ONE batch at a time — no memory contention.
    
    Args:
        mel_wins: Mel spectrogram windows for this batch
        batch_idx: Batch index to calculate source frame for hand actions
    """
    global _ref_Rd0, _ref_xd0

    # All required state
    assert _w2l is not None and _avatar is not None
    assert _lp_wrap is not None and _lp_cfg is not None
    assert _lp_xsi is not None and _lp_fs is not None
    assert _lp_xs is not None and _lp_Rs is not None
    assert _lp_ci is not None and _lp_xcs is not None
    assert _face_cached is not None and _dev is not None
    assert "M_o2c" in _lp_ci

    cfg  = _lp_cfg
    wrap = _lp_wrap
    xs   = _lp_xs
    Rs   = _lp_Rs
    fs   = _lp_fs
    xsi  = _lp_xsi
    ci   = _lp_ci
    dev  = _dev
    fp16 = _fp16
    xcs  = _lp_xcs

    N = len(mel_wins)
    if N == 0:
        log.warning("[Render] empty mel_wins; returning no frames")
        return []
    if N > BATCH_FRAMES:
        log.warning("[Render] incoming batch size %d > BATCH_FRAMES %d", N, BATCH_FRAMES)
    t0 = _now_ms()

    # ── STAGE 1: Wav2Lip forward pass ────────────────────────────────────
    imgs   = np.tile(_face_cached, (N, 1, 1, 1))   # (N,96,96,3)
    mels   = np.stack(mel_wins)                     # (N,80,16)
    masked = imgs.copy()
    masked[:, W2L_FACE_SZ // 2:] = 0               # mask lower half
    img_in = np.concatenate((masked, imgs), axis=3) / 255.0
    img_t = torch.from_numpy(img_in.transpose(0, 3, 1, 2)).float().to(dev, non_blocking=True)
    mel_t = torch.from_numpy(mels).float().unsqueeze(1).to(dev, non_blocking=True)
    log.debug("[Render] img_t=%s mel_t=%s device=%s", tuple(img_t.shape), tuple(mel_t.shape), dev)

    with torch.inference_mode():
        pred = _w2l(mel_t, img_t)

    if torch.cuda.is_available() and dev.type == "cuda":
        torch.cuda.synchronize(device=dev)
    pred_np = (pred.float().cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)
    del img_t, mel_t, pred
    t1 = _now_ms()

    # ── Paste Wav2Lip output onto full avatar frames ─────────────────────
    y1, y2 = _face_y1, _face_y2
    x1, x2 = _face_x1, _face_x2
    fh, fw = _face_fh, _face_fw
    blend_mask = _face_blend_mask

    w2l_bgr: List[np.ndarray] = []
    for i, p in enumerate(pred_np):
        # Use corresponding frame from original video to preserve hand actions
        # Calculate which frame from source video this corresponds to
        src_frame_idx = (batch_idx * BATCH_FRAMES + i) % len(_avatar_frames) if len(_avatar_frames) > 1 else 0
        
        # Get the frame with hand actions from original video
        frame = _avatar_frames[src_frame_idx].copy() if len(_avatar_frames) > 1 else _avatar.copy()
        
        pred_face = cv2.resize(p, (fw, fh))
        
        # Quality improvement: Use edge-preserving guided filter instead of Gaussian blur
        # This maintains sharp lip edges while blending smoothly
        if blend_mask is not None:
            base_face = frame[y1:y2, x1:x2].astype(np.float32)
            # First apply light bilateral filter for edge preservation
            pred_face_filtered = cv2.bilateralFilter(pred_face.astype(np.uint8), 5, 30, 30)
            pred_face_filtered = pred_face_filtered.astype(np.float32)
            # Then blend with mask
            blended = pred_face_filtered * blend_mask + base_face * (1.0 - blend_mask)
            frame[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
        else:
            # Even without mask, use bilateral filter for better quality
            pred_face = cv2.bilateralFilter(pred_face.astype(np.uint8), 5, 30, 30)
            frame[y1:y2, x1:x2] = pred_face
        w2l_bgr.append(frame)
    t2 = _now_ms()

    if not USE_LIVEPORTRAIT:
        log.info(
            "[RenderTiming] mode=w2l_only frames=%d w2l=%.1fms paste=%.1fms total=%.1fms",
            N, t1 - t0, t2 - t1, t2 - t0,
        )
        return w2l_bgr

    # ── STAGE 2: Crop driving faces via LivePortrait pipeline ─────────────
    # Use the proper crop_driving_video() that detects + aligns the face in
    # each driving frame.  The old warpAffine shortcut assumed the face was
    # in the exact same position as the source, but the Wav2Lip-altered lip
    # region may not align perfectly, causing subtle lip geometry errors.
    # Use the proper crop_driving_video() that detects + aligns the face in
    # each driving frame. The direct affine shortcut was faster, but it caused
    # visible geometry/artifact issues on real outputs.
    driving_rgb_lst: List[np.ndarray] = [f[..., ::-1].copy() for f in w2l_bgr]
    assert _lp_crop is not None
    ret_d = _lp_crop.crop_driving_video(driving_rgb_lst)
    driving_rgb_crop_lst = ret_d["frame_crop_lst"]
    rgb_lst: List[np.ndarray] = [
        cv2.resize(f, (LP_SIZE, LP_SIZE)) for f in driving_rgb_crop_lst
    ]
    t3 = _now_ms()

    # ── STAGE 3: LivePortrait keypoints + motion ─────────────────────────
    _I_raw    = wrap.prepare_videos(rgb_lst)
    I_d_batch = _I_raw.squeeze(1)

    xd_all = wrap.get_kp_info(I_d_batch)
    Rd_all = get_rotation_matrix(xd_all["pitch"], xd_all["yaw"], xd_all["roll"])

    # Set reference pose (first batch of each request)
    with _ref_lock:
        if _ref_Rd0 is None:
            _ref_Rd0 = Rd_all[0:1].clone()
            _ref_xd0 = {
                k: v[0:1].clone() if isinstance(v, torch.Tensor) else v
                for k, v in xd_all.items()
            }
        assert _ref_Rd0 is not None
        assert _ref_xd0 is not None
        Rd0 = _ref_Rd0
        xd0 = _ref_xd0

    # Vectorized relative motion
    if cfg.flag_relative_motion:
        R_new = (Rd_all @ Rd0.permute(0, 2, 1)) @ Rs
        s_new = xsi["scale"] * (xd_all["scale"] / xd0["scale"])
        t_new = (xsi["t"] + (xd_all["t"] - xd0["t"])).clone()
    else:
        R_new = Rd_all
        s_new = xsi["scale"]
        t_new = xd_all["t"].clone()

    t_new[..., 2] = 0.0

    # Batched keypoint transform: (N,n_kp,3)
    x_new = s_new.unsqueeze(-1) * (xcs @ R_new + xd_all["exp"]) + t_new.unsqueeze(-2)

    if cfg.flag_stitching:
        stitched = [wrap.stitching(xs, x_new[i:i+1]) for i in range(N)]
        x_new = torch.cat(stitched, dim=0)

    x_new = xs + (x_new - xs) * cfg.driving_multiplier
    t4 = _now_ms()

    # ── STAGE 4: Warp decode ─────────────────────────────────────────────
    fs_exp = fs.expand(N, *fs.shape[1:])
    xs_exp = xs.expand(N, *xs.shape[1:])

    with torch.inference_mode():
        ret = wrap.warp_decode(fs_exp, xs_exp, x_new)

    if isinstance(ret, dict):
        out_tensor = ret.get("out")
        if not isinstance(out_tensor, torch.Tensor):
            raise RuntimeError("LivePortrait warp_decode returned no tensor in 'out'")
    else:
        out_tensor = ret
        if not isinstance(out_tensor, torch.Tensor):
            raise RuntimeError("LivePortrait warp_decode returned no output tensor")
    if torch.cuda.is_available() and dev.type == "cuda":
        torch.cuda.synchronize(device=dev)
    I_p_all: List[np.ndarray] = list(wrap.parse_output(out_tensor))  # type: ignore[arg-type]
    t5 = _now_ms()

    del _I_raw, I_d_batch, xd_all, Rd_all, x_new, fs_exp, xs_exp, ret, out_tensor

    # ── STAGE 5: Paste back onto source (with hand actions from original video) ──────────────────────────────────
    # The key insight: I_p_all is already the animated face (256x256 crop space)
    # We need to paste it onto the corresponding frame from _avatar_frames
    # But we must use the CORRECT transformation for each frame
    
    mask_local = _lp_mask
    
    # Calculate source frame indices for this batch
    start_frame_idx = batch_idx * BATCH_FRAMES
    
    if cfg.flag_pasteback and mask_local is not None and len(_avatar_frames) > 0:
        pasted = []
        for i, ip in enumerate(I_p_all):
            # Get the corresponding frame from original video (with hand actions)
            src_frame_idx = (start_frame_idx + i) % len(_avatar_frames)
            src_frame = _avatar_frames[src_frame_idx]
            
            # Paste the animated face back onto the full body frame (with hands)
            # Use the affine matrix from the FIRST frame (ci["M_c2o"])
            # This works because all frames are from the same video with same face position
            pasted_frame = paste_back(ip, ci["M_c2o"], src_frame, mask_local)  # type: ignore[arg-type]
            pasted.append(pasted_frame)
            
            log.log(
                logging.DEBUG if len(_avatar_frames) > 1 else logging.INFO,
                "[Paste] frame %d: src_frame_idx=%d (hand_action=%s)", 
                i, src_frame_idx, "YES" if len(_avatar_frames) > 1 else "NO"
            )
        
        # Apply temporal smoothing to reduce flicker
        global _temporal_smooth_buffer
        smoothed = []
        for frame in pasted:
            # Apply quality enhancement first
            if ENHANCE_QUALITY:
                frame = _enhance_frame_quality(frame)
            
            if len(_temporal_smooth_buffer) > 0:
                prev = _temporal_smooth_buffer[-1]
                # Blend current with previous frame
                smoothed_frame = cv2.addWeighted(frame, 1 - _TEMPORAL_SMOOTH_ALPHA, 
                                                  prev, _TEMPORAL_SMOOTH_ALPHA, 0)
                smoothed.append(smoothed_frame)
                _temporal_smooth_buffer.append(smoothed_frame)
            else:
                smoothed.append(frame)
                _temporal_smooth_buffer.append(frame)
        
        # Keep buffer size manageable
        if len(_temporal_smooth_buffer) > 30:
            _temporal_smooth_buffer = _temporal_smooth_buffer[-15:]
        
        t6 = _now_ms()
        log.info(
            "[RenderTiming] frames=%d w2l=%.1fms paste=%.1fms lp_crop=%.1fms lp_motion=%.1fms "
            "lp_decode=%.1fms paste_back=%.1fms total=%.1fms (hand_actions=%d frames)",
            N, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t6 - t0, len(_avatar_frames)
        )
        return smoothed

    t6 = _now_ms()
    
    # Apply quality enhancement even without pasteback
    if ENHANCE_QUALITY:
        I_p_all = [_enhance_frame_quality(frame) for frame in I_p_all]
    
    log.info(
        "[RenderTiming] frames=%d w2l=%.1fms paste=%.1fms lp_crop=%.1fms lp_motion=%.1fms "
        "lp_decode=%.1fms paste_back=0.0ms total=%.1fms",
        N, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t0,
    )
    return list(I_p_all)


# ─────────────────────────────────────────────────────────────────────────────
# FFmpeg HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _cv2_write(frames: List[np.ndarray], path: str) -> None:
    """Write frames to MP4 using OpenCV."""
    h, w = frames[0].shape[:2]
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # type: ignore[attr-defined]
    except AttributeError:
        fourcc = 0x7634706D
    wr = cv2.VideoWriter(path, fourcc, FPS, (w, h))
    for f in frames:
        wr.write(f)
    wr.release()


def render_q_put_with_backpressure(
    render_q: "Queue[Any]",
    item: Any,
    timeout: float = 0.5,
) -> bool:
    """Try to enqueue a rendered batch without blocking forever."""
    try:
        render_q.put(item, timeout=timeout)
        return True
    except queue.Full:
        try:
            qsize = render_q.qsize()
        except Exception:
            qsize = -1
        log.warning("[Backpressure] render_q full after %.0fms (qsize=%d)", timeout * 1000.0, qsize)
        return False
    except Exception:
        log.exception("[Backpressure] unexpected error when enqueuing render batch")
        return False


def _ffmpeg_mux_chunk(
    frames_rgb: List[np.ndarray],
    audio_f32:  np.ndarray,
    out_path:   str,
) -> bool:
    """Mux one batch of frames + its matching audio slice → fragmented MP4 chunk."""
    t0 = _now_ms()
    h_px, w_px = frames_rgb[0].shape[:2]
    aud_tmp = out_path + ".aud"
    try:
        with open(aud_tmp, "wb") as af:
            af.write(audio_f32.tobytes())
        # Quality improvements for chunked streaming:
        # - slow preset: better compression efficiency and quality than medium
        # - CRF 20: higher quality than 23 (range 18-28, lower=better)
        # - main profile: better quality than baseline
        # - deblock filter: reduces blocking artifacts
        # - refs=4: more reference frames for better quality
        # - me_method=hex: better motion estimation
        # - subq=7: better subpixel motion estimation
        # - trellis=2: better trellis quantization
        # - 8x8dct: better DCT for detail preservation
        proc = subprocess.Popen(
            [
                "ffmpeg", "-y",
                "-f", "rawvideo", "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24", "-s", f"{w_px}x{h_px}",
                "-r", str(int(FPS)), "-i", "pipe:0",
                "-f", "f32le", "-ar", "24000", "-ac", "1", "-i", aud_tmp,
                "-map", "0:v", "-map", "1:a",
                "-c:v", "libx264", "-preset", "slow",
                "-profile:v", "main",
                "-crf", "20",
                "-tune", "zerolatency",
                "-x264-params", "deblock=-2:-2:refs=4:me=hex:subq=7:trellis=2:8x8dct=1",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "160k",
                "-movflags", "frag_keyframe+empty_moov+default_base_moof",
                out_path,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_WIN_FLAGS,
        )
        try:
            assert proc.stdin is not None
            for f in frames_rgb:
                proc.stdin.write(f.tobytes())
            proc.stdin.close()
            _, stderr = proc.communicate(timeout=45)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr = proc.communicate()
            log.error("[Mux] FFmpeg timeout: %s", stderr.decode(errors="ignore")[:400])
            return False

        if proc.returncode != 0:
            log.error("[Mux] FFmpeg: %s", stderr.decode(errors="ignore")[:400])
            return False

        log.info("[MuxTiming] frames=%d audio=%.0fms total=%.1fms",
                 len(frames_rgb), len(audio_f32) / PCM_SR * 1000.0, _now_ms() - t0)
        return True
    except Exception as exc:
        log.error("[Mux] chunk: %s", exc)
        return False
    finally:
        try:
            os.remove(aud_tmp)
        except OSError:
            pass


def _ffmpeg_mux_file(video: str, audio_f32: np.ndarray, out: str) -> bool:
    """Mux a video file + raw audio → MP4."""
    aud_tmp = out + ".aud"
    try:
        with open(aud_tmp, "wb") as af:
            af.write(audio_f32.tobytes())
        # Quality improvements for idle clip and non-streaming output
        r = subprocess.run(
            [
                "ffmpeg", "-y", "-i", video,
                "-f", "f32le", "-ar", "24000", "-ac", "1", "-i", aud_tmp,
                "-map", "0:v", "-map", "1:a",
                "-c:v", "libx264", "-preset", "slow",
                "-crf", "19",  # Even higher quality for full video
                "-profile:v", "high",
                "-x264-params", "deblock=-2:-2:refs=5:me=umh:subq=8:trellis=2:8x8dct=1",
                "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "192k",
                "-movflags", "+faststart", out,
            ],
            capture_output=True, timeout=60, creationflags=_WIN_FLAGS,
        )
        return r.returncode == 0
    except Exception as exc:
        log.error("[Mux] file: %s", exc)
        return False
    finally:
        try:
            os.remove(aud_tmp)
        except OSError:
            pass


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE THREADS
# ─────────────────────────────────────────────────────────────────────────────

def _thread_render(
    pcm: "StreamingPCMBuffer",
    render_q: "Queue[Any]",
    err_q:    "Queue[Any]",
) -> None:
    """GPU render thread — starts from partial PCM, then streams sequential batches."""
    global _ref_Rd0, _ref_xd0, _temporal_smooth_buffer

    # Reset reference pose and temporal buffer at start of every request
    with _ref_lock:
        _ref_Rd0 = None
        _ref_xd0 = None
    _temporal_smooth_buffer = []  # Clear temporal smoothing buffer

    try:
        next_frame = 0
        batch_idx = 0
        first_batch = True
        first_batch_need = max(MIN_PCM_BYTES, _min_pcm_bytes_for_frames(FIRST_BATCH_FRAMES))
        steady_batch_need = _min_pcm_bytes_for_frames(BATCH_FRAMES)

        while True:
            needed_bytes = first_batch_need if first_batch else steady_batch_need
            if not pcm.wait_for_bytes(needed_bytes, timeout=0.5):
                if pcm.is_done():
                    break
                continue

            raw_pcm = pcm.read_all()
            have_bytes = len(raw_pcm)
            done = pcm.is_done()

            if have_bytes < MIN_PCM_BYTES:
                if done:
                    break
                continue

            wav16k = _pcm24_to_wav16k(raw_pcm)
            mel = _pcm_to_mel(wav16k)
            target_frames = FIRST_BATCH_FRAMES if first_batch else BATCH_FRAMES
            mel_wins = _extract_mel_windows(mel, next_frame, target_frames)

            if not mel_wins:
                if done:
                    break
                continue

            if done and batch_idx > 0 and len(mel_wins) < 2:
                log.info("[Render] skipping tiny tail batch of %d frame(s)", len(mel_wins))
                break

            if len(mel_wins) < target_frames and not done:
                continue

            frames = _render_batch(mel_wins, batch_idx)
            audio_f32 = _pcm24_to_f32(raw_pcm)
            t_start = next_frame / FPS
            t_end = (next_frame + len(frames)) / FPS
            s0 = int(t_start * PCM_SR)
            s1 = min(int(t_end * PCM_SR), len(audio_f32))
            audio_chunk = audio_f32[s0:s1].copy() if s1 > s0 else np.zeros(
                int(len(frames) / FPS * PCM_SR), np.float32)

            log.info("[Render] batch %d (%d frames) done", batch_idx + 1, len(frames))
            try:
                qsize = render_q.qsize()
            except Exception:
                qsize = -1
            log.debug("[Render] pushing batch %d frames=%d render_q_size=%d",
                      batch_idx, len(frames), qsize)
            put_t0 = _now_ms()
            ok = render_q_put_with_backpressure(
                render_q, (batch_idx, frames, audio_chunk), timeout=0.75
            )
            put_dt = _now_ms() - put_t0
            if put_dt > 20.0:
                log.info("[Backpressure] waited %.1fms for mux queue slot", put_dt)
            if not ok:
                log.warning("[Render] Dropped batch %d due to mux backpressure", batch_idx)
                continue
            next_frame += len(frames)
            batch_idx += 1
            first_batch = False

        render_q.put(None, timeout=1.0)  # sentinel
    except Exception as exc:
        log.error("[Render] error: %s", exc, exc_info=True)
        err_q.put(exc)
        try:
            render_q.put(None, timeout=1.0)
        except Exception:
            pass
    finally:
        with _ref_lock:
            _ref_Rd0 = None
            _ref_xd0 = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            log.info("[Render] GPU cache cleared.")


def _thread_mux(
    render_q:  "Queue[Any]",
    out_dir:   str,
    on_chunk:  Callable[[str], None],
    err_q:     "Queue[Any]",
) -> None:
    """CPU mux thread — FFmpeg encodes each batch as it arrives from GPU."""
    try:
        while True:
            item = render_q.get()
            if item is None:
                break
            bi, frames, audio_chunk = item
            path = os.path.join(out_dir, f"chunk_{bi:03d}.mp4")

            ok = _ffmpeg_mux_chunk(frames, audio_chunk, path)
            if ok:
                log.info("[Mux] chunk_%03d ready → browser", bi)
                on_chunk(path)
            else:
                log.error("[Mux] chunk_%03d FFmpeg failed", bi)

        err_q.put(None)
    except Exception as exc:
        log.error("[Mux] error: %s", exc, exc_info=True)
        err_q.put(exc)


# ─────────────────────────────────────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────────────────

def _run_pipeline(
    pcm:      StreamingPCMBuffer,
    out_dir:  str,
    on_chunk: Callable[[str], None],
    on_error: Callable[[Exception], None],
) -> None:
    """Start rendering once enough PCM exists for chunk 0, then stream chunks incrementally."""
    try:
        os.makedirs(out_dir, exist_ok=True)
        first_batch_need = max(MIN_PCM_BYTES, _min_pcm_bytes_for_frames(FIRST_BATCH_FRAMES))

        pcm.wait_for_bytes(first_batch_need, timeout=5.0)

        if pcm.is_done() and pcm.nbytes < MIN_PCM_BYTES:
            msg = (f"PCM too small: {pcm.nbytes} bytes "
                   f"(need >= {MIN_PCM_BYTES}).")
            log.error("[Pipeline] %s", msg)
            on_error(RuntimeError(msg))
            return

        log.info("[Pipeline] starting stream with pcm=%d bytes (first batch=%d, steady=%d)",
                 pcm.nbytes, FIRST_BATCH_FRAMES, BATCH_FRAMES)

        render_q: Queue[Any] = Queue(maxsize=RENDER_QUEUE_MAX)
        err_q: Queue[Any] = Queue()

        t_render = threading.Thread(
            target=_thread_render,
            args=(pcm, render_q, err_q),
            daemon=True, name="RenderThread")
        t_mux = threading.Thread(
            target=_thread_mux,
            args=(render_q, out_dir, on_chunk, err_q),
            daemon=True, name="MuxThread")

        t_render.start()
        t_mux.start()

        while True:
            try:
                e = err_q.get_nowait()
            except queue.Empty:
                e = None

            if isinstance(e, Exception):
                raise e

            if not t_render.is_alive() and not t_mux.is_alive():
                break
            time.sleep(0.05)

        t_render.join(timeout=1.0)
        t_mux.join(timeout=1.0)
        if t_render.is_alive() or t_mux.is_alive():
            log.warning("[Pipeline] worker threads did not exit cleanly")

        errs = []
        while not err_q.empty():
            e = err_q.get_nowait()
            if isinstance(e, Exception):
                errs.append(e)
        if errs:
            on_error(errs[0])

    except Exception as exc:
        log.error("[Pipeline] fatal: %s", exc, exc_info=True)
        on_error(exc)



# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC ASYNC API
# ─────────────────────────────────────────────────────────────────────────────

async def generate_lipsync_stream_from_buffer(
    pcm:     StreamingPCMBuffer,
    out_dir: Optional[str] = None,
) -> AsyncIterator[str]:
    """Async generator that yields chunk file paths as they're muxed."""
    if not _is_ready():
        preload_models()

    d = out_dir or os.path.join(OUTPUTS_DIR, uuid.uuid4().hex[:8])
    os.makedirs(d, exist_ok=True)

    loop   = asyncio.get_running_loop()
    path_q: asyncio.Queue[Any] = asyncio.Queue(maxsize=max(8, RENDER_QUEUE_MAX * 4))

    def _put_path_item(item: Any) -> None:
        try:
            path_q.put_nowait(item)
        except asyncio.QueueFull:
            log.warning("[Generator] path queue full; dropping item of type %s", type(item).__name__)

    def _on_chunk(path: str) -> None:
        loop.call_soon_threadsafe(_put_path_item, path)

    def _on_error(exc: Exception) -> None:
        loop.call_soon_threadsafe(_put_path_item, exc)

    def _run() -> None:
        try:
            _run_pipeline(pcm, d, _on_chunk, _on_error)
        finally:
            loop.call_soon_threadsafe(_put_path_item, None)

    t = threading.Thread(target=_run, daemon=True, name="PipelineOrchestrator")
    t.start()

    try:
        while True:
            item = await path_q.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item
    except asyncio.CancelledError:
        log.info("[Generator] cancelled; signalling PCM done")
        try:
            pcm.mark_done()
        except Exception:
            pass
        raise
    finally:
        try:
            if t.is_alive():
                t.join(timeout=1.0)
        except Exception:
            pass


async def generate_lipsync_video(audio: bytes) -> str:
    """One-shot: audio bytes → single output video path."""
    buf = StreamingPCMBuffer()
    buf.write(_any_to_pcm24(audio))
    buf.mark_done()
    first: Optional[str] = None
    async for path in generate_lipsync_stream_from_buffer(buf):
        if first is None:
            first = path
    if first is None:
        raise RuntimeError("Pipeline produced no output")
    return first


# ─────────────────────────────────────────────────────────────────────────────
# STT (faster-whisper, optional)
# ─────────────────────────────────────────────────────────────────────────────

def _transcribe_fast(wav_bytes: bytes) -> str:
    """Local STT via faster-whisper (optional dependency)."""
    try:
        from faster_whisper import WhisperModel  # type: ignore[import]
        import tempfile
        mdl = WhisperModel(
            "base.en",
            device="cuda" if torch.cuda.is_available() else "cpu",
            compute_type="float16" if torch.cuda.is_available() else "int8",
        )
        with tempfile.NamedTemporaryFile(
            suffix=".wav", delete=False, dir=TEMP_AUDIO_DIR
        ) as f:
            f.write(wav_bytes)
            tmp = f.name
        try:
            segs, _ = mdl.transcribe(
                tmp, beam_size=1, vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 200})
            return " ".join(s.text for s in segs).strip()
        finally:
            try:
                os.remove(tmp)
            except OSError:
                pass
    except ImportError:
        return ""
    except Exception as exc:
        log.warning("[STT] faster-whisper: %s", exc)
        return ""


# ─────────────────────────────────────────────────────────────────────────────
# CLEANUP
# ─────────────────────────────────────────────────────────────────────────────

def cleanup_old_outputs(keep: int = 20) -> None:
    """Remove old output directories, keeping the most recent `keep`."""
    if not os.path.isdir(OUTPUTS_DIR):
        return
    dirs = sorted(
        [d for d in os.listdir(OUTPUTS_DIR)
         if os.path.isdir(os.path.join(OUTPUTS_DIR, d))],
        key=lambda d: os.path.getctime(os.path.join(OUTPUTS_DIR, d)),
    )
    for old in dirs[:-keep]:
        shutil.rmtree(os.path.join(OUTPUTS_DIR, old), ignore_errors=True)
