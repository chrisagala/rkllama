# rknnlite.py — Vision & Audio RKNN multimodal encoders
import base64
import io
import logging
import os
import subprocess
from typing import List, Optional, Tuple

import cv2
import numpy as np
import requests
import rkllama.config

try:
    import soundfile as sf
except ImportError:
    sf = None

logger = logging.getLogger("rkllama.rknnlite")

# Gemma-4 audio preprocessing constants (mirroring Rockchip rknn-llm v1.3.1 audio_utils.h)
GEMMA4_SAMPLE_RATE = 16000
GEMMA4_HOP_LENGTH = 160       # 10 ms @ 16 kHz
GEMMA4_FRAME_LENGTH = 320     # 20 ms @ 16 kHz
GEMMA4_FFT_LENGTH = 512       # 2^ceil(log2(320)) = 512
GEMMA4_F_MIN = 0.0
GEMMA4_F_MAX = 8000.0
GEMMA4_MEL_FLOOR = 1e-3
GEMMA4_PAD_TO_MULTIPLE = 128
GEMMA4_SEMI_CAUSAL_LEFT = GEMMA4_FRAME_LENGTH // 2  # 160

_MEL_FILTER_CACHE = {}


def _get_rknn_core_mask(rknn_cls):
    processor = (rkllama.config.get("platform", "processor", "rk3588") or "rk3588").lower()
    if processor == "rk3588" and hasattr(rknn_cls, "NPU_CORE_0_1_2"):
        return rknn_cls.NPU_CORE_0_1_2
    if processor == "rk3576" and hasattr(rknn_cls, "NPU_CORE_0_1"):
        return rknn_cls.NPU_CORE_0_1
    return getattr(rknn_cls, "NPU_CORE_AUTO", 0)


def _query_rknn_io(rknn_lite) -> Tuple[List[dict], List[dict]]:
    """Query RKNNLite input/output tensor attributes (dims, fmt, type)."""
    runtime = getattr(rknn_lite, "rknn_runtime", None)
    if runtime is None:
        return [], []
    n_in, n_out = runtime.get_in_out_num()
    in_attrs, out_attrs = [], []
    for idx in range(n_in):
        a = runtime.get_tensor_attr(idx, is_output=False)
        in_attrs.append({
            "name": a.name.decode("utf-8", errors="ignore") if isinstance(a.name, bytes) else str(a.name),
            "dims": [int(d) for d in a.dims[: a.n_dims]],
            "fmt": int(a.fmt),
            "type": int(a.type),
        })
    for idx in range(n_out):
        a = runtime.get_tensor_attr(idx, is_output=True)
        out_attrs.append({
            "name": a.name.decode("utf-8", errors="ignore") if isinstance(a.name, bytes) else str(a.name),
            "dims": [int(d) for d in a.dims[: a.n_dims]],
            "fmt": int(a.fmt),
            "type": int(a.type),
        })
    return in_attrs, out_attrs


def _extract_token_and_embed_dims(out_dims: List[int]) -> Tuple[int, int]:
    """Extract (n_tokens, embed_dim) from output tensor shape like [100, 2560] or [1, 189, 2560]."""
    for i in range(len(out_dims) - 1):
        if out_dims[i] > 1:
            return int(out_dims[i]), int(out_dims[i + 1])
    if len(out_dims) >= 2:
        return int(out_dims[-2]), int(out_dims[-1])
    raise ValueError(f"Unexpected RKNN output tensor dims: {out_dims}")


def _merge_rknn_outputs(outputs: List[np.ndarray], n_tokens: int) -> np.ndarray:
    """Merge single or multi-output (deepstack) RKNN encoder embeddings into float32 [n_tokens, total_embed]."""
    if len(outputs) == 1:
        arr = np.asarray(outputs[0], dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        return arr

    # Multi-output deepstack interleaving per token (matching Rockchip image_enc.cc / audio_enc.cc)
    parts = []
    for out in outputs:
        arr = np.asarray(out, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]
        parts.append(arr[:n_tokens])
    return np.concatenate(parts, axis=-1)


# ── Vision Encoder ──

def load_image(source: str) -> Optional[np.ndarray]:
    """Load an image from local path, URL, or Base64 string and return RGB uint8 HWC array."""
    img = None

    if os.path.exists(source):
        img = cv2.imread(source)
    elif source.startswith("http://") or source.startswith("https://"):
        try:
            response = requests.get(source, timeout=10)
            response.raise_for_status()
            img_array = np.frombuffer(response.content, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.error(f"Error loading image from URL: {e}")
    else:
        try:
            raw = source.split(",", 1)[1] if "," in source else source
            img_data = base64.b64decode(raw)
            img_array = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        except Exception as e:
            logger.error(f"Error loading image from Base64: {e}")

    if img is not None:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    return img


def prepare_image(image_source: str, image_width: int, image_height: int) -> np.ndarray:
    """Expand image to square with neutral gray (128), resize to target WxH, return (1, H, W, 3) uint8 NHWC."""
    img = load_image(image_source)
    if img is None:
        raise FileNotFoundError(f"Could not decode image source: {str(image_source)[:120]}")

    h, w = img.shape[:2]
    if w != h:
        size = max(w, h)
        canvas = np.full((size, size, 3), 128, dtype=np.uint8)
        x_offset = (size - w) // 2
        y_offset = (size - h) // 2
        canvas[y_offset : y_offset + h, x_offset : x_offset + w] = img
    else:
        canvas = img

    resized = cv2.resize(canvas, (int(image_width), int(image_height)), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(resized[np.newaxis, :, :, :], dtype=np.uint8)


def run_vision_encoder(
    model_encoder_path: str,
    images_source: List[str],
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> Tuple[np.ndarray, int, int, int]:
    """Run vision .rknn encoder on one or more images.

    Auto-detects width, height, and n_image_tokens directly from the RKNN tensor attributes
    when image_width/image_height are omitted.

    Returns:
        (concatenated_embeddings_fp32, n_image_tokens, resolved_width, resolved_height)
    """
    from rknnlite.api.rknn_lite import RKNNLite

    vision_encoder = RKNNLite(verbose=False)
    try:
        ret = vision_encoder.load_rknn(model_encoder_path)
        if ret != 0:
            raise RuntimeError(f"Failed to load vision RKNN model '{model_encoder_path}' (ret={ret})")
        ret = vision_encoder.init_runtime(core_mask=_get_rknn_core_mask(RKNNLite))
        if ret != 0:
            raise RuntimeError(f"Failed to init vision RKNN runtime (ret={ret})")

        in_attrs, out_attrs = _query_rknn_io(vision_encoder)
        if in_attrs:
            dims = in_attrs[0]["dims"]
            fmt = in_attrs[0]["fmt"]
            # fmt == 0 is RKNN_TENSOR_NCHW, fmt == 1 is RKNN_TENSOR_NHWC
            if len(dims) == 4:
                if fmt == 0:
                    detected_h, detected_w = dims[2], dims[3]
                else:
                    detected_h, detected_w = dims[1], dims[2]
                if not image_width:
                    image_width = detected_w
                if not image_height:
                    image_height = detected_h

        if not image_width or not image_height:
            raise RuntimeError("Could not determine vision encoder image_width / image_height.")

        detected_tokens = None
        if out_attrs:
            detected_tokens, _ = _extract_token_and_embed_dims(out_attrs[0]["dims"])

        prepared_images = [prepare_image(src, image_width, image_height) for src in images_source]

        embeddings = []
        for img_tensor in prepared_images:
            outputs = vision_encoder.inference(inputs=[img_tensor], data_type="uint8", data_format="nhwc")
            if outputs is None or len(outputs) == 0:
                raise RuntimeError("Vision RKNN inference returned no outputs.")
            n_tok = detected_tokens
            if n_tok is None:
                n_tok, _ = _extract_token_and_embed_dims(list(outputs[0].shape))
                detected_tokens = n_tok
            embeddings.append(_merge_rknn_outputs(outputs, n_tok))

        concatenated = np.ascontiguousarray(np.concatenate(embeddings, axis=0), dtype=np.float32)
        logger.debug(
            f"Vision encoder output shape={concatenated.shape} "
            f"(n_images={len(images_source)}, n_image_tokens={detected_tokens}, {image_width}x{image_height})"
        )
        return concatenated, int(detected_tokens), int(image_width), int(image_height)
    finally:
        try:
            vision_encoder.release()
        except Exception:
            pass


# ── Gemma 4 / MedGemma 2 Audio Encoder ──

def _decode_audio_bytes_to_16k_mono(raw_bytes: bytes) -> np.ndarray:
    """Decode arbitrary audio container bytes (WAV/MP3/WebM/OGG/FLAC/M4A) to 16 kHz mono float32."""
    # Prefer ffmpeg when available so browser WebM/Opus, MP3, M4A, OGG, and WAV all work uniformly
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "pipe:0",
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(GEMMA4_SAMPLE_RATE),
                "pipe:1",
            ],
            input=raw_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
            timeout=30,
        )
        samples = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        if samples.size > 0:
            return samples
    except FileNotFoundError:
        logger.debug("ffmpeg not found; falling back to soundfile for audio decoding.")
    except subprocess.CalledProcessError as exc:
        logger.warning(f"ffmpeg decode failed ({exc.stderr.decode('utf-8', errors='ignore').strip()}); trying soundfile fallback.")

    if sf is not None:
        data, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != GEMMA4_SAMPLE_RATE and data.size > 0:
            # Linear resampling fallback if ffmpeg is unavailable
            new_len = max(1, int(round(data.shape[0] * GEMMA4_SAMPLE_RATE / sr)))
            x_old = np.linspace(0.0, 1.0, num=data.shape[0], endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
            data = np.interp(x_new, x_old, data).astype(np.float32)
        return np.ascontiguousarray(data, dtype=np.float32)

    raise RuntimeError("Failed to decode audio: neither ffmpeg nor soundfile could decode the input.")


def load_audio(source: str) -> np.ndarray:
    """Load audio from local path, URL, Base64 string, or data:audio/...;base64 URI -> 16 kHz mono float32."""
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Audio source must be a non-empty string.")

    src = source.strip()
    if os.path.isfile(src):
        with open(src, "rb") as f:
            raw_bytes = f.read()
    elif src.startswith("http://") or src.startswith("https://"):
        response = requests.get(src, timeout=15)
        response.raise_for_status()
        raw_bytes = response.content
    else:
        b64_payload = src.split(",", 1)[1] if "," in src else src
        raw_bytes = base64.b64decode(b64_payload)

    return _decode_audio_bytes_to_16k_mono(raw_bytes)


def build_gemma4_mel_filters(
    n_freqs: int = GEMMA4_FFT_LENGTH // 2 + 1,
    n_mels: int = 128,
    f_min: float = GEMMA4_F_MIN,
    f_max: float = GEMMA4_F_MAX,
    sample_rate: int = GEMMA4_SAMPLE_RATE,
    fft_length: int = GEMMA4_FFT_LENGTH,
) -> np.ndarray:
    """Build USM-style HTK mel filterbank [n_freqs, n_mels] matching Rockchip audio_utils.cc."""
    cache_key = (n_freqs, n_mels, f_min, f_max, sample_rate, fft_length)
    cached = _MEL_FILTER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    all_freqs = np.arange(n_freqs, dtype=np.float32) * (float(sample_rate) / float(fft_length))
    m_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    m_max = 2595.0 * np.log10(1.0 + f_max / 700.0)

    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = (700.0 * (np.power(10.0, m_pts / 2595.0) - 1.0)).astype(np.float32)
    f_diff = np.diff(f_pts)

    # Vectorized triangular filters: shape [n_freqs, n_mels]
    down = (all_freqs[:, None] - f_pts[None, :-2]) / f_diff[None, :-1]
    up = (f_pts[None, 2:] - all_freqs[:, None]) / f_diff[None, 1:]
    fb = np.maximum(0.0, np.minimum(down, up)).astype(np.float32)

    _MEL_FILTER_CACHE[cache_key] = fb
    return fb


def gemma4_audio_preprocess(
    samples: np.ndarray,
    n_mels: int = 128,
    n_frame: int = 756,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Compute Gemma-4 semi-causal log-mel spectrogram and mask matching Rockchip audio_utils.cc.

    Returns:
        (padded_feature_fp16 [1, n_frame, n_mels], padded_mask_fp16 [1, n_frame], actual_len)
    """
    frame_length = GEMMA4_FRAME_LENGTH
    fft_length = GEMMA4_FFT_LENGTH
    hop_length = GEMMA4_HOP_LENGTH
    n_freqs = fft_length // 2 + 1
    pad_left = GEMMA4_SEMI_CAUSAL_LEFT
    pad_multiple = GEMMA4_PAD_TO_MULTIPLE
    mel_floor = GEMMA4_MEL_FLOOR

    audio = np.asarray(samples, dtype=np.float32).ravel()
    audio_length = int(audio.shape[0])

    l_pad128 = ((audio_length + pad_multiple - 1) // pad_multiple) * pad_multiple if audio_length > 0 else 0
    l_total = pad_left + l_pad128
    min_buf = ((n_frame - 1) * hop_length + frame_length + 1) if n_frame > 0 else 0
    buf_size = max(l_total, min_buf) + 16

    padded_audio = np.zeros(buf_size, dtype=np.float32)
    if audio_length > 0:
        padded_audio[pad_left : pad_left + audio_length] = audio

    rhs = audio_length + pad_left - frame_length
    n_valid = (rhs + hop_length - 1) // hop_length if rhs > 0 else 0
    actual_len = min(int(n_frame), int(n_valid))

    padded_feature = np.zeros((n_frame, n_mels), dtype=np.float32)
    if actual_len > 0:
        # Build [actual_len, frame_length] strided view of frames
        starts = np.arange(actual_len, dtype=np.int64) * hop_length
        offsets = np.arange(frame_length, dtype=np.int64)
        frames = padded_audio[starts[:, None] + offsets[None, :]]

        window = (0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(frame_length, dtype=np.float32) / frame_length))).astype(
            np.float32
        )
        windowed = frames * window[None, :]
        spec = np.fft.rfft(windowed, n=fft_length, axis=1)
        magnitude = np.abs(spec).astype(np.float32)

        mel_filters = build_gemma4_mel_filters(n_freqs=n_freqs, n_mels=n_mels)
        mel_energy = magnitude @ mel_filters
        padded_feature[:actual_len] = np.log(mel_energy + mel_floor)

    padded_mask = np.zeros((n_frame,), dtype=np.float32)
    if actual_len > 0:
        padded_mask[:actual_len] = 1.0

    feat_fp16 = np.ascontiguousarray(padded_feature[np.newaxis, :, :], dtype=np.float16)
    mask_fp16 = np.ascontiguousarray(padded_mask[np.newaxis, :], dtype=np.float16)
    return feat_fp16, mask_fp16, actual_len


def compute_gemma4_valid_audio_tokens(actual_len: int, max_audio_tokens: int) -> int:
    """Compute valid audio token count after Gemma-4's 4x temporal subsampling (matching main.cpp)."""
    if actual_len <= 0:
        return 0
    n_tok = ((int(actual_len) + 1) // 2 + 1) // 2
    return min(n_tok, int(max_audio_tokens))


def run_audio_encoder(
    model_encoder_path: str,
    audios_source: List[str],
) -> Tuple[np.ndarray, int]:
    """Run Gemma-4 audio .rknn encoder on one or more audio sources.

    Returns:
        (concatenated_audio_embeddings_fp32, n_audio_tokens_per_clip)
    """
    from rknnlite.api.rknn_lite import RKNNLite

    audio_encoder = RKNNLite(verbose=False)
    try:
        ret = audio_encoder.load_rknn(model_encoder_path)
        if ret != 0:
            raise RuntimeError(f"Failed to load audio RKNN model '{model_encoder_path}' (ret={ret})")
        ret = audio_encoder.init_runtime(core_mask=_get_rknn_core_mask(RKNNLite))
        if ret != 0:
            raise RuntimeError(f"Failed to init audio RKNN runtime (ret={ret})")

        in_attrs, out_attrs = _query_rknn_io(audio_encoder)
        if not in_attrs or len(in_attrs[0]["dims"]) < 3:
            raise RuntimeError(f"Unexpected audio RKNN input tensor attributes: {in_attrs}")

        n_frame = int(in_attrs[0]["dims"][1])
        n_mels = int(in_attrs[0]["dims"][2])
        max_audio_tokens, _ = _extract_token_and_embed_dims(out_attrs[0]["dims"])

        raw_clips = []
        valid_token_counts = []
        for src in audios_source:
            samples = load_audio(src)
            feat_fp16, mask_fp16, actual_len = gemma4_audio_preprocess(samples, n_mels=n_mels, n_frame=n_frame)
            n_valid_tokens = compute_gemma4_valid_audio_tokens(actual_len, max_audio_tokens)
            if n_valid_tokens <= 0:
                raise ValueError("Audio clip is empty or too short to produce valid audio tokens.")

            inputs = [feat_fp16, mask_fp16] if len(in_attrs) >= 2 else [feat_fp16]
            outputs = audio_encoder.inference(inputs=inputs, data_type="float16", data_format=None)
            if outputs is None or len(outputs) == 0:
                raise RuntimeError("Audio RKNN inference returned no outputs.")

            merged = _merge_rknn_outputs(outputs, max_audio_tokens)
            raw_clips.append(merged)
            valid_token_counts.append(n_valid_tokens)

        # RKLLM expects a uniform n_audio_tokens per clip when n_audio > 1; use max valid count across clips
        n_audio_tokens = max(valid_token_counts)
        sliced = [clip[:n_audio_tokens] for clip in raw_clips]
        concatenated = np.ascontiguousarray(np.concatenate(sliced, axis=0), dtype=np.float32)
        logger.debug(
            f"Audio encoder output shape={concatenated.shape} "
            f"(n_audio={len(audios_source)}, n_audio_tokens={n_audio_tokens}/{max_audio_tokens})"
        )
        return concatenated, int(n_audio_tokens)
    finally:
        try:
            audio_encoder.release()
        except Exception:
            pass
