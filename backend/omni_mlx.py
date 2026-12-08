"""BidirLM-Omni natively on Apple Silicon GPU via MLX — zero Core ML compilation, zero PyTorch.

Implements the complete BidirLM-Omni-2.5B-Embedding architecture directly in mlx.core / mlx.nn:
  - Text encoder:   28-layer bidirectional Qwen3 backbone (QK-Norm, interleaved 3D M-RoPE, DeepStack visual injection, mean pooling)
  - Vision encoder: 24-layer Qwen3-VL ViT (2D RoPE, interpolated pos_embed, spatial 2x2 merger + DeepStack layers 8 & 16)
  - Audio encoder:  24-layer Qwen3-ASR / AuT encoder (3x Conv2d stride-2 stem, sinusoidal pos_embed, bidirectional Transformer)

Supports BOTH:
  - Pre-quantized MLX checkpoints (4-bit / 8-bit safetensors, ~1.4–2.6 GB, instant mmap load in ~1s)
  - Original HuggingFace BidirLM/BidirLM-Omni-2.5B-Embedding bf16 safetensors (directly or quantized on-the-fly)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

HIDDEN, HEAD_DIM = 2048, 128
PATCH, MERGE, TEMPORAL = 16, 2, 2
FACTOR = PATCH * MERGE
IMAGE_SIDE = 768
MIN_PIXELS, MAX_PIXELS = 65536, 1048576
AUDIO_SECONDS, AUDIO_RATE, HOP, N_FFT = 30, 16000, 160, 400
AUDIO_N_WINDOW = 100
AUDIO_CHUNK_FRAMES = AUDIO_N_WINDOW * 2  # 200 frames per conv chunk
MAX_TEXT_TOKENS = 1024
PROMPT, END = "<|im_start|>user\n", "<|im_end|>\n"

_DEFAULT_IMAGE_TOKEN_ID = 151655
_DEFAULT_AUDIO_TOKEN_ID = 151676


# MARK: - Pure NumPy preprocessing (no librosa / scipy / PyTorch)

def slaney_mel_filter_bank(
    num_frequency_bins: int = N_FFT // 2 + 1,
    num_mel_filters: int = 128,
    min_frequency: float = 0.0,
    max_frequency: float = AUDIO_RATE / 2.0,
    sampling_rate: int = AUDIO_RATE,
) -> np.ndarray:
    """Exact Whisper / Slaney mel filterbank, shape (201, 128), matching transformers.audio_utils."""
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(freq: np.ndarray | float) -> np.ndarray:
        arr = np.asarray(freq, dtype=np.float64)
        return np.where(arr >= min_log_hz, min_log_mel + np.log(np.maximum(arr, min_log_hz) / min_log_hz) / logstep, arr / f_sp)

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        return np.where(mels >= min_log_mel, min_log_hz * np.exp(logstep * (mels - min_log_mel)), mels * f_sp)

    mel_points = np.linspace(float(hz_to_mel(min_frequency)), float(hz_to_mel(max_frequency)), num_mel_filters + 2)
    filter_freqs = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0.0, sampling_rate / 2.0, num_frequency_bins, dtype=np.float64)
    down = (fft_freqs[:, None] - filter_freqs[:-2][None, :]) / (filter_freqs[1:-1] - filter_freqs[:-2])[None, :]
    up = (filter_freqs[2:][None, :] - fft_freqs[:, None]) / (filter_freqs[2:] - filter_freqs[1:-1])[None, :]
    weights = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])
    return (weights * enorm[None, :]).astype(np.float32)


_MEL_FILTERS: np.ndarray | None = None
_HANN_WINDOW: np.ndarray | None = None


def _mel_filters() -> np.ndarray:
    global _MEL_FILTERS
    if _MEL_FILTERS is None:
        _MEL_FILTERS = slaney_mel_filter_bank()
    return _MEL_FILTERS


def _hann_window() -> np.ndarray:
    global _HANN_WINDOW
    if _HANN_WINDOW is None:
        _HANN_WINDOW = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(N_FFT, dtype=np.float64) / N_FFT)).astype(np.float32)
    return _HANN_WINDOW


def image_size(width: int, height: int) -> tuple[int, int]:
    """Target (width, height) within IMAGE_SIDE, each a multiple of 32 (Qwen2-VL / Qwen3-VL rule)."""
    scale = min(1.0, IMAGE_SIDE / max(width, height))
    w, h = width * scale, height * scale
    if max(w, h) / max(min(w, h), 1e-9) > 200:
        raise ValueError("This image is too long and thin to read.")
    h_bar, w_bar = round(h / FACTOR) * FACTOR, round(w / FACTOR) * FACTOR
    if h_bar * w_bar > MAX_PIXELS:
        beta = math.sqrt(h * w / MAX_PIXELS)
        h_bar = max(FACTOR, math.floor(h / beta / FACTOR) * FACTOR)
        w_bar = max(FACTOR, math.floor(w / beta / FACTOR) * FACTOR)
    elif h_bar * w_bar < MIN_PIXELS:
        beta = math.sqrt(MIN_PIXELS / max(h * w, 1.0))
        h_bar = math.ceil(h * beta / FACTOR) * FACTOR
        w_bar = math.ceil(w * beta / FACTOR) * FACTOR
    return max(FACTOR, int(w_bar)), max(FACTOR, int(h_bar))


def resize_image(image: Any) -> Any:
    """An RGB PIL image resized once to the exact dimensions the model reads."""
    from PIL import Image
    if image.mode != "RGB":
        image = image.convert("RGB")
    size = image_size(*image.size)
    return image if image.size == size else image.resize(size, Image.BICUBIC)


def image_patches(image: Any) -> tuple[np.ndarray, tuple[int, int]]:
    """Qwen3-VL patches of an already resized RGB image: (patches, 1536) float32 and (rows, cols) patch grid."""
    pixels = np.asarray(image, dtype=np.float32) * (1.0 / 127.5) - 1.0  # (H, W, 3) in [-1, 1]
    pixels = pixels.transpose(2, 0, 1)  # (3, H, W)
    rows, cols = pixels.shape[1] // PATCH, pixels.shape[2] // PATCH
    p = pixels.reshape(3, rows // MERGE, MERGE, PATCH, cols // MERGE, MERGE, PATCH).transpose(1, 4, 2, 5, 0, 3, 6)
    p = np.broadcast_to(p[:, :, :, :, :, None], (*p.shape[:5], TEMPORAL, *p.shape[5:]))
    return np.ascontiguousarray(p).reshape(rows * cols, 3 * TEMPORAL * PATCH * PATCH), (rows, cols)


def resample_audio(samples: np.ndarray, orig_sr: int, target_sr: int = AUDIO_RATE) -> np.ndarray:
    """Fast high-quality resampling via soxr (falls back to linear interpolation if absent in minimal tests)."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if orig_sr == target_sr or len(audio) == 0:
        return audio
    try:
        import soxr
        return soxr.resample(audio, orig_sr, target_sr, quality="HQ").astype(np.float32, copy=False)
    except ImportError:
        target_len = max(1, int(round(len(audio) * target_sr / orig_sr)))
        x_old = np.linspace(0.0, 1.0, len(audio), dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
        return np.interp(x_new, x_old, audio).astype(np.float32)


def audio_features(samples: np.ndarray, rate: int, mel_filters: np.ndarray | None = None) -> np.ndarray:
    """Whisper-style log-mel spectrum (128, frames) in float32: 16 kHz, 400-sample Hann frames every 160 samples."""
    audio = resample_audio(samples, rate, AUDIO_RATE)
    if len(audio) == 0:
        return np.zeros((128, 0), dtype=np.float32)
    padded = np.pad(audio, N_FFT // 2, mode="reflect")
    count = 1 + (len(padded) - N_FFT) // HOP
    if count <= 1:
        return np.zeros((128, 0), dtype=np.float32)
    frames = np.lib.stride_tricks.as_strided(padded, (count, N_FFT), (padded.strides[0] * HOP, padded.strides[0]))
    spectrum = np.fft.rfft(frames * _hann_window(), axis=1)
    power = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag).astype(np.float32)  # (frames, 201)
    fb = _mel_filters() if mel_filters is None else mel_filters.astype(np.float32, copy=False)
    mel = np.log10(np.maximum(fb.T @ power.T, 1e-10))[:, :-1]
    mel = np.maximum(mel, mel.max() - 8.0)
    return ((mel + 4.0) * 0.25).astype(np.float32)


def _after_cnn(length: int) -> int:
    for _ in range(3):
        length = (length - 1) // 2 + 1
    return length


def photo_positions(ids: np.ndarray, image_token: int, grid: tuple[int, int]) -> np.ndarray:
    """3-D M-RoPE positions (3, tokens) for one photo's sequence."""
    rows, cols = grid[0] // MERGE, grid[1] // MERGE
    where = np.flatnonzero(ids == image_token)
    first, count = int(where[0]), len(where)
    out = np.zeros((3, len(ids)), dtype=np.int32)
    out[:, :first] = np.arange(first, dtype=np.int32)
    r, c = np.meshgrid(np.arange(rows, dtype=np.int32), np.arange(cols, dtype=np.int32), indexing="ij")
    out[0, first : first + count] = first
    out[1, first : first + count] = first + r.reshape(-1)
    out[2, first : first + count] = first + c.reshape(-1)
    after = first + count
    out[:, after:] = out[:, first:after].max() + 1 + np.arange(len(ids) - after, dtype=np.int32)
    return out


# MARK: - MLX Architecture (imported lazily so pure-CPU tests don't require mlx)

def _build_mlx_classes():
    import mlx.core as mx
    import mlx.nn as nn

    def rotate_half(x: mx.array) -> mx.array:
        half = x.shape[-1] // 2
        return mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)

    def apply_rotary(q: mx.array, k: mx.array, cos: mx.array, sin: mx.array) -> tuple[mx.array, mx.array]:
        q_out = (q * cos) + (rotate_half(q) * sin)
        k_out = (k * cos) + (rotate_half(k) * sin)
        return q_out, k_out

    # ── Audio Encoder ───────────────────────────────────────────────────

    class AudioAttention(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            self.embed_dim = int(cfg["d_model"])
            self.num_heads = int(cfg["encoder_attention_heads"])
            self.head_dim = self.embed_dim // self.num_heads
            self.scaling = self.head_dim ** -0.5
            self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
            self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
            self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
            self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

        def __call__(self, x: mx.array, mask: mx.array | None = None) -> mx.array:
            b, l, _ = x.shape
            q = self.q_proj(x).reshape(b, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k = self.k_proj(x).reshape(b, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(b, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scaling, mask=mask)
            out = out.transpose(0, 2, 1, 3).reshape(b, l, self.embed_dim)
            return self.out_proj(out)

    class AudioEncoderLayer(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            d_model = int(cfg["d_model"])
            ffn_dim = int(cfg["encoder_ffn_dim"])
            self.self_attn = AudioAttention(cfg)
            self.self_attn_layer_norm = nn.LayerNorm(d_model, eps=1e-5)
            self.fc1 = nn.Linear(d_model, ffn_dim, bias=True)
            self.fc2 = nn.Linear(ffn_dim, d_model, bias=True)
            self.final_layer_norm = nn.LayerNorm(d_model, eps=1e-5)

        def __call__(self, x: mx.array, mask: mx.array | None = None) -> mx.array:
            x = x + self.self_attn(self.self_attn_layer_norm(x), mask=mask)
            x = x + self.fc2(nn.gelu(self.fc1(self.final_layer_norm(x))))
            return x

    class AudioEncoder(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            d_model = int(cfg["d_model"])
            down = int(cfg["downsample_hidden_size"])
            mel_bins = int(cfg["num_mel_bins"])
            out_dim = int(cfg["output_dim"])
            self.d_model = d_model
            self.n_window = int(cfg.get("n_window", 100))
            self.conv2d1 = nn.Conv2d(1, down, kernel_size=3, stride=2, padding=1)
            self.conv2d2 = nn.Conv2d(down, down, kernel_size=3, stride=2, padding=1)
            self.conv2d3 = nn.Conv2d(down, down, kernel_size=3, stride=2, padding=1)
            freq_out = ((((mel_bins + 1) // 2 + 1) // 2 + 1) // 2)
            self.conv_out = nn.Linear(down * freq_out, d_model, bias=False)
            self.layers = [AudioEncoderLayer(cfg) for _ in range(int(cfg["encoder_layers"]))]
            self.ln_post = nn.LayerNorm(d_model, eps=1e-5)
            self.proj1 = nn.Linear(d_model, d_model, bias=True)
            self.proj2 = nn.Linear(d_model, out_dim, bias=True)
            # Precompute sinusoidal position table in float32 (exact match to SinusoidsPositionEmbedding).
            half = d_model // 2
            log_inc = math.log(10000.0) / (half - 1)
            inv = np.exp(-log_inc * np.arange(half, dtype=np.float32))
            self._pos_inv = inv
            self._pos_cache: dict[int, mx.array] = {}

        def _sinusoid(self, length: int, dtype: mx.Dtype) -> mx.array:
            cached = self._pos_cache.get(length)
            if cached is None:
                t = np.arange(length, dtype=np.float32)[:, None] * self._pos_inv[None, :]
                table = np.concatenate([np.sin(t), np.cos(t)], axis=1)
                cached = mx.array(table)
                self._pos_cache[length] = cached
            return cached.astype(dtype)

        def encode_windows(self, mels: list[np.ndarray], dtype: mx.Dtype) -> tuple[mx.array, list[int]]:
            """Batch-encode a list of log-mel arrays, each of shape (128, frames <= 3000)."""
            chunk_w = self.n_window * 2  # 200
            all_chunks: list[np.ndarray] = []
            chunk_valid_lens: list[int] = []
            chunks_per_item: list[int] = []
            for mel in mels:
                frames = mel.shape[1]
                n_chunks = max(1, (frames + chunk_w - 1) // chunk_w)
                chunks_per_item.append(n_chunks)
                for c in range(n_chunks):
                    part = mel[:, c * chunk_w : (c + 1) * chunk_w]
                    all_chunks.append(part)
                    chunk_valid_lens.append(_after_cnn(part.shape[1]))
            max_chunk_frames = max(p.shape[1] for p in all_chunks)
            buf = np.zeros((len(all_chunks), 128, max_chunk_frames, 1), dtype=np.float32)
            for idx, part in enumerate(all_chunks):
                buf[idx, :, : part.shape[1], 0] = part
            x = mx.array(buf).astype(dtype)
            # 3x Conv2d (NHWC: B, F=128, T, C) -> (B, 16, T_out, 480)
            x = nn.gelu(self.conv2d1(x))
            x = nn.gelu(self.conv2d2(x))
            x = nn.gelu(self.conv2d3(x))
            b, f, t, c = x.shape
            # Match PyTorch permute(0, 3, 1, 2).view(b, t, c * f) where PyTorch was (b, c, f, t)
            x = x.transpose(0, 2, 3, 1).reshape(b, t, c * f)
            x = self.conv_out(x)
            x = x + self._sinusoid(t, x.dtype)[None, :, :]

            # Reassemble per-item sequences (each item has sum of its chunks' valid tokens)
            item_seqs: list[mx.array] = []
            item_counts: list[int] = []
            cursor = 0
            for n_chunks in chunks_per_item:
                pieces = [x[cursor + k, : chunk_valid_lens[cursor + k], :] for k in range(n_chunks)]
                cursor += n_chunks
                seq = pieces[0] if len(pieces) == 1 else mx.concatenate(pieces, axis=0)
                item_seqs.append(seq)
                item_counts.append(seq.shape[0])

            max_seq = max(item_counts)
            if len(item_seqs) == 1:
                h = item_seqs[0][None, :, :]
                mask = None
            elif all(c == max_seq for c in item_counts):
                h = mx.stack(item_seqs, axis=0)
                mask = None
            else:
                padded = [
                    s if s.shape[0] == max_seq else mx.pad(s, [(0, max_seq - s.shape[0]), (0, 0)])
                    for s in item_seqs
                ]
                h = mx.stack(padded, axis=0)
                valid = np.zeros((len(item_counts), 1, 1, max_seq), dtype=np.float32)
                for idx, count in enumerate(item_counts):
                    if count < max_seq:
                        valid[idx, 0, 0, count:] = -1e9
                mask = mx.array(valid).astype(h.dtype)

            for layer in self.layers:
                h = layer(h, mask=mask)
            h = self.proj2(nn.gelu(self.proj1(self.ln_post(h))))
            return h, item_counts

    # ── Vision Encoder ──────────────────────────────────────────────────

    class VisionPatchEmbed(nn.Module):
        """Equivalent to PyTorch Conv3d(3, 1024, kernel=(2,16,16), stride=(2,16,16)) on flattened (N, 1536) patches."""

        def __init__(self, cfg: dict):
            super().__init__()
            in_dim = int(cfg["in_channels"]) * int(cfg["temporal_patch_size"]) * int(cfg["patch_size"]) ** 2
            self.proj = nn.Linear(in_dim, int(cfg["hidden_size"]), bias=True)

        def __call__(self, x: mx.array) -> mx.array:
            return self.proj(x)

    class VisionPatchMerger(nn.Module):
        def __init__(self, cfg: dict, use_postshuffle_norm: bool = False):
            super().__init__()
            self.hidden_size = int(cfg["hidden_size"]) * (int(cfg["spatial_merge_size"]) ** 2)
            self.use_postshuffle_norm = use_postshuffle_norm
            self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else int(cfg["hidden_size"]), eps=1e-6)
            self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
            self.linear_fc2 = nn.Linear(self.hidden_size, int(cfg["out_hidden_size"]), bias=True)

        def __call__(self, x: mx.array) -> mx.array:
            lead = x.shape[:-2]
            if self.use_postshuffle_norm:
                x = self.norm(x.reshape(*lead, -1, self.hidden_size))
            else:
                x = self.norm(x).reshape(*lead, -1, self.hidden_size)
            return self.linear_fc2(nn.gelu(self.linear_fc1(x)))

    class VisionAttention(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            self.dim = int(cfg["hidden_size"])
            self.num_heads = int(cfg["num_heads"])
            self.head_dim = self.dim // self.num_heads
            self.scaling = self.head_dim ** -0.5
            self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
            self.proj = nn.Linear(self.dim, self.dim, bias=True)

        def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
            b, l, _ = x.shape
            qkv = self.qkv(x).reshape(b, l, 3, self.num_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(0, 2, 1, 3)
            k = qkv[:, :, 1].transpose(0, 2, 1, 3)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)
            # Vision RoPE in float32 for precision, matching apply_rotary_pos_emb_vision
            orig = q.dtype
            q, k = apply_rotary(q.astype(mx.float32), k.astype(mx.float32), cos, sin)
            q, k = q.astype(orig), k.astype(orig)
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scaling, mask=None)
            out = out.transpose(0, 2, 1, 3).reshape(b, l, self.dim)
            return self.proj(out)

    class VisionMLP(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            self.linear_fc1 = nn.Linear(int(cfg["hidden_size"]), int(cfg["intermediate_size"]), bias=True)
            self.linear_fc2 = nn.Linear(int(cfg["intermediate_size"]), int(cfg["hidden_size"]), bias=True)

        def __call__(self, x: mx.array) -> mx.array:
            return self.linear_fc2(nn.gelu_approx(self.linear_fc1(x)))

    class VisionBlock(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            self.norm1 = nn.LayerNorm(int(cfg["hidden_size"]), eps=1e-6)
            self.norm2 = nn.LayerNorm(int(cfg["hidden_size"]), eps=1e-6)
            self.attn = VisionAttention(cfg)
            self.mlp = VisionMLP(cfg)

        def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
            x = x + self.attn(self.norm1(x), cos, sin)
            x = x + self.mlp(self.norm2(x))
            return x

    class VisionModel(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            self.spatial_merge_size = int(cfg["spatial_merge_size"])
            self.num_grid_per_side = int(round(math.sqrt(int(cfg["num_position_embeddings"]))))
            self.head_dim = int(cfg["hidden_size"]) // int(cfg["num_heads"])
            self.patch_embed = VisionPatchEmbed(cfg)
            self.pos_embed = nn.Embedding(int(cfg["num_position_embeddings"]), int(cfg["hidden_size"]))
            self.blocks = [VisionBlock(cfg) for _ in range(int(cfg["depth"]))]
            self.merger = VisionPatchMerger(cfg, use_postshuffle_norm=False)
            self.deepstack_visual_indexes = list(cfg.get("deepstack_visual_indexes", [8, 16, 24]))
            self.deepstack_merger_list = [
                VisionPatchMerger(cfg, use_postshuffle_norm=True)
                for _ in range(len(self.deepstack_visual_indexes))
            ]
            self._grid_cache: dict[tuple[int, int], tuple[mx.array, mx.array, mx.array, mx.array]] = {}

        def _grid_tables(self, rows: int, cols: int) -> tuple[mx.array, mx.array, mx.array]:
            """Cached bilinear pos_embed (patches, 1024) and 2D RoPE cos/sin (1, 1, patches, 64) for a (rows, cols) grid."""
            cached = self._grid_cache.get((rows, cols))
            if cached is None:
                side = self.num_grid_per_side
                hs = np.linspace(0.0, side - 1, rows, dtype=np.float32)
                ws = np.linspace(0.0, side - 1, cols, dtype=np.float32)
                h0, w0 = hs.astype(np.int32), ws.astype(np.int32)
                h1, w1 = np.minimum(h0 + 1, side - 1), np.minimum(w0 + 1, side - 1)
                dh, dw = (hs - h0)[:, None], (ws - w0)[None, :]
                i00 = (h0[:, None] * side + w0[None, :]).reshape(-1)
                i01 = (h0[:, None] * side + w1[None, :]).reshape(-1)
                i10 = (h1[:, None] * side + w0[None, :]).reshape(-1)
                i11 = (h1[:, None] * side + w1[None, :]).reshape(-1)
                w00 = ((1.0 - dh) * (1.0 - dw)).reshape(-1)
                w01 = ((1.0 - dh) * dw).reshape(-1)
                w10 = (dh * (1.0 - dw)).reshape(-1)
                w11 = (dh * dw).reshape(-1)
                # Permute indices/weights into spatial merge-block order
                m = self.spatial_merge_size
                perm = (
                    np.arange(rows * cols, dtype=np.int32)
                    .reshape(rows // m, m, cols // m, m)
                    .transpose(0, 2, 1, 3)
                    .reshape(-1)
                )
                r = np.arange(rows // m, dtype=np.int32)[:, None, None, None] * m + np.arange(m, dtype=np.int32)[None, None, :, None]
                c = np.arange(cols // m, dtype=np.int32)[None, :, None, None] * m + np.arange(m, dtype=np.int32)[None, None, None, :]
                r = np.broadcast_to(r, (rows // m, cols // m, m, m)).reshape(-1).astype(np.float32)
                c = np.broadcast_to(c, (rows // m, cols // m, m, m)).reshape(-1).astype(np.float32)
                dim = self.head_dim // 2
                inv = 1.0 / (10000.0 ** (np.arange(0, dim, 2, dtype=np.float32) / dim))
                angles = np.concatenate([r[:, None] * inv, c[:, None] * inv], axis=1)
                angles = np.concatenate([angles, angles], axis=1)
                cos = mx.array(np.cos(angles)[None, None, :, :], dtype=mx.float32)
                sin = mx.array(np.sin(angles)[None, None, :, :], dtype=mx.float32)
                idx = mx.array(np.stack([i00[perm], i01[perm], i10[perm], i11[perm]], axis=0))
                wts = mx.array(np.stack([w00[perm], w01[perm], w10[perm], w11[perm]], axis=0))
                cached = (idx, wts, cos, sin)
                self._grid_cache[(rows, cols)] = cached
            idx, wts, cos, sin = cached
            pos = (self.pos_embed(idx) * wts[:, :, None].astype(self.pos_embed.weight.dtype)).sum(axis=0)
            return pos, cos, sin

        def __call__(self, patches: mx.array, rows: int, cols: int) -> tuple[mx.array, list[mx.array]]:
            """patches: (B, N_patches, 1536) for B images sharing the same (rows, cols) grid."""
            x = self.patch_embed(patches)
            pos, cos, sin = self._grid_tables(rows, cols)
            x = x + pos[None, :, :].astype(x.dtype)
            deepstack: list[mx.array] = []
            for layer_idx, blk in enumerate(self.blocks):
                x = blk(x, cos, sin)
                if layer_idx in self.deepstack_visual_indexes:
                    merger = self.deepstack_merger_list[self.deepstack_visual_indexes.index(layer_idx)]
                    deepstack.append(merger(x))
            merged = self.merger(x)
            return merged, deepstack

    # ── Text Encoder (Bidirectional Qwen3 + DeepStack) ──────────────────

    class TextAttention(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            self.num_heads = int(cfg["num_attention_heads"])
            self.num_kv_heads = int(cfg["num_key_value_heads"])
            self.head_dim = int(cfg.get("head_dim", int(cfg["hidden_size"]) // self.num_heads))
            self.scaling = self.head_dim ** -0.5
            hidden = int(cfg["hidden_size"])
            bias = bool(cfg.get("attention_bias", False))
            eps = float(cfg.get("rms_norm_eps", 1e-6))
            self.q_proj = nn.Linear(hidden, self.num_heads * self.head_dim, bias=bias)
            self.k_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=bias)
            self.v_proj = nn.Linear(hidden, self.num_kv_heads * self.head_dim, bias=bias)
            self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden, bias=bias)
            self.q_norm = nn.RMSNorm(self.head_dim, eps=eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=eps)

        def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, mask: mx.array | None = None) -> mx.array:
            b, l, _ = x.shape
            q = self.q_norm(self.q_proj(x).reshape(b, l, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
            k = self.k_norm(self.k_proj(x).reshape(b, l, self.num_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
            v = self.v_proj(x).reshape(b, l, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
            q, k = apply_rotary(q, k, cos, sin)
            # MLX scaled_dot_product_attention natively handles GQA (num_heads != num_kv_heads)!
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scaling, mask=mask)
            out = out.transpose(0, 2, 1, 3).reshape(b, l, self.num_heads * self.head_dim)
            return self.o_proj(out)

    class TextMLP(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            hidden = int(cfg["hidden_size"])
            inter = int(cfg["intermediate_size"])
            self.gate_proj = nn.Linear(hidden, inter, bias=False)
            self.up_proj = nn.Linear(hidden, inter, bias=False)
            self.down_proj = nn.Linear(inter, hidden, bias=False)

        def __call__(self, x: mx.array) -> mx.array:
            return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))

    class TextLayer(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            hidden = int(cfg["hidden_size"])
            eps = float(cfg.get("rms_norm_eps", 1e-6))
            self.self_attn = TextAttention(cfg)
            self.mlp = TextMLP(cfg)
            self.input_layernorm = nn.RMSNorm(hidden, eps=eps)
            self.post_attention_layernorm = nn.RMSNorm(hidden, eps=eps)

        def __call__(self, x: mx.array, cos: mx.array, sin: mx.array, mask: mx.array | None = None) -> mx.array:
            x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask=mask)
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x

    class TextModel(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            self.vocab_size = int(cfg["vocab_size"])
            self.hidden_size = int(cfg["hidden_size"])
            self.head_dim = int(cfg.get("head_dim", self.hidden_size // int(cfg["num_attention_heads"])))
            self.rope_theta = float(cfg.get("rope_theta", 5000000.0))
            self.mrope_section = tuple((cfg.get("rope_scaling") or {}).get("mrope_section", [24, 20, 20]))
            self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)
            self.layers = [TextLayer(cfg) for _ in range(int(cfg["num_hidden_layers"]))]
            self.norm = nn.RMSNorm(self.hidden_size, eps=float(cfg.get("rms_norm_eps", 1e-6)))
            self._inv_freq = 1.0 / (
                self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float64) / self.head_dim)
            )
            self._rope_1d_cache: dict[int, tuple[mx.array, mx.array]] = {}

        def _rope_1d(self, seq_len: int, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
            cached = self._rope_1d_cache.get(seq_len)
            if cached is None:
                pos = np.arange(seq_len, dtype=np.float64)[:, None]
                freqs = pos * self._inv_freq[None, :]
                angles = np.concatenate([freqs, freqs], axis=-1)
                cos = mx.array(np.cos(angles)[None, None, :, :], dtype=mx.float32)
                sin = mx.array(np.sin(angles)[None, None, :, :], dtype=mx.float32)
                cached = (cos, sin)
                if len(self._rope_1d_cache) > 256:
                    self._rope_1d_cache.clear()
                self._rope_1d_cache[seq_len] = cached
            return cached[0].astype(dtype), cached[1].astype(dtype)

        def _rope_3d(self, positions: np.ndarray, dtype: mx.Dtype) -> tuple[mx.array, mx.array]:
            """positions: (3, B, L) int -> cos, sin of shape (B, 1, L, head_dim)."""
            freqs = positions[:, :, :, None].astype(np.float64) * self._inv_freq[None, None, None, :]
            mixed = freqs[0].copy()
            for axis, offset in ((1, 1), (2, 2)):
                span = slice(offset, self.mrope_section[axis] * 3, 3)
                mixed[..., span] = freqs[axis][..., span]
            angles = np.concatenate([mixed, mixed], axis=-1)
            cos = mx.array(np.cos(angles)[:, None, :, :]).astype(dtype)
            sin = mx.array(np.sin(angles)[:, None, :, :]).astype(dtype)
            return cos, sin

        def __call__(
            self,
            x: mx.array,
            attention_mask: mx.array | None = None,
            positions_3d: np.ndarray | None = None,
            deepstack_slice: slice | None = None,
            deepstack_embeds: list[mx.array] | None = None,
        ) -> mx.array:
            _, seq_len, _ = x.shape
            if positions_3d is None:
                cos, sin = self._rope_1d(seq_len, x.dtype)
            else:
                cos, sin = self._rope_3d(positions_3d, x.dtype)

            attn_mask: mx.array | None = None
            if attention_mask is not None:
                # attention_mask: (B, L) float32 in {0, 1} -> additive (B, 1, 1, L)
                attn_mask = ((1.0 - attention_mask)[:, None, None, :] * (-1e9)).astype(x.dtype)

            for idx, layer in enumerate(self.layers):
                x = layer(x, cos, sin, mask=attn_mask)
                if deepstack_embeds is not None and deepstack_slice is not None and idx < len(deepstack_embeds):
                    ds = deepstack_embeds[idx].astype(x.dtype)
                    before = x[:, : deepstack_slice.start, :]
                    mid = x[:, deepstack_slice, :] + ds
                    after = x[:, deepstack_slice.stop :, :]
                    x = mx.concatenate([before, mid, after], axis=1)

            x = self.norm(x)
            # Mean pool in float32 over real tokens
            x_f32 = x.astype(mx.float32)
            if attention_mask is None:
                pooled = x_f32.mean(axis=1)
            else:
                weights = attention_mask[:, :, None]
                pooled = (x_f32 * weights).sum(axis=1) / mx.maximum(weights.sum(axis=1), 1.0)
            return pooled

    class BidirLMOmniMLX(nn.Module):
        def __init__(self, cfg: dict):
            super().__init__()
            self.config = cfg
            self.audio_tower = AudioEncoder(cfg["audio_config"])
            self.visual = VisionModel(cfg["vision_config"])
            self.language_model = TextModel(cfg["text_config"])

    return BidirLMOmniMLX


def quantize_predicate(path: str, module: Any) -> bool:
    """Quantize all Transformer linear projections and token embeddings; keep convs, patch_embed, pos_embed, norms full precision."""
    import mlx.nn as nn
    if isinstance(module, nn.Linear):
        if path.endswith("patch_embed.proj"):
            return False
        return module.weight.shape[-1] % 64 == 0
    if isinstance(module, nn.Embedding):
        return path.endswith("embed_tokens")
    return False


def sanitize_weights(weights: dict[str, Any]) -> dict[str, Any]:
    """Convert HuggingFace PyTorch-layout BidirLM-Omni safetensors weights to MLX layout."""
    out: dict[str, Any] = {}
    for k, v in weights.items():
        # Strip optional leading "model." prefix if present
        key = k[6:] if k.startswith("model.") else k
        if key.startswith("lm_head."):
            continue
        # Audio Conv2d: PyTorch (C_out, C_in, kH, kW) -> MLX (C_out, kH, kW, C_in)
        if key in ("audio_tower.conv2d1.weight", "audio_tower.conv2d2.weight", "audio_tower.conv2d3.weight"):
            if v.ndim == 4 and v.shape[2] == 3 and v.shape[3] == 3 and v.shape[1] != 3:
                v = v.transpose(0, 2, 3, 1)
        # Vision PatchEmbed Conv3d (1024, 3, 2, 16, 16) -> Linear (1024, 1536)
        elif key == "visual.patch_embed.proj.weight" and v.ndim == 5:
            v = v.reshape(v.shape[0], -1)
        out[key] = v
    return out


def quantize_folder(folder: Path, bits: int = 8, group_size: int = 64) -> None:
    """Quantize an unquantized bf16 BidirLM-Omni folder to compact MLX weights in place (~3–5 seconds, atomic)."""
    import os
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    folder = Path(folder)
    cfg_path = folder / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if cfg.get("quantization"):
        return

    BidirLMOmniMLX = _build_mlx_classes()
    model = BidirLMOmniMLX(cfg)
    raw: dict[str, mx.array] = {}
    weight_files = sorted(folder.glob("*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"No .safetensors weight files found in {folder}")
    for wf in weight_files:
        raw.update(mx.load(str(wf)))
    model.load_weights(list(sanitize_weights(raw).items()), strict=False)
    del raw
    mx.eval(model.parameters())

    nn.quantize(model, group_size=group_size, bits=bits, class_predicate=quantize_predicate)
    mx.eval(model.parameters())
    flat = dict(tree_flatten(model.parameters()))

    tmp_weights = folder / "model.quantized.tmp.safetensors"
    mx.save_safetensors(str(tmp_weights), flat, metadata={"format": "docufind-omni-mlx", "bits": str(bits)})
    del flat, model

    cfg["quantization"] = {"bits": bits, "group_size": group_size}
    tmp_cfg = folder / "config.quantized.tmp.json"
    tmp_cfg.write_text(json.dumps(cfg, indent=2) + "\n")

    target_weights = folder / "model.safetensors"
    os.replace(tmp_weights, target_weights)
    for wf in weight_files:
        if wf != target_weights:
            wf.unlink(missing_ok=True)
    os.replace(tmp_cfg, cfg_path)


# MARK: - Public OmniModel (drop-in high-speed MLX runtime)

class OmniModel:
    """BidirLM-Omni on Apple Silicon GPU via MLX — loads in ~1 second, no compilation."""

    def __init__(self, folder: Path, progress: Callable[[str, float, float], None] | None = None):
        import mlx.core as mx
        import mlx.nn as nn
        from tokenizers import Tokenizer

        self.folder = Path(folder)
        if progress:
            progress("loading", 0.0, 0.3)

        self.config = json.loads((self.folder / "config.json").read_text())
        self.manifest = (
            json.loads((self.folder / "omni.json").read_text())
            if (self.folder / "omni.json").is_file()
            else {}
        )
        self.tokenizer = Tokenizer.from_file(str(self.folder / "tokenizer.json"))
        self.image_token_id = int(self.config.get("image_token_id", _DEFAULT_IMAGE_TOKEN_ID))
        self.audio_token_id = int(self.config.get("audio_token_id", _DEFAULT_AUDIO_TOKEN_ID))
        self.dtype = mx.bfloat16 if mx.default_device() == mx.gpu else mx.float32

        BidirLMOmniMLX = _build_mlx_classes()
        self.model = BidirLMOmniMLX(self.config)

        quant = self.config.get("quantization")
        if quant:
            nn.quantize(
                self.model,
                group_size=int(quant.get("group_size", 64)),
                bits=int(quant.get("bits", 4)),
                class_predicate=quantize_predicate,
            )

        if progress:
            progress("weights", 0.3, 0.6)

        weight_files = sorted(self.folder.glob("*.safetensors"))
        if not weight_files:
            raise FileNotFoundError(f"No .safetensors weight files found in {self.folder}")
        raw_weights: dict[str, mx.array] = {}
        for wf in weight_files:
            raw_weights.update(mx.load(str(wf)))
        weights = sanitize_weights(raw_weights)
        self.model.load_weights(list(weights.items()), strict=False)
        self.model.eval()
        mx.eval(self.model.parameters())

        # Determine compute dtype from first unquantized norm weight
        self.compute_dtype = self.model.language_model.norm.weight.dtype

        # Optional custom mel_filters.npy if bundled, else exact Slaney computation
        mel_path = self.folder / "mel_filters.npy"
        self.mel_filters = np.load(mel_path).astype(np.float32) if mel_path.is_file() else _mel_filters()

        if progress:
            progress("ready", 0.9, 0.1)

    # ── Tokenization ────────────────────────────────────────────────────

    def text_ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(f"{PROMPT}{text}{END}", add_special_tokens=False).ids

    def wrapped_ids(self, start: str, pad: str, count: int, end: str) -> np.ndarray:
        return np.asarray(
            self.tokenizer.encode(f"{PROMPT}{start}{pad * count}{end}{END}", add_special_tokens=False).ids,
            dtype=np.int32,
        )

    # ── Text encoding (dynamic length + length-sorted GPU micro-batches) ─

    def encode_texts(self, texts: list[str], max_batch_tokens: int = 4096) -> list[np.ndarray]:
        import mlx.core as mx

        if not texts:
            return []
        ids = [self.text_ids(t) for t in texts]
        limit, prefix, suffix = MAX_TEXT_TOKENS, 3, 2
        parts: list[tuple[int, list[int]]] = []
        for index, row in enumerate(ids):
            if len(row) <= limit:
                parts.append((index, row))
                continue
            body, step = row[prefix:-suffix], limit - prefix - suffix
            for start in range(0, len(body), step):
                parts.append((index, row[:prefix] + body[start : start + step] + row[-suffix:]))

        # Fast path: single text (search query!) — ZERO padding, ZERO mask overhead!
        if len(parts) == 1:
            seq = mx.array([parts[0][1]], dtype=mx.int32)
            embeds = self.model.language_model.embed_tokens(seq)
            pooled = self.model.language_model(embeds, attention_mask=None)
            mx.eval(pooled)
            return [np.asarray(pooled[0], dtype=np.float32)]

        # Sort parts by length so micro-batches have almost zero padding waste
        order = sorted(range(len(parts)), key=lambda k: len(parts[k][1]))
        batches: list[list[int]] = []
        current: list[int] = []
        for k in order:
            seq_len = len(parts[k][1])
            if current and (len(current) + 1) * seq_len > max_batch_tokens:
                batches.append(current)
                current = []
            current.append(k)
        if current:
            batches.append(current)

        vectors: dict[int, list[np.ndarray]] = {}
        for batch_keys in batches:
            seqs = [parts[k][1] for k in batch_keys]
            max_len = max(len(s) for s in seqs)
            min_len = min(len(s) for s in seqs)
            arr = np.zeros((len(seqs), max_len), dtype=np.int32)
            for i, s in enumerate(seqs):
                arr[i, : len(s)] = s
            embeds = self.model.language_model.embed_tokens(mx.array(arr))
            if min_len == max_len:
                mask = None
            else:
                m = np.zeros((len(seqs), max_len), dtype=np.float32)
                for i, s in enumerate(seqs):
                    m[i, : len(s)] = 1.0
                mask = mx.array(m)
            pooled = self.model.language_model(embeds, attention_mask=mask)
            mx.eval(pooled)
            np_pooled = np.asarray(pooled, dtype=np.float32)
            for k, vec in zip(batch_keys, np_pooled):
                vectors.setdefault(parts[k][0], []).append(vec)

        out: list[np.ndarray] = []
        for index in range(len(texts)):
            found = vectors[index]
            if len(found) == 1:
                out.append(found[0])
            else:
                normed = [v / max(float(np.linalg.norm(v)), 1e-12) for v in found]
                out.append(np.mean(normed, axis=0).astype(np.float32))
        return out

    # ── Vision encoding (aspect-ratio grouped GPU batching) ─────────────

    def encode_images(self, images: list[Any], max_batch: int = 4) -> list[np.ndarray]:
        """Batch-encode PIL images (or pre-extracted (patches, grid) tuples), grouping identical grids on GPU."""
        import mlx.core as mx

        if not images:
            return []
        prepared: list[tuple[np.ndarray, tuple[int, int]]] = []
        for img in images:
            if isinstance(img, tuple) and len(img) == 2 and isinstance(img[0], np.ndarray):
                prepared.append(img)
            else:
                prepared.append(image_patches(resize_image(img)))

        groups: dict[tuple[int, int], list[int]] = {}
        for idx, (_, grid) in enumerate(prepared):
            groups.setdefault(grid, []).append(idx)

        out: list[Any] = [None] * len(images)
        for (rows, cols), indices in groups.items():
            m = (rows * cols) // (MERGE * MERGE)
            ids = self.wrapped_ids("<|vision_start|>", "<|image_pad|>", m, "<|vision_end|>")
            where = np.flatnonzero(ids == self.image_token_id)
            img_slice = slice(int(where[0]), int(where[-1]) + 1)
            pos_single = photo_positions(ids, self.image_token_id, (rows, cols))  # (3, L)
            prefix_ids = mx.array(ids[: img_slice.start], dtype=mx.int32)
            suffix_ids = mx.array(ids[img_slice.stop :], dtype=mx.int32)
            prefix_emb = self.model.language_model.embed_tokens(prefix_ids)
            suffix_emb = self.model.language_model.embed_tokens(suffix_ids)

            for start in range(0, len(indices), max_batch):
                chunk_idx = indices[start : start + max_batch]
                bsz = len(chunk_idx)
                batch_patches = np.stack([prepared[i][0] for i in chunk_idx], axis=0)
                patches_mx = mx.array(batch_patches).astype(self.compute_dtype)
                merged, deepstack = self.model.visual(patches_mx, rows, cols)
                merged = merged.astype(prefix_emb.dtype)
                pre = mx.broadcast_to(prefix_emb[None, :, :], (bsz, prefix_emb.shape[0], prefix_emb.shape[1]))
                suf = mx.broadcast_to(suffix_emb[None, :, :], (bsz, suffix_emb.shape[0], suffix_emb.shape[1]))
                embeds = mx.concatenate([pre, merged, suf], axis=1)
                pos_batch = np.broadcast_to(pos_single[:, None, :], (3, bsz, len(ids)))
                pooled = self.model.language_model(
                    embeds,
                    attention_mask=None,
                    positions_3d=pos_batch,
                    deepstack_slice=img_slice,
                    deepstack_embeds=deepstack,
                )
                mx.eval(pooled)
                np_pooled = np.asarray(pooled, dtype=np.float32)
                for idx_out, vec in zip(chunk_idx, np_pooled):
                    out[idx_out] = vec
        return out

    def encode_image(self, image: Any) -> np.ndarray:
        return self.encode_images([image])[0]

    # ── Audio encoding (dynamic length + GPU window batching) ───────────

    def encode_audios(self, items: list[tuple[np.ndarray, int]], max_windows_per_batch: int = 4) -> list[np.ndarray]:
        """Batch-encode a list of (samples, sample_rate) audio clips (or precomputed log-mel arrays)."""
        import mlx.core as mx

        if not items:
            return []
        window_frames = AUDIO_SECONDS * AUDIO_RATE // HOP  # 3000 frames
        all_windows: list[tuple[int, np.ndarray]] = []
        for idx, item in enumerate(items):
            if isinstance(item, np.ndarray) and item.ndim == 2 and item.shape[0] == 128:
                feats = item
            else:
                samples, rate = item
                feats = audio_features(samples, rate, self.mel_filters)
            parts = [feats[:, s : s + window_frames] for s in range(0, max(feats.shape[1], 1), window_frames)]
            parts = [p for p in parts if p.shape[1] > 0]
            if not parts:
                raise ValueError("This recording is too short to read.")
            for p in parts:
                all_windows.append((idx, p))

        # Group windows of equal frame count so batches run with zero attention masking
        per_item: dict[int, list[np.ndarray]] = {}
        order = sorted(range(len(all_windows)), key=lambda k: all_windows[k][1].shape[1])
        for start in range(0, len(order), max_windows_per_batch):
            batch_keys = order[start : start + max_windows_per_batch]
            mels = [all_windows[k][1] for k in batch_keys]
            audio_h, counts = self.model.audio_tower.encode_windows(mels, self.compute_dtype)

            # Group by token count (e.g. all full 30s windows have count == 375!)
            by_count: dict[int, list[int]] = {}
            for local_i, c in enumerate(counts):
                by_count.setdefault(c, []).append(local_i)

            for count, local_indices in by_count.items():
                ids = self.wrapped_ids("<|audio_start|>", "<|audio_pad|>", count, "<|audio_end|>")
                where = np.flatnonzero(ids == self.audio_token_id)
                aud_slice = slice(int(where[0]), int(where[-1]) + 1)
                prefix_emb = self.model.language_model.embed_tokens(mx.array(ids[: aud_slice.start], dtype=mx.int32))
                suffix_emb = self.model.language_model.embed_tokens(mx.array(ids[aud_slice.stop :], dtype=mx.int32))
                bsz = len(local_indices)
                sel = mx.stack([audio_h[i, :count, :] for i in local_indices], axis=0).astype(prefix_emb.dtype)
                pre = mx.broadcast_to(prefix_emb[None, :, :], (bsz, prefix_emb.shape[0], prefix_emb.shape[1]))
                suf = mx.broadcast_to(suffix_emb[None, :, :], (bsz, suffix_emb.shape[0], suffix_emb.shape[1]))
                embeds = mx.concatenate([pre, sel, suf], axis=1)
                pooled = self.model.language_model(embeds, attention_mask=None)
                mx.eval(pooled)
                np_pooled = np.asarray(pooled, dtype=np.float32)
                for local_i, vec in zip(local_indices, np_pooled):
                    item_idx = all_windows[batch_keys[local_i]][0]
                    per_item.setdefault(item_idx, []).append(vec)

        out: list[np.ndarray] = []
        for idx in range(len(items)):
            found = per_item[idx]
            if len(found) == 1:
                out.append(found[0])
            else:
                normed = [v / max(float(np.linalg.norm(v)), 1e-12) for v in found]
                out.append(np.mean(normed, axis=0).astype(np.float32))
        return out

    def encode_audio(self, samples: np.ndarray, rate: int) -> np.ndarray:
        return self.encode_audios([(samples, rate)])[0]

    # ── Self-check ──────────────────────────────────────────────────────

    def self_check(self) -> float:
        """Validates embeddings against published reference vectors (if present) or runs a fast smoke check."""
        check = self.manifest.get("check")
        if check and (self.folder / check["vectors"]).is_file():
            from PIL import Image
            found = self.encode_texts(check["texts"])
            found += self.encode_images([Image.open(self.folder / p) for p in check["images"]])
            found.append(self.encode_audio(np.load(self.folder / check["audio"]), AUDIO_RATE))
            want = np.load(self.folder / check["vectors"]).astype(np.float64)
            got = np.asarray(found, dtype=np.float64)
            got /= np.linalg.norm(got, axis=1, keepdims=True)
            return float((got * want).sum(1).min())
        # Smoke check when running straight from the upstream HuggingFace repo without check assets
        vec = self.encode_texts(["DocuFind health check"])[0]
        if vec.shape != (HIDDEN,) or not np.isfinite(vec).all() or float(np.linalg.norm(vec)) <= 0:
            raise ValueError("Model health check produced invalid embeddings.")
        return 1.0
