"""
Numpy utilities for ONNX inference pipeline.

Functions replicate PyTorch computations that cannot be captured in the
exported ONNX graphs (MRoPE position embeddings, attention mask).
"""

import math
import numpy as np
from pathlib import Path


def cosine_similarity(a, b):
    a_flat = a.flatten().astype(np.float64)
    b_flat = b.flatten().astype(np.float64)
    return float(np.dot(a_flat, b_flat) /
                 (np.linalg.norm(a_flat) * np.linalg.norm(b_flat) + 1e-10))


def _compute_inv_freq(head_dim, theta=10000.0):
    half = head_dim // 2
    idx = np.arange(0, half, dtype=np.float32)
    freqs = 1.0 / (theta ** (idx / half))
    return freqs


def compute_mrope(position_ids, inv_freq, mrope_section, attention_scaling=1.0,
                  dtype=None):
    """Compute MRoPE cos/sin from position_ids.

    Replicates Qwen3VLTextRotaryEmbedding.forward.

    Args:
        position_ids: [3, 1, seq_len] int-like numpy array
        inv_freq: [head_dim // 2] float32 numpy array
        mrope_section: tuple of 3 ints, e.g. (24, 20, 20)
        attention_scaling: float scaling factor
        dtype: output dtype (default float16)

    Returns:
        cos: [1, seq_len, head_dim] float array
        sin: [1, seq_len, head_dim] float array
    """
    if dtype is None:
        dtype = np.float16

    position_ids = np.asarray(position_ids, dtype=np.float32)
    inv_freq = np.asarray(inv_freq, dtype=np.float32)

    # inv_freq_expanded: [3, 1, head_dim//2, 1]
    inv_freq_expanded = inv_freq[None, None, :, None].repeat(3, axis=0)
    inv_freq_expanded = np.broadcast_to(inv_freq_expanded,
                                        (3, position_ids.shape[1], inv_freq.shape[0], 1))

    # position_ids_expanded: [3, bs, 1, seq_len]
    position_ids_expanded = position_ids[:, :, None, :]

    # freqs: [3, bs, head_dim//2, seq_len]
    freqs = inv_freq_expanded @ position_ids_expanded
    freqs = freqs.transpose(0, 1, 3, 2)  # [3, bs, seq_len, head_dim//2]

    # apply_interleaved_mrope
    freqs_t = freqs[0].copy()
    for dim, offset in enumerate((1, 2), start=1):
        length = mrope_section[dim] * 3
        idx = slice(offset, length, 3)
        freqs_t[..., idx] = freqs[dim, ..., idx]

    # concat: [bs, seq_len, head_dim]
    emb = np.concatenate([freqs_t, freqs_t], axis=-1)

    emb_cos = np.cos(emb, dtype=np.float64) * attention_scaling
    emb_sin = np.sin(emb, dtype=np.float64) * attention_scaling

    cos = emb_cos.astype(dtype)
    sin = emb_sin.astype(dtype)

    return cos, sin


def build_attention_mask(token_types, total_seq_len, dtype=None):
    """Build 4D attention mask for standard (non-flash) attention.

    Replicates _run_decoder_standard_layer_by_layer mask construction.

    - Causal mask (upper triangular) for auto-regressive tokens
    - Gen tokens (token_types > 0) attend to everything (row = 0)

    Args:
        token_types: [1, total_seq_len] int/float array (0=AR, >0=gen)
        total_seq_len: int
        dtype: float dtype (default float16)

    Returns:
        mask: [1, 1, total_seq_len, total_seq_len] float array
              with very negative values in masked positions
    """
    if dtype is None:
        dtype = np.float16

    token_types = np.asarray(token_types)
    if token_types.ndim == 1:
        token_types = token_types[np.newaxis, :]

    min_val = np.finfo(dtype).min
    mask = np.full((total_seq_len, total_seq_len), min_val, dtype=dtype)
    mask = np.triu(mask, k=1)

    gen_positions = np.asarray(token_types[0], dtype=bool)
    mask[gen_positions, :] = 0

    return mask[np.newaxis, np.newaxis, :, :]


def load_rope_params(model_path):
    """Load RoPE parameters (inv_freq, mrope_section, attention_scaling).

    These are needed by compute_mrope() to produce cos/sin for the ONNX
    decoder layers.

    Args:
        model_path: path to HuggingFace model directory

    Returns:
        dict with keys: inv_freq (ndarray), mrope_section (tuple),
                        attention_scaling (float), head_dim (int)
    """
    import json
    import torch

    config_path = Path(model_path) / "config.json"
    with open(config_path) as f:
        config = json.load(f)

    tc = config.get("text_config", config)
    head_dim = tc.get("head_dim", tc["hidden_size"] // tc["num_attention_heads"])

    rope_scaling = tc.get("rope_scaling", {})
    mrope_section = tuple(rope_scaling.get("mrope_section", [24, 20, 20]))

    # Compute inv_freq matching Qwen3VLTextRotaryEmbedding
    theta = 10000.0
    half = head_dim // 2
    idx = np.arange(0, half, dtype=np.float64)
    inv_freq = (1.0 / (theta ** (idx / half))).astype(np.float32)

    # Try to load actual inv_freq from saved model buffers
    try:
        buf_path = Path(model_path) / "splitted_layers" / "embed.safetensors"
        if buf_path.exists():
            from safetensors.torch import load_file
            sd = load_file(str(buf_path))
            for k, v in sd.items():
                if "inv_freq" in k:
                    inv_freq = v.float().numpy()
                    break
    except Exception:
        pass

    attention_scaling = 1.0

    return {
        "inv_freq": inv_freq.astype(np.float32),
        "mrope_section": mrope_section,
        "attention_scaling": attention_scaling,
        "head_dim": head_dim,
    }


def rotate_half(x):
    """Rotate half the hidden dims of the input (numpy version).

    Used for reference / debugging; the DecoderLayerONNXWrapper handles
    RoPE internally so this is not needed during ONNX inference.
    """
    d = x.shape[-1] // 2
    x1 = x[..., :d]
    x2 = x[..., d:]
    return np.concatenate([-x2, x1], axis=-1)


def numpy_where(condition, x, y):
    """numpy equivalent of torch.where for batched tensors."""
    condition = np.asarray(condition)
    x = np.asarray(x)
    y = np.asarray(y)
    return np.where(condition, x, y)
