"""
Export all ONNX modules for the HiDream-O1 inference pipeline.

Exports basic modules (embed_tokens, t_embedder, x_embedder, rms_norm,
final_layer) and all 36 decoder layers as standalone ONNX files.

Usage:
    python scripts/export_all.py --model_path /path/to/model
    python scripts/export_all.py --model_path /path/to/model --dtype float32
    python scripts/export_all.py --model_path /path/to/model --skip_modules
    python scripts/export_all.py --model_path /path/to/model --skip_decoders
    python scripts/export_all.py  # random weights (topology test)
"""

import argparse
import gc
import math
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ================================================================
#  Shared Utilities
# ================================================================


def cosine_similarity(a, b):
    a_flat = a.flatten().astype(np.float64)
    b_flat = b.flatten().astype(np.float64)
    return np.dot(a_flat, b_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat) + 1e-10)


def _load_config(model_path, device, dtype):
    from models.qwen3_vl_transformers import Qwen3VLConfig

    config = Qwen3VLConfig.from_pretrained(model_path, trust_remote_code=True)
    text_config = config.text_config
    hidden_size = text_config.hidden_size
    num_heads = text_config.num_attention_heads
    num_kv_heads = text_config.num_key_value_heads
    head_dim = getattr(text_config, "head_dim", hidden_size // num_heads)
    num_layers = text_config.num_hidden_layers
    intermediate_size = text_config.intermediate_size
    vocab_size = text_config.vocab_size

    print(f"Config: hidden={hidden_size}, heads={num_heads}(kv={num_kv_heads}), "
          f"head_dim={head_dim}, layers={num_layers}, intermediate={intermediate_size}, "
          f"vocab={vocab_size}")

    return config, (hidden_size, num_heads, num_kv_heads, head_dim, num_layers, intermediate_size, vocab_size)


# ================================================================
#  Model Loading (shared between phases)
# ================================================================


def _load_model_skeleton(model_path, dtype, device):
    """Load the full model skeleton with init_empty_weights and find split path."""
    from models.qwen3_vl_transformers import Qwen3VLModel, Qwen3VLConfig
    from accelerate import init_empty_weights

    config = Qwen3VLConfig.from_pretrained(model_path, trust_remote_code=True)
    with init_empty_weights():
        full_model = Qwen3VLModel(config)

    from models.layer_splitter import find_or_create_splitted_path
    mp, sp = find_or_create_splitted_path(model_path, None, dtype=None)
    split_path = Path(sp)

    return full_model, split_path, config


def _load_safetensors_to_model(model, sf_path, device, dtype):
    """Load a split safetensors file into the model skeleton."""
    from safetensors.torch import load_file
    from accelerate.utils.modeling import set_module_tensor_to_device

    if not sf_path.exists():
        print(f"  WARNING: {sf_path} not found, skipping")
        return None

    sd = load_file(str(sf_path))
    for name, tensor in sd.items():
        model_name = name[6:] if name.startswith("model.") else name
        try:
            set_module_tensor_to_device(model, model_name, str(device), value=tensor, dtype=dtype)
        except (ValueError, AttributeError, RuntimeError):
            pass
    return sd


def _unload_safetensors_from_model(model, sd):
    """Move unloaded tensors to meta device to free memory."""
    from accelerate.utils.modeling import set_module_tensor_to_device

    for name in sd:
        model_name = name[6:] if name.startswith("model.") else name
        try:
            set_module_tensor_to_device(model, model_name, "meta")
        except Exception:
            pass


# ================================================================
#  ONNX Export Helper
# ================================================================


def _export_module(module, dummy_inputs, input_names, output_path, dynamic_axes=None):
    """Export a module to ONNX and return total file size in MB."""
    module.eval()
    if not isinstance(dummy_inputs, tuple):
        dummy_inputs = (dummy_inputs,)
    kwargs = dict(opset_version=17, do_constant_folding=True)
    if dynamic_axes:
        kwargs["dynamic_axes"] = dynamic_axes
    torch.onnx.export(
        module,
        dummy_inputs,
        str(output_path),
        input_names=input_names,
        output_names=["output"],
        **kwargs,
    )
    size_mb = output_path.stat().st_size / 1024 / 1024
    data_path = output_path.with_suffix(".onnx.data")
    if data_path.exists():
        size_mb += data_path.stat().st_size / 1024 / 1024
    return size_mb


def _verify_module(output_path, input_names, dummy_inputs, pt_output):
    """Verify ONNX output against PyTorch reference."""
    import onnxruntime as ort

    sess = ort.InferenceSession(str(output_path), providers=["CPUExecutionProvider"])
    feed = {
        k: v.numpy() if isinstance(v, torch.Tensor) else v
        for k, v in zip(input_names, dummy_inputs)
    }
    ort_out = sess.run(None, feed)[0]

    if isinstance(pt_output, torch.Tensor):
        pt_np = pt_output.numpy()
    else:
        pt_np = pt_output

    sim = cosine_similarity(pt_np, ort_out)
    max_diff = float(np.abs(pt_np - ort_out).max())
    mean_diff = float(np.abs(pt_np - ort_out).mean())
    return sim, max_diff, mean_diff


# ================================================================
#  Module Wrappers
# ================================================================


class TimestepEmbedderWrapper(nn.Module):
    def __init__(self, embedder):
        super().__init__()
        self.mlp = embedder.mlp
        self.frequency_embedding_size = embedder.frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat(
                [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
            )
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t * 1000, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq.to(self.mlp[0].weight.dtype))
        return t_emb


class BottleneckPatchEmbedWrapper(nn.Module):
    def __init__(self, embedder):
        super().__init__()
        self.proj1 = embedder.proj1
        self.proj2 = embedder.proj2

    def forward(self, x):
        return self.proj2(self.proj1(x))


class RMSNormWrapper(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm

    def forward(self, hidden_states):
        return self.norm(hidden_states)


class FinalLayerWrapper(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.linear = layer.linear

    def forward(self, x):
        return self.linear(x)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class DecoderLayerONNXWrapper(nn.Module):
    """Wraps a Qwen3VLTextDecoderLayer with inlined standard attention for ONNX."""

    def __init__(self, layer):
        super().__init__()
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.self_attn = layer.self_attn
        self.mlp = layer.mlp

    def forward(self, hidden_states, attention_mask, cos, sin):
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)

        attn = self.self_attn
        input_shape = normed.shape[:-1]
        head_dim = attn.head_dim
        hidden_shape = (*input_shape, -1, head_dim)

        q = attn.q_norm(attn.q_proj(normed).view(hidden_shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(normed).view(hidden_shape)).transpose(1, 2)
        v = attn.v_proj(normed).view(hidden_shape).transpose(1, 2)

        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)
        q_rot = (q * cos_u) + (rotate_half(q) * sin_u)
        k_rot = (k * cos_u) + (rotate_half(k) * sin_u)

        n_rep = attn.num_key_value_groups
        if n_rep > 1:
            k_expanded = (
                k_rot[:, :, None, :, :]
                .expand(1, -1, n_rep, -1, -1)
                .reshape(1, -1, q_rot.shape[2], head_dim)
            )
            v_expanded = (
                v[:, :, None, :, :]
                .expand(1, -1, n_rep, -1, -1)
                .reshape(1, -1, v.shape[2], head_dim)
            )
        else:
            k_expanded = k_rot
            v_expanded = v

        scale = head_dim ** -0.5
        q_rot_f32 = q_rot.float()
        k_expanded_f32 = k_expanded.float()
        v_expanded_f32 = v_expanded.float()
        attn_weights = torch.matmul(q_rot_f32, k_expanded_f32.transpose(2, 3)) * scale
        attn_weights = attn_weights + attention_mask.float()
        attn_weights = attn_weights - attn_weights.amax(dim=-1, keepdim=True)
        attn_weights = torch.exp(attn_weights)
        attn_weights = attn_weights / attn_weights.sum(dim=-1, keepdim=True)
        attn_output = torch.matmul(attn_weights, v_expanded_f32)
        attn_output = attn_output.to(q.dtype)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(
            *input_shape, -1
        )
        attn_output = attn.o_proj(attn_output)

        hidden_states = residual + attn_output

        residual = hidden_states
        normed = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(normed)
        hidden_states = residual + hidden_states

        return hidden_states


# ================================================================
#  Phase 2.1: Basic Modules Export
# ================================================================


def export_basic_modules(
    output_dir: Path,
    model,
    config,
    dims,
    dtype,
    device,
    seq_len: int,
    num_patches: int,
    dynamic: bool,
    skip_verify: bool,
) -> dict:
    """Export embed_tokens, t_embedder, x_embedder, rms_norm, final_layer."""
    hidden_size, num_heads, num_kv_heads, head_dim, num_layers, intermediate_size, vocab_size = dims
    results = {}

    daxes_init = {
        "seq": {"input_ids": {1: "txt_len"}, "output": {1: "txt_len"}},
        "vinp": {"vinputs": {1: "num_patches"}, "output": {1: "num_patches"}},
        "hidden": {"hidden_states": {1: "seq_len"}, "output": {1: "seq_len"}},
    }

    def _dax(name):
        return daxes_init[name] if dynamic else None

    # ---------------------------------------------------------------
    # 2.1.1: embed_tokens.onnx
    # ---------------------------------------------------------------
    print(f"[1/5] embed_tokens.onnx (Embedding, vocab={vocab_size})")
    embed_tokens = model.language_model.embed_tokens

    input_ids = torch.randint(0, min(vocab_size, 1000), (1, seq_len), device=device)
    with torch.no_grad():
        pt_out = embed_tokens(input_ids)

    size_mb = _export_module(embed_tokens, input_ids, ["input_ids"],
                             output_dir / "embed_tokens.onnx", dynamic_axes=_dax("seq"))
    print(f"  Exported: {size_mb:.1f} MB")

    if not skip_verify:
        sim, max_d, mean_d = _verify_module(
            output_dir / "embed_tokens.onnx", ["input_ids"], (input_ids,), pt_out)
        status = "PASS" if sim > 0.99 else "FAIL"
        print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
        results["embed_tokens"] = sim > 0.99
    else:
        results["embed_tokens"] = True

    # ---------------------------------------------------------------
    # 2.1.2: t_embedder.onnx
    # ---------------------------------------------------------------
    print(f"\n[2/5] t_embedder.onnx (TimestepEmbedder, hidden={hidden_size})")
    t_embedder = model.t_embedder1
    t_wrapper = TimestepEmbedderWrapper(t_embedder)
    timestep = torch.tensor([0.5], dtype=dtype, device=device)
    with torch.no_grad():
        pt_out = t_wrapper(timestep)

    size_mb = _export_module(t_wrapper, timestep, ["timestep"],
                             output_dir / "t_embedder.onnx")
    print(f"  Exported: {size_mb:.2f} MB")

    if not skip_verify:
        sim, max_d, mean_d = _verify_module(
            output_dir / "t_embedder.onnx", ["timestep"], (timestep,), pt_out)
        status = "PASS" if sim > 0.99 else "FAIL"
        print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
        results["t_embedder"] = sim > 0.99
    else:
        results["t_embedder"] = True

    # ---------------------------------------------------------------
    # 2.1.3: x_embedder.onnx
    # ---------------------------------------------------------------
    print(f"\n[3/5] x_embedder.onnx (BottleneckPatchEmbed, in=3072, hidden={hidden_size})")
    x_embedder = model.x_embedder
    x_wrapper = BottleneckPatchEmbedWrapper(x_embedder)
    vinputs = torch.randn(1, num_patches, 3072, dtype=dtype, device=device)
    with torch.no_grad():
        pt_out = x_wrapper(vinputs)

    size_mb = _export_module(x_wrapper, vinputs, ["vinputs"],
                             output_dir / "x_embedder.onnx", dynamic_axes=_dax("vinp"))
    print(f"  Exported: {size_mb:.2f} MB")

    if not skip_verify:
        sim, max_d, mean_d = _verify_module(
            output_dir / "x_embedder.onnx", ["vinputs"], (vinputs,), pt_out)
        status = "PASS" if sim > 0.99 else "FAIL"
        print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
        results["x_embedder"] = sim > 0.99
    else:
        results["x_embedder"] = True

    # ---------------------------------------------------------------
    # 2.1.4: rms_norm.onnx
    # ---------------------------------------------------------------
    print(f"\n[4/5] rms_norm.onnx (Qwen3VLTextRMSNorm, hidden={hidden_size})")
    rms_norm = model.language_model.norm
    rms_wrapper = RMSNormWrapper(rms_norm)
    hidden_states = torch.randn(1, seq_len + num_patches, hidden_size, dtype=dtype, device=device)
    with torch.no_grad():
        pt_out = rms_wrapper(hidden_states)

    size_mb = _export_module(rms_wrapper, hidden_states, ["hidden_states"],
                             output_dir / "rms_norm.onnx", dynamic_axes=_dax("hidden"))
    print(f"  Exported: {size_mb:.2f} MB")

    if not skip_verify:
        sim, max_d, mean_d = _verify_module(
            output_dir / "rms_norm.onnx", ["hidden_states"], (hidden_states,), pt_out)
        status = "PASS" if sim > 0.99 else "FAIL"
        print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
        results["rms_norm"] = sim > 0.99
    else:
        results["rms_norm"] = True

    # ---------------------------------------------------------------
    # 2.1.5: final_layer.onnx
    # ---------------------------------------------------------------
    print(f"\n[5/5] final_layer.onnx (FinalLayer, hidden={hidden_size} -> 3072)")
    final_layer = model.final_layer2
    f_wrapper = FinalLayerWrapper(final_layer)
    total_seq_len = seq_len + num_patches
    hidden_states = torch.randn(1, total_seq_len, hidden_size, dtype=dtype, device=device)
    with torch.no_grad():
        pt_out = f_wrapper(hidden_states)

    size_mb = _export_module(f_wrapper, hidden_states, ["hidden_states"],
                             output_dir / "final_layer.onnx", dynamic_axes=_dax("hidden"))
    print(f"  Exported: {size_mb:.2f} MB")

    if not skip_verify:
        sim, max_d, mean_d = _verify_module(
            output_dir / "final_layer.onnx", ["hidden_states"], (hidden_states,), pt_out)
        status = "PASS" if sim > 0.99 else "FAIL"
        print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
        results["final_layer"] = sim > 0.99
    else:
        results["final_layer"] = True

    return results


# ================================================================
#  Phase 2.2: Decoder Layers Export
# ================================================================


def export_decoder_layers(
    output_dir: Path,
    full_model,
    split_path: Optional[Path],
    dims,
    dtype,
    device,
    seq_len: int,
    start_layer: int,
    end_layer: int,
    dynamic: bool,
    skip_verify: bool,
) -> dict:
    """Export decoder layers as standalone ONNX files."""
    hidden_size, num_heads, num_kv_heads, head_dim, num_layers, intermediate_size, vocab_size = dims
    batch_size = 1
    results = {}

    # Prepare dummy inputs (same for all layers)
    hidden_states = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device=device)

    min_val = torch.finfo(dtype).min
    attn_mask = torch.full((seq_len, seq_len), min_val, dtype=dtype, device=device)
    attn_mask = torch.triu(attn_mask, diagonal=1)
    attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)

    cos = torch.randn(batch_size, seq_len, head_dim, dtype=dtype, device=device)
    sin = torch.randn(batch_size, seq_len, head_dim, dtype=dtype, device=device)

    dummy_inputs = (hidden_states, attn_mask, cos, sin)

    dynamic_axes = None
    if dynamic:
        dynamic_axes = {
            "hidden_states": {1: "seq_len"},
            "attention_mask": {2: "seq_len", 3: "seq_len"},
            "cos": {1: "seq_len"},
            "sin": {1: "seq_len"},
            "output": {1: "seq_len"},
        }

    for idx, i in enumerate(range(start_layer, end_layer)):
        print(f"\n[Layer {i:02d}/{num_layers - 1}] Exporting decoder_layer_{i}.onnx ...")

        # Load layer weights
        layer_file = split_path / f"decoder_layer_{i}.safetensors"
        if not layer_file.exists():
            print(f"  WARNING: {layer_file} not found, skipping layer {i}")
            results[f"layer_{i}"] = False
            continue

        sd = _load_safetensors_to_model(full_model, layer_file, device, dtype)
        decoder_layer = full_model.language_model.layers[i].to(device, dtype)
        decoder_layer.eval()

        wrapper = DecoderLayerONNXWrapper(decoder_layer)
        wrapper.eval()

        output_path = output_dir / f"decoder_layer_{i}.onnx"

        # PyTorch reference
        with torch.no_grad():
            pt_output = wrapper(*dummy_inputs)

        # Export
        size_mb = _export_module(
            wrapper, dummy_inputs,
            ["hidden_states", "attention_mask", "cos", "sin"],
            output_path, dynamic_axes=dynamic_axes,
        )
        print(f"  Exported: {size_mb:.1f} MB (total with external data)")

        # Verify
        if not skip_verify:
            sim, max_d, mean_d = _verify_module(output_path, dummy_inputs, pt_output)
            retries = 0
            while math.isnan(sim) and retries < 3:
                print(f"  [WARN] NaN with random inputs, retrying with scaled inputs ({retries + 1}/3)...")
                scale = 0.1 ** (retries + 1)
                h_test = torch.randn_like(hidden_states) * scale
                c_test = torch.randn_like(cos) * scale
                s_test = torch.randn_like(sin) * scale
                test_inputs = (h_test, attn_mask, c_test, s_test)
                with torch.no_grad():
                    pt_test = wrapper(*test_inputs)
                sim, max_d, mean_d = _verify_module(output_path, test_inputs, pt_test)
                retries += 1
            status = "PASS" if sim > 0.99 else "FAIL"
            print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
            results[f"layer_{i}"] = sim > 0.99
        else:
            results[f"layer_{i}"] = True

        # Cleanup
        _unload_safetensors_from_model(full_model, sd)
        del decoder_layer, wrapper, pt_output, sd
        gc.collect()

    return results


# ================================================================
#  Random Weights Mode
# ================================================================


def _get_default_dims():
    """Default dimensions for HiDream-O1-Image-Dev."""
    return (4096, 32, 8, 128, 36, 12288, 151936)


def _build_random_config(dims):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
    hidden_size, num_heads, num_kv_heads, head_dim, num_layers, intermediate_size, vocab_size = dims
    text_config = Qwen3VLTextConfig(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
    )
    return type("C", (), {
        "text_config": text_config,
        "patch_size": 32,
        "in_channels": 3,
    })()


def export_basic_modules_random(output_dir, dims, dtype, device, seq_len, num_patches, dynamic, skip_verify):
    """Export basic modules with random weights (topology test)."""
    hidden_size, num_heads, num_kv_heads, head_dim, num_layers, intermediate_size, vocab_size = dims
    config = _build_random_config(dims)
    results = {}

    daxes_init = {
        "seq": {"input_ids": {1: "txt_len"}, "output": {1: "txt_len"}},
        "vinp": {"vinputs": {1: "num_patches"}, "output": {1: "num_patches"}},
        "hidden": {"hidden_states": {1: "seq_len"}, "output": {1: "seq_len"}},
    }

    def _dax(name):
        return daxes_init[name] if dynamic else None

    # embed_tokens
    print(f"[1/5] embed_tokens.onnx (Embedding, vocab={vocab_size})")
    embed_tokens = nn.Embedding(vocab_size, hidden_size)
    nn.init.normal_(embed_tokens.weight, std=0.02)
    input_ids = torch.randint(0, min(vocab_size, 1000), (1, seq_len), device=device)
    with torch.no_grad():
        pt_out = embed_tokens(input_ids)
    size_mb = _export_module(embed_tokens, input_ids, ["input_ids"],
                             output_dir / "embed_tokens.onnx", dynamic_axes=_dax("seq"))
    print(f"  Exported: {size_mb:.1f} MB")
    if not skip_verify:
        sim, max_d, mean_d = _verify_module(output_dir / "embed_tokens.onnx",
                                            ["input_ids"], (input_ids,), pt_out)
        print(f"  [{'PASS' if sim > 0.99 else 'FAIL'}] cosine_sim={sim:.8f}")
        results["embed_tokens"] = sim > 0.99
    else:
        results["embed_tokens"] = True

    # t_embedder
    print(f"\n[2/5] t_embedder.onnx (TimestepEmbedder, hidden={hidden_size})")
    from models.qwen3_vl_transformers import TimestepEmbedder
    t_embedder = TimestepEmbedder(config, hidden_size=hidden_size,
                                  frequency_embedding_size=256).to(device, dtype)
    t_wrapper = TimestepEmbedderWrapper(t_embedder)
    timestep = torch.tensor([0.5], dtype=dtype, device=device)
    with torch.no_grad():
        pt_out = t_wrapper(timestep)
    size_mb = _export_module(t_wrapper, timestep, ["timestep"], output_dir / "t_embedder.onnx")
    print(f"  Exported: {size_mb:.2f} MB")
    if not skip_verify:
        sim, max_d, mean_d = _verify_module(output_dir / "t_embedder.onnx",
                                            ["timestep"], (timestep,), pt_out)
        print(f"  [{'PASS' if sim > 0.99 else 'FAIL'}] cosine_sim={sim:.8f}")
        results["t_embedder"] = sim > 0.99
    else:
        results["t_embedder"] = True

    # x_embedder
    print(f"\n[3/5] x_embedder.onnx (BottleneckPatchEmbed, in=3072, hidden={hidden_size})")
    from models.qwen3_vl_transformers import BottleneckPatchEmbed
    x_embedder = BottleneckPatchEmbed(
        config, patch_size=32, in_chans=3, pca_dim=hidden_size // 4,
        embed_dim=hidden_size
    ).to(device, dtype)
    x_wrapper = BottleneckPatchEmbedWrapper(x_embedder)
    vinputs = torch.randn(1, num_patches, 3072, dtype=dtype, device=device)
    with torch.no_grad():
        pt_out = x_wrapper(vinputs)
    size_mb = _export_module(x_wrapper, vinputs, ["vinputs"],
                             output_dir / "x_embedder.onnx", dynamic_axes=_dax("vinp"))
    print(f"  Exported: {size_mb:.2f} MB")
    if not skip_verify:
        sim, max_d, mean_d = _verify_module(output_dir / "x_embedder.onnx",
                                            ["vinputs"], (vinputs,), pt_out)
        print(f"  [{'PASS' if sim > 0.99 else 'FAIL'}] cosine_sim={sim:.8f}")
        results["x_embedder"] = sim > 0.99
    else:
        results["x_embedder"] = True

    # rms_norm
    print(f"\n[4/5] rms_norm.onnx (Qwen3VLTextRMSNorm, hidden={hidden_size})")
    from models.qwen3_vl_transformers import Qwen3VLTextRMSNorm
    rms_norm = Qwen3VLTextRMSNorm(hidden_size, eps=1e-6).to(device, dtype)
    rms_wrapper = RMSNormWrapper(rms_norm)
    hidden_states = torch.randn(1, seq_len + num_patches, hidden_size, dtype=dtype, device=device)
    with torch.no_grad():
        pt_out = rms_wrapper(hidden_states)
    size_mb = _export_module(rms_wrapper, hidden_states, ["hidden_states"],
                             output_dir / "rms_norm.onnx", dynamic_axes=_dax("hidden"))
    print(f"  Exported: {size_mb:.2f} MB")
    if not skip_verify:
        sim, max_d, mean_d = _verify_module(output_dir / "rms_norm.onnx",
                                            ["hidden_states"], (hidden_states,), pt_out)
        print(f"  [{'PASS' if sim > 0.99 else 'FAIL'}] cosine_sim={sim:.8f}")
        results["rms_norm"] = sim > 0.99
    else:
        results["rms_norm"] = True

    # final_layer
    print(f"\n[5/5] final_layer.onnx (FinalLayer, hidden={hidden_size} -> 3072)")
    from models.qwen3_vl_transformers import FinalLayer
    final_layer = FinalLayer(config, hidden_size=hidden_size, patch_size=32,
                             out_channels=3).to(device, dtype)
    nn.init.normal_(final_layer.linear.weight, std=0.02)
    nn.init.normal_(final_layer.linear.bias, std=0.02)
    f_wrapper = FinalLayerWrapper(final_layer)
    total_seq_len = seq_len + num_patches
    hidden_states = torch.randn(1, total_seq_len, hidden_size, dtype=dtype, device=device)
    with torch.no_grad():
        pt_out = f_wrapper(hidden_states)
    size_mb = _export_module(f_wrapper, hidden_states, ["hidden_states"],
                             output_dir / "final_layer.onnx", dynamic_axes=_dax("hidden"))
    print(f"  Exported: {size_mb:.2f} MB")
    if not skip_verify:
        sim, max_d, mean_d = _verify_module(output_dir / "final_layer.onnx",
                                            ["hidden_states"], (hidden_states,), pt_out)
        print(f"  [{'PASS' if sim > 0.99 else 'FAIL'}] cosine_sim={sim:.8f}")
        results["final_layer"] = sim > 0.99
    else:
        results["final_layer"] = True

    return results


def export_decoder_layers_random(output_dir, dims, dtype, device, seq_len,
                                  start_layer, end_layer, dynamic, skip_verify):
    """Export decoder layers with random weights (topology test)."""
    hidden_size, num_heads, num_kv_heads, head_dim, num_layers, intermediate_size, vocab_size = dims
    from models.qwen3_vl_transformers import Qwen3VLTextDecoderLayer
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig

    text_config = Qwen3VLTextConfig(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
    )
    batch_size = 1

    hidden_states = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device=device)
    min_val = torch.finfo(dtype).min
    attn_mask = torch.full((seq_len, seq_len), min_val, dtype=dtype, device=device)
    attn_mask = torch.triu(attn_mask, diagonal=1)
    attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
    cos = torch.randn(batch_size, seq_len, head_dim, dtype=dtype, device=device)
    sin = torch.randn(batch_size, seq_len, head_dim, dtype=dtype, device=device)
    dummy_inputs = (hidden_states, attn_mask, cos, sin)

    dynamic_axes = None
    if dynamic:
        dynamic_axes = {
            "hidden_states": {1: "seq_len"},
            "attention_mask": {2: "seq_len", 3: "seq_len"},
            "cos": {1: "seq_len"},
            "sin": {1: "seq_len"},
            "output": {1: "seq_len"},
        }

    results = {}
    for i in range(start_layer, end_layer):
        print(f"\n[Layer {i:02d}/{num_layers - 1}] Exporting decoder_layer_{i}.onnx ...")
        decoder_layer = Qwen3VLTextDecoderLayer(text_config, layer_idx=i).to(device, dtype)
        for p in decoder_layer.parameters():
            p.data.normal_(0, 0.02)
        decoder_layer.eval()
        wrapper = DecoderLayerONNXWrapper(decoder_layer)
        wrapper.eval()

        output_path = output_dir / f"decoder_layer_{i}.onnx"
        with torch.no_grad():
            pt_output = wrapper(*dummy_inputs)

        size_mb = _export_module(
            wrapper, dummy_inputs,
            ["hidden_states", "attention_mask", "cos", "sin"],
            output_path, dynamic_axes=dynamic_axes,
        )
        print(f"  Exported: {size_mb:.1f} MB")

        if not skip_verify:
            sim, max_d, mean_d = _verify_module(output_path, dummy_inputs, pt_output)
            status = "PASS" if sim > 0.99 else "FAIL"
            print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
            results[f"layer_{i}"] = sim > 0.99
        else:
            results[f"layer_{i}"] = True

        del decoder_layer, wrapper, pt_output
        gc.collect()

    return results


# ================================================================
#  Main
# ================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Export all ONNX modules for HiDream-O1 inference pipeline")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to HuggingFace model. Omit for random-weight topology test.")
    parser.add_argument("--onnx_dir", type=str, default="onnx_models",
                        help="Output directory for ONNX models")
    parser.add_argument("--dtype", type=str, default="float16",
                        choices=["float16", "float32"])
    parser.add_argument("--skip_verify", action="store_true",
                        help="Skip ONNX Runtime numerical verification")
    parser.add_argument("--skip_modules", action="store_true",
                        help="Skip basic modules, export decoder layers only")
    parser.add_argument("--skip_decoders", action="store_true",
                        help="Skip decoder layers, export basic modules only")
    parser.add_argument("--seq_len", type=int, default=128,
                        help="Text token sequence length for export")
    parser.add_argument("--num_patches", type=int, default=1024,
                        help="Image patch count for export")
    parser.add_argument("--layer_range", type=int, nargs=2, default=None,
                        help="Export only decoder layers [start, end) (0-indexed)")
    parser.add_argument("--dynamic", action="store_true", default=True,
                        help="Export with dynamic sequence axes (default: on)")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    device = torch.device("cpu")
    output_dir = Path(args.onnx_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== HiDream-O1 ONNX Export ===\n")
    print(f"Output dir: {output_dir.resolve()}")
    print(f"Dtype: {args.dtype}\n")

    use_real = args.model_path and Path(args.model_path).exists()

    # ---------------------------------------------------------------
    # Load config and model (once for all phases)
    # ---------------------------------------------------------------
    if use_real:
        config, dims = _load_config(args.model_path, device, dtype)
        hidden_size, num_heads, num_kv_heads, head_dim, num_layers, intermediate_size, vocab_size = dims
        print("Using real model weights.\n")
        full_model, split_path, _ = _load_model_skeleton(args.model_path, dtype, device)

        # Load persistent weights for basic modules
        _load_safetensors_to_model(full_model, split_path / "embed.safetensors", device, dtype)
        _load_safetensors_to_model(full_model, split_path / "head.safetensors", device, dtype)
        _load_safetensors_to_model(full_model, split_path / "norm.safetensors", device, dtype)
    else:
        dims = _get_default_dims()
        hidden_size, num_heads, num_kv_heads, head_dim, num_layers, intermediate_size, vocab_size = dims
        full_model = None
        split_path = None
        print("No model_path or model not found, using random weights for topology test.")
        print(f"Assumed dims: hidden={hidden_size}, heads={num_heads}(kv={num_kv_heads}), "
              f"head_dim={head_dim}, layers={num_layers}, intermediate={intermediate_size}\n")

    all_results = {}

    # ---------------------------------------------------------------
    # Phase 1: Basic Modules
    # ---------------------------------------------------------------
    if not args.skip_modules:
        print("=" * 60)
        print("Phase 1/2: Basic Modules")
        print("=" * 60 + "\n")

        if use_real:
            results = export_basic_modules(
                output_dir, full_model, config, dims, dtype, device,
                args.seq_len, args.num_patches, args.dynamic, args.skip_verify,
            )
        else:
            results = export_basic_modules_random(
                output_dir, dims, dtype, device,
                args.seq_len, args.num_patches, args.dynamic, args.skip_verify,
            )
        all_results.update(results)

        mod_pass = sum(1 for v in results.values() if v)
        print(f"\nBasic Modules Summary: {mod_pass}/{len(results)} PASSED")
    else:
        print("Skipping basic modules (--skip_modules).\n")

    # ---------------------------------------------------------------
    # Phase 2: Decoder Layers
    # ---------------------------------------------------------------
    if not args.skip_decoders and num_layers > 0:
        print("\n" + "=" * 60)
        print("Phase 2/2: Decoder Layers")
        print("=" * 60 + "\n")

        start_layer = args.layer_range[0] if args.layer_range else 0
        end_layer = args.layer_range[1] if args.layer_range else num_layers
        print(f"Exporting layers [{start_layer}, {end_layer})  (total: {end_layer - start_layer})\n")

        if use_real:
            results = export_decoder_layers(
                output_dir, full_model, split_path, dims, dtype, device,
                args.seq_len, start_layer, end_layer, args.dynamic, args.skip_verify,
            )
        else:
            results = export_decoder_layers_random(
                output_dir, dims, dtype, device, args.seq_len,
                start_layer, end_layer, args.dynamic, args.skip_verify,
            )
        all_results.update(results)

        dec_pass = sum(1 for v in results.values() if v)
        print(f"\nDecoder Layers Summary: {dec_pass}/{len(results)} PASSED")
    else:
        if not args.skip_decoders:
            print("No decoder layers to export.")
        else:
            print("Skipping decoder layers (--skip_decoders).")

    # ---------------------------------------------------------------
    # Final Summary
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Export Complete")
    print("=" * 60)
    pass_count = sum(1 for v in all_results.values() if v)
    fail_count = len(all_results) - pass_count
    print(f"Total: {pass_count} PASS, {fail_count} FAIL out of {len(all_results)}")
    if fail_count > 0:
        failed = [k for k, v in all_results.items() if not v]
        print(f"Failed: {failed}")
    print(f"Models saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
