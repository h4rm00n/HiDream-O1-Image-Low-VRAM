"""
Phase 1 - Step 1.1: Single Decoder Layer ONNX Export + Verification

Exports one Qwen3VLTextDecoderLayer to ONNX with inlined standard attention
(no Flash Attention), then verifies numerical alignment with ONNX Runtime.

Usage:
    python scripts/export_decoder_layer.py --model_path /path/to/model
    python scripts/export_decoder_layer.py --model_path /path/to/model --layer_idx 0 --seq_len 128
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.qwen3_vl_transformers import (
    Qwen3VLConfig,
    Qwen3VLModel,
    Qwen3VLTextRMSNorm,
    apply_rotary_pos_emb,
)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class DecoderLayerONNXWrapper(nn.Module):
    """Wraps a decoder layer with inlined standard attention for ONNX export.

    Flattens the forward pass so that position_embeddings are passed as
    separate cos/sin tensors (not a tuple), and uses manual SDPA instead
    of the `attention_interface` dispatch which may reference Flash Attention.
    """

    def __init__(self, layer):
        super().__init__()
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.self_attn = layer.self_attn
        self.mlp = layer.mlp

    def forward(self, hidden_states, attention_mask, cos, sin):
        # 1. Self Attention
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)

        attn = self.self_attn
        input_shape = normed.shape[:-1]
        head_dim = attn.head_dim
        hidden_shape = (*input_shape, -1, head_dim)

        q = attn.q_norm(attn.q_proj(normed).view(hidden_shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(normed).view(hidden_shape)).transpose(1, 2)
        v = attn.v_proj(normed).view(hidden_shape).transpose(1, 2)

        # Apply RoPE
        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)
        q_rot = (q * cos_u) + (rotate_half(q) * sin_u)
        k_rot = (k * cos_u) + (rotate_half(k) * sin_u)

        # GQA repeat kv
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

        # Scaled dot-product attention
        scale = head_dim**-0.5
        # Compute attention in float32 to avoid fp16 overflow for large seq_len
        q_rot_f32 = q_rot.float()
        k_expanded_f32 = k_expanded.float()
        v_expanded_f32 = v_expanded.float()
        attn_weights = torch.matmul(q_rot_f32, k_expanded_f32.transpose(2, 3)) * scale
        attn_weights = attn_weights + attention_mask.float()
        # Stable softmax in float32
        attn_weights = attn_weights - attn_weights.amax(dim=-1, keepdim=True)
        attn_weights = torch.exp(attn_weights)
        attn_weights = attn_weights / attn_weights.sum(dim=-1, keepdim=True)
        attn_output = torch.matmul(attn_weights, v_expanded_f32)
        attn_output = attn_output.to(q.dtype)
        attn_output = torch.matmul(attn_weights, v_expanded)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(
            *input_shape, -1
        )
        attn_output = attn.o_proj(attn_output)

        hidden_states = residual + attn_output

        # 2. MLP
        residual = hidden_states
        normed = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(normed)
        hidden_states = residual + hidden_states

        return hidden_states


def cosine_similarity(a, b):
    a_flat = a.flatten().astype(np.float64)
    b_flat = b.flatten().astype(np.float64)
    return np.dot(a_flat, b_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat) + 1e-10)


def main():
    parser = argparse.ArgumentParser(description="Export single decoder layer to ONNX")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model weights")
    parser.add_argument("--layer_idx", type=int, default=0, help="Which decoder layer to export")
    parser.add_argument("--seq_len", type=int, default=128, help="Fixed sequence length for export")
    parser.add_argument("--output", type=str, default=None, help="Output ONNX file path")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"])
    parser.add_argument("--skip_verify", action="store_true", help="Skip ONNX Runtime verification")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    device = torch.device("cpu")

    output_path = args.output or f"onnx_models/decoder_layer_{args.layer_idx}_test.onnx"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== Phase 1 Step 1.1: Decoder Layer {args.layer_idx} ONNX Export ===")
    print(f"Model path: {args.model_path}")
    print(f"Seq length: {args.seq_len}")
    print(f"Dtype: {args.dtype}")
    print(f"Output: {output_path}")

    # Load config
    config = Qwen3VLConfig.from_pretrained(args.model_path, trust_remote_code=True)
    text_config = config.text_config
    hidden_size = text_config.hidden_size
    num_heads = text_config.num_attention_heads
    num_kv_heads = text_config.num_key_value_heads
    head_dim = getattr(text_config, "head_dim", hidden_size // num_heads)

    print(f"\nModel config:")
    print(f"  hidden_size={hidden_size}, num_heads={num_heads}, "
          f"num_kv_heads={num_kv_heads}, head_dim={head_dim}")
    print(f"  num_layers={text_config.num_hidden_layers}, "
          f"intermediate_size={text_config.intermediate_size}")

    # Build model skeleton and load weights for just one layer
    print(f"\nLoading model weights (layer {args.layer_idx})...")
    from accelerate import init_empty_weights
    from safetensors.torch import load_file as safetensors_load

    with init_empty_weights():
        full_model = Qwen3VLModel(config)

    # Try loading from split layer files first
    from models.layer_splitter import find_or_create_splitted_path
    mp, sp = find_or_create_splitted_path(args.model_path, None, dtype=dtype)
    split_path = Path(sp)

    # Load the specific decoder layer weights
    layer_file = split_path / f"decoder_layer_{args.layer_idx}.safetensors"
    if layer_file.exists():
        print(f"  Loading from split file: {layer_file}")
        sd = safetensors_load(str(layer_file))
        from accelerate.utils.modeling import set_module_tensor_to_device
        for name, tensor in sd.items():
            # Keys may be prefixed with "model." from the top-level model
            if name.startswith("model."):
                name = name[len("model."):]
            set_module_tensor_to_device(full_model, name, str(device), tensor.to(dtype))
    else:
        print(f"  WARNING: Split file not found, using random weights for export test")
        decoder_layer = full_model.language_model.layers[args.layer_idx].to(device, dtype)
        for p in decoder_layer.parameters():
            p.data.normal_(0, 0.02)

    decoder_layer = full_model.language_model.layers[args.layer_idx].to(device, dtype)
    decoder_layer.eval()

    # Create wrapper
    wrapper = DecoderLayerONNXWrapper(decoder_layer)
    wrapper.eval()

    # Create dummy inputs with fixed shapes
    batch_size = 1
    seq_len = args.seq_len

    hidden_states = torch.randn(batch_size, seq_len, hidden_size, dtype=dtype, device=device)

    # Attention mask: causal upper triangular with gen tokens attending to everything
    # For simplicity in this test, use pure causal mask (all tokens are AR)
    min_val = torch.finfo(dtype).min
    attn_mask = torch.full((seq_len, seq_len), min_val, dtype=dtype, device=device)
    attn_mask = torch.triu(attn_mask, diagonal=1)
    attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)  # [1, 1, seq, seq]

    # RoPE cos/sin: [batch, seq_len, head_dim]
    cos = torch.randn(batch_size, seq_len, head_dim, dtype=dtype, device=device)
    sin = torch.randn(batch_size, seq_len, head_dim, dtype=dtype, device=device)

    # Run PyTorch reference
    print("\nRunning PyTorch reference inference...")
    with torch.no_grad():
        pt_output = wrapper(hidden_states, attn_mask, cos, sin)
    print(f"  PyTorch output shape: {pt_output.shape}")
    print(f"  PyTorch output mean={pt_output.mean().item():.6f}, std={pt_output.std().item():.6f}")

    # Export to ONNX
    print(f"\nExporting to ONNX (opset=17)...")
    torch.onnx.export(
        wrapper,
        (hidden_states, attn_mask, cos, sin),
        str(output_path),
        input_names=["hidden_states", "attention_mask", "cos", "sin"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
        dynamic_axes=None,
    )
    print(f"  Export complete: {output_path}")
    print(f"  File size: {output_path.stat().st_size / 1024 / 1024:.1f} MB")

    # Verify with ONNX Runtime
    if not args.skip_verify:
        print("\n=== ONNX Runtime Verification ===")
        import onnxruntime as ort

        available_providers = ort.get_available_providers()
        print(f"  Available ORT providers: {available_providers}")

        # Try Vulkan first, fall back to CPU
        providers = []
        if "VulkanExecutionProvider" in available_providers:
            providers.append("VulkanExecutionProvider")
            print("  Using VulkanExecutionProvider")
        elif "CUDAExecutionProvider" in available_providers:
            providers.append("CUDAExecutionProvider")
            print("  Using CUDAExecutionProvider")
        else:
            print("  Vulkan EP not available, falling back to CPUExecutionProvider")

        providers.append("CPUExecutionProvider")

        sess = ort.InferenceSession(
            str(output_path),
            providers=providers,
        )
        active_providers = sess.get_providers()
        print(f"  Active providers: {active_providers}")

        ort_output = sess.run(
            None,
            {
                "hidden_states": hidden_states.numpy(),
                "attention_mask": attn_mask.numpy(),
                "cos": cos.numpy(),
                "sin": sin.numpy(),
            },
        )[0]

        print(f"  ORT output shape: {ort_output.shape}")
        print(f"  ORT output mean={ort_output.mean():.6f}, std={ort_output.std():.6f}")

        # Numerical alignment
        sim = cosine_similarity(pt_output.numpy(), ort_output)
        print(f"\n  Cosine similarity (PyTorch vs ORT): {sim:.8f}")
        if sim > 0.99:
            print("  ✓ PASS: Cosine similarity > 0.99")
        else:
            print("  ✗ FAIL: Cosine similarity < 0.99")

        max_diff = np.abs(pt_output.numpy() - ort_output).max()
        print(f"  Max absolute difference: {max_diff:.8f}")
        print(f"  Mean absolute difference: {np.abs(pt_output.numpy() - ort_output).mean():.8f}")
    else:
        print("\n  Skipping ONNX Runtime verification (--skip_verify)")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()
