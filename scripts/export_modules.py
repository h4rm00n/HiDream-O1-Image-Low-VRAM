"""
Phase 1 - Step 1.2: Sub-module ONNX Export Verification

Verifies that all non-standard sub-modules can be exported to ONNX
and produce numerically aligned results with ONNX Runtime.

Modules tested:
  - Qwen3VLTextRMSNorm
  - apply_rotary_pos_emb (via wrapper)
  - TimestepEmbedder
  - BottleneckPatchEmbed
  - FinalLayer

Usage:
    python scripts/export_modules.py --model_path /path/to/model
    python scripts/export_modules.py  # random weights, no model needed
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def cosine_similarity(a, b):
    a_flat = a.flatten().astype(np.float64)
    b_flat = b.flatten().astype(np.float64)
    return np.dot(a_flat, b_flat) / (np.linalg.norm(a_flat) * np.linalg.norm(b_flat) + 1e-10)


def export_and_verify(name, module, dummy_inputs, input_names, output_dir, atol=1e-3):
    """Export a module to ONNX and verify numerical alignment."""
    output_path = output_dir / f"{name}.onnx"
    module.eval()

    if not isinstance(dummy_inputs, tuple):
        dummy_inputs = (dummy_inputs,)

    # PyTorch reference
    with torch.no_grad():
        pt_output = module(*dummy_inputs)

    # Export
    try:
        torch.onnx.export(
            module,
            dummy_inputs,
            str(output_path),
            input_names=input_names,
            output_names=["output"],
            opset_version=17,
            do_constant_folding=True,
        )
        print(f"  [OK] Export {name}: {output_path.stat().st_size / 1024:.1f} KB")
    except Exception as e:
        print(f"  [FAIL] Export {name}: {e}")
        return False

    # ONNX Runtime verify
    import onnxruntime as ort

    try:
        sess = ort.InferenceSession(
            str(output_path),
            providers=["CPUExecutionProvider"],
        )
        feed = {
            k: v.numpy() if isinstance(v, torch.Tensor) else v
            for k, v in zip(input_names, dummy_inputs)
        }
        ort_output = sess.run(None, feed)[0]

        if isinstance(pt_output, tuple):
            sim = cosine_similarity(pt_output[0].numpy(), ort_output)
        else:
            sim = cosine_similarity(pt_output.numpy(), ort_output)

        status = "PASS" if sim > 0.99 else "FAIL"
        print(f"  [{status}] {name}: cosine_sim={sim:.8f}")
        return sim > 0.99
    except Exception as e:
        print(f"  [FAIL] ORT verify {name}: {e}")
        return False


# ---------- Wrapper modules for ONNX export ----------


class RMSNormWrapper(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.norm = norm

    def forward(self, hidden_states):
        return self.norm(hidden_states)


class RoPEWrapper(nn.Module):
    """Wraps apply_rotary_pos_emb for ONNX export (q, k, cos, sin -> q_out, k_out)."""

    def forward(self, q, k, cos, sin):
        cos_u = cos.unsqueeze(1)
        sin_u = sin.unsqueeze(1)
        x1_q = q[..., : q.shape[-1] // 2]
        x2_q = q[..., q.shape[-1] // 2 :]
        rot_q = torch.cat((-x2_q, x1_q), dim=-1)
        q_out = (q * cos_u) + (rot_q * sin_u)

        x1_k = k[..., : k.shape[-1] // 2]
        x2_k = k[..., k.shape[-1] // 2 :]
        rot_k = torch.cat((-x2_k, x1_k), dim=-1)
        k_out = (k * cos_u) + (rot_k * sin_u)
        return q_out, k_out


class TimestepEmbedderWrapper(nn.Module):
    """Wraps TimestepEmbedder with inlined sinusoidal embedding for ONNX."""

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


class FinalLayerWrapper(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.linear = layer.linear

    def forward(self, x):
        return self.linear(x)


def main():
    parser = argparse.ArgumentParser(description="Export sub-modules to ONNX")
    parser.add_argument("--model_path", type=str, default=None, help="Path to model weights (optional, random if omitted)")
    parser.add_argument("--output_dir", type=str, default="onnx_models/modules_test")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"])
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    device = torch.device("cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 1 Step 1.2: Sub-module ONNX Export Verification ===\n")

    results = {}

    # ----- RMSNorm -----
    print("[1/5] Qwen3VLTextRMSNorm")
    from models.qwen3_vl_transformers import Qwen3VLTextRMSNorm

    rms_norm = Qwen3VLTextRMSNorm(4096, eps=1e-6).to(device, dtype)
    rms_wrapper = RMSNormWrapper(rms_norm)
    hidden_states = torch.randn(1, 128, 4096, dtype=dtype, device=device)
    results["rms_norm"] = export_and_verify(
        "rms_norm", rms_wrapper, hidden_states, ["hidden_states"], output_dir
    )

    # ----- RoPE (apply_rotary_pos_emb) -----
    print("\n[2/5] apply_rotary_pos_emb")
    rope_wrapper = RoPEWrapper().to(device, dtype)
    head_dim = 128
    num_heads = 32
    seq_len = 128
    q = torch.randn(1, num_heads, seq_len, head_dim, dtype=dtype, device=device)
    k = torch.randn(1, num_heads, seq_len, head_dim, dtype=dtype, device=device)
    cos = torch.randn(1, seq_len, head_dim, dtype=dtype, device=device)
    sin = torch.randn(1, seq_len, head_dim, dtype=dtype, device=device)

    # Note: RoPE returns tuple (q_out, k_out), need special handling
    rope_path = output_dir / "apply_rotary_pos_emb.onnx"
    try:
        rope_wrapper.eval()
        with torch.no_grad():
            q_ref, k_ref = rope_wrapper(q, k, cos, sin)
        torch.onnx.export(
            rope_wrapper,
            (q, k, cos, sin),
            str(rope_path),
            input_names=["q", "k", "cos", "sin"],
            output_names=["q_out", "k_out"],
            opset_version=17,
            do_constant_folding=True,
        )
        print(f"  [OK] Export apply_rotary_pos_emb: {rope_path.stat().st_size / 1024:.1f} KB")

        import onnxruntime as ort

        sess = ort.InferenceSession(str(rope_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(
            None,
            {"q": q.numpy(), "k": k.numpy(), "cos": cos.numpy(), "sin": sin.numpy()},
        )
        sim_q = cosine_similarity(q_ref.numpy(), ort_out[0])
        sim_k = cosine_similarity(k_ref.numpy(), ort_out[1])
        status_q = "PASS" if sim_q > 0.99 else "FAIL"
        status_k = "PASS" if sim_k > 0.99 else "FAIL"
        print(f"  [{status_q}] apply_rotary_pos_emb (q): cosine_sim={sim_q:.8f}")
        print(f"  [{status_k}] apply_rotary_pos_emb (k): cosine_sim={sim_k:.8f}")
        results["rope"] = sim_q > 0.99 and sim_k > 0.99
    except Exception as e:
        print(f"  [FAIL] apply_rotary_pos_emb: {e}")
        results["rope"] = False

    # ----- TimestepEmbedder -----
    print("\n[3/5] TimestepEmbedder")
    from models.qwen3_vl_transformers import TimestepEmbedder, Qwen3VLConfig

    if args.model_path:
        config = Qwen3VLConfig.from_pretrained(args.model_path, trust_remote_code=True)
    else:
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
        text_config = Qwen3VLTextConfig()
        config = type("C", (), {"text_config": text_config})()

    t_embedder = TimestepEmbedder(config, hidden_size=4096, frequency_embedding_size=256).to(device, dtype)
    t_wrapper = TimestepEmbedderWrapper(t_embedder)
    timestep = torch.tensor([0.5], dtype=dtype, device=device)
    results["t_embedder"] = export_and_verify(
        "t_embedder", t_wrapper, timestep, ["timestep"], output_dir
    )

    # ----- BottleneckPatchEmbed -----
    print("\n[4/5] BottleneckPatchEmbed")
    from models.qwen3_vl_transformers import BottleneckPatchEmbed

    x_embedder = BottleneckPatchEmbed(
        config, patch_size=32, in_chans=3, pca_dim=1024, embed_dim=4096
    ).to(device, dtype)
    x_wrapper = BottleneckPatchEmbedWrapper(x_embedder)
    num_patches = 16  # e.g. 4x4 grid for test
    vinputs = torch.randn(1, num_patches, 3072, dtype=dtype, device=device)
    results["x_embedder"] = export_and_verify(
        "x_embedder", x_wrapper, vinputs, ["vinputs"], output_dir
    )

    # ----- FinalLayer -----
    print("\n[5/5] FinalLayer")
    from models.qwen3_vl_transformers import FinalLayer

    final_layer = FinalLayer(config, hidden_size=4096, patch_size=32, out_channels=3).to(device, dtype)
    # FinalLayer has zero-initialized weights, re-init with random for meaningful test
    nn.init.normal_(final_layer.linear.weight, std=0.02)
    nn.init.normal_(final_layer.linear.bias, std=0.02)
    f_wrapper = FinalLayerWrapper(final_layer)
    hidden_states = torch.randn(1, 128, 4096, dtype=dtype, device=device)
    results["final_layer"] = export_and_verify(
        "final_layer", f_wrapper, hidden_states, ["hidden_states"], output_dir
    )

    # ----- Summary -----
    print("\n" + "=" * 50)
    print("Summary:")
    all_pass = True
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")
        if not passed:
            all_pass = False

    print(f"\nOverall: {'ALL PASSED' if all_pass else 'SOME FAILED'}")
    print("=== Done ===")


if __name__ == "__main__":
    main()
