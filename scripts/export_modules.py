"""
Phase 2 - Step 2.1: Export sub-modules to standalone ONNX files.

Exports the five persistent (non-decoder-layer) modules required for the
ONNX inference pipeline:

    embed_tokens.onnx   - Text token embedding (nn.Embedding)
    t_embedder.onnx     - Timestep embedding with sinusoidal frequencies
    x_embedder.onnx     - Vinputs bottleneck patch embedding
    rms_norm.onnx       - Final RMS layer norm
    final_layer.onnx    - Output linear projection to pixel space

Usage:
    python scripts/export_modules.py --model_path /path/to/model
    python scripts/export_modules.py --model_path /path/to/model --dtype float32
    python scripts/export_modules.py  # random weights (export topology test)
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


def _load_real_weights(model_path, dtype, device):
    from models.qwen3_vl_transformers import Qwen3VLModel, Qwen3VLConfig
    from accelerate import init_empty_weights

    config = Qwen3VLConfig.from_pretrained(model_path, trust_remote_code=True)
    with init_empty_weights():
        model = Qwen3VLModel(config)

    from models.layer_splitter import find_or_create_splitted_path
    # Use dtype=None to avoid re-splitting; we convert to target dtype on load
    mp, sp = find_or_create_splitted_path(model_path, None, dtype=None)
    split_path = Path(sp)
    from safetensors.torch import load_file as safetensors_load
    from accelerate.utils.modeling import set_module_tensor_to_device

    def _load_file_to_model(sf_path):
        if not sf_path.exists():
            print(f"  WARNING: {sf_path} not found, skipping")
            return
        sd = safetensors_load(str(sf_path))
        for name, tensor in sd.items():
            # Keys are from Qwen3VLForConditionalGeneration (prefix "model.")
            # Strip prefix since we're loading into Qwen3VLModel directly.
            # Skip keys that don't exist on Qwen3VLModel (e.g. lm_head.*).
            model_name = name[6:] if name.startswith("model.") else name
            try:
                set_module_tensor_to_device(model, model_name, str(device), value=tensor, dtype=dtype)
            except (ValueError, AttributeError, RuntimeError):
                pass

    _load_file_to_model(split_path / "embed.safetensors")
    _load_file_to_model(split_path / "head.safetensors")
    _load_file_to_model(split_path / "norm.safetensors")

    return model


# ---------- Wrapper modules for ONNX export ----------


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


# ---------- Export helper ----------


def export_module(module, dummy_inputs, input_names, output_path, dynamic_axes=None):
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


def verify_module(output_path, input_names, dummy_inputs, pt_output):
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


# ---------- Main ----------


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Step 2.1: Export sub-modules to ONNX")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to HuggingFace model (real weights). Omit for random-weight export test.")
    parser.add_argument("--output_dir", type=str, default="onnx_models")
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"])
    parser.add_argument("--skip_verify", action="store_true", help="Skip ONNX Runtime numerical check")
    parser.add_argument("--seq_len", type=int, default=128, help="Text token sequence length for export")
    parser.add_argument("--num_patches", type=int, default=1024, help="Image patch count for export")
    parser.add_argument("--dynamic", action="store_true", default=True,
                        help="Export with dynamic sequence axes (default: on)")
    args = parser.parse_args()

    dtype = torch.float16 if args.dtype == "float16" else torch.float32
    device = torch.device("cpu")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=== Phase 2 Step 2.1: Sub-module ONNX Export ===\n")

    # ---------------------------------------------------------------
    # Determine model dimensions (from real config or defaults)
    # ---------------------------------------------------------------
    if args.model_path and Path(args.model_path).exists():
        config, dims = _load_config(args.model_path, device, dtype)
        hidden_size, num_heads, num_kv_heads, head_dim, num_layers, intermediate_size, vocab_size = dims
        model = _load_real_weights(args.model_path, dtype, device)
        use_real = True
        print("Using real model weights.\n")
    else:
        # Default dimensions for HiDream-O1-Image-Dev (from Phase 1 discovery)
        hidden_size = 4096
        num_heads = 32
        num_kv_heads = 8
        head_dim = 128
        num_layers = 36
        intermediate_size = 12288
        vocab_size = 151936
        use_real = False
        # Create a minimal config for module constructors
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
        text_config = Qwen3VLTextConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
        )
        config = type("C", (), {
            "text_config": text_config,
            "patch_size": 32,
            "in_channels": 3,
        })()
        print(f"No model_path or model not found, using random weights for topology test.")
        print(f"Assumed dims: hidden={hidden_size}, heads={num_heads}(kv={num_kv_heads}), "
              f"head_dim={head_dim}, layers={num_layers}, intermediate={intermediate_size}\n")

    results = {}
    seq_len = args.seq_len
    num_patches = args.num_patches

    # ---------------------------------------------------------------
    # 2.1.1: embed_tokens.onnx
    # ---------------------------------------------------------------
    # 2.1.1: embed_tokens.onnx
    # ---------------------------------------------------------------
    print(f"[1/5] embed_tokens.onnx (Embbeding, vocab={vocab_size})")
    if use_real:
        embed_tokens = model.language_model.embed_tokens
    else:
        embed_tokens = nn.Embedding(vocab_size, hidden_size)
        nn.init.normal_(embed_tokens.weight, std=0.02)

    input_ids = torch.randint(0, min(vocab_size, 1000), (1, seq_len), device=device)
    with torch.no_grad():
        pt_out = embed_tokens(input_ids)

    daxes = {"input_ids": {1: "txt_len"}, "output": {1: "txt_len"}} if args.dynamic else None
    size_mb = export_module(embed_tokens, input_ids, ["input_ids"],
                            output_dir / "embed_tokens.onnx", dynamic_axes=daxes)
    print(f"  Exported: {size_mb:.1f} MB")

    if not args.skip_verify:
        sim, max_d, mean_d = verify_module(output_dir / "embed_tokens.onnx",
                                           ["input_ids"], (input_ids,), pt_out)
        status = "PASS" if sim > 0.99 else "FAIL"
        print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
        results["embed_tokens"] = sim > 0.99
    else:
        results["embed_tokens"] = True

    # ---------------------------------------------------------------
    # 2.1.2: t_embedder.onnx
    # ---------------------------------------------------------------
    print(f"\n[2/5] t_embedder.onnx (TimestepEmbedder, hidden={hidden_size})")
    if use_real:
        t_embedder = model.t_embedder1
    else:
        from models.qwen3_vl_transformers import TimestepEmbedder
        t_embedder = TimestepEmbedder(config, hidden_size=hidden_size,
                                      frequency_embedding_size=256).to(device, dtype)

    t_wrapper = TimestepEmbedderWrapper(t_embedder)
    timestep = torch.tensor([0.5], dtype=dtype, device=device)
    with torch.no_grad():
        pt_out = t_wrapper(timestep)

    size_mb = export_module(t_wrapper, timestep, ["timestep"],
                            output_dir / "t_embedder.onnx")  # no dynamic axes needed
    print(f"  Exported: {size_mb:.2f} MB")

    if not args.skip_verify:
        sim, max_d, mean_d = verify_module(output_dir / "t_embedder.onnx",
                                           ["timestep"], (timestep,), pt_out)
        status = "PASS" if sim > 0.99 else "FAIL"
        print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
        results["t_embedder"] = sim > 0.99
    else:
        results["t_embedder"] = True

    # ---------------------------------------------------------------
    # 2.1.3: x_embedder.onnx
    # ---------------------------------------------------------------
    print(f"\n[3/5] x_embedder.onnx (BottleneckPatchEmbed, in=3072, hidden={hidden_size})")
    if use_real:
        x_embedder = model.x_embedder
    else:
        from models.qwen3_vl_transformers import BottleneckPatchEmbed
        x_embedder = BottleneckPatchEmbed(
            config, patch_size=32, in_chans=3, pca_dim=hidden_size // 4,
            embed_dim=hidden_size
        ).to(device, dtype)

    x_wrapper = BottleneckPatchEmbedWrapper(x_embedder)
    vinputs = torch.randn(1, num_patches, 3072, dtype=dtype, device=device)
    with torch.no_grad():
        pt_out = x_wrapper(vinputs)

    daxes = {"vinputs": {1: "num_patches"}, "output": {1: "num_patches"}} if args.dynamic else None
    size_mb = export_module(x_wrapper, vinputs, ["vinputs"],
                            output_dir / "x_embedder.onnx", dynamic_axes=daxes)
    print(f"  Exported: {size_mb:.2f} MB")

    if not args.skip_verify:
        sim, max_d, mean_d = verify_module(output_dir / "x_embedder.onnx",
                                           ["vinputs"], (vinputs,), pt_out)
        status = "PASS" if sim > 0.99 else "FAIL"
        print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
        results["x_embedder"] = sim > 0.99
    else:
        results["x_embedder"] = True

    # ---------------------------------------------------------------
    # 2.1.4: rms_norm.onnx
    # ---------------------------------------------------------------
    print(f"\n[4/5] rms_norm.onnx (Qwen3VLTextRMSNorm, hidden={hidden_size})")
    if use_real:
        rms_norm = model.language_model.norm
    else:
        from models.qwen3_vl_transformers import Qwen3VLTextRMSNorm
        rms_norm = Qwen3VLTextRMSNorm(hidden_size, eps=1e-6).to(device, dtype)

    rms_wrapper = RMSNormWrapper(rms_norm)
    hidden_states = torch.randn(1, seq_len + num_patches, hidden_size, dtype=dtype, device=device)
    with torch.no_grad():
        pt_out = rms_wrapper(hidden_states)

    daxes = {"hidden_states": {1: "seq_len"}, "output": {1: "seq_len"}} if args.dynamic else None
    size_mb = export_module(rms_wrapper, hidden_states, ["hidden_states"],
                            output_dir / "rms_norm.onnx", dynamic_axes=daxes)
    print(f"  Exported: {size_mb:.2f} MB")

    if not args.skip_verify:
        sim, max_d, mean_d = verify_module(output_dir / "rms_norm.onnx",
                                           ["hidden_states"], (hidden_states,), pt_out)
        status = "PASS" if sim > 0.99 else "FAIL"
        print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
        results["rms_norm"] = sim > 0.99
    else:
        results["rms_norm"] = True

    # ---------------------------------------------------------------
    # 2.1.5: final_layer.onnx
    # ---------------------------------------------------------------
    print(f"\n[5/5] final_layer.onnx (FinalLayer, hidden={hidden_size} -> 3072)")
    if use_real:
        final_layer = model.final_layer2
    else:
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

    daxes = {"hidden_states": {1: "seq_len"}, "output": {1: "seq_len"}} if args.dynamic else None
    size_mb = export_module(f_wrapper, hidden_states, ["hidden_states"],
                            output_dir / "final_layer.onnx", dynamic_axes=daxes)
    print(f"  Exported: {size_mb:.2f} MB")

    if not args.skip_verify:
        sim, max_d, mean_d = verify_module(output_dir / "final_layer.onnx",
                                           ["hidden_states"], (hidden_states,), pt_out)
        status = "PASS" if sim > 0.99 else "FAIL"
        print(f"  [{status}] cosine_sim={sim:.8f}, max_err={max_d:.6f}, mean_err={mean_d:.6f}")
        results["final_layer"] = sim > 0.99
    else:
        results["final_layer"] = True

    # ---------------------------------------------------------------
    # Summary
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Export Summary:")
    for name, passed in results.items():
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}")
    all_pass = all(results.values())
    print(f"\nOverall: {'ALL PASSED' if all_pass else 'SOME FAILED'}")
    if not all_pass:
        print("Review the FAIL entries above and adjust export configuration.")
    print(f"Models saved to: {output_dir.resolve()}")
    print("=== Done ===")


if __name__ == "__main__":
    main()
