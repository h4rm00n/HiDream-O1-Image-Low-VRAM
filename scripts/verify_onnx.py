"""
Phase 4 - Step 4.2: ONNX vs PyTorch Wrapper single-step alignment.

Compares ONNX Runtime inference against the equivalent PyTorch DecoderLayerONNXWrapper
computation. Uses the same algorithm (no Flash Attention, standard 4D mask path).

Usage:
    python scripts/verify_onnx.py --model_path /path/to/model
    python scripts/verify_onnx.py --model_path /path/to/model --height 2048 --width 2048
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.onnx_utils import cosine_similarity, compute_mrope, build_attention_mask
from models.pipeline import build_t2i_text_sample, PATCH_SIZE
from scripts.export_decoder_layers import DecoderLayerONNXWrapper


def main():
    parser = argparse.ArgumentParser(
        description="ONNX vs PyTorch Wrapper alignment"
    )
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--onnx_dir", type=str, default="onnx_models")
    parser.add_argument("--height", type=int, default=2048)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--layers_to_check", type=int, nargs="*",
                        default=[0, 17, 35])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", type=str, default="float16",
                        choices=["float16", "float32"])
    opts = parser.parse_args()

    dtype = torch.float16
    np_dtype = np.float16
    device = torch.device("cpu")

    print("=== ONNX vs PyTorch Wrapper Alignment ===\n")

    # ---------------------------------------------------------------
    # 1. Load config and processor
    # ---------------------------------------------------------------
    from transformers import AutoProcessor
    from models.qwen3_vl_transformers import Qwen3VLConfig

    print(f"[1] Loading processor and config from {opts.model_path} ...")
    processor = AutoProcessor.from_pretrained(opts.model_path)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    for t in ["boi_token", "tms_token", "bor_token", "eor_token", "bot_token"]:
        setattr(tokenizer, t, f"<|{t}|>")
    config = Qwen3VLConfig.from_pretrained(opts.model_path, trust_remote_code=True)
    tc = config.text_config
    hidden_size = tc.hidden_size
    head_dim = getattr(tc, "head_dim", hidden_size // tc.num_attention_heads)

    # ---------------------------------------------------------------
    # 2. Build sample
    # ---------------------------------------------------------------
    print(f"[2] Building sample ({opts.width}x{opts.height}) ...")
    sample = build_t2i_text_sample(
        "a cat", opts.height, opts.width, tokenizer, processor, config
    )
    txt_seq_len = sample["input_ids"].shape[-1]
    n_patches = (opts.height // PATCH_SIZE) * (opts.width // PATCH_SIZE)
    total_seq_len = sample["token_types"].shape[-1]
    print(f"    txt={txt_seq_len}, patches={n_patches}, total={total_seq_len}")

    # Noise z
    torch.manual_seed(opts.seed + 1)
    z = torch.randn(1, n_patches, 3072, dtype=torch.float32)
    timestep = torch.tensor([0.001])

    # ---------------------------------------------------------------
    # 3. Build PyTorch model with wrappers
    # ---------------------------------------------------------------
    print(f"[3] Loading model weights ...")
    from models.qwen3_vl_transformers import Qwen3VLModel
    from accelerate import init_empty_weights
    from accelerate.utils.modeling import set_module_tensor_to_device
    from safetensors.torch import load_file
    from models.layer_splitter import find_or_create_splitted_path

    _, sp = find_or_create_splitted_path(opts.model_path, None, dtype=None)
    split_path = Path(sp)

    with init_empty_weights():
        pt_full = Qwen3VLModel(config)

    # Load persistent modules
    def _load_sf(sf_name):
        sf = split_path / sf_name
        if sf.exists():
            sd = load_file(str(sf))
            for name, tensor in sd.items():
                mn = name[6:] if name.startswith("model.") else name
                try:
                    set_module_tensor_to_device(pt_full, mn, "cpu", value=tensor, dtype=dtype)
                except Exception:
                    pass

    _load_sf("embed.safetensors")
    _load_sf("head.safetensors")
    _load_sf("norm.safetensors")

    # ---------------------------------------------------------------
    # 4. Load RoPE params
    # ---------------------------------------------------------------
    from models.onnx_utils import load_rope_params
    rope_p = load_rope_params(opts.model_path)

    # ---------------------------------------------------------------
    # 5. PyTorch forward chain
    # ---------------------------------------------------------------
    print(f"[4] PyTorch Wrapper forward ...")

    input_ids = sample["input_ids"]
    position_ids = sample["position_ids"]
    token_types = sample["token_types"]
    timestep_val = timestep.item()

    # embed_tokens
    t0 = time.time()
    pt_embed = pt_full.language_model.embed_tokens(input_ids)
    pt_embed = pt_embed.to(device, dtype)

    # timestep injection
    t_embedder = pt_full.t_embedder1
    t_val = torch.tensor([timestep_val], dtype=dtype, device=device)
    # Manual sinusoidal embedding
    import math as _math
    freq_dim = t_embedder.frequency_embedding_size
    half = freq_dim // 2
    freqs = torch.exp(-_math.log(10000) * torch.arange(0, half, dtype=torch.float32) / half).to(device)
    args = t_val[:, None].float() * freqs[None]
    t_emb_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype)
    pt_t_emb = t_embedder.mlp(t_emb_freq).to(device, dtype)

    tms_pos = input_ids[0] == 151673
    if tms_pos.sum() > 0:
        mask_3d = tms_pos.unsqueeze(0).unsqueeze(-1).expand_as(pt_embed)
        t_expanded = pt_t_emb.unsqueeze(1).expand_as(pt_embed)
        pt_embed = torch.where(mask_3d, t_expanded, pt_embed)

    # x_embedder
    z_fp16 = z.to(device, dtype)
    pt_v_emb = pt_full.x_embedder(z_fp16).to(device, dtype)

    # concat
    pt_hs = torch.cat([pt_embed, pt_v_emb], dim=1)
    pt_time = time.time() - t0
    print(f"    Embed+concat: {pt_time:.1f}s, shape={list(pt_hs.shape)}")

    # RoPE
    position_ids_np = np.asarray(position_ids.cpu(), dtype=np.float32)
    if position_ids_np.ndim == 3 and position_ids_np.shape[0] == 4:
        position_ids_np = position_ids_np[1:]
    cos_np, sin_np = compute_mrope(position_ids_np, rope_p["inv_freq"],
                                    rope_p["mrope_section"], rope_p["attention_scaling"],
                                    np_dtype)
    pt_cos = torch.from_numpy(cos_np.copy()).to(device)
    pt_sin = torch.from_numpy(sin_np.copy()).to(device)

    # attention mask
    token_types_np = np.asarray(token_types.cpu(), dtype=np.float32)
    if token_types_np.ndim == 2 and token_types_np.shape[-1] == 1:
        token_types_np = token_types_np.squeeze(-1)[np.newaxis, :]
    mask_np = build_attention_mask(token_types_np, total_seq_len, np_dtype)
    pt_mask = torch.from_numpy(mask_np.copy()).to(device)

    # ---------------------------------------------------------------
    # 6. Run layers via wrappers
    # ---------------------------------------------------------------
    pt_hs_by_layer = {}
    t0 = time.time()
    for i in range(tc.num_hidden_layers):
        sf = split_path / f"decoder_layer_{i}.safetensors"
        sd = load_file(str(sf))
        for name, tensor in sd.items():
            mn = name[6:] if name.startswith("model.") else name
            try:
                set_module_tensor_to_device(pt_full, mn, "cpu", value=tensor, dtype=dtype)
            except Exception:
                pass
        layer = pt_full.language_model.layers[i].to("cpu", dtype)
        layer.eval()
        wrapper = DecoderLayerONNXWrapper(layer)
        wrapper.eval()
        with torch.no_grad():
            pt_hs = wrapper(pt_hs, pt_mask, pt_cos, pt_sin)
        pt_hs = torch.clamp(pt_hs, -5000.0, 5000.0)
        pt_hs_by_layer[i] = pt_hs
        # unload
        for name in sd:
            mn = name[6:] if name.startswith("model.") else name
            try:
                set_module_tensor_to_device(pt_full, mn, "meta")
            except Exception:
                pass
    pt_layer_time = time.time() - t0
    print(f"    Layers (Wrapper): {pt_layer_time:.1f}s")

    # norm + final
    with torch.no_grad():
        pt_normed = pt_full.language_model.norm(pt_hs)
        pt_final = pt_full.final_layer2(pt_normed)

    # Extract vision
    vinput_mask = sample["vinput_mask"]
    pt_vis = pt_final.detach()[0, vinput_mask[0]].numpy()
    print(f"    PT vision pred: shape={pt_vis.shape}")

    # ---------------------------------------------------------------
    # 7. ONNX forward chain
    # ---------------------------------------------------------------
    print(f"[5] ONNX forward ...")
    import onnxruntime as ort
    sess_opt = ort.SessionOptions()
    sess_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess_opt.log_severity_level = 3

    def ort_load(name):
        return ort.InferenceSession(str(Path(opts.onnx_dir) / f"{name}.onnx"),
                                    sess_options=sess_opt, providers=["CPUExecutionProvider"])

    onnx_embed = ort_load("embed_tokens")
    onnx_t = ort_load("t_embedder")
    onnx_x = ort_load("x_embedder")
    onnx_norm = ort_load("rms_norm")
    onnx_final = ort_load("final_layer")

    input_ids_np = np.asarray(input_ids.cpu(), dtype=np.int64)
    onnx_hs = onnx_embed.run(None, {"input_ids": input_ids_np})[0]

    # timestep injection
    timestep_np = np.asarray(timestep.cpu().reshape(-1), dtype=np_dtype)
    onnx_t_emb = onnx_t.run(None, {"timestep": timestep_np})[0]
    tms_pos_np = input_ids_np[0] == 151673
    if tms_pos_np.sum() > 0:
        m3d = np.broadcast_to(tms_pos_np[np.newaxis, :, np.newaxis], onnx_hs.shape)
        te = np.broadcast_to(onnx_t_emb[:, np.newaxis, :], (1, txt_seq_len, hidden_size))
        onnx_hs = np.where(m3d, te, onnx_hs)

    vinputs_np = np.asarray(z.cpu(), dtype=np_dtype)
    onnx_v = onnx_x.run(None, {"vinputs": vinputs_np})[0]
    onnx_hs = np.concatenate([onnx_hs, onnx_v.astype(onnx_hs.dtype)], axis=1)

    t0 = time.time()
    onnx_hs_by_layer = {}
    for i in range(tc.num_hidden_layers):
        sess = ort_load(f"decoder_layer_{i}")
        onnx_hs = sess.run(None, {
            "hidden_states": onnx_hs,
            "attention_mask": mask_np,
            "cos": cos_np,
            "sin": sin_np,
        })[0]
        onnx_hs = np.clip(onnx_hs, -5000.0, 5000.0)
        onnx_hs_by_layer[i] = onnx_hs.copy()
    onnx_layer_time = time.time() - t0
    print(f"    Layers (ONNX): {onnx_layer_time:.1f}s")

    onnx_hs = onnx_norm.run(None, {"hidden_states": onnx_hs})[0]
    onnx_final_out = onnx_final.run(None, {"hidden_states": onnx_hs})[0]
    onnx_vis = onnx_final_out[0, vinput_mask[0].numpy().astype(bool)]
    print(f"    ONNX vision pred: shape={onnx_vis.shape}")

    # ---------------------------------------------------------------
    # 8. Compare
    # ---------------------------------------------------------------
    print("\n" + "=" * 60)
    print("Layer-by-layer comparison (cosine similarity):")

    for i in opts.layers_to_check:
        if i in pt_hs_by_layer and i in onnx_hs_by_layer:
            pt_val = pt_hs_by_layer[i].numpy()
            onnx_val = onnx_hs_by_layer[i]
            sim = cosine_similarity(pt_val, onnx_val)
            diff = np.abs(pt_val.astype(np.float64) - onnx_val.astype(np.float64))
            print(f"  Layer {i:02d}: cos={sim:.8f}  max_err={diff.max():.4f}  mean_err={diff.mean():.6f}")

    # Final vision output
    sim_final = cosine_similarity(pt_vis, onnx_vis)
    diff_final = np.abs(pt_vis.astype(np.float64) - onnx_vis.astype(np.float64))
    print(f"  Vision x_pred: cos={sim_final:.8f}  max_err={diff_final.max():.4f}  "
          f"mean_err={diff_final.mean():.6f}")
    print(f"  PT range:  [{pt_vis.min():.4f}, {pt_vis.max():.4f}]")
    print(f"  ONNX range: [{onnx_vis.min():.4f}, {onnx_vis.max():.4f}]")

    threshold = 0.99
    if sim_final > threshold:
        print(f"\n  ✓ PASS: Cosine similarity {sim_final:.8f} > {threshold}")
    else:
        print(f"\n  ✗ FAIL: Cosine similarity {sim_final:.8f} <= {threshold}")

    print(f"\nTiming: PT layers={pt_layer_time:.1f}s, ONNX layers={onnx_layer_time:.1f}s")
    print("=== Done ===")


if __name__ == "__main__":
    main()
