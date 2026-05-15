"""
Phase 3 - Step 3.1: ONNX Inference Scheduler (CPU-backed, layer-by-layer).

Provides ONNXImageGenerationModel, which mirrors LowVRAMImageGenerationModel's
interface but runs the transformer forward pass via pre-exported ONNX models
and numpy computations on CPU.

All computation stays on CPU. The ONNX sessions use CPUExecutionProvider.
"""

import gc
import os
import time
from pathlib import Path
from typing import Optional

import numpy as np
import onnx
import onnxruntime as ort
import torch
import tqdm

from models.onnx_utils import (
    compute_mrope,
    build_attention_mask,
    load_rope_params,
)


class ONNXImageGenerationModel:
    """ONNX + CPU inference scheduler with per-layer loading/unloading.

    Mimics LowVRAMImageGenerationModel's forward interface so it can
    be plugged into pipeline.py's generate_image() with minimal changes.

    Persistent (always loaded) ONNX sessions:
        embed_tokens, t_embedder, x_embedder, rms_norm, final_layer

    On-demand ONNX sessions (loaded one at a time):
        decoder_layer_{0..N-1}
    """

    TMS_TOKEN_ID = 151673

    def __init__(
        self,
        model_path: str,
        onnx_dir: Optional[str] = None,
        num_layers: Optional[int] = None,
        dtype: str = "float16",
        layer_sleep: float = 0.0,
    ):
        self.model_path = Path(model_path)
        self.onnx_dir = Path(onnx_dir or "onnx_models")
        self.dtype_name = dtype
        self.np_dtype = np.float16 if dtype == "float16" else np.float32
        self.layer_sleep = layer_sleep

        # Load config
        self._load_config()

        self.num_layers = num_layers or self._num_layers

        # Load RoPE parameters
        rope_params = load_rope_params(str(self.model_path))
        self._inv_freq = rope_params["inv_freq"]
        self._mrope_section = rope_params["mrope_section"]
        self._attention_scaling = rope_params["attention_scaling"]
        self._head_dim = rope_params["head_dim"]

        # Create ONNX Runtime session options
        self._sess_options = ort.SessionOptions()
        self._sess_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        # Lower logging
        self._sess_options.log_severity_level = 3  # ERROR

        # Resolve execution providers (GPU priority, CPU fallback)
        self._providers = self._resolve_providers()

        # Load persistent (small) modules
        self._load_persistent_sessions()

        # Decoder layer sessions (loaded on demand)
        self._decoder_sessions = {}

        # Step info for progress display
        self._step_info = None

        # The original model's config (for pipeline compatibility)
        from models.qwen3_vl_transformers import Qwen3VLConfig
        self.config = Qwen3VLConfig.from_pretrained(str(self.model_path), trust_remote_code=True)

    @property
    def device(self):
        return self._device

    def _load_config(self):
        import json
        with open(self.model_path / "config.json") as f:
            config = json.load(f)
        tc = config.get("text_config", config)
        self._hidden_size = tc["hidden_size"]
        self._num_layers = tc["num_hidden_layers"]
        self._vocab_size = tc.get("vocab_size", 151936)
        self._device = torch.device("cpu")  # CPU-only for ONNX inference

    _GPU_PROVIDERS = [
        "MIGraphXExecutionProvider",
        "ROCMExecutionProvider",
        "CUDAExecutionProvider",
        "DmlExecutionProvider",
    ]

    @staticmethod
    def _resolve_providers():
        available = ort.get_available_providers()
        providers = []
        for ep in ONNXImageGenerationModel._GPU_PROVIDERS:
            if ep in available:
                providers.append(ep)
                break
        providers.append("CPUExecutionProvider")
        print(f"[onnx_model] Available providers: {available}")
        print(f"[onnx_model] Using providers: {providers}")
        return providers

    def _make_session(self, name):
        path = self.onnx_dir.resolve() / f"{name}.onnx"
        if not path.exists():
            raise FileNotFoundError(f"ONNX model not found: {path}")
        if "MIGraphXExecutionProvider" in self._providers:
            model = onnx.load(str(path))
            model_bytes = model.SerializeToString()
            del model
            return ort.InferenceSession(
                model_bytes,
                sess_options=self._sess_options,
                providers=self._providers,
            )
        return ort.InferenceSession(
            str(path),
            sess_options=self._sess_options,
            providers=self._providers,
        )

    def _load_persistent_sessions(self):
        self._embed_session = self._make_session("embed_tokens")
        self._t_embedder_session = self._make_session("t_embedder")
        self._x_embedder_session = self._make_session("x_embedder")
        self._norm_session = self._make_session("rms_norm")
        self._final_layer_session = self._make_session("final_layer")
        print(f"[onnx_model] Persistent sessions loaded "
              f"(embed, t_embedder, x_embedder, norm, final_layer)")

    def _load_decoder_session(self, idx):
        if idx not in self._decoder_sessions:
            self._decoder_sessions[idx] = self._make_session(
                f"decoder_layer_{idx}"
            )
        return self._decoder_sessions[idx]

    def _unload_decoder_session(self, idx):
        if idx in self._decoder_sessions:
            del self._decoder_sessions[idx]
            gc.collect()

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, input_ids, position_ids, vinputs, timestep,
                token_types, pixel_values=None, image_grid_thw=None,
                use_flash_attn=False, **kwargs):
        """Execute the transformer forward pass on CPU via ONNX Runtime.

        All input tensors are PyTorch tensors on the current device.
        They are converted to numpy for ONNX inference.

        Returns:
            x_pred: numpy array [1, total_seq_len, 3072] (patch-space prediction)
        """
        # Convert inputs to float16 numpy on CPU
        input_ids_np = np.asarray(input_ids.cpu(), dtype=np.int64)
        timestep_np = np.asarray(timestep.cpu().reshape(-1), dtype=self.np_dtype)
        vinputs_np = np.asarray(vinputs.cpu(), dtype=self.np_dtype)
        token_types_np = np.asarray(token_types.cpu(), dtype=np.float32)

        # Ensure correct shapes
        if token_types_np.ndim == 1:
            token_types_np = token_types_np[np.newaxis, :]
        elif token_types_np.ndim == 2 and token_types_np.shape[-1] == 1:
            token_types_np = token_types_np.squeeze(-1)[np.newaxis, :]

        batch_size = 1

        # 1. Text token embeddings
        inputs_embeds = self._embed_session.run(
            None, {"input_ids": input_ids_np}
        )[0]  # [1, txt_seq_len, hidden]
        txt_seq_len = inputs_embeds.shape[1]

        # 2. Timestep embedding → inject at tms_token positions
        t_emb = self._t_embedder_session.run(
            None, {"timestep": timestep_np}
        )[0]  # [1, hidden]

        tms_positions = input_ids_np[0] == self.TMS_TOKEN_ID  # [txt_seq_len]
        tms_count = tms_positions.sum()
        if tms_count > 0:
            tms_mask_3d = np.broadcast_to(
                tms_positions[np.newaxis, :, np.newaxis],
                inputs_embeds.shape,
            )
            t_emb_expanded = np.broadcast_to(
                t_emb[:, np.newaxis, :], (1, txt_seq_len, self._hidden_size)
            )
            inputs_embeds = np.where(tms_mask_3d, t_emb_expanded, inputs_embeds.astype(t_emb.dtype))

        # 3. Vinputs embedding
        vinputs_embedded = self._x_embedder_session.run(
            None, {"vinputs": vinputs_np}
        )[0]  # [1, num_patches, hidden]

        # 4. Concat
        inputs_embeds = np.concatenate(
            [inputs_embeds, vinputs_embedded.astype(inputs_embeds.dtype)], axis=1
        )
        total_seq_len = inputs_embeds.shape[1]

        # 5. Build attention mask
        attention_mask = build_attention_mask(
            token_types_np, total_seq_len, dtype=self.np_dtype
        )

        # 6. Compute RoPE cos/sin
        if isinstance(position_ids, list):
            import torch
            position_ids = torch.cat(position_ids, dim=-1) if position_ids else None
        position_ids_np = np.asarray(position_ids.cpu(), dtype=np.float32)
        if position_ids_np.ndim == 2:
            position_ids_np = position_ids_np[None, ...].repeat(3, axis=0)
        elif position_ids_np.ndim == 3 and position_ids_np.shape[0] == 4:
            position_ids_np = position_ids_np[1:]  # skip text position_ids

        cos, sin = compute_mrope(
            position_ids_np, self._inv_freq,
            self._mrope_section, self._attention_scaling,
            dtype=self.np_dtype,
        )

        # 7. Decoder layers (on-demand loading)
        hidden_states = inputs_embeds
        step_label = f" {self._step_info}" if self._step_info else ""
        for layer_idx in tqdm.tqdm(
            range(self.num_layers), desc=f"Decoder layers{step_label}", unit="layer",
            position=1, leave=False,
        ):
            sess = self._load_decoder_session(layer_idx)
            outputs = sess.run(
                None,
                {
                    "hidden_states": hidden_states,
                    "attention_mask": attention_mask,
                    "cos": cos,
                    "sin": sin,
                },
            )
            hidden_states = outputs[0]
            # Clip to prevent fp16 overflow from accumulating across deep layers
            # (HiDream-O1 deep layers have large RMSNorm weights)
            hidden_states = np.clip(hidden_states, -5000.0, 5000.0)
            self._unload_decoder_session(layer_idx)

        # 8. Norm
        hidden_states = self._norm_session.run(
            None, {"hidden_states": hidden_states}
        )[0]

        # 9. Final layer → x_pred
        x_pred = self._final_layer_session.run(
            None, {"hidden_states": hidden_states}
        )[0]

        return x_pred  # [1, total_seq_len, 3072]


def to_numpy(tensor):
    """Convert a PyTorch tensor to numpy (on CPU)."""
    return np.asarray(tensor.cpu())


def from_numpy(arr, device="cpu", dtype=None):
    """Convert a numpy array to a PyTorch tensor."""
    import torch
    t = torch.from_numpy(np.asarray(arr))
    if dtype is not None:
        t = t.to(dtype)
    return t.to(device)
