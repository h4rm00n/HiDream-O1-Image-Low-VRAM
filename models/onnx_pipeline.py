"""
Phase 3 - Step 3.4: ONNX denoising pipeline.

Wraps ONNXImageGenerationModel into a generate_image() function compatible
with the existing pipeline.py interface.

Currently supports text-to-image (T2I) only.
Image-conditioned generation (I2I) requires vision encoder ONNX export
(Phase 2 Step 2.3, not yet implemented).
"""

import einops
import numpy as np
import torch
import tqdm
from PIL import Image

from models.onnx_model import ONNXImageGenerationModel

PATCH_SIZE = 32
TIMESTEP_TOKEN_NUM = 1


def generate_image_onnx(
        model_path: str,
        onnx_dir: str,
        prompt: str,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 28,
        guidance_scale: float = 5.0,
        seed: int = 42,
        output_image: str = "output_onnx.png",
        dtype: str = "float16",
        layer_sleep: float = 0.0,
        ref_images: list = None,
        scheduler_name: str = "default",
) -> Image.Image:
    """Generate an image using the ONNX + CPU inference pipeline.

    Args:
        model_path: path to HuggingFace model directory (for tokenizer/config)
        onnx_dir: path to pre-exported ONNX models
        prompt: text prompt
        height, width: output image dimensions (must be multiples of PATCH_SIZE)
        num_inference_steps: number of denoising steps
        guidance_scale: CFG scale
        seed: random seed
        output_image: path to save the output image
        dtype: model dtype ("float16" or "float32")
        layer_sleep: seconds to sleep after each decoder layer (throttle)
        ref_images: list of reference image paths (I2I, NOT YET SUPPORTED)
        scheduler_name: "default" (UniPC) or "flow_match" (Euler)

    Returns:
        PIL Image
    """
    if ref_images:
        raise NotImplementedError(
            "I2I (image-conditioned) generation is not yet supported. "
            "Vision encoder ONNX export not implemented."
        )

    from transformers import AutoProcessor
    from models.qwen3_vl_transformers import Qwen3VLConfig
    from models.pipeline import (
        build_t2i_text_sample,
        build_scheduler,
        NOISE_SCALE,
    )
    from models.utils import get_rope_index_fix_point, find_closest_resolution

    device = torch.device("cpu")

    # Snap resolution
    w, h = find_closest_resolution(width, height)
    if w != width or h != height:
        print(f"[info] Resolution snapped: {width}x{height} -> {w}x{h}")
        width, height = w, h

    h_patches = height // PATCH_SIZE
    w_patches = width // PATCH_SIZE

    # Load tokenizer and processor
    print(f"[onnx_pipeline] Loading processor from {model_path}")
    processor = AutoProcessor.from_pretrained(model_path)
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor

    # Add special tokens
    tokenizer.boi_token = "<|boi_token|>"
    tokenizer.bor_token = "<|bor_token|>"
    tokenizer.eor_token = "<|eor_token|>"
    tokenizer.bot_token = "<|bot_token|>"
    tokenizer.tms_token = "<|tms_token|>"

    model_config = Qwen3VLConfig.from_pretrained(model_path, trust_remote_code=True)

    # Build text samples
    cond_sample = build_t2i_text_sample(
        prompt, height, width, tokenizer, processor, model_config
    )
    uncond_sample = None
    if guidance_scale > 1.0:
        uncond_sample = build_t2i_text_sample(
            " ", height, width, tokenizer, processor, model_config
        )

    # Initialize ONNX model
    print(f"[onnx_pipeline] Loading ONNX model from {onnx_dir}")
    onnx_model = ONNXImageGenerationModel(
        model_path=model_path,
        onnx_dir=onnx_dir,
        dtype=dtype,
        layer_sleep=layer_sleep,
    )

    # Initialize noise
    torch.manual_seed(seed + 1)
    noise_scale = NOISE_SCALE
    noise = noise_scale * torch.randn(
        (1, 3, height, width),
        generator=torch.Generator("cpu").manual_seed(seed + 1),
    )
    z = einops.rearrange(
        noise, "B C (H p1) (W p2) -> B (H W) (C p1 p2)",
        p1=PATCH_SIZE, p2=PATCH_SIZE,
    ).to(device, torch.float32)

    # Scheduler
    from models.pipeline import DEFAULT_TIMESTEPS
    sched = build_scheduler(
        num_inference_steps, DEFAULT_TIMESTEPS[:num_inference_steps],
        shift=3.0, device=device, scheduler_name=scheduler_name,
    )

    tgt_image_len = h_patches * w_patches
    T_EPS = 0.001

    def forward_once(sample, z_in, t_val):
        """Single ONNX forward call for one sample."""
        input_ids = sample["input_ids"].unsqueeze(0) if sample["input_ids"].ndim == 1 else sample["input_ids"]
        position_ids = sample["position_ids"]
        token_types = sample["token_types"]

        # ONNX forward
        x_pred_np = onnx_model.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            vinputs=z_in,
            timestep=torch.tensor([t_val]),
            token_types=token_types,
        )
        # x_pred_np: [1, total_seq_len, 3072]
        x_pred = torch.from_numpy(np.asarray(x_pred_np)).to(device, torch.float32)

        # Extract vision tokens (vinput_mask selects gen+ref positions)
        vinput_mask = sample["vinput_mask"]
        if vinput_mask.ndim == 1:
            vinput_mask = vinput_mask.unsqueeze(0)
        x_pred_vis = x_pred[0, vinput_mask[0]].unsqueeze(0)
        return x_pred_vis

    # Denoising loop
    for step_idx, step_t in enumerate(
        tqdm.tqdm(sched.timesteps, desc="Denoising", unit="step")
    ):
        total_steps = len(sched.timesteps)
        step_label = f"step {step_idx + 1}/{total_steps}"
        onnx_model._step_info = step_label

        t_pixeldit = 1.0 - step_t.float() / 1000.0
        sigma = (step_t.float() / 1000.0).clamp_min(T_EPS)

        # Conditional
        onnx_model._step_info = step_label + " [cond]"
        x_pred_cond = forward_once(cond_sample, z, t_pixeldit.item())
        v_cond = (x_pred_cond.to(torch.float32) - z.to(torch.float32)) / sigma

        if uncond_sample is not None:
            onnx_model._step_info = step_label + " [uncond]"
            x_pred_uncond = forward_once(uncond_sample, z, t_pixeldit.item())
            v_uncond = (x_pred_uncond.to(torch.float32) - z.to(torch.float32)) / sigma
            v_guided = v_uncond + guidance_scale * (v_cond - v_uncond)
        else:
            v_guided = v_cond

        model_output = -v_guided
        z = sched.step(
            model_output.float(), step_t.to(torch.float32), z.float(),
            return_dict=False,
        )[0].to(torch.float32)

    # Decode final image
    img = (z + 1) / 2
    img = einops.rearrange(
        img.cpu().float(),
        "B (H W) (C p1 p2) -> B C (H p1) (W p2)",
        H=h_patches, W=w_patches, p1=PATCH_SIZE, p2=PATCH_SIZE,
    )
    arr = np.round(
        np.clip(img[0].numpy().transpose(1, 2, 0) * 255, 0, 255)
    ).astype(np.uint8)
    result = Image.fromarray(arr).convert("RGB")

    if output_image:
        result.save(output_image)
        print(f"[onnx_pipeline] Saved to {output_image}")

    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("ONNX Image Generation")
    parser.add_argument("--model_path", type=str, required=True,
                        help="Path to HuggingFace model")
    parser.add_argument("--onnx_dir", type=str, default="onnx_models",
                        help="Path to exported ONNX models")
    parser.add_argument("--prompt", type=str,
                        default="A cat sitting on a chair")
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance_scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="output_onnx.png")
    parser.add_argument("--dtype", type=str, default="float16")
    parser.add_argument("--sleep", type=float, default=0.0,
                        help="Sleep seconds after each decoder layer")
    parser.add_argument("--scheduler", type=str, default="default",
                        choices=["default", "flow_match"])

    args = parser.parse_args()

    generate_image_onnx(
        model_path=args.model_path,
        onnx_dir=args.onnx_dir,
        prompt=args.prompt,
        height=args.height,
        width=args.width,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        output_image=args.output,
        dtype=args.dtype,
        layer_sleep=args.sleep,
        scheduler_name=args.scheduler,
    )
