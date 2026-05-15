import argparse

from models.onnx_pipeline import generate_image_onnx
from models.pipeline import DEFAULT_TIMESTEPS


def main():
    p = argparse.ArgumentParser(
        "ONNX-based HiDream-O1 inference (layer-by-layer, CPU-backed)"
    )
    p.add_argument(
        "--model_path", type=str, required=True,
        help="Path to HuggingFace model directory (for tokenizer/config)",
    )
    p.add_argument(
        "--onnx_dir", type=str, default="onnx_models",
        help="Path to pre-exported ONNX model files",
    )
    p.add_argument(
        "--prompt", type=str,
        default="medium shot, eye-level, front view. A woman is seated in an "
                "ornate bedroom, illuminated by candlelight, with a calm and "
                "composed expression.",
    )
    p.add_argument(
        "--ref_images", nargs="*", default=[],
        help="Path to reference images (I2I not yet supported)",
    )
    p.add_argument("--output_image", type=str, default="output_onnx.png")
    p.add_argument("--height", type=int, default=2048)
    p.add_argument("--width", type=int, default=2048)
    p.add_argument(
        "--model_type", type=str, default="dev",
        choices=["full", "dev"],
    )
    p.add_argument("--seed", type=int, default=32)
    p.add_argument("--guidance_scale", type=float, default=5.0)
    p.add_argument("--noise_scale_start", type=float, default=7.5)
    p.add_argument("--noise_scale_end", type=float, default=7.5)
    p.add_argument("--noise_clip_std", type=float, default=2.5)
    p.add_argument(
        "--sleep", type=float, default=0,
        help="Seconds to sleep after each decoder layer (throttle)",
    )
    p.add_argument(
        "--dtype", type=str, default="float16",
        choices=["float16", "float32"],
        help="ONNX model dtype (bfloat16 not supported)",
    )
    p.add_argument(
        "--scheduler", type=str, default="default",
        choices=["default", "flow_match"],
        help="Scheduler type: UniPC (default) or Euler (flow_match)",
    )
    p.add_argument(
        "--keep_original_aspect",
        action="store_true",
        help="When exactly one reference image is provided, resize it with "
             "max_size=2048 and use its dimensions for the target image "
             "(preserves the reference's aspect ratio).",
    )
    args = p.parse_args()

    if args.model_type == "full":
        num_inference_steps = 50
        guidance_scale = args.guidance_scale
        scheduler_name = "default"
    else:
        num_inference_steps = 28
        guidance_scale = args.guidance_scale
        scheduler_name = args.scheduler

    generate_image_onnx(
        model_path=args.model_path,
        onnx_dir=args.onnx_dir,
        prompt=args.prompt,
        height=args.height,
        width=args.width,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        seed=args.seed,
        output_image=args.output_image,
        dtype=args.dtype,
        layer_sleep=args.sleep,
        ref_images=args.ref_images,
        scheduler_name=scheduler_name,
    )


if __name__ == "__main__":
    main()
