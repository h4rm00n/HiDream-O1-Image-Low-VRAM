"""
MNN operator coverage test for HiDream-O1-Image ONNX models.
Converts each ONNX model to MNN format and runs a smoke inference test.

Usage:
    python scripts/test_mnn_coverage.py [--onnx_dir onnx_models] [--mnn_dir mnn_models] [--backend CPU|Vulkan]
"""

import argparse
import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

# Patch the MNN .so execstack issue before import (only needed once)
_so_path = None
try:
    import _mnncengine
    _so_path = _mnncengine.__file__
except Exception:
    pass

if _so_path and os.path.exists(_so_path):
    import struct
    try:
        with open(_so_path, 'r+b') as f:
            f.seek(0)
            magic = f.read(4)
            if magic == b'\x7fELF':
                f.seek(0x36)
                phentsize = struct.unpack('<H', f.read(2))[0]
                f.seek(0x38)
                phnum = struct.unpack('<H', f.read(2))[0]
                f.seek(0x20)
                phoff = struct.unpack('<Q', f.read(8))[0]
                for i in range(phnum):
                    pos = phoff + i * phentsize
                    f.seek(pos)
                    p_type = struct.unpack('<I', f.read(4))[0]
                    if p_type == 0x6474E551:  # PT_GNU_STACK
                        f.seek(pos + 4)
                        curr_flags = struct.unpack('<I', f.read(4))[0]
                        if curr_flags & 0x1:  # has X bit
                            f.seek(pos + 4)
                            f.write(struct.pack('<I', curr_flags & ~0x1))  # clear X
    except Exception:
        pass

import MNN
import onnx


# ---------------------------------------------------------------------------
# Model metadata helpers
# ---------------------------------------------------------------------------
def _get_model_inputs(onnx_path):
    """Extract input name/shape/dtype from ONNX model."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    inputs = []
    for inp in model.graph.input:
        shape = []
        if inp.type.tensor_type.shape.dim:
            for d in inp.type.tensor_type.shape.dim:
                shape.append(d.dim_value if d.dim_value else 1)
        inp_dtype = inp.type.tensor_type.elem_type
        inputs.append({
            "name": inp.name,
            "shape": shape,
            "elem_type": inp_dtype,
        })
    output_name = model.graph.output[0].name if model.graph.output else "output"
    return inputs, output_name


ONNX_DTYPE_TO_NP = {
    1: np.float32,  6: np.int32,   7: np.int64,
    10: np.float16, 11: np.double, 12: np.uint32,
}

MNN_DTYPE_FROM_NP = {
    np.float32: MNN.Halide_Type_Float,
    np.float16: MNN.Halide_Type_Float,
    np.int32:   MNN.Halide_Type_Int,
    np.int64:   MNN.Halide_Type_Int,
}


def generate_random_inputs(metadata):
    """Generate random test inputs matching ONNX model input specs."""
    inputs = {}
    for inp in metadata:
        shape = inp["shape"]
        np_dtype = ONNX_DTYPE_TO_NP.get(inp["elem_type"], np.float32)
        if inp["elem_type"] == 7:  # int64
            arr = np.random.randint(0, 1000, shape, dtype=np_dtype)
        else:
            arr = np.random.randn(*shape).astype(np_dtype)
        inputs[inp["name"]] = arr
    return inputs


# ---------------------------------------------------------------------------
# MNN conversion & inference
# ---------------------------------------------------------------------------
def convert_onnx_to_mnn(onnx_path, mnn_path, verbose=False):
    """Convert ONNX model to MNN format using MNN's converter API."""
    try:
        # MNN.Converter is available in MNN >= 2.x
        converter = getattr(MNN, 'Converter', None)
        if converter is None:
            raise RuntimeError("MNN.Converter not available in this build")

        # Create temp MNN model via memory conversion
        # MNN 3.x uses MNN.Tools.mnnconvert or direct loading
        # Try loading ONNX directly first (MNN supports ONNX in some versions)
        pass
    except Exception:
        pass

    # MNN 3.x approach: try loading ONNX file directly via MNN.Express
    try:
        var_map = MNN.Express.load_as_dict(str(onnx_path))
        if var_map is None or len(var_map) == 0:
            return False, "MNN.Express.load_as_dict returned empty"
        # Save to .mnn file
        MNN.Express.save(var_map.values(), str(mnn_path))
        return True, None
    except Exception as e:
        return False, str(e)


def run_mnn_inference(mnn_path, inputs, backend="CPU", verbose=False):
    """Run MNN inference with given inputs."""
    import MNN.expr as _F
    try:
        # Load model
        var_map = MNN.Express.load_as_dict(str(mnn_path))
        if var_map is None or len(var_map) == 0:
            return None, f"load_as_dict returned empty"

        # Find output variables (those not assigned to any node's input list)
        # Simpler: use MNN interpreter
        return None, "using interpreter instead"
    except Exception as e:
        return None, str(e)


def test_with_interpreter(mnn_path, input_dict, backend="CPU", verbose=False):
    """Test MNN model via Interpreter (production API)."""
    import MNN.cnn as cnn

    # Configure backend
    forward_type = getattr(MNN, f'MNN_FORWARD_{backend.upper()}', MNN.MNN_FORWARD_CPU)
    config = {
        'backend': forward_type,
        'precision': 'high',
    }

    try:
        net = MNN.nn.load_module_from_file(
            str(mnn_path), list(input_dict.keys()), list(input_dict.keys()),
            runtime_manager=config,
        )
        # net is a nn.Module; forward
        if net is None:
            return None, "MNN.nn.load_module_from_file returned None"
        return net, None
    except Exception as e:
        return None, str(e)


def test_onnx_directly(onnx_path, input_dict, backend="CPU", verbose=False):
    """Try running ONNX model directly via MNN Express."""
    import MNN.expr as _F

    config = {
        'backend': getattr(MNN, f'MNN_FORWARD_{backend.upper()}', MNN.MNN_FORWARD_CPU),
        'precision': 'high',
    }

    try:
        # Load ONNX into MNN compute graph via Express
        net = MNN.nn.load_module_from_file(
            str(onnx_path), list(input_dict.keys()), list(input_dict.keys()),
            runtime_manager=config,
        )
        return net, None
    except Exception as e:
        return None, str(e)


# ---------------------------------------------------------------------------
# Main test loop
# ---------------------------------------------------------------------------

BACKEND_COLORS = {
    "CPU": "\033[96m",    # cyan
    "Vulkan": "\033[95m", # magenta
    "RESET": "\033[0m",
}


def main():
    parser = argparse.ArgumentParser(description="MNN coverage test for ONNX models")
    parser.add_argument("--onnx_dir", type=str, default="onnx_models")
    parser.add_argument("--mnn_dir", type=str, default="mnn_models")
    parser.add_argument("--backend", type=str, default="CPU", choices=["CPU", "Vulkan", "OpenCL"])
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Max models to test (0=all)")
    parser.add_argument("--skip_convert", action="store_true", help="Skip MNN conversion, test ONNX directly")
    args = parser.parse_args()

    onnx_dir = Path(args.onnx_dir)
    mnn_dir = Path(args.mnn_dir)
    mnn_dir.mkdir(exist_ok=True)

    # Collect ONNX models
    onnx_files = sorted(onnx_dir.glob("*.onnx"))
    if not onnx_files:
        print(f"[ERROR] No .onnx files found in {onnx_dir}")
        sys.exit(1)

    # Classify
    persistent = [f for f in onnx_files if not f.stem.startswith("decoder_layer")]
    decoders = [f for f in onnx_files if f.stem.startswith("decoder_layer")]
    # Sort decoders by index
    decoders.sort(key=lambda x: int(x.stem.split("_")[-1]))
    all_models = persistent + decoders

    if args.limit > 0:
        all_models = all_models[:args.limit]

    print(f"\n{'='*70}")
    print(f"  MNN Coverage Test — {len(all_models)} models, backend={args.backend}")
    print(f"  ONNX dir: {onnx_dir}")
    print(f"  MNN dir:  {mnn_dir}")
    print(f"{'='*70}\n")

    results = {
        "passed": [],
        "failed_convert": [],
        "failed_infer": [],
        "ops_all": set(),
    }
    timing = defaultdict(list)

    for onnx_path in all_models:
        name = onnx_path.stem
        mnn_path = mnn_dir / f"{name}.mnn"

        # ------------------------------------------------------------------
        # Step 1: Get metadata
        # ------------------------------------------------------------------
        try:
            meta, out_name = _get_model_inputs(onnx_path)
        except Exception as e:
            print(f"  [{name}] ✗ METADATA: {e}")
            results["failed_convert"].append({"name": name, "error": str(e)})
            continue

        # ------------------------------------------------------------------
        # Step 2: Convert ONNX → MNN (or load ONNX directly)
        # ------------------------------------------------------------------
        t0 = time.time()
        if args.skip_convert:
            test_path = onnx_path
            convert_ok = True
            convert_err = None
        else:
            if mnn_path.exists():
                convert_ok = True
                convert_err = None
                test_path = mnn_path
            else:
                convert_ok, convert_err = convert_onnx_to_mnn(onnx_path, mnn_path, args.verbose)
                test_path = mnn_path if convert_ok else None

        t_convert = time.time() - t0

        if not convert_ok:
            print(f"  [{name}] ✗ CONVERT: {convert_err}")
            results["failed_convert"].append({"name": name, "error": convert_err})
            continue

        if test_path is None:
            print(f"  [{name}] ✗ CONVERT: unknown error (test_path=None)")
            results["failed_convert"].append({"name": name, "error": "test_path is None"})
            continue

        # ------------------------------------------------------------------
        # Step 3: Generate test inputs
        # ------------------------------------------------------------------
        try:
            test_inputs = generate_random_inputs(meta)
        except Exception as e:
            results["failed_infer"].append({"name": name, "error": f"input gen: {e}"})
            continue

        # ------------------------------------------------------------------
        # Step 4: Run inference
        # ------------------------------------------------------------------
        t0 = time.time()
        try:
            net, err = test_onnx_directly(test_path, test_inputs, args.backend, args.verbose)
        except Exception as e:
            net, err = None, str(e)

        t_infer = time.time() - t0

        if net is None:
            print(f"  [{name}] ✗ INFER: {err}")
            results["failed_infer"].append({"name": name, "error": err})
            continue

        # ------------------------------------------------------------------
        # Step 5: Forward pass
        # ------------------------------------------------------------------
        try:
            # MNN nn.Module forward
            output = net.forward(*[MNN.expr.const(v, list(v.shape)) for v in test_inputs.values()])
            output_np = np.asarray(output.read())
            results["passed"].append({
                "name": name,
                "convert_s": round(t_convert, 3),
                "infer_s": round(t_infer, 3),
                "output_shape": output_np.shape if output_np is not None else "?",
                "output_range": (float(output_np.min()), float(output_np.max())) if output_np is not None else None,
                "has_nan": bool(np.any(np.isnan(output_np))) if output_np is not None else None,
            })
            print(f"  {BACKEND_COLORS.get(args.backend, '')}[{name}] ✓ PASS  "
                  f"convert={t_convert:.2f}s  infer={t_infer:.2f}s  "
                  f"out_shape={output_np.shape}"
                  f"{BACKEND_COLORS['RESET']}")
        except Exception as e:
            print(f"  [{name}] ✗ FORWARD: {e}")
            results["failed_infer"].append({"name": name, "error": str(e)})
            continue

        gc.collect()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    n_total = len(all_models)
    n_pass = len(results["passed"])
    n_conv_fail = len(results["failed_convert"])
    n_infer_fail = len(results["failed_infer"])

    print(f"\n{'='*70}")
    print(f"  SUMMARY (backend={args.backend})")
    print(f"{'='*70}")
    print(f"  Total models:      {n_total}")
    print(f"  Passed:            {n_pass} ({100*n_pass/max(1,n_total):.1f}%)")
    print(f"  Convert failed:    {n_conv_fail}")
    print(f"  Inference failed:  {n_infer_fail}")

    if results["failed_convert"]:
        print(f"\n  Conversion failures:")
        for r in results["failed_convert"]:
            print(f"    - {r['name']}: {r['error'][:120]}")

    if results["failed_infer"]:
        print(f"\n  Inference failures:")
        for r in results["failed_infer"]:
            print(f"    - {r['name']}: {r['error'][:120]}")

    if results["passed"]:
        convert_times = [r['convert_s'] for r in results['passed']]
        infer_times = [r['infer_s'] for r in results['passed']]
        print(f"\n  Timing:")
        print(f"    Convert: avg={np.mean(convert_times):.2f}s, "
              f"min={np.min(convert_times):.2f}s, max={np.max(convert_times):.2f}s")
        print(f"    Infer:   avg={np.mean(infer_times):.2f}s, "
              f"min={np.min(infer_times):.2f}s, max={np.max(infer_times):.2f}s")

    # Save results
    report_path = mnn_dir / "coverage_report.json"
    with open(report_path, "w") as f:
        json.dump({
            "backend": args.backend,
            "total": n_total,
            "passed": n_pass,
            "convert_failed": n_conv_fail,
            "infer_failed": n_infer_fail,
            "details": results["passed"] + results["failed_convert"] + results["failed_infer"],
        }, f, indent=2)
    print(f"\n  Report saved to: {report_path}")

    if n_pass == n_total:
        print(f"\n  ✅ ALL {n_total} models passed MNN coverage test!")
    elif n_pass > 0:
        print(f"\n  ⚠️  Partial coverage: {n_pass}/{n_total} passed")
    else:
        print(f"\n  ❌ No models passed. Check errors above.")

    return 0 if n_pass == n_total else 1


if __name__ == "__main__":
    sys.exit(main())
