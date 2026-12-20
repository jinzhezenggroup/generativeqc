#!/usr/bin/env python3
"""Export an OMol25 DPA4 checkpoint to a standalone WASM32 SIMD + external weights bundle.

Example
-------
Export ``DPA4-Nano-OMol25`` with FP16 wire-compressed weights ready for hosting
on Hugging Face Hub or ModelScope:

    python3 tools/export_mlip_wasm.py \
        --checkpoint /path/to/DPA4-Nano-OMol25-100M-v20260820.pt \
        --model-id dpa4-nano-omol25 \
        --display-name "DPA4-Nano (OMol25)" \
        --out-dir dist/dpa4-nano-omol25 \
        --weight-dtype float16 \
        --compile-wasm \
        --eigen-include /path/to/eigen-5.0.1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from generativeqc.mlip.dpa4_wasm import export_dpa4_checkpoint


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compile a DeePMD DPA4 OMol25 checkpoint to dynamic WASM32 SIMD + external weights."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to .pt checkpoint")
    parser.add_argument(
        "--model-id", required=True, help="Artifact slug, e.g. dpa4-nano-omol25"
    )
    parser.add_argument(
        "--display-name", default=None, help="Human-readable display name"
    )
    parser.add_argument("--out-dir", required=True, help="Output bundle directory")
    parser.add_argument(
        "--weight-dtype",
        choices=("float32", "float16"),
        default="float32",
        help="Wire precision for float32 model weights in weights.bin (default: float32; float16 halves size)",
    )
    parser.add_argument(
        "--shard-mb",
        type=int,
        default=16,
        help="Maximum weight shard size in MiB (0 disables sharding; default: 16)",
    )
    parser.add_argument(
        "--compile-wasm",
        action="store_true",
        help="Invoke Emscripten (em++) to emit <model-id>.wasm and <model-id>.mjs",
    )
    parser.add_argument(
        "--threads",
        action="store_true",
        help="Also compile multi-threaded WASM-MT (<model-id>_mt.wasm + <model-id>_mt.mjs)",
    )
    parser.add_argument(
        "--pthread-pool-size",
        type=int,
        default=4,
        help="Emscripten pthread pool size when --threads is enabled (default: 4)",
    )
    parser.add_argument(
        "--webgpu",
        action="store_true",
        help="Also emit WebGPU 1.0 WGSL compute kernels (kernels.wgsl + webgpu_plan.json)",
    )
    parser.add_argument(
        "--eigen-include",
        default=None,
        help="Path to Eigen headers (enables SIMD128 Eigen GEMM in WASM)",
    )
    parser.add_argument("--emxx", default="em++", help="Emscripten C++ compiler binary")
    parser.add_argument(
        "--hf-url",
        default=None,
        help="Optional Hugging Face Hub base URL for manifest.mirrors.huggingface",
    )
    parser.add_argument(
        "--modelscope-url",
        default=None,
        help="Optional ModelScope base URL for manifest.mirrors.modelscope",
    )
    parser.add_argument(
        "--trust-checkpoint",
        action="store_true",
        help=(
            "Allow unrestricted torch.load(..., weights_only=False) for trusted legacy "
            "checkpoints that fail restricted weights_only=True loading. Never enable "
            "this for untrusted .pt files."
        ),
    )
    args = parser.parse_args(argv)

    artifact = export_dpa4_checkpoint(
        args.checkpoint,
        args.out_dir,
        model_id=args.model_id,
        display_name=args.display_name,
        weight_storage_dtype=args.weight_dtype,
        shard_mb=args.shard_mb,
        compile_wasm=args.compile_wasm,
        compile_wasm_mt=args.threads,
        pthread_pool_size=args.pthread_pool_size,
        export_webgpu=args.webgpu,
        eigen_include_dir=Path(args.eigen_include) if args.eigen_include else None,
        emxx=args.emxx,
        huggingface_base_url=args.hf_url,
        modelscope_base_url=args.modelscope_url,
        trust_checkpoint=args.trust_checkpoint,
    )
    print(json.dumps(artifact.manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
