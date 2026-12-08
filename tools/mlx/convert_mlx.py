#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#   "mlx>=0.24,<1",
#   "numpy>=1.26,<3",
#   "Pillow>=10.4,<13",
#   "tokenizers>=0.21,<1",
#   "huggingface_hub>=0.28,<3",
#   "soxr>=0.5,<2",
# ]
# ///
"""Convert BidirLM/BidirLM-Omni-2.5B-Embedding into a compact 4-bit or 8-bit MLX checkpoint.

Produces a ready-to-publish HuggingFace folder (~1.4 GB at 4-bit, ~2.6 GB at 8-bit) with:
  - model.safetensors     (MLX-layout quantized weights, instant mmap load, zero compilation)
  - config.json           (includes MLX quantization metadata)
  - tokenizer.json        (copied from upstream)
  - omni.json             (manifest + optional check vectors for first-load verification)
  - files.json            (byte sizes + SHA-256 checksums for reliable resumable downloads)

Usage:
  uv run tools/mlx/convert_mlx.py --out ./BidirLM-Omni-2.5B-Embedding-MLX-4bit --bits 4
  uv run tools/mlx/convert_mlx.py --out ./BidirLM-Omni-2.5B-Embedding-MLX-4bit --bits 4 --upload BidirLM/BidirLM-Omni-2.5B-Embedding-MLX-4bit
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

BASE_MODEL = "BidirLM/BidirLM-Omni-2.5B-Embedding"
BASE_REVISION = "447a6e31be61b84443144afda21374339ce408e6"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def generate_check_assets(bf16_folder: Path, out_folder: Path, mlx_model) -> dict:
    """Create deterministic text/image/audio check samples and compare quantized MLX against bf16 MLX."""
    from PIL import Image
    import omni_mlx

    check_dir = out_folder / "check"
    check_dir.mkdir(parents=True, exist_ok=True)

    texts = [
        "a beach at sunset",
        "the invoice from the plumber",
        "Notes from the meeting: launch moves to March; design review next Tuesday; Sam owns the budget.",
    ]
    # Deterministic synthetic RGB gradient images
    img0 = Image.fromarray(
        np.stack(
            [
                np.tile(np.linspace(0, 255, 256, dtype=np.uint8), (192, 1)),
                np.tile(np.linspace(255, 0, 192, dtype=np.uint8)[:, None], (1, 256)),
                np.full((192, 256), 120, dtype=np.uint8),
            ],
            axis=-1,
        )
    )
    img1 = Image.fromarray(
        np.stack(
            [
                np.full((256, 192), 40, dtype=np.uint8),
                np.tile(np.linspace(20, 230, 192, dtype=np.uint8), (256, 1)),
                np.tile(np.linspace(200, 30, 256, dtype=np.uint8)[:, None], (1, 192)),
            ],
            axis=-1,
        )
    )
    img0.save(check_dir / "image0.png")
    img1.save(check_dir / "image1.png")

    # Deterministic 2-second 440 Hz + 880 Hz audio tone
    t = np.arange(omni_mlx.AUDIO_RATE * 2, dtype=np.float32) / omni_mlx.AUDIO_RATE
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) + 0.2 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    np.save(check_dir / "tone.npy", tone)

    print("Computing bf16 reference embeddings…")
    ref_model = omni_mlx.OmniModel(bf16_folder)
    ref_vecs = ref_model.encode_texts(texts) + ref_model.encode_images([img0, img1]) + [ref_model.encode_audio(tone, omni_mlx.AUDIO_RATE)]
    ref_arr = np.asarray(ref_vecs, dtype=np.float32)
    ref_arr /= np.linalg.norm(ref_arr, axis=1, keepdims=True)
    np.save(check_dir / "vectors.npy", ref_arr)
    del ref_model

    print("Verifying quantized MLX model against bf16 reference…")
    q_vecs = mlx_model.encode_texts(texts) + mlx_model.encode_images([img0, img1]) + [mlx_model.encode_audio(tone, omni_mlx.AUDIO_RATE)]
    q_arr = np.asarray(q_vecs, dtype=np.float32)
    q_arr /= np.linalg.norm(q_arr, axis=1, keepdims=True)
    sims = (q_arr * ref_arr).sum(axis=1)
    for label, sim in zip(["text0", "text1", "text2", "image0", "image1", "audio"], sims):
        print(f"  {label}: cosine agreement = {sim:.5f}")
    min_sim = float(sims.min())
    print(f"  minimum agreement = {min_sim:.5f}")
    return {
        "texts": texts,
        "images": ["check/image0.png", "check/image1.png"],
        "audio": "check/tone.npy",
        "vectors": "check/vectors.npy",
        "minimumAgreement": round(max(0.85, min(0.995, min_sim - 0.01)), 3),
    }


def convert(source: Path, out: Path, bits: int = 4, group_size: int = 64, verify: bool = True) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    import omni_mlx

    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((source / "config.json").read_text())

    print(f"Loading bf16 model from {source}…")
    BidirLMOmniMLX = omni_mlx._build_mlx_classes()
    model = BidirLMOmniMLX(cfg)
    raw: dict[str, mx.array] = {}
    for wf in sorted(source.glob("*.safetensors")):
        raw.update(mx.load(str(wf)))
    weights = omni_mlx.sanitize_weights(raw)
    model.load_weights(list(weights.items()), strict=False)
    mx.eval(model.parameters())

    if bits in (4, 6, 8):
        print(f"Quantizing to {bits}-bit (group_size={group_size})…")
        nn.quantize(model, group_size=group_size, bits=bits, class_predicate=omni_mlx.quantize_predicate)
        mx.eval(model.parameters())
        cfg["quantization"] = {"bits": bits, "group_size": group_size}
    else:
        cfg.pop("quantization", None)

    flat = dict(tree_flatten(model.parameters()))
    weights_path = out / "model.safetensors"
    print(f"Saving {len(flat)} tensors to {weights_path}…")
    mx.save_safetensors(str(weights_path), flat, metadata={"format": "docufind-omni-mlx", "bits": str(bits)})
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    shutil.copy2(Path(__file__).resolve().parents[2] / "backend" / "omni_mlx.py", out / "omni_mlx.py")
    shutil.copy2(source / "tokenizer.json", out / "tokenizer.json")
    for extra in ("tokenizer_config.json", "special_tokens_map.json"):
        if (source / extra).is_file():
            shutil.copy2(source / extra, out / extra)

    manifest = {
        "format": "docufind-omni-mlx",
        "version": 1,
        "baseModel": {"id": BASE_MODEL, "revision": BASE_REVISION},
        "dimensions": omni_mlx.HIDDEN,
        "quantization": cfg.get("quantization") or {"bits": 16},
    }
    if verify:
        loaded = omni_mlx.OmniModel(out)
        manifest["check"] = generate_check_assets(source, out, loaded)
        del loaded
    (out / "omni.json").write_text(json.dumps(manifest, indent=2) + "\n")

    card = f"""---
base_model: {BASE_MODEL}
library_name: mlx
license: apache-2.0
tags:
- mlx
- embeddings
- multimodal
- omnimodal
- bidirlm
- docufind
---

# BidirLM-Omni-2.5B-Embedding ({bits}-bit MLX)

Compact {bits}-bit Apple Silicon **MLX** conversion of [{BASE_MODEL}](https://huggingface.co/{BASE_MODEL}) (revision `{BASE_REVISION}`), built for [DocuFind](https://github.com/Theodb/DocuFind).

- **Zero compilation:** loads directly via `mmap` onto Apple Silicon GPU in ~1 second (no Core ML / Neural Engine build step).
- **Omnimodal 2048-D shared space:** embeds text, images, and audio natively with `mlx.core` / `mlx.nn`.
- **Quantization:** `{bits}-bit` affine (`group_size={group_size}`) on Transformer projections and token embeddings; convolutions, patch projection, position embeddings, and norms remain full precision.
"""
    (out / "README.md").write_text(card)

    # Build files.json manifest with sizes + SHA-256 for DocuFind's downloader
    files_manifest = {}
    for file_path in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "files.json"):
        rel = file_path.relative_to(out).as_posix()
        files_manifest[rel] = {"bytes": file_path.stat().st_size, "sha256": sha256_file(file_path)}
    (out / "files.json").write_text(json.dumps(files_manifest, indent=2) + "\n")

    total_gb = sum(entry["bytes"] for entry in files_manifest.values()) / 1e9
    print(f"Done in {time.perf_counter() - t0:.1f}s! Output size: {total_gb:.2f} GB ({out})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local BidirLM-Omni-2.5B-Embedding folder (downloaded from HF if omitted)")
    parser.add_argument("--out", type=Path, required=True, help="Output folder for the MLX checkpoint")
    parser.add_argument("--bits", type=int, choices=(4, 6, 8, 16), default=8, help="Quantization bits (default: 8)")
    parser.add_argument("--group-size", type=int, default=64, help="MLX quantization group size (default: 64)")
    parser.add_argument("--skip-verify", action="store_true", help="Skip bf16 vs quantized cosine verification")
    parser.add_argument("--upload-only", action="store_true", help="Skip conversion and only upload an existing --out folder")
    parser.add_argument("--upload", type=str, help="Optional HuggingFace repo ID to upload the converted folder to")
    args = parser.parse_args()

    if not args.upload_only:
        source = args.source
        if source is None:
            from huggingface_hub import snapshot_download
            print(f"Downloading {BASE_MODEL}@{BASE_REVISION}…")
            source = Path(
                snapshot_download(
                    BASE_MODEL,
                    revision=BASE_REVISION,
                    allow_patterns=["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
                )
            )
        convert(source, args.out, bits=args.bits, group_size=args.group_size, verify=not args.skip_verify)

    if args.upload:
        import os
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        from huggingface_hub import HfApi, constants
        constants.HF_HUB_DISABLE_XET = True
        api = HfApi()
        api.create_repo(args.upload, exist_ok=True, repo_type="model")
        print(f"Uploading {args.out} to https://huggingface.co/{args.upload}…")
        api.upload_folder(folder_path=str(args.out), repo_id=args.upload, repo_type="model")
        print("Upload complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
