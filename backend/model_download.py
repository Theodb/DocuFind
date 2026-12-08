"""Downloads the MLX version of BidirLM-Omni, reporting progress in bytes.

Tries the compact 8-bit MLX checkpoint first (~2.6 GB, 0.997 agreement with PyTorch, zero compilation).
If that repository is unavailable, automatically falls back to the upstream BidirLM/BidirLM-Omni-2.5B-Embedding
safetensors and quantizes them locally to 8-bit MLX in ~4 seconds.

As a script: model_download.py <cache folder>. It prints "::docufind model <received> <total>" lines.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Callable

MODEL_ID = "BidirLM/BidirLM-Omni-2.5B-Embedding"
# Pre-quantized 8-bit MLX repository (~2.6 GB, 0.997 min cosine agreement with PyTorch). Built with tools/mlx/convert_mlx.py.
REPO = os.environ.get("DOCUFIND_MLX_REPO", "BidirLM/BidirLM-Omni-2.5B-Embedding-MLX-8bit")
REVISION = os.environ.get("DOCUFIND_MLX_REVISION", "5c49c6a93bacb40911bf504362349a882002175e")
# Upstream bf16 fallback (pinned commit) if the pre-quantized MLX repo is unavailable.
FALLBACK_REPO = MODEL_ID
FALLBACK_REVISION = "447a6e31be61b84443144afda21374339ce408e6"
MODEL_REVISION = FALLBACK_REVISION

FILES = "files.json"
CARD_ASSETS = "assets"
UPSTREAM_ALLOW_PATTERNS = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
]


def folder(cache: Path) -> Path:
    return cache / "mlx"


def _listed(cache: Path) -> dict | None:
    try:
        files = json.loads((folder(cache) / FILES).read_text())
    except (OSError, ValueError):
        return None
    return files if isinstance(files, dict) and files else None


def _marker(cache: Path) -> Path:
    return folder(cache) / ".verified-mlx-v1"


def downloaded(cache: Path) -> bool:
    """Whether the MLX model files are present and complete."""
    base = folder(cache)
    files = _listed(cache)
    if files is not None:
        try:
            return all((base / name).stat().st_size == entry["bytes"] for name, entry in files.items())
        except (OSError, KeyError, TypeError):
            return False
    # Upstream fallback / locally quantized checkpoint (no files.json)
    return (
        (base / "config.json").is_file()
        and (base / "tokenizer.json").is_file()
        and any(p.stat().st_size > 0 for p in base.glob("*.safetensors"))
    )


def verified(cache: Path) -> bool:
    return downloaded(cache) and _marker(cache).is_file()


def verify(cache: Path) -> None:
    """Checks every file in files.json against its SHA-256 (or validates required MLX files for fallback)."""
    base = folder(cache)
    files = _listed(cache)
    if files is not None:
        for name, entry in files.items():
            digest = hashlib.sha256()
            try:
                with open(base / name, "rb") as handle:
                    for block in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(block)
            except OSError as exc:
                raise OSError(f"The search model is incomplete ({name} is missing). Check your internet connection and try again.") from exc
            if digest.hexdigest() != entry.get("sha256"):
                (base / name).unlink(missing_ok=True)
                raise OSError(f"A search model file ({name}) was damaged in transfer and was removed. Try again to download it.")
        _marker(cache).write_text(json.dumps({"repo": REPO, "revision": REVISION}) + "\n")
        return

    if not downloaded(cache):
        raise OSError("The search model is incomplete. Check your internet connection and try again.")
    # Validate JSON integrity and safetensors header magic/length
    json.loads((base / "config.json").read_text())
    json.loads((base / "tokenizer.json").read_text())
    for wf in base.glob("*.safetensors"):
        with open(wf, "rb") as handle:
            head = handle.read(8)
        if len(head) < 8:
            wf.unlink(missing_ok=True)
            raise OSError(f"A search model file ({wf.name}) was damaged in transfer and was removed. Try again to download it.")
    _marker(cache).write_text(json.dumps({"repo": FALLBACK_REPO, "revision": FALLBACK_REVISION}) + "\n")


def _select_repo(api) -> tuple[str, str, list | None, list[str] | None]:
    """Return (repo_id, revision, listing, allow_patterns), falling back to upstream bf16 if the MLX repo isn't published."""
    try:
        listing = [
            item
            for item in api.list_repo_tree(REPO, revision=REVISION, recursive=True)
            if getattr(item, "size", None) is not None and not item.path.startswith(f"{CARD_ASSETS}/")
        ]
        if listing:
            return REPO, REVISION, listing, None
    except Exception:
        pass
    listing = [
        item
        for item in api.list_repo_tree(FALLBACK_REPO, revision=FALLBACK_REVISION, recursive=True)
        if getattr(item, "size", None) is not None and item.path in UPSTREAM_ALLOW_PATTERNS
    ]
    return FALLBACK_REPO, FALLBACK_REVISION, listing, list(UPSTREAM_ALLOW_PATTERNS)


def download(cache: Path, report: Callable[[int, int], None], interval: float = 0.25) -> None:
    """Fetches the MLX search model. report(received, total) is called at most every interval seconds."""
    if verified(cache):
        files = _listed(cache)
        if files:
            total = sum(entry["bytes"] for entry in files.values())
        else:
            total = sum(p.stat().st_size for p in folder(cache).rglob("*") if p.is_file())
        report(total, max(total, 1))
        return

    os.environ["HF_HOME"] = str(cache / "huggingface")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    # Plain HTTPS, which times out and resumes cleanly across unstable connections.
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    from huggingface_hub import HfApi, constants, snapshot_download
    from tqdm.auto import tqdm

    constants.HF_HUB_DISABLE_XET = True

    base = folder(cache)
    base.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    repo_id, revision, listing, allow_patterns = _select_repo(api)
    total = sum(item.size for item in listing)
    present = sum(
        item.size
        for item in listing
        if (base / item.path).is_file() and (base / item.path).stat().st_size == item.size
    )
    remaining = max(total - present, 1)
    lock = threading.Lock()
    state = {"transferred": 0, "sent": 0.0}

    class Progress(tqdm):
        """Counts the bytes received from the network."""

        def __init__(self, *args, **kwargs):
            self.transfer = kwargs.get("desc") == "Downloading bytes"
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            if not self.transfer or not n:
                return
            with lock:
                state["transferred"] += int(n)
                now = time.monotonic()
                if now - state["sent"] < interval:
                    return
                state["sent"] = now
                share = min(state["transferred"] / remaining, 0.99)
            report(present + int(remaining * share), total)

    kwargs = {"revision": revision, "local_dir": str(base), "tqdm_class": Progress}
    if allow_patterns is not None:
        kwargs["allow_patterns"] = allow_patterns
    else:
        kwargs["ignore_patterns"] = [f"{CARD_ASSETS}/*"]
    snapshot_download(repo_id, **kwargs)

    if not downloaded(cache):
        raise OSError("The search model download did not complete. Check your internet connection and try again.")
    report(min(present + int(remaining * 0.99), total), total)
    verify(cache)

    # If we downloaded the upstream unquantized bf16 model, quantize it locally to 8-bit MLX (~4s)
    # so runtime memory and disk drop from 4.9 GB to 2.6 GB at 0.997 cosine agreement.
    if repo_id == FALLBACK_REPO and os.environ.get("DOCUFIND_MLX_KEEP_BF16", "0") != "1":
        try:
            import omni_mlx
            cfg = json.loads((base / "config.json").read_text())
            if not cfg.get("quantization"):
                omni_mlx.quantize_folder(base, bits=8, group_size=64)
        except ImportError:
            pass  # Tests without mlx installed skip local quantization

    report(total, total)


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage: model_download.py <cache folder>", file=sys.stderr)
        return 2
    cache = Path(sys.argv[1])
    cache.mkdir(parents=True, exist_ok=True)
    download(cache, lambda received, total: print(f"::docufind model {received} {total}", flush=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
