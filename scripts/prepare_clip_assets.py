#!/usr/bin/env python3
"""Download once and export the CLIP text branch as portable local assets.

Run this script on a machine that can access Hugging Face. The output contains
only the CLIP text model and tokenizer used by CLEAR-Mammo, rather than the
unused vision branch of the full CLIP checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="openai/clip-vit-base-patch32")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "weights" / "clip-vit-base-patch32",
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()) and not args.force:
        parser.error(f"Output is not empty: {output}. Use --force to replace files.")
    output.mkdir(parents=True, exist_ok=True)

    try:
        import transformers
        from transformers import CLIPTextModel, CLIPTokenizer
    except ImportError as exc:
        raise SystemExit(
            "transformers is required. Install requirements.txt first."
        ) from exc

    print(f"Downloading CLIP text model from {args.source} ...")
    model = CLIPTextModel.from_pretrained(
        args.source,
        cache_dir=str(args.cache_dir) if args.cache_dir else None,
        use_safetensors=True,
    )
    tokenizer = CLIPTokenizer.from_pretrained(
        args.source,
        cache_dir=str(args.cache_dir) if args.cache_dir else None,
    )

    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)

    files = {}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "asset_manifest.json":
            files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256(path)}
    manifest = {
        "source": args.source,
        "asset_type": "CLIPTextModel + CLIPTokenizer",
        "transformers_version": transformers.__version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": files,
    }
    (output / "asset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    from src.utilities.offline_assets import validate_clip_assets

    missing = validate_clip_assets(output)
    if missing:
        raise SystemExit(f"Export incomplete; missing: {', '.join(missing)}")
    size_mb = sum(item["bytes"] for item in files.values()) / 1024**2
    print(f"Portable CLIP text assets ready: {output} ({size_mb:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
