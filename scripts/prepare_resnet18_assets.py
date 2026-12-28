#!/usr/bin/env python3
"""Export torchvision ResNet18 ImageNet weights for the offline baseline."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "weights" / "resnet18-imagenet1k-v1.pth",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists() and not args.force:
        parser.error(f"Output exists: {output}. Use --force to replace it.")

    try:
        import torch
        from torchvision.models import ResNet18_Weights, resnet18
    except ImportError as exc:
        raise SystemExit("torch and torchvision are required") from exc

    output.parent.mkdir(parents=True, exist_ok=True)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    torch.save(model.state_dict(), output)
    print(
        f"ResNet18 assets ready: {output} "
        f"({output.stat().st_size / 1024**2:.1f} MiB, sha256={sha256(output)})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
