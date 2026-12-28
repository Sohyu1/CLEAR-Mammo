"""Resolve model assets without requiring network access at training time."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLIP_REPO_ID = "openai/clip-vit-base-patch32"
DEFAULT_CLIP_DIR = PROJECT_ROOT / "weights" / "clip-vit-base-patch32"
CLIP_PATH_ENV = "CLEAR_MAMMO_CLIP_PATH"
DEFAULT_RESNET18_PATH = PROJECT_ROOT / "weights" / "resnet18-imagenet1k-v1.pth"
RESNET18_PATH_ENV = "CLEAR_MAMMO_RESNET18_WEIGHTS"


def _candidate_paths(value: str) -> Iterable[Path]:
    path = Path(value).expanduser()
    if path.is_absolute():
        yield path
        return
    yield Path.cwd() / path
    yield PROJECT_ROOT / path


def validate_clip_assets(path: os.PathLike | str) -> List[str]:
    """Return missing files for a locally exported CLIP text model directory."""
    root = Path(path)
    missing = []
    for name in ("config.json", "vocab.json", "merges.txt"):
        if not (root / name).is_file():
            missing.append(name)

    if not any((root / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
        missing.append("model.safetensors (or pytorch_model.bin)")
    return missing


def resolve_clip_path(requested: str | None = None) -> str:
    """Resolve the CLIP text model/tokenizer to an explicit local directory.

    Resolution order:
      1. ``CLEAR_MAMMO_CLIP_PATH``
      2. an explicitly supplied local path
      3. ``<project>/weights/clip-vit-base-patch32``

    The Hugging Face repository id is deliberately not used as an implicit
    fallback. This makes a missing asset fail immediately and predictably on
    an offline server. Set ``CLEAR_MAMMO_ALLOW_HF_CACHE=1`` only when relying
    on an already populated Hugging Face cache is intentional.
    """
    env_value = os.environ.get(CLIP_PATH_ENV)
    values = []
    if env_value:
        values.append(env_value)
    elif requested and requested != DEFAULT_CLIP_REPO_ID:
        values.append(requested)
    else:
        values.append(str(DEFAULT_CLIP_DIR))

    checked = []
    for value in values:
        for candidate in _candidate_paths(value):
            candidate = candidate.resolve()
            if candidate in checked:
                continue
            checked.append(candidate)
            if not candidate.is_dir():
                continue
            missing = validate_clip_assets(candidate)
            if missing:
                raise FileNotFoundError(
                    f"Incomplete CLIP assets in {candidate}. Missing: {', '.join(missing)}. "
                    "Run scripts/prepare_clip_assets.py on a connected machine first."
                )
            return str(candidate)

    if (
        not env_value
        and (requested is None or requested == DEFAULT_CLIP_REPO_ID)
        and os.environ.get("CLEAR_MAMMO_ALLOW_HF_CACHE") == "1"
    ):
        return DEFAULT_CLIP_REPO_ID

    searched = ", ".join(str(path) for path in checked)
    raise FileNotFoundError(
        "Local CLIP text assets were not found. "
        f"Searched: {searched}. Run `python scripts/prepare_clip_assets.py`, "
        f"upload `{DEFAULT_CLIP_DIR.relative_to(PROJECT_ROOT)}`, or set {CLIP_PATH_ENV}."
    )


def resolve_resnet18_path(requested: str | None = None) -> str:
    """Resolve the optional ResNet18 baseline's ImageNet weights locally."""
    value = os.environ.get(RESNET18_PATH_ENV) or requested or str(DEFAULT_RESNET18_PATH)
    checked = []
    for candidate in _candidate_paths(value):
        candidate = candidate.resolve()
        if candidate in checked:
            continue
        checked.append(candidate)
        if candidate.is_file():
            return str(candidate)
    searched = ", ".join(str(path) for path in checked)
    raise FileNotFoundError(
        f"Local ResNet18 ImageNet weights were not found. Searched: {searched}. "
        "Run `python scripts/prepare_resnet18_assets.py` on a connected machine "
        f"or set {RESNET18_PATH_ENV}."
    )
