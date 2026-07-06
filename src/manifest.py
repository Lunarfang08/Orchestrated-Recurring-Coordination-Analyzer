"""Run manifest generation for reproducibility tracking."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .types import Account, EmbeddingMatrix, Post

logger = logging.getLogger(__name__)


def _sha256_file(path: Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_run_manifest(
    output_dir: Path,
    tier: str,
    config_path: Path,
    random_seed: int,
    posts: list[Post],
    accounts: list[Account],
    embeddings: EmbeddingMatrix,
    generated_paths: list[Path],
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write a JSON manifest describing a pipeline run.

    Args:
        output_dir: Directory where the manifest will be written.
        tier: Dataset tier that was processed.
        config_path: Path to the configuration file used.
        posts: Posts that were loaded.
        accounts: Accounts that were loaded.
        embeddings: Embeddings that were loaded.
        generated_paths: Output files produced by the run.
        extra: Optional additional metadata.

    Returns:
        Path to the written manifest file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"

    manifest: dict[str, Any] = {
        "tier": tier,
        "random_seed": random_seed,
        "config_hash_sha256": _sha256_file(config_path),
        "config_path": str(config_path),
        "input_files": {
            "posts": {
                "filename": "posts.jsonl",
                "row_count": len(posts),
            },
            "accounts": {
                "filename": "accounts.jsonl",
                "row_count": len(accounts),
            },
            "embeddings": {
                "filename": "embeddings.parquet",
                "row_count": embeddings.vectors.shape[0],
                "dimension": embeddings.vectors.shape[1],
            },
        },
        "generated_outputs": [str(p) for p in generated_paths],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "package_version": __version__,
    }
    if extra:
        manifest.update(extra)

    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)

    logger.info("Wrote run manifest to %s", manifest_path)
    return manifest_path
