"""Load posts, accounts, and embeddings from the dataset files."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .types import Account, EmbeddingMatrix, Post

logger = logging.getLogger(__name__)


def load_posts(path: Path) -> list[Post]:
    """Load posts from a JSONL file.

    Args:
        path: Path to ``posts.jsonl``.

    Returns:
        List of ``Post`` dataclass instances.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a timestamp cannot be parsed.
    """
    logger.info("Loading posts from %s", path)
    posts: list[Post] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}") from exc
            try:
                posts.append(_post_from_dict(raw))
            except (KeyError, ValueError) as exc:
                raise ValueError(f"Malformed post on line {line_number}: {exc}") from exc

    logger.info("Loaded %d posts", len(posts))
    return posts


def _post_from_dict(raw: dict[str, Any]) -> Post:
    """Convert a raw post dictionary into a ``Post`` dataclass."""
    return Post(
        post_id=raw["post_id"],
        account_id=raw["account_id"],
        created_at=datetime.fromisoformat(raw["created_at"]),
        text=raw["text"],
        language=raw["language"],
        hashtags=tuple(raw.get("hashtags", [])),
        urls=tuple(raw.get("urls", [])),
        mentions=tuple(raw.get("mentions", [])),
        reply_to_post_id=raw.get("reply_to_post_id"),
        thread_id=raw.get("thread_id"),
        quoted_post_id=raw.get("quoted_post_id"),
        platform=raw.get("platform", "twitter"),
    )


def load_accounts(path: Path) -> list[Account]:
    """Load accounts from a JSONL file.

    Args:
        path: Path to ``accounts.jsonl``.

    Returns:
        List of ``Account`` dataclass instances.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If a record is missing ``account_id``.
    """
    logger.info("Loading accounts from %s", path)
    accounts: list[Account] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}") from exc
            if "account_id" not in raw:
                raise ValueError(f"Missing account_id on line {line_number}")
            accounts.append(
                Account(
                    account_id=raw["account_id"],
                    profile=raw.get("profile", {}),
                )
            )

    logger.info("Loaded %d accounts", len(accounts))
    return accounts


def _vectors_from_arrow_column(column, n_posts: int) -> np.ndarray:
    """Convert a Parquet list column to a ``float32`` matrix.

    Tries a fast zero-copy path when all rows have the same length; falls
    back to a Python list representation for variable-size or non-contiguous
    data.
    """
    try:
        combined = column.combine_chunks()
        values = combined.values.to_numpy().astype(np.float32)
        offsets = combined.offsets.to_numpy()
        if len(offsets) < 2:
            return values.reshape(n_posts, -1)

        actual_dimension = int(offsets[1] - offsets[0])
        if np.all(np.diff(offsets) == actual_dimension):
            return values.reshape(n_posts, actual_dimension)
        # Variable-length rows: fallback.
        return np.vstack(combined.to_pylist()).astype(np.float32)
    except (AttributeError, ValueError, IndexError):
        # Fallback for unexpected Arrow layouts.
        return np.vstack(column.to_pylist()).astype(np.float32)


def load_embeddings(path: Path, dimension: int = 1024) -> EmbeddingMatrix:
    """Load embeddings from a Parquet file and cosine-normalize them.

    Args:
        path: Path to ``embeddings.parquet``.
        dimension: Expected vector dimension.

    Returns:
        ``EmbeddingMatrix`` with ``float32`` unit vectors.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the embedding dimension does not match ``dimension``.
    """
    logger.info("Loading embeddings from %s", path)
    table = pq.read_table(path)
    post_ids = table["post_id"].to_pylist()
    vectors = _vectors_from_arrow_column(table["vector"], n_posts=len(post_ids))

    if vectors.shape[1] != dimension:
        raise ValueError(
            f"Expected embedding dimension {dimension}, got {vectors.shape[1]}"
        )

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.clip(norms, 1e-12, None)

    logger.info("Loaded %d embeddings of dimension %d", vectors.shape[0], dimension)
    return EmbeddingMatrix(post_ids=post_ids, vectors=vectors)


def load_tier(data_dir: Path, dimension: int = 1024) -> tuple[list[Post], list[Account], EmbeddingMatrix]:
    """Load all files for a single data tier.

    Args:
        data_dir: Directory containing ``posts.jsonl``, ``accounts.jsonl``,
            and ``embeddings.parquet``.
        dimension: Expected embedding dimension.

    Returns:
        Tuple of ``(posts, accounts, embeddings)``.
    """
    posts = load_posts(data_dir / "posts.jsonl")
    accounts = load_accounts(data_dir / "accounts.jsonl")
    embeddings = load_embeddings(data_dir / "embeddings.parquet", dimension=dimension)
    return posts, accounts, embeddings
