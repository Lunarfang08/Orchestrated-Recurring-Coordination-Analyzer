"""Core domain types for posts, accounts, and embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Post:
    """A single social-media post with content and interaction metadata."""

    post_id: str
    account_id: str
    created_at: datetime
    text: str
    language: str
    hashtags: tuple[str, ...]
    urls: tuple[str, ...]
    mentions: tuple[str, ...]
    reply_to_post_id: str | None
    thread_id: str | None
    quoted_post_id: str | None
    platform: str


@dataclass(frozen=True)
class Account:
    """A social-media account with optional profile metadata."""

    account_id: str
    profile: dict[str, Any]


@dataclass
class EmbeddingMatrix:
    """A collection of post embeddings stored as a dense matrix.

    Attributes:
        post_ids: Ordered list of post identifiers, parallel to ``vectors`` rows.
        vectors: ``float32`` array of shape ``(n_posts, n_dimensions)``. Rows are
            cosine-normalized (unit length).
    """

    post_ids: list[str]
    vectors: np.ndarray

    def __post_init__(self) -> None:
        """Validate matrix shape consistency."""
        if len(self.post_ids) != self.vectors.shape[0]:
            raise ValueError(
                f"post_ids length ({len(self.post_ids)}) must match "
                f"vectors row count ({self.vectors.shape[0]})"
            )
