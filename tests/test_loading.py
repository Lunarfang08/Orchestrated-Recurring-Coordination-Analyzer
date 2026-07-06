"""Tests for data loading functions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.data_loader import load_accounts, load_embeddings, load_posts, load_tier
from src.types import Account, Post


def test_load_posts_reads_jsonl(data_directory: Path) -> None:
    """Loading should return Post dataclasses with parsed timestamps."""
    posts = load_posts(data_directory / "posts.jsonl")
    assert len(posts) == 3
    assert all(isinstance(p, Post) for p in posts)
    assert posts[0].post_id == "p_1"
    assert posts[0].language == "English"


def test_load_accounts_reads_jsonl(data_directory: Path) -> None:
    """Loading should return Account dataclasses."""
    accounts = load_accounts(data_directory / "accounts.jsonl")
    assert len(accounts) == 3
    assert all(isinstance(a, Account) for a in accounts)
    assert accounts[0].account_id == "acct_1"


def test_load_embeddings_normalizes(data_directory: Path) -> None:
    """Loaded embeddings should be cosine-normalized to unit length."""
    embeddings = load_embeddings(data_directory / "embeddings.parquet", dimension=1024)
    assert embeddings.vectors.shape == (3, 1024)
    norms = np.linalg.norm(embeddings.vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_load_embeddings_wrong_dimension(data_directory: Path) -> None:
    """Loading with a mismatched dimension should raise ValueError."""
    with pytest.raises(ValueError, match="Expected embedding dimension 512"):
        load_embeddings(data_directory / "embeddings.parquet", dimension=512)


def test_load_tier_returns_all_components(data_directory: Path) -> None:
    """load_tier should return posts, accounts, and embeddings together."""
    posts, accounts, embeddings = load_tier(data_directory, dimension=1024)
    assert len(posts) == 3
    assert len(accounts) == 3
    assert embeddings.vectors.shape[0] == 3


def test_load_posts_rejects_bad_timestamp(tmp_path: Path) -> None:
    """Malformed ISO timestamps should raise ValueError."""
    path = tmp_path / "posts.jsonl"
    path.write_text(
        json.dumps(
            {
                "post_id": "p_1",
                "account_id": "acct_1",
                "created_at": "not-a-timestamp",
                "text": "x",
                "language": "English",
                "hashtags": [],
                "urls": [],
                "mentions": [],
                "reply_to_post_id": None,
                "thread_id": None,
                "quoted_post_id": None,
                "platform": "twitter",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Malformed post"):
        load_posts(path)


def test_load_accounts_rejects_missing_id(tmp_path: Path) -> None:
    """Account records without account_id should raise ValueError."""
    path = tmp_path / "accounts.jsonl"
    path.write_text(json.dumps({"profile": {}}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing account_id"):
        load_accounts(path)
