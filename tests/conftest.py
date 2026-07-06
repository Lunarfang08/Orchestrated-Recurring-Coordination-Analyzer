"""Shared test fixtures."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.types import Account, EmbeddingMatrix, Post


@pytest.fixture
def sample_post() -> Post:
    """A single valid post."""
    return Post(
        post_id="p_1",
        account_id="acct_1",
        created_at=datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc),
        text="Hello world",
        language="English",
        hashtags=("hello",),
        urls=(),
        mentions=(),
        reply_to_post_id=None,
        thread_id=None,
        quoted_post_id=None,
        platform="twitter",
    )


@pytest.fixture
def sample_posts() -> list[Post]:
    """A small collection of valid posts from three accounts."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    return [
        Post(
            post_id="p_1",
            account_id="acct_1",
            created_at=base,
            text="Hello",
            language="English",
            hashtags=("hello",),
            urls=(),
            mentions=(),
            reply_to_post_id=None,
            thread_id=None,
            quoted_post_id=None,
            platform="twitter",
        ),
        Post(
            post_id="p_2",
            account_id="acct_2",
            created_at=base,
            text="Hola",
            language="Spanish",
            hashtags=("hola",),
            urls=("lnk_1.example",),
            mentions=(),
            reply_to_post_id=None,
            thread_id=None,
            quoted_post_id=None,
            platform="twitter",
        ),
        Post(
            post_id="p_3",
            account_id="acct_3",
            created_at=base,
            text="Bonjour",
            language="French",
            hashtags=(),
            urls=(),
            mentions=("@acct_1",),
            reply_to_post_id="p_1",
            thread_id="p_1",
            quoted_post_id=None,
            platform="twitter",
        ),
    ]


@pytest.fixture
def sample_accounts() -> list[Account]:
    """A small collection of valid accounts."""
    return [
        Account(account_id="acct_1", profile={"followers_count": 100}),
        Account(account_id="acct_2", profile={"followers_count": 200}),
        Account(account_id="acct_3", profile={"followers_count": 300}),
    ]


@pytest.fixture
def sample_embeddings() -> EmbeddingMatrix:
    """Three random unit-normalized 1024-d embeddings."""
    rng = np.random.default_rng(seed=42)
    vectors = rng.standard_normal((3, 1024), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return EmbeddingMatrix(post_ids=["p_1", "p_2", "p_3"], vectors=vectors)


def _write_posts_jsonl(path: Path, posts: list[dict[str, Any]]) -> None:
    """Write a list of post dictionaries to a JSONL file."""
    with path.open("w", encoding="utf-8") as handle:
        for post in posts:
            handle.write(json.dumps(post, ensure_ascii=False) + "\n")


def _write_accounts_jsonl(path: Path, accounts: list[dict[str, Any]]) -> None:
    """Write a list of account dictionaries to a JSONL file."""
    with path.open("w", encoding="utf-8") as handle:
        for account in accounts:
            handle.write(json.dumps(account) + "\n")


def _write_embeddings_parquet(path: Path, post_ids: list[str], vectors: np.ndarray) -> None:
    """Write embeddings to a Parquet file with int8 vectors.

    Input vectors are assumed to be unit-normalized ``float32`` values in
    ``[-1, 1]``. They are scaled to the ``int8`` range before writing so the
    quantisation mirrors real data and does not collapse to zeros.
    """
    scaled = np.clip(vectors * 127.0, -127, 127).astype(np.int8)
    vector_lists = scaled.tolist()
    table = pa.table({"post_id": post_ids, "vector": vector_lists})
    pq.write_table(table, path)


@pytest.fixture
def data_directory(tmp_path: Path, sample_posts: list[Post], sample_accounts: list[Account]) -> Path:
    """A temporary directory containing a valid mini dataset."""
    data_dir = tmp_path / "tier"
    data_dir.mkdir()

    post_dicts = [
        {
            "post_id": p.post_id,
            "account_id": p.account_id,
            "created_at": p.created_at.isoformat(),
            "text": p.text,
            "language": p.language,
            "hashtags": list(p.hashtags),
            "urls": list(p.urls),
            "mentions": list(p.mentions),
            "reply_to_post_id": p.reply_to_post_id,
            "thread_id": p.thread_id,
            "quoted_post_id": p.quoted_post_id,
            "platform": p.platform,
        }
        for p in sample_posts
    ]
    _write_posts_jsonl(data_dir / "posts.jsonl", post_dicts)

    account_dicts = [
        {"account_id": a.account_id, "profile": a.profile} for a in sample_accounts
    ]
    _write_accounts_jsonl(data_dir / "accounts.jsonl", account_dicts)

    rng = np.random.default_rng(seed=123)
    vectors = rng.standard_normal((len(sample_posts), 1024), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    _write_embeddings_parquet(
        data_dir / "embeddings.parquet",
        [p.post_id for p in sample_posts],
        vectors,
    )

    return data_dir
