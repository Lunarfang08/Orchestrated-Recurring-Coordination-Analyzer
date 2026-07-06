"""Tests for dataset validation rules."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from src.types import Account, EmbeddingMatrix, Post
from src.validation import (
    has_errors,
    validate_accounts,
    validate_dataset,
    validate_disjointness,
    validate_embeddings,
    validate_posts,
    validate_references,
)


def _make_post(
    post_id: str = "p_1",
    account_id: str = "acct_1",
    text: str = "Hello",
    language: str = "English",
) -> Post:
    """Factory for a minimal valid Post."""
    return Post(
        post_id=post_id,
        account_id=account_id,
        created_at=datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc),
        text=text,
        language=language,
        hashtags=(),
        urls=(),
        mentions=(),
        reply_to_post_id=None,
        thread_id=None,
        quoted_post_id=None,
        platform="twitter",
    )


def _make_unit_vectors(count: int, dimension: int = 1024) -> np.ndarray:
    """Create random unit-normalized vectors."""
    rng = np.random.default_rng(seed=42)
    vectors = rng.standard_normal((count, dimension), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors


def test_validate_posts_rejects_duplicates() -> None:
    """Duplicate post_id values should produce an error."""
    posts = [_make_post("p_1"), _make_post("p_1")]
    issues = validate_posts(posts)
    assert any(issue.severity == "error" for issue in issues)
    assert any("duplicate post_id" in issue.message for issue in issues)


def test_validate_accounts_rejects_duplicates() -> None:
    """Duplicate account_id values should produce an error."""
    accounts = [Account("acct_1", {}), Account("acct_1", {})]
    issues = validate_accounts(accounts)
    assert any(issue.severity == "error" for issue in issues)
    assert any("duplicate account_id" in issue.message for issue in issues)


def test_validate_embeddings_rejects_missing_embeddings() -> None:
    """Posts without embeddings should produce an error."""
    posts = [_make_post("p_1"), _make_post("p_2")]
    embeddings = EmbeddingMatrix(
        post_ids=["p_1"], vectors=_make_unit_vectors(1)
    )
    issues = validate_embeddings(posts, embeddings)
    assert any("posts lack embeddings" in issue.message for issue in issues)


def test_validate_embeddings_rejects_orphan_embeddings() -> None:
    """Embeddings without matching posts should produce an error."""
    posts = [_make_post("p_1")]
    embeddings = EmbeddingMatrix(
        post_ids=["p_1", "p_2"], vectors=_make_unit_vectors(2)
    )
    issues = validate_embeddings(posts, embeddings)
    assert any("embeddings reference unknown posts" in issue.message for issue in issues)


def test_validate_embeddings_rejects_wrong_dimension() -> None:
    """Embedding dimension mismatch should produce an error."""
    posts = [_make_post("p_1")]
    embeddings = EmbeddingMatrix(post_ids=["p_1"], vectors=_make_unit_vectors(1, dimension=512))
    issues = validate_embeddings(posts, embeddings, expected_dimension=1024)
    assert any("Embedding dimension" in issue.message for issue in issues)


def test_validate_embeddings_rejects_unnormalized() -> None:
    """Non-unit vectors should produce an error."""
    posts = [_make_post("p_1")]
    embeddings = EmbeddingMatrix(
        post_ids=["p_1"], vectors=np.array([[2.0, 0.0] + [0.0] * 1022], dtype=np.float32)
    )
    issues = validate_embeddings(posts, embeddings)
    assert any("not cosine-normalized" in issue.message for issue in issues)


def test_validate_references_rejects_unknown_account() -> None:
    """Posts referencing missing accounts should produce an error."""
    posts = [_make_post(account_id="acct_99")]
    accounts = [Account("acct_1", {})]
    issues = validate_references(posts, accounts)
    assert any("unknown account_id" in issue.message for issue in issues)


def test_validate_disjointness_rejects_overlap() -> None:
    """Shared accounts between tiers should produce an error."""
    dev_posts = [_make_post("p_1", "acct_shared")]
    eval_posts = [_make_post("p_2", "acct_shared")]
    issues = validate_disjointness(dev_posts, eval_posts)
    assert has_errors(issues)
    assert any("Dev and eval share" in issue.message for issue in issues)


def test_validate_disjointness_passes_when_disjoint() -> None:
    """Disjoint tiers should produce no errors."""
    dev_posts = [_make_post("p_1", "acct_a")]
    eval_posts = [_make_post("p_2", "acct_b")]
    issues = validate_disjointness(dev_posts, eval_posts)
    assert not issues


def test_validate_dataset_passes_clean_data(
    sample_posts: list[Post],
    sample_accounts: list[Account],
    sample_embeddings: EmbeddingMatrix,
) -> None:
    """A consistent sample dataset should produce no errors."""
    issues = validate_dataset(
        sample_posts,
        sample_accounts,
        sample_embeddings,
        expected_dimension=1024,
    )
    assert not has_errors(issues)


def test_has_errors_only_sees_error_severity() -> None:
    """has_errors should ignore warnings."""
    from src.validation import ValidationIssue

    assert has_errors([ValidationIssue("error", "x")])
    assert not has_errors([ValidationIssue("warning", "x")])
    assert not has_errors([])
