"""Dataset validation rules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .types import Account, EmbeddingMatrix, Post


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation finding."""

    severity: str
    message: str

    def __str__(self) -> str:
        return f"[{self.severity.upper()}] {self.message}"


def _collect_duplicates(items: Iterable[str]) -> set[str]:
    """Return the set of values that appear more than once."""
    seen: set[str] = set()
    duplicates: set[str] = set()
    for item in items:
        if item in seen:
            duplicates.add(item)
        seen.add(item)
    return duplicates


def validate_posts(posts: list[Post]) -> list[ValidationIssue]:
    """Validate the post collection.

    Checks:
        * No duplicate ``post_id`` values.
        * Timestamps were parsed (implicit in the dataclass).
    """
    issues: list[ValidationIssue] = []
    duplicates = _collect_duplicates(p.post_id for p in posts)
    if duplicates:
        sample = sorted(duplicates)[:5]
        issues.append(
            ValidationIssue(
                "error",
                f"{len(duplicates)} duplicate post_id values (sample: {sample})",
            )
        )
    return issues


def validate_accounts(accounts: list[Account]) -> list[ValidationIssue]:
    """Validate the account collection.

    Checks:
        * No duplicate ``account_id`` values.
    """
    issues: list[ValidationIssue] = []
    duplicates = _collect_duplicates(a.account_id for a in accounts)
    if duplicates:
        sample = sorted(duplicates)[:5]
        issues.append(
            ValidationIssue(
                "error",
                f"{len(duplicates)} duplicate account_id values (sample: {sample})",
            )
        )
    return issues


def validate_embeddings(
    posts: list[Post],
    embeddings: EmbeddingMatrix,
    expected_dimension: int = 1024,
) -> list[ValidationIssue]:
    """Validate embeddings against the post collection.

    Checks:
        * Every post has an embedding.
        * Every embedding maps to a known post.
        * Vectors are unit-normalized (within tolerance).
        * Dimension matches ``expected_dimension``.
    """
    issues: list[ValidationIssue] = []
    post_ids = {p.post_id for p in posts}
    embedding_ids = set(embeddings.post_ids)

    missing_embeddings = post_ids - embedding_ids
    if missing_embeddings:
        issues.append(
            ValidationIssue(
                "error",
                f"{len(missing_embeddings)} posts lack embeddings",
            )
        )

    orphan_embeddings = embedding_ids - post_ids
    if orphan_embeddings:
        issues.append(
            ValidationIssue(
                "error",
                f"{len(orphan_embeddings)} embeddings reference unknown posts",
            )
        )

    if embeddings.vectors.shape[1] != expected_dimension:
        issues.append(
            ValidationIssue(
                "error",
                f"Embedding dimension {embeddings.vectors.shape[1]} "
                f"does not match expected {expected_dimension}",
            )
        )

    if embeddings.vectors.size > 0:
        norms = np.linalg.norm(embeddings.vectors, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-4):
            issues.append(
                ValidationIssue(
                    "error",
                    "Embeddings are not cosine-normalized (unit length)",
                )
            )

    return issues


def validate_references(
    posts: list[Post], accounts: list[Account]
) -> list[ValidationIssue]:
    """Validate that every post references an existing account."""
    issues: list[ValidationIssue] = []
    account_ids = {a.account_id for a in accounts}
    unknown_accounts = {p.account_id for p in posts if p.account_id not in account_ids}
    if unknown_accounts:
        issues.append(
            ValidationIssue(
                "error",
                f"{len(unknown_accounts)} posts reference unknown account_id values",
            )
        )
    return issues


def validate_dataset(
    posts: list[Post],
    accounts: list[Account],
    embeddings: EmbeddingMatrix,
    expected_dimension: int = 1024,
) -> list[ValidationIssue]:
    """Run the full validation suite on a single tier."""
    issues: list[ValidationIssue] = []
    issues.extend(validate_posts(posts))
    issues.extend(validate_accounts(accounts))
    issues.extend(
        validate_embeddings(posts, embeddings, expected_dimension=expected_dimension)
    )
    issues.extend(validate_references(posts, accounts))
    return issues


def validate_disjointness(
    dev_posts: list[Post], eval_posts: list[Post]
) -> list[ValidationIssue]:
    """Validate that dev and eval share no accounts.

    The assignment promises that the two tiers are account-disjoint; this
    function checks that promise against the supplied data.
    """
    issues: list[ValidationIssue] = []
    dev_accounts = {p.account_id for p in dev_posts}
    eval_accounts = {p.account_id for p in eval_posts}
    overlap = dev_accounts & eval_accounts
    if overlap:
        sample = sorted(overlap)[:5]
        issues.append(
            ValidationIssue(
                "error",
                f"Dev and eval share {len(overlap)} account_id values "
                f"(sample: {sample})",
            )
        )
    return issues


def has_errors(issues: list[ValidationIssue]) -> bool:
    """Return ``True`` if any issue has severity ``error``."""
    return any(issue.severity == "error" for issue in issues)
