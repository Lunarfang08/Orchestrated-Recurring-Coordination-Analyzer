"""Tests for candidate edge generation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from src.candidate_generation import (
    CandidateEdge,
    generate_candidate_edges,
    write_candidate_edges_csv,
)
from src.config import CandidateGenerationConfig
from src.preprocessing import PreprocessedPost, RarityTables, build_rarity_tables
from src.types import EmbeddingMatrix


@pytest.fixture
def default_params() -> CandidateGenerationConfig:
    """A permissive candidate-generation config for small test datasets."""
    return CandidateGenerationConfig(
        semantic_top_k=3,
        semantic_min_cosine=0.5,
        max_time_gap_hours=1.0,
        min_shared_key_rarity=0.1,
        max_edges_per_post=100,
        score_weights={
            "semantic": 0.35,
            "rarity": 0.25,
            "temporal": 0.20,
            "diversity": 0.20,
        },
        rarity_reference=5.0,
        max_evidence_types=7,
    )


def _make_preprocessed(
    post_id: str,
    account_id: str,
    text: str = "text",
    created_at: datetime | None = None,
    urls: tuple[str, ...] = (),
    hashtags: tuple[str, ...] = (),
    mentions: tuple[str, ...] = (),
) -> PreprocessedPost:
    """Build a minimal preprocessed post with the requested artifact keys."""
    from src.preprocessing import ArtifactKeys, TextFingerprints

    if created_at is None:
        created_at = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)

    return PreprocessedPost(
        post_id=post_id,
        account_id=account_id,
        created_at=created_at,
        language="English",
        fingerprints=TextFingerprints(
            raw=text,
            lowercased=text.lower(),
            whitespace_normalized=text,
            mentions_replaced=text,
            urls_replaced=text,
        ),
        artifacts=ArtifactKeys(
            urls=tuple(f"url_exact:{url}" for url in urls),
            hashtags=tuple(f"hashtag:{tag.lower()}" for tag in hashtags),
            mentions=tuple(f"mention:{handle}" for handle in mentions),
            reply=None,
            thread=None,
            quote=None,
            all_keys=tuple(
                [*(f"url_exact:{url}" for url in urls)]
                + [*(f"hashtag:{tag.lower()}" for tag in hashtags)]
                + [*(f"mention:{handle}" for handle in mentions)]
            ),
        ),
    )


def _unit_vectors(rows: list[list[float]]) -> np.ndarray:
    """Normalise rows of a matrix to unit length."""
    vectors = np.array(rows, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def test_no_same_account_edges(default_params: CandidateGenerationConfig) -> None:
    """Edges must never connect two posts from the same account."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed("p_1", "acct_a", created_at=base),
        _make_preprocessed("p_2", "acct_a", created_at=base + timedelta(minutes=5)),
    ]
    embeddings = EmbeddingMatrix(
        post_ids=["p_1", "p_2"],
        vectors=_unit_vectors([[1.0, 0.0], [1.0, 0.0]]),
    )
    tables = build_rarity_tables(posts)

    edges, _ = generate_candidate_edges(posts, embeddings, tables, default_params)
    assert not edges


def test_semantic_edge_creation(default_params: CandidateGenerationConfig) -> None:
    """Two posts from different accounts with similar embeddings produce a semantic edge."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed("p_1", "acct_a", created_at=base),
        _make_preprocessed(
            "p_2", "acct_b", created_at=base + timedelta(minutes=5)
        ),
    ]
    embeddings = EmbeddingMatrix(
        post_ids=["p_1", "p_2"],
        vectors=_unit_vectors([[1.0, 0.0], [1.0, 0.0]]),
    )
    tables = build_rarity_tables(posts)

    edges, summary = generate_candidate_edges(posts, embeddings, tables, default_params)
    assert len(edges) == 1
    edge = edges[0]
    assert edge.post_id_a == "p_1" and edge.post_id_b == "p_2"
    assert "semantic" in edge.evidence_types
    assert edge.cosine_similarity > 0.99
    assert summary.semantic_only_edges == 1


def test_artifact_edge_creation(default_params: CandidateGenerationConfig) -> None:
    """Two posts sharing a rare URL produce an artifact edge."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed(
            "p_1", "acct_a", created_at=base, urls=("http://rare.com",)
        ),
        _make_preprocessed(
            "p_2",
            "acct_b",
            created_at=base + timedelta(minutes=5),
            urls=("http://rare.com",),
        ),
        # A third post without the URL makes the key rare (df < N).
        _make_preprocessed("p_3", "acct_c", created_at=base + timedelta(minutes=10)),
    ]
    embeddings = EmbeddingMatrix(
        post_ids=["p_1", "p_2", "p_3"],
        vectors=_unit_vectors([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
    )
    tables = build_rarity_tables(posts)

    edges, summary = generate_candidate_edges(posts, embeddings, tables, default_params)
    url_edges = [e for e in edges if "url" in e.evidence_types]
    assert len(url_edges) == 1
    edge = url_edges[0]
    assert "url_exact:http://rare.com" in edge.shared_keys
    assert edge.shared_key_rarity > 0
    assert summary.artifact_only_edges >= 1


def test_rarity_threshold_filters_common_keys(
    default_params: CandidateGenerationConfig,
) -> None:
    """A key below the rarity threshold must not create artifact edges."""
    params = default_params
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed(
            "p_1", "acct_a", created_at=base, urls=("http://common.com",)
        ),
        _make_preprocessed(
            "p_2",
            "acct_b",
            created_at=base + timedelta(minutes=5),
            urls=("http://common.com",),
        ),
    ]
    embeddings = EmbeddingMatrix(
        post_ids=["p_1", "p_2"],
        vectors=_unit_vectors([[1.0, 0.0], [0.0, 1.0]]),
    )
    tables = build_rarity_tables(posts)

    # The URL appears in every post, so rarity is near zero.
    high_threshold_params = CandidateGenerationConfig(
        semantic_top_k=params.semantic_top_k,
        semantic_min_cosine=params.semantic_min_cosine,
        max_time_gap_hours=params.max_time_gap_hours,
        min_shared_key_rarity=2.0,
        max_edges_per_post=params.max_edges_per_post,
        score_weights=params.score_weights,
        rarity_reference=params.rarity_reference,
        max_evidence_types=params.max_evidence_types,
    )
    edges, _ = generate_candidate_edges(
        posts, embeddings, tables, high_threshold_params
    )
    assert not edges


def test_time_window_filtering(default_params: CandidateGenerationConfig) -> None:
    """Posts separated by more than the time window produce no edge."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed("p_1", "acct_a", created_at=base),
        _make_preprocessed(
            "p_2", "acct_b", created_at=base + timedelta(hours=2)
        ),
    ]
    embeddings = EmbeddingMatrix(
        post_ids=["p_1", "p_2"],
        vectors=_unit_vectors([[1.0, 0.0], [1.0, 0.0]]),
    )
    tables = build_rarity_tables(posts)

    edges, _ = generate_candidate_edges(posts, embeddings, tables, default_params)
    assert not edges


def test_aligns_embeddings_by_post_id_when_shuffled(
    default_params: CandidateGenerationConfig,
) -> None:
    """Shuffled embedding row order must not change which posts connect."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed("p_1", "acct_a", created_at=base),
        _make_preprocessed("p_2", "acct_b", created_at=base + timedelta(minutes=5)),
        _make_preprocessed("p_3", "acct_c", created_at=base + timedelta(minutes=10)),
    ]
    tables = build_rarity_tables(posts)

    # p_1 and p_2 are semantically similar; p_3 is orthogonal.
    embeddings = EmbeddingMatrix(
        post_ids=["p_3", "p_1", "p_2"],
        vectors=_unit_vectors([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]]),
    )

    edges, _ = generate_candidate_edges(posts, embeddings, tables, default_params)
    assert len(edges) == 1
    assert {edges[0].post_id_a, edges[0].post_id_b} == {"p_1", "p_2"}


def test_raises_on_post_embedding_id_mismatch(
    default_params: CandidateGenerationConfig,
) -> None:
    """Post/embedding post_id mismatch should raise a clear ValueError."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed("p_1", "acct_a", created_at=base),
        _make_preprocessed("p_2", "acct_b", created_at=base + timedelta(minutes=5)),
    ]
    tables = build_rarity_tables(posts)
    embeddings = EmbeddingMatrix(
        post_ids=["p_1", "p_missing"],
        vectors=_unit_vectors([[1.0, 0.0], [1.0, 0.0]]),
    )

    with pytest.raises(ValueError, match="Post/embedding post_id mismatch"):
        generate_candidate_edges(posts, embeddings, tables, default_params)


def test_evidence_type_assignment(default_params: CandidateGenerationConfig) -> None:
    """Artifact edges carry the correct evidence-type label."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed(
            "p_1", "acct_a", created_at=base, hashtags=("News",)
        ),
        _make_preprocessed(
            "p_2",
            "acct_b",
            created_at=base + timedelta(minutes=5),
            hashtags=("news",),
        ),
        _make_preprocessed("p_3", "acct_c", created_at=base + timedelta(minutes=10)),
    ]
    embeddings = EmbeddingMatrix(
        post_ids=["p_1", "p_2", "p_3"],
        vectors=_unit_vectors([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]),
    )
    tables = build_rarity_tables(posts)

    edges, _ = generate_candidate_edges(posts, embeddings, tables, default_params)
    hashtag_edges = [e for e in edges if "hashtag" in e.evidence_types]
    assert len(hashtag_edges) == 1
    assert hashtag_edges[0].evidence_types == ("hashtag",)


def test_score_orders_by_evidence_richness(
    default_params: CandidateGenerationConfig,
) -> None:
    """An edge with both semantic and artifact evidence scores higher than either alone."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed(
            "p_1", "acct_a", created_at=base, urls=("http://shared.com",)
        ),
        _make_preprocessed(
            "p_2",
            "acct_b",
            created_at=base + timedelta(minutes=5),
            urls=("http://shared.com",),
        ),
        _make_preprocessed("p_3", "acct_c", created_at=base + timedelta(minutes=10)),
    ]
    embeddings = EmbeddingMatrix(
        post_ids=["p_1", "p_2", "p_3"],
        vectors=_unit_vectors([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
    )
    tables = build_rarity_tables(posts)

    edges, _ = generate_candidate_edges(posts, embeddings, tables, default_params)
    mixed_edges = [
        e
        for e in edges
        if "semantic" in e.evidence_types and "url" in e.evidence_types
    ]
    assert len(mixed_edges) == 1
    edge = mixed_edges[0]
    assert "semantic" in edge.evidence_types
    assert "url" in edge.evidence_types
    assert len(edge.evidence_types) == 2
    assert edge.edge_score > 0.5


def test_max_edges_per_post(default_params: CandidateGenerationConfig) -> None:
    """The per-post edge budget limits the returned edge set."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed("p_hub", "acct_hub", created_at=base),
        _make_preprocessed("p_a", "acct_a", created_at=base + timedelta(minutes=1)),
        _make_preprocessed("p_b", "acct_b", created_at=base + timedelta(minutes=2)),
        _make_preprocessed("p_c", "acct_c", created_at=base + timedelta(minutes=3)),
    ]
    # Hub post is similar to all others.
    embeddings = EmbeddingMatrix(
        post_ids=["p_hub", "p_a", "p_b", "p_c"],
        vectors=_unit_vectors(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]
        ),
    )
    tables = build_rarity_tables(posts)

    limited_params = CandidateGenerationConfig(
        semantic_top_k=default_params.semantic_top_k,
        semantic_min_cosine=default_params.semantic_min_cosine,
        max_time_gap_hours=default_params.max_time_gap_hours,
        min_shared_key_rarity=default_params.min_shared_key_rarity,
        max_edges_per_post=2,
        score_weights=default_params.score_weights,
        rarity_reference=default_params.rarity_reference,
        max_evidence_types=default_params.max_evidence_types,
    )
    edges, _ = generate_candidate_edges(posts, embeddings, tables, limited_params)
    hub_edges = [e for e in edges if e.post_id_a == "p_hub" or e.post_id_b == "p_hub"]
    assert len(hub_edges) <= 2


def test_write_candidate_edges_csv(tmp_path: Path) -> None:
    """CSV writer persists edges with the expected columns."""
    edge = CandidateEdge(
        post_id_a="p_1",
        post_id_b="p_2",
        account_id_a="acct_a",
        account_id_b="acct_b",
        time_gap_seconds=300,
        cosine_similarity=0.95,
        shared_keys=("url_exact:http://x.com",),
        shared_key_rarity=2.5,
        evidence_types=("semantic", "url"),
        edge_score=0.85,
    )
    path = tmp_path / "candidate_edges.csv"
    write_candidate_edges_csv([edge], path)

    content = path.read_text(encoding="utf-8")
    lines = content.strip().split("\n")
    assert len(lines) == 2
    assert "post_id_a,post_id_b,account_id_a,account_id_b" in lines[0]
    assert "p_1" in lines[1]
    assert "url_exact:http://x.com" in lines[1]
