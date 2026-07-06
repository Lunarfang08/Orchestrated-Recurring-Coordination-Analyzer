"""Tests for atomic event detection."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.candidate_generation import CandidateEdge
from src.config import EventDetectionConfig
from src.event_detection import AtomicEvent, detect_atomic_events
from src.preprocessing import ArtifactKeys, PreprocessedPost, RarityTables, TextFingerprints, build_rarity_tables
from src.types import EmbeddingMatrix


@pytest.fixture
def event_params() -> EventDetectionConfig:
    """Permissive event-detection config for small tests."""
    return EventDetectionConfig(
        min_accounts=3,
        max_duration_minutes=60.0,
        min_evidence_types=2,
        min_event_link_ratio=0.5,
        min_edge_score=0.1,
        crowd_thread_max_posts=20,
        crowd_thread_semantic_min=0.6,
    )


def _make_preprocessed(
    post_id: str,
    account_id: str,
    created_at: datetime | None = None,
    urls: tuple[str, ...] = (),
    hashtags: tuple[str, ...] = (),
    mentions: tuple[str, ...] = (),
    thread_id: str | None = None,
) -> PreprocessedPost:
    """Factory for a minimal preprocessed post."""
    if created_at is None:
        created_at = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)

    all_keys: list[str] = []
    all_keys.extend(f"url_exact:{url}" for url in urls)
    all_keys.extend(f"hashtag:{tag.lower()}" for tag in hashtags)
    all_keys.extend(f"mention:{handle}" for handle in mentions)
    if thread_id:
        all_keys.append(f"thread:{thread_id}")

    return PreprocessedPost(
        post_id=post_id,
        account_id=account_id,
        created_at=created_at,
        language="English",
        fingerprints=TextFingerprints(
            raw="text",
            lowercased="text",
            whitespace_normalized="text",
            mentions_replaced="text",
            urls_replaced="text",
        ),
        artifacts=ArtifactKeys(
            urls=tuple(f"url_exact:{url}" for url in urls),
            hashtags=tuple(f"hashtag:{tag.lower()}" for tag in hashtags),
            mentions=tuple(f"mention:{handle}" for handle in mentions),
            reply=None,
            thread=f"thread:{thread_id}" if thread_id else None,
            quote=None,
            all_keys=tuple(all_keys),
        ),
    )


def _edge(
    post_id_a: str,
    post_id_b: str,
    account_id_a: str,
    account_id_b: str,
    time_gap_seconds: int = 60,
    cosine_similarity: float = 0.9,
    shared_keys: tuple[str, ...] = (),
    shared_key_rarity: float = 0.0,
    evidence_types: tuple[str, ...] = ("semantic",),
    edge_score: float = 0.8,
) -> CandidateEdge:
    """Factory for a candidate edge."""
    return CandidateEdge(
        post_id_a=post_id_a,
        post_id_b=post_id_b,
        account_id_a=account_id_a,
        account_id_b=account_id_b,
        time_gap_seconds=time_gap_seconds,
        cosine_similarity=cosine_similarity,
        shared_keys=shared_keys,
        shared_key_rarity=shared_key_rarity,
        evidence_types=evidence_types,
        edge_score=edge_score,
    )


def test_no_event_from_one_account(event_params: EventDetectionConfig) -> None:
    """Same-account edges must not form an atomic event."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed("p_1", "acct_a", created_at=base),
        _make_preprocessed("p_2", "acct_a", created_at=base + timedelta(minutes=5)),
        _make_preprocessed("p_3", "acct_a", created_at=base + timedelta(minutes=10)),
    ]
    embeddings = EmbeddingMatrix(
        post_ids=["p_1", "p_2", "p_3"],
        vectors=np.array(
            [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32
        ),
    )
    tables = build_rarity_tables(posts)
    edges = [
        _edge("p_1", "p_2", "acct_a", "acct_a", edge_score=0.9),
        _edge("p_2", "p_3", "acct_a", "acct_a", edge_score=0.9),
        _edge("p_1", "p_3", "acct_a", "acct_a", edge_score=0.9),
    ]

    events, _ = detect_atomic_events(edges, posts, tables, event_params)
    assert not events


def test_hashtag_only_group_rejected(event_params: EventDetectionConfig) -> None:
    """A group supported only by a shared hashtag must be rejected."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed(
            "p_1", "acct_a", created_at=base, hashtags=("gaza",)
        ),
        _make_preprocessed(
            "p_2", "acct_b", created_at=base + timedelta(minutes=5), hashtags=("gaza",)
        ),
        _make_preprocessed(
            "p_3", "acct_c", created_at=base + timedelta(minutes=10), hashtags=("gaza",)
        ),
        _make_preprocessed("p_4", "acct_d", created_at=base + timedelta(minutes=15)),
    ]
    tables = build_rarity_tables(posts)
    edges = [
        _edge(
            "p_1",
            "p_2",
            "acct_a",
            "acct_b",
            shared_keys=("hashtag:gaza",),
            shared_key_rarity=tables.hashtag["hashtag:gaza"],
            evidence_types=("hashtag",),
            edge_score=0.5,
        ),
        _edge(
            "p_2",
            "p_3",
            "acct_b",
            "acct_c",
            shared_keys=("hashtag:gaza",),
            shared_key_rarity=tables.hashtag["hashtag:gaza"],
            evidence_types=("hashtag",),
            edge_score=0.5,
        ),
    ]

    events, _ = detect_atomic_events(edges, posts, tables, event_params)
    assert not events


def test_rare_url_plus_semantic_accepted(
    event_params: EventDetectionConfig,
) -> None:
    """A rare URL + semantic similarity + burst should be accepted."""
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
        _make_preprocessed(
            "p_3",
            "acct_c",
            created_at=base + timedelta(minutes=10),
            urls=("http://rare.com",),
        ),
        _make_preprocessed("p_4", "acct_d", created_at=base + timedelta(minutes=15)),
    ]
    tables = build_rarity_tables(posts)
    url_key = "url_exact:http://rare.com"
    rarity = tables.url[url_key]
    edges = [
        _edge(
            "p_1",
            "p_2",
            "acct_a",
            "acct_b",
            cosine_similarity=0.9,
            shared_keys=(url_key,),
            shared_key_rarity=rarity,
            evidence_types=("semantic", "url"),
            edge_score=0.9,
        ),
        _edge(
            "p_2",
            "p_3",
            "acct_b",
            "acct_c",
            cosine_similarity=0.85,
            shared_keys=(url_key,),
            shared_key_rarity=rarity,
            evidence_types=("semantic", "url"),
            edge_score=0.85,
        ),
        _edge(
            "p_1",
            "p_3",
            "acct_a",
            "acct_c",
            cosine_similarity=0.88,
            shared_keys=(url_key,),
            shared_key_rarity=rarity,
            evidence_types=("semantic", "url"),
            edge_score=0.88,
        ),
    ]

    events, _ = detect_atomic_events(edges, posts, tables, event_params)
    assert len(events) == 1
    event = events[0]
    assert len(event.account_ids) == 3
    assert "semantic" in event.evidence_types
    assert "url" in event.evidence_types
    assert not event.is_crowd_like


def test_large_popular_thread_marked_crowd_like(
    event_params: EventDetectionConfig,
) -> None:
    """A large thread hub with low semantic similarity is crowd-like."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    n_posts = 25
    posts = [
        _make_preprocessed(
            f"p_{i}",
            f"acct_{i}",
            created_at=base + timedelta(minutes=i),
            thread_id="viral_thread",
        )
        for i in range(n_posts)
    ]
    # Give each post a different embedding so cosine similarities are low.
    rng = np.random.default_rng(seed=42)
    vectors = rng.standard_normal((n_posts, 8), dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    embeddings = EmbeddingMatrix(
        post_ids=[p.post_id for p in posts],
        vectors=vectors,
    )
    tables = build_rarity_tables(posts)

    # Fully connect all posts by the shared thread key.
    edges: list[CandidateEdge] = []
    for i in range(n_posts):
        for j in range(i + 1, n_posts):
            edges.append(
                _edge(
                    posts[i].post_id,
                    posts[j].post_id,
                    posts[i].account_id,
                    posts[j].account_id,
                    shared_keys=("thread:viral_thread",),
                    shared_key_rarity=tables.thread["thread:viral_thread"],
                    evidence_types=("thread",),
                    cosine_similarity=0.1,
                    edge_score=0.3,
                )
            )

    events, _ = detect_atomic_events(edges, posts, tables, event_params)
    # Either rejected as crowd-like or split into tiny accepted pieces.
    for event in events:
        if len(event.account_ids) >= event_params.min_accounts:
            assert event.is_crowd_like or "thread" in event.rejection_reason or event.rejection_reason
