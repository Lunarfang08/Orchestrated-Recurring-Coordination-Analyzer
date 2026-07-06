"""Regression tests for deterministic IDs and referential integrity."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.candidate_generation import CandidateEdge, generate_candidate_edges
from src.campaign_detection import detect_campaigns
from src.config import CandidateGenerationConfig, CampaignDetectionConfig, EventDetectionConfig
from src.event_detection import _make_event_id, detect_atomic_events
from src.campaign_detection import _make_campaign_id
from src.preprocessing import ArtifactKeys, PreprocessedPost, RarityTables, TextFingerprints, build_rarity_tables
from src.types import EmbeddingMatrix


@pytest.fixture
def tiny_params() -> tuple[CandidateGenerationConfig, EventDetectionConfig, CampaignDetectionConfig]:
    """Permissive configs for a tiny reproducible pipeline."""
    candidate_params = CandidateGenerationConfig(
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
    event_params = EventDetectionConfig(
        min_accounts=3,
        max_duration_minutes=60.0,
        min_evidence_types=2,
        min_event_link_ratio=0.5,
        min_edge_score=0.1,
        crowd_thread_max_posts=20,
        crowd_thread_semantic_min=0.6,
    )
    campaign_params = CampaignDetectionConfig(
        min_recurrent_pairs=2,
        core_overlap_threshold=0.5,
        min_shared_rare_keys=2,
        min_campaign_score=0.0,
    )
    return candidate_params, event_params, campaign_params


def _make_preprocessed(
    post_id: str,
    account_id: str,
    created_at: datetime | None = None,
    urls: tuple[str, ...] = (),
) -> PreprocessedPost:
    """Factory for a minimal preprocessed post."""
    if created_at is None:
        created_at = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    return PreprocessedPost(
        post_id=post_id,
        account_id=account_id,
        created_at=created_at,
        language="English",
        fingerprints=TextFingerprints(
            raw="text", lowercased="text", whitespace_normalized="text",
            mentions_replaced="text", urls_replaced="text",
        ),
        artifacts=ArtifactKeys(
            urls=tuple(f"url_exact:{url}" for url in urls),
            hashtags=(),
            mentions=(),
            reply=None,
            thread=None,
            quote=None,
            all_keys=tuple(f"url_exact:{url}" for url in urls),
        ),
    )


def _build_tiny_dataset() -> tuple[list[PreprocessedPost], EmbeddingMatrix, RarityTables, list[CandidateEdge]]:
    """Create a tiny reproducible dataset that yields events and campaigns."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    posts = [
        _make_preprocessed("p_a1", "acct_1", base, urls=("http://rare.com",)),
        _make_preprocessed("p_a2", "acct_2", base + timedelta(minutes=2), urls=("http://rare.com",)),
        _make_preprocessed("p_a3", "acct_3", base + timedelta(minutes=4), urls=("http://rare.com",)),
        _make_preprocessed("p_b1", "acct_1", base + timedelta(hours=2), urls=("http://other.com",)),
        _make_preprocessed("p_b2", "acct_2", base + timedelta(hours=2, minutes=2), urls=("http://other.com",)),
        _make_preprocessed("p_b3", "acct_3", base + timedelta(hours=2, minutes=4), urls=("http://other.com",)),
        _make_preprocessed("p_c1", "acct_4", base + timedelta(minutes=6)),
    ]
    vectors = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.5],
        ],
        dtype=np.float32,
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    embeddings = EmbeddingMatrix(
        post_ids=[p.post_id for p in posts], vectors=vectors
    )
    tables = build_rarity_tables(posts)
    candidate_params = CandidateGenerationConfig(
        semantic_top_k=3,
        semantic_min_cosine=0.5,
        max_time_gap_hours=3.0,
        min_shared_key_rarity=0.1,
        max_edges_per_post=100,
        score_weights={"semantic": 0.35, "rarity": 0.25, "temporal": 0.20, "diversity": 0.20},
        rarity_reference=5.0,
        max_evidence_types=7,
    )
    edges, _ = generate_candidate_edges(posts, embeddings, tables, candidate_params)
    return posts, embeddings, tables, edges


def test_event_ids_stable_across_runs(tiny_params) -> None:
    """Atomic event IDs must be identical across identical runs."""
    _, event_params, _ = tiny_params
    posts, embeddings, tables, edges = _build_tiny_dataset()

    events_a, _ = detect_atomic_events(edges, posts, tables, event_params)
    events_b, _ = detect_atomic_events(edges, posts, tables, event_params)

    ids_a = {e.event_id for e in events_a}
    ids_b = {e.event_id for e in events_b}
    assert ids_a == ids_b


def test_campaign_ids_stable_across_runs(tiny_params) -> None:
    """Campaign IDs must be identical across identical runs."""
    _, event_params, campaign_params = tiny_params
    posts, embeddings, tables, edges = _build_tiny_dataset()

    events_a, _ = detect_atomic_events(edges, posts, tables, event_params)
    campaigns_a, _ = detect_campaigns(events_a, campaign_params)
    events_b, _ = detect_atomic_events(edges, posts, tables, event_params)
    campaigns_b, _ = detect_campaigns(events_b, campaign_params)

    ids_a = {c.campaign_id for c in campaigns_a}
    ids_b = {c.campaign_id for c in campaigns_b}
    assert ids_a == ids_b


def test_campaign_event_ids_referential_integrity(tiny_params) -> None:
    """Every campaign event ID must exist in the atomic-events list."""
    _, event_params, campaign_params = tiny_params
    posts, embeddings, tables, edges = _build_tiny_dataset()

    events, _ = detect_atomic_events(edges, posts, tables, event_params)
    campaigns, _ = detect_campaigns(events, campaign_params)

    event_ids = {e.event_id for e in events}
    for campaign in campaigns:
        for event_id in campaign.event_ids:
            assert event_id in event_ids


def test_event_count_equals_len_event_ids(tiny_params) -> None:
    """Campaign.event_count must equal len(event_ids)."""
    _, event_params, campaign_params = tiny_params
    posts, embeddings, tables, edges = _build_tiny_dataset()

    events, _ = detect_atomic_events(edges, posts, tables, event_params)
    campaigns, _ = detect_campaigns(events, campaign_params)

    for campaign in campaigns:
        assert campaign.event_count == len(campaign.event_ids)


def test_event_id_order_independence() -> None:
    """Event IDs must not depend on input ordering."""
    post_ids_a = ["p_2", "p_1", "p_3"]
    post_ids_b = ["p_1", "p_2", "p_3"]
    post_ids_c = {"p_3", "p_1", "p_2"}
    assert _make_event_id(post_ids_a) == _make_event_id(post_ids_b)
    assert _make_event_id(post_ids_a) == _make_event_id(post_ids_c)


def test_campaign_id_order_independence() -> None:
    """Campaign IDs must not depend on event ordering."""
    event_ids_a = ["evt_b", "evt_a"]
    event_ids_b = ["evt_a", "evt_b"]
    event_ids_c = {"evt_a", "evt_b"}
    assert _make_campaign_id(event_ids_a) == _make_campaign_id(event_ids_b)
    assert _make_campaign_id(event_ids_a) == _make_campaign_id(event_ids_c)
