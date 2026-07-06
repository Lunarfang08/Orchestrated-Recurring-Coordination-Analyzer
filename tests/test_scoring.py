"""Tests for campaign scoring and decision rules."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.campaign_detection import Campaign
from src.config import ScoringConfig
from src.event_detection import AtomicEvent
from src.preprocessing import (
    ArtifactKeys,
    PreprocessedPost,
    RarityTables,
    TextFingerprints,
    build_rarity_tables,
)
from src.scoring import (
    CampaignScore,
    assign_decision,
    score_campaign,
    score_campaigns,
)


def _pp(
    post_id: str,
    account_id: str,
    created_at: datetime,
    urls: tuple[str, ...] = (),
    hashtags: tuple[str, ...] = (),
    mentions: tuple[str, ...] = (),
    language: str = "English",
) -> PreprocessedPost:
    """Build a minimal PreprocessedPost for scoring tests."""
    keys: list[str] = []
    keys.extend(f"url_exact:{u}" for u in urls)
    keys.extend(f"hashtag:{h.lower()}" for h in hashtags)
    keys.extend(f"mention:{m}" for m in mentions)
    return PreprocessedPost(
        post_id=post_id,
        account_id=account_id,
        created_at=created_at,
        language=language,
        fingerprints=TextFingerprints(
            raw="text", lowercased="text", whitespace_normalized="text",
            mentions_replaced="text", urls_replaced="text",
        ),
        artifacts=ArtifactKeys(
            urls=tuple(f"url_exact:{u}" for u in urls),
            hashtags=tuple(f"hashtag:{h.lower()}" for h in hashtags),
            mentions=tuple(f"mention:{m}" for m in mentions),
            reply=None,
            thread=None,
            quote=None,
            all_keys=tuple(keys),
        ),
    )


def _event(
    event_id: str,
    post_ids: tuple[str, ...],
    account_ids: tuple[str, ...],
    start: datetime,
    end: datetime,
    evidence_types: tuple[str, ...],
    mean_cosine: float,
    mean_edge: float = 0.5,
    shared_keys: tuple[str, ...] = (),
) -> AtomicEvent:
    """Build a minimal AtomicEvent for scoring tests."""
    return AtomicEvent(
        event_id=event_id,
        post_ids=post_ids,
        account_ids=account_ids,
        start_time=start,
        end_time=end,
        duration_seconds=int((end - start).total_seconds()),
        shared_keys=shared_keys,
        evidence_types=evidence_types,
        mean_edge_score=mean_edge,
        mean_cosine_similarity=mean_cosine,
        artifact_rarity_score=0.0,
        is_crowd_like=False,
        rejection_reason=None,
    )


def _campaign(
    campaign_id: str,
    event_ids: tuple[str, ...],
    post_ids: tuple[str, ...],
    account_ids: tuple[str, ...],
    recurrent_pairs: tuple[tuple[str, str], ...] = (),
    event_count: int = 1,
    repeated_core: int = 0,
    evidence_types: tuple[str, ...] = (),
    shared_keys: tuple[str, ...] = (),
) -> Campaign:
    """Build a minimal Campaign for scoring tests."""
    return Campaign(
        campaign_id=campaign_id,
        event_ids=event_ids,
        post_ids=post_ids,
        account_ids=account_ids,
        recurrent_account_pairs=recurrent_pairs,
        event_count=event_count,
        recurrent_account_pair_count=len(recurrent_pairs),
        repeated_core_account_count=repeated_core,
        core_account_overlap_score=0.0,
        evidence_types=evidence_types,
        shared_keys=shared_keys,
        campaign_score_preliminary=50.0,
    )


@pytest.fixture
def scoring_cfg() -> ScoringConfig:
    """A scoring config with strong penalties for crowd-like behaviour."""
    return ScoringConfig(
        score_scale=100.0,
        weights={
            "semantic": 0.25,
            "temporal": 0.20,
            "rarity": 0.20,
            "recurrence": 0.25,
            "consistency": 0.10,
        },
        semantic_min_reference=0.60,
        semantic_high_reference=0.92,
        rarity_reference=5.0,
        tight_burst_minutes=60.0,
        max_burst_minutes=360.0,
        max_signal_types=5,
        single_event_no_recurrence_penalty=18.0,
        no_recurring_membership_penalty=16.0,
        hashtag_only_penalty=35.0,
        thread_or_reply_hub_penalty=25.0,
        artifact_only_weak_semantic_penalty=25.0,
        weak_semantic_threshold=0.68,
        large_hub_key_count_threshold=20,
        single_event_score_cap=58.0,
        artifact_only_weak_semantic_cap=35.0,
        hashtag_only_score_cap=25.0,
        calibrated_score_threshold=60.0,
        review_score_threshold=35.0,
        high_confidence_min_accounts=3,
        high_confidence_max_crowd_penalty=25.0,
    )


def test_repeated_comembership_increases_score(scoring_cfg: ScoringConfig) -> None:
    """A campaign with recurrent account pairs scores higher on recurrence."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    pps = [
        _pp("p1", "a1", base, urls=("http://rare.com",)),
        _pp("p2", "a2", base + timedelta(minutes=1), urls=("http://rare.com",)),
        _pp("p3", "a3", base + timedelta(minutes=2), urls=("http://rare.com",)),
        _pp("p4", "a1", base + timedelta(hours=2), urls=("http://rare.com",)),
        _pp("p5", "a2", base + timedelta(hours=2, minutes=1), urls=("http://rare.com",)),
        _pp("p6", "a3", base + timedelta(hours=2, minutes=2), urls=("http://rare.com",)),
    ]
    tables = build_rarity_tables(pps)
    post_info = {pp.post_id: pp for pp in pps}

    single = _campaign(
        "c_single", ("e1",), ("p1", "p2", "p3"), ("a1", "a2", "a3"),
        event_count=1, evidence_types=("url",), shared_keys=("url_exact:http://rare.com",),
    )
    multi = _campaign(
        "c_multi", ("e1", "e2"),
        ("p1", "p2", "p3", "p4", "p5", "p6"), ("a1", "a2", "a3"),
        recurrent_pairs=(("a1", "a2"), ("a2", "a3")),
        event_count=2, repeated_core=3,
        evidence_types=("url",), shared_keys=("url_exact:http://rare.com",),
    )
    events = [
        _event("e1", ("p1", "p2", "p3"), ("a1", "a2", "a3"), base, base + timedelta(minutes=2), ("url",), 0.75, shared_keys=("url_exact:http://rare.com",)),
        _event("e2", ("p4", "p5", "p6"), ("a1", "a2", "a3"), base + timedelta(hours=2), base + timedelta(hours=2, minutes=2), ("url",), 0.75, shared_keys=("url_exact:http://rare.com",)),
    ]

    scored = score_campaigns([single, multi], events, post_info, tables, scoring_cfg)
    by_id = {s.campaign_id: s for s in scored}
    assert by_id["c_multi"].repeated_comembership_score > by_id["c_single"].repeated_comembership_score
    assert by_id["c_multi"].preliminary_score > by_id["c_single"].preliminary_score


def test_one_off_hashtag_thread_crowd_receives_penalty(scoring_cfg: ScoringConfig) -> None:
    """Hashtag-only and large thread campaigns receive crowd penalties and low scores."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    pps = [
        _pp("p1", "a1", base, hashtags=("viral",)),
        _pp("p2", "a2", base + timedelta(minutes=1), hashtags=("viral",)),
        _pp("p3", "a3", base + timedelta(minutes=2), hashtags=("viral",)),
    ]
    tables = build_rarity_tables(pps)
    post_info = {pp.post_id: pp for pp in pps}

    hashtag_campaign = _campaign(
        "c_hash", ("e1",), ("p1", "p2", "p3"), ("a1", "a2", "a3"),
        event_count=1, evidence_types=("hashtag",), shared_keys=("hashtag:viral",),
    )
    events = [
        _event("e1", ("p1", "p2", "p3"), ("a1", "a2", "a3"), base, base + timedelta(minutes=2), ("hashtag",), 0.35, shared_keys=("hashtag:viral",)),
    ]

    scored = score_campaigns([hashtag_campaign], events, post_info, tables, scoring_cfg)
    score = scored[0]
    assert any("hashtag" in reason for reason in score.crowd_penalty_explanation)
    assert score.crowd_penalty > 0.0
    assert score.preliminary_score <= scoring_cfg.hashtag_only_score_cap + 1e-9


def test_synchronized_rare_url_plus_semantic_improves_score(scoring_cfg: ScoringConfig) -> None:
    """A campaign with rare URL and semantic evidence scores higher than a weak artifact-only one."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    pps = [
        _pp("p1", "a1", base, urls=("http://rare.com",)),
        _pp("p2", "a2", base + timedelta(minutes=1), urls=("http://rare.com",)),
        _pp("p3", "a3", base + timedelta(minutes=2), urls=("http://rare.com",)),
        _pp("p4", "a4", base + timedelta(minutes=3)),
    ]
    tables = build_rarity_tables(pps)
    post_info = {pp.post_id: pp for pp in pps}

    strong_campaign = _campaign(
        "c_strong", ("e1",), ("p1", "p2", "p3"), ("a1", "a2", "a3"),
        event_count=1, evidence_types=("url", "semantic"), shared_keys=("url_exact:http://rare.com",),
    )
    weak_campaign = _campaign(
        "c_weak", ("e1",), ("p1", "p2", "p3"), ("a1", "a2", "a3"),
        event_count=1, evidence_types=("url",), shared_keys=("url_exact:http://rare.com",),
    )
    events_strong = [
        _event("e1", ("p1", "p2", "p3"), ("a1", "a2", "a3"), base, base + timedelta(minutes=2), ("url", "semantic"), 0.88, shared_keys=("url_exact:http://rare.com",)),
    ]
    events_weak = [
        _event("e1", ("p1", "p2", "p3"), ("a1", "a2", "a3"), base, base + timedelta(minutes=2), ("url",), 0.35, shared_keys=("url_exact:http://rare.com",)),
    ]

    strong = score_campaigns([strong_campaign], events_strong, post_info, tables, scoring_cfg)[0]
    weak = score_campaigns([weak_campaign], events_weak, post_info, tables, scoring_cfg)[0]

    assert strong.semantic_cohesion > 0.7
    assert strong.rare_artifact_score > 0.0
    assert strong.multi_signal_consistency > weak.multi_signal_consistency
    assert strong.preliminary_score > weak.preliminary_score


def test_suggested_decision_rules(scoring_cfg: ScoringConfig) -> None:
    """HIGH_CONFIDENCE, REVIEW, and REJECT rules behave as configured."""
    # Before calibration: never HIGH_CONFIDENCE.
    assert assign_decision(3, 0.0, 80.0, 99.9, scoring_cfg, is_calibrated=False) == "REVIEW"
    assert assign_decision(2, 0.0, 80.0, 99.9, scoring_cfg, is_calibrated=False) == "REJECT"
    assert assign_decision(3, 30.0, 80.0, 99.9, scoring_cfg, is_calibrated=False) == "REJECT"
    assert assign_decision(3, 0.0, 30.0, 99.9, scoring_cfg, is_calibrated=False) == "REJECT"

    # After calibration.
    assert assign_decision(
        3,
        0.0,
        80.0,
        99.9,
        scoring_cfg,
        is_calibrated=True,
        percentile_threshold=99.0,
        event_count=2,
        recurrent_account_pair_count=1,
        repeated_core_account_count=2,
    ) == "HIGH_CONFIDENCE"
    assert assign_decision(3, 0.0, 80.0, 98.0, scoring_cfg, is_calibrated=True, percentile_threshold=99.0) == "REVIEW"
    assert assign_decision(3, 0.0, 50.0, 99.9, scoring_cfg, is_calibrated=True, percentile_threshold=99.0) == "REVIEW"
    assert assign_decision(3, 30.0, 80.0, 99.9, scoring_cfg, is_calibrated=True, percentile_threshold=99.0) == "REJECT"
    assert assign_decision(
        3,
        0.0,
        80.0,
        99.9,
        scoring_cfg,
        is_calibrated=True,
        percentile_threshold=99.0,
        event_count=1,
        recurrent_account_pair_count=0,
        repeated_core_account_count=0,
        null_is_degenerate=True,
    ) == "REVIEW"
    assert assign_decision(
        3,
        0.0,
        80.0,
        50.0,
        scoring_cfg,
        is_calibrated=True,
        percentile_threshold=99.0,
        event_count=3,
        recurrent_account_pair_count=2,
        repeated_core_account_count=2,
        null_is_degenerate=True,
    ) == "HIGH_CONFIDENCE"
