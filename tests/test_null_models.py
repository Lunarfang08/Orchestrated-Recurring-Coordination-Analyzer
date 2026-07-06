"""Tests for null-model calibration."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from src.campaign_detection import Campaign
from src.config import NullModelConfig, ScoringConfig
from src.event_detection import AtomicEvent
from src.null_models import (
    _campaign_from_mapped_events,
    _map_event_accounts,
    _recompute_event_timing,
    compute_empirical_p_value,
    compute_null_percentile,
    permute_accounts_conditionally,
    run_null_model_calibration,
    shift_timestamps_by_account,
)
from src.preprocessing import (
    ArtifactKeys,
    PreprocessedPost,
    RarityTables,
    TextFingerprints,
    build_rarity_tables,
)
from src.scoring import score_campaign


def _pp(
    post_id: str,
    account_id: str,
    created_at: datetime,
    urls: tuple[str, ...] = (),
    language: str = "English",
) -> PreprocessedPost:
    """Build a minimal PreprocessedPost."""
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
            hashtags=(),
            mentions=(),
            reply=None,
            thread=None,
            quote=None,
            all_keys=tuple(f"url_exact:{u}" for u in urls),
        ),
    )


def _campaign() -> Campaign:
    """Return a tiny two-event campaign with recurrent membership."""
    return Campaign(
        campaign_id="c1",
        event_ids=("e1", "e2"),
        post_ids=("p1", "p2", "p3", "p4"),
        account_ids=("a1", "a2"),
        recurrent_account_pairs=(("a1", "a2"),),
        event_count=2,
        recurrent_account_pair_count=1,
        repeated_core_account_count=2,
        core_account_overlap_score=1.0,
        evidence_types=("url", "semantic"),
        shared_keys=("url_exact:http://x.com",),
        campaign_score_preliminary=50.0,
    )


def _events() -> list[AtomicEvent]:
    """Return atomic events matching ``_campaign``."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    return [
        AtomicEvent(
            event_id="e1",
            post_ids=("p1", "p2"),
            account_ids=("a1", "a2"),
            start_time=base,
            end_time=base + timedelta(minutes=1),
            duration_seconds=60,
            shared_keys=("url_exact:http://x.com",),
            evidence_types=("url", "semantic"),
            mean_edge_score=0.6,
            mean_cosine_similarity=0.8,
            artifact_rarity_score=2.0,
            is_crowd_like=False,
            rejection_reason=None,
        ),
        AtomicEvent(
            event_id="e2",
            post_ids=("p3", "p4"),
            account_ids=("a1", "a2"),
            start_time=base + timedelta(hours=2),
            end_time=base + timedelta(hours=2, minutes=1),
            duration_seconds=60,
            shared_keys=("url_exact:http://x.com",),
            evidence_types=("url", "semantic"),
            mean_edge_score=0.6,
            mean_cosine_similarity=0.8,
            artifact_rarity_score=2.0,
            is_crowd_like=False,
            rejection_reason=None,
        ),
    ]


@pytest.fixture
def scoring_cfg() -> ScoringConfig:
    """Default scoring config for null-model tests."""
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


@pytest.fixture
def null_cfg() -> NullModelConfig:
    """Default null-model config for tests."""
    return NullModelConfig(
        permutations=10,
        random_seed=1234,
        percentile_threshold=99.0,
        time_bucket_hours=6.0,
        use_timestamp_shift=True,
        use_account_permutation=True,
        calibrated_score_formula="preliminary_times_null_percentile",
        approximation_note="test approximation note",
    )


def test_timestamp_shift_is_deterministic() -> None:
    """Circular timestamp shifts are identical when seeded identically."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    pps = [
        _pp("p1", "a1", base, urls=("http://x.com",)),
        _pp("p2", "a1", base + timedelta(hours=1), urls=("http://x.com",)),
        _pp("p3", "a1", base + timedelta(hours=2), urls=("http://x.com",)),
        _pp("p4", "a2", base, urls=("http://x.com",)),
        _pp("p5", "a2", base + timedelta(hours=3), urls=("http://x.com",)),
    ]
    shifted_a = shift_timestamps_by_account(pps, seed=999)
    shifted_b = shift_timestamps_by_account(pps, seed=999)
    assert sorted(shifted_a.keys()) == sorted(shifted_b.keys())
    for post_id in shifted_a:
        assert shifted_a[post_id].created_at == shifted_b[post_id].created_at


def test_account_permutation_breaks_membership() -> None:
    """Event-local account permutation changes account IDs within strata."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    pps = [
        _pp("p1", "a1", base, urls=("http://x.com",), language="en"),
        _pp("p2", "a2", base + timedelta(minutes=1), urls=("http://x.com",), language="en"),
        _pp("p3", "a3", base + timedelta(minutes=2), urls=("http://x.com",), language="en"),
        _pp("p4", "a4", base + timedelta(minutes=3), urls=("http://x.com",), language="fr"),
    ]
    campaign = _campaign()
    events = _events()
    event_maps = permute_accounts_conditionally(pps, events, [campaign], seed=100, time_bucket_hours=6.0)
    assert set(event_maps.keys()) == {"e1", "e2"}
    for event_map in event_maps.values():
        for old, new in event_map.items():
            assert old != new


def test_percentile_and_pvalue_calculation() -> None:
    """Empirical percentile and p-value are computed as expected."""
    null_scores = [10.0, 20.0, 30.0, 40.0, 50.0]

    # 35 is <= 30 and 40? at_or_below = 3 -> percentile = 60
    assert compute_null_percentile(35.0, null_scores) == 60.0
    # 40 and 50 are >= 35 -> p = (2+1)/(5+1) = 0.5
    assert pytest.approx(compute_empirical_p_value(35.0, null_scores)) == 0.5

    assert compute_null_percentile(60.0, null_scores) == 100.0
    assert pytest.approx(compute_empirical_p_value(60.0, null_scores)) == 1.0 / 6.0


def test_null_calibration_is_deterministic(
    scoring_cfg: ScoringConfig, null_cfg: NullModelConfig
) -> None:
    """Running calibration twice with the same seed yields identical results."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    pps = [
        _pp("p1", "a1", base, urls=("http://x.com",)),
        _pp("p2", "a2", base + timedelta(minutes=1), urls=("http://x.com",)),
        _pp("p3", "a1", base + timedelta(hours=2), urls=("http://x.com",)),
        _pp("p4", "a2", base + timedelta(hours=2, minutes=1), urls=("http://x.com",)),
    ]
    tables = build_rarity_tables(pps)
    campaign = _campaign()
    events = _events()

    scores_a, summary_a = run_null_model_calibration(
        [campaign], events, pps, tables, scoring_cfg, null_cfg
    )
    scores_b, summary_b = run_null_model_calibration(
        [campaign], events, pps, tables, scoring_cfg, null_cfg
    )

    assert len(scores_a) == len(scores_b) == 1
    assert scores_a[0].calibrated_score == pytest.approx(scores_b[0].calibrated_score)
    assert scores_a[0].null_percentile == pytest.approx(scores_b[0].null_percentile)
    assert scores_a[0].empirical_p_value == pytest.approx(scores_b[0].empirical_p_value)


def test_recompute_event_timing_uses_shifted_post_info() -> None:
    """_recompute_event_timing reflects the supplied post_info timestamps."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    event = AtomicEvent(
        event_id="e1",
        post_ids=("p1", "p2"),
        account_ids=("a1", "a2"),
        start_time=base,
        end_time=base + timedelta(hours=2),
        duration_seconds=7200,
        shared_keys=("url_exact:http://x.com",),
        evidence_types=("url", "semantic"),
        mean_edge_score=0.6,
        mean_cosine_similarity=0.8,
        artifact_rarity_score=2.0,
        is_crowd_like=False,
        rejection_reason=None,
    )
    shifted = {
        "p1": _pp("p1", "a1", base + timedelta(hours=1)),
        "p2": _pp("p2", "a2", base + timedelta(hours=1)),
    }
    recomputed = _recompute_event_timing(event, shifted)
    assert recomputed.duration_seconds == 0
    assert recomputed.start_time == base + timedelta(hours=1)
    assert recomputed.end_time == base + timedelta(hours=1)


def test_timestamp_shift_changes_event_duration() -> None:
    """Circular timestamp shifts produce different event durations."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    pps = [
        _pp("p1", "a1", base),
        _pp("p2", "a1", base + timedelta(minutes=5)),
        _pp("p3", "a2", base),
        _pp("p4", "a2", base + timedelta(minutes=60)),
    ]
    event = AtomicEvent(
        event_id="e1",
        post_ids=("p1", "p2", "p3", "p4"),
        account_ids=("a1", "a2"),
        start_time=base,
        end_time=base + timedelta(minutes=60),
        duration_seconds=3600,
        shared_keys=("url_exact:http://x.com",),
        evidence_types=("url", "semantic"),
        mean_edge_score=0.6,
        mean_cosine_similarity=0.8,
        artifact_rarity_score=2.0,
        is_crowd_like=False,
        rejection_reason=None,
    )
    shifted = shift_timestamps_by_account(pps, seed=42)
    recomputed = _recompute_event_timing(event, shifted)
    assert recomputed.duration_seconds != event.duration_seconds


def test_event_local_permutation_changes_repeated_comembership(
    scoring_cfg: ScoringConfig,
) -> None:
    """Event-local permutation breaks original recurrent co-membership."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    accounts = ["a1", "a2", "a3", "a4", "a5", "a6"]
    pps = [
        _pp(f"p{i + 1}", account, base + timedelta(minutes=i), urls=("http://x.com",), language="en")
        for i, account in enumerate(accounts)
    ]
    tables = build_rarity_tables(pps)

    campaign = Campaign(
        campaign_id="c1",
        event_ids=("e1", "e2", "e3"),
        post_ids=("p1", "p2", "p3", "p4", "p5", "p6"),
        account_ids=("a1", "a2"),
        recurrent_account_pairs=(("a1", "a2"),),
        event_count=3,
        recurrent_account_pair_count=1,
        repeated_core_account_count=2,
        core_account_overlap_score=1.0,
        evidence_types=("url", "semantic"),
        shared_keys=("url_exact:http://x.com",),
        campaign_score_preliminary=50.0,
    )
    events = [
        AtomicEvent(
            event_id="e1",
            post_ids=("p1", "p2"),
            account_ids=("a1", "a2"),
            start_time=base,
            end_time=base + timedelta(minutes=1),
            duration_seconds=60,
            shared_keys=("url_exact:http://x.com",),
            evidence_types=("url", "semantic"),
            mean_edge_score=0.6,
            mean_cosine_similarity=0.8,
            artifact_rarity_score=2.0,
            is_crowd_like=False,
            rejection_reason=None,
        ),
        AtomicEvent(
            event_id="e2",
            post_ids=("p3", "p4"),
            account_ids=("a1", "a2"),
            start_time=base + timedelta(hours=2),
            end_time=base + timedelta(hours=2, minutes=1),
            duration_seconds=60,
            shared_keys=("url_exact:http://x.com",),
            evidence_types=("url", "semantic"),
            mean_edge_score=0.6,
            mean_cosine_similarity=0.8,
            artifact_rarity_score=2.0,
            is_crowd_like=False,
            rejection_reason=None,
        ),
        AtomicEvent(
            event_id="e3",
            post_ids=("p5", "p6"),
            account_ids=("a1", "a2"),
            start_time=base + timedelta(hours=4),
            end_time=base + timedelta(hours=4, minutes=1),
            duration_seconds=60,
            shared_keys=("url_exact:http://x.com",),
            evidence_types=("url", "semantic"),
            mean_edge_score=0.6,
            mean_cosine_similarity=0.8,
            artifact_rarity_score=2.0,
            is_crowd_like=False,
            rejection_reason=None,
        ),
    ]

    post_info = {pp.post_id: pp for pp in pps}
    observed = score_campaign(campaign, events, post_info, tables, scoring_cfg)
    assert observed.repeated_comembership_score > 0.0

    event_maps = permute_accounts_conditionally(
        pps, events, [campaign], seed=0, time_bucket_hours=6.0
    )
    null_events = [_map_event_accounts(e, event_maps[e.event_id]) for e in events]
    null_campaign = _campaign_from_mapped_events(campaign, null_events)
    null_score = score_campaign(
        null_campaign, null_events, post_info, tables, scoring_cfg, calibrated=True
    )

    original_pair = frozenset(("a1", "a2"))
    null_pairs = {frozenset(pair) for pair in null_campaign.recurrent_account_pairs}
    assert original_pair not in null_pairs
    assert null_score.repeated_comembership_score <= observed.repeated_comembership_score
