"""Tests for campaign-level event merging."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.campaign_detection import Campaign, detect_campaigns
from src.config import CampaignDetectionConfig
from src.event_detection import AtomicEvent


@pytest.fixture
def campaign_params() -> CampaignDetectionConfig:
    """Standard campaign-detection config for tests."""
    return CampaignDetectionConfig(
        min_recurrent_pairs=2,
        core_overlap_threshold=0.5,
        min_shared_rare_keys=2,
        min_campaign_score=0.0,
    )


def _make_event(
    event_id: str,
    post_ids: tuple[str, ...],
    account_ids: tuple[str, ...],
    shared_keys: tuple[str, ...] = (),
    evidence_types: tuple[str, ...] = ("url",),
    mean_edge_score: float = 0.8,
    mean_cosine_similarity: float = 0.85,
    artifact_rarity_score: float = 3.0,
) -> AtomicEvent:
    """Factory for an atomic event."""
    return AtomicEvent(
        event_id=event_id,
        post_ids=post_ids,
        account_ids=account_ids,
        start_time=datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc),
        end_time=datetime(2026, 3, 29, 13, 0, 0, tzinfo=timezone.utc),
        duration_seconds=3600,
        shared_keys=shared_keys,
        evidence_types=evidence_types,
        mean_edge_score=mean_edge_score,
        mean_cosine_similarity=mean_cosine_similarity,
        artifact_rarity_score=artifact_rarity_score,
        is_crowd_like=False,
        rejection_reason=None,
    )


def test_recurring_account_pairs_merge_events(
    campaign_params: CampaignDetectionConfig,
) -> None:
    """Two events sharing recurring account pairs become one campaign."""
    event_a = _make_event(
        "evt_a",
        post_ids=("p_a1", "p_a2", "p_a3"),
        account_ids=("acct_1", "acct_2", "acct_3"),
        shared_keys=("url_exact:x",),
    )
    event_b = _make_event(
        "evt_b",
        post_ids=("p_b1", "p_b2", "p_b3"),
        account_ids=("acct_1", "acct_2", "acct_4"),
        shared_keys=("url_exact:y",),
    )
    events = [event_a, event_b]

    campaigns, _ = detect_campaigns(events, campaign_params)
    assert len(campaigns) == 1
    campaign = campaigns[0]
    assert set(campaign.event_ids) == {"evt_a", "evt_b"}
    assert ("acct_1", "acct_2") in campaign.recurrent_account_pairs
    assert campaign.event_count == 2
    assert campaign.recurrent_account_pair_count == 1
    assert campaign.repeated_core_account_count == 2
    assert campaign.core_account_overlap_score > 0.0


def test_unrelated_same_topic_events_do_not_merge(
    campaign_params: CampaignDetectionConfig,
) -> None:
    """Events sharing only a hashtag but different accounts stay separate."""
    event_a = _make_event(
        "evt_a",
        post_ids=("p_a1", "p_a2", "p_a3"),
        account_ids=("acct_1", "acct_2", "acct_3"),
        shared_keys=("hashtag:gaza",),
        evidence_types=("hashtag",),
    )
    event_b = _make_event(
        "evt_b",
        post_ids=("p_b1", "p_b2", "p_b3"),
        account_ids=("acct_4", "acct_5", "acct_6"),
        shared_keys=("hashtag:gaza",),
        evidence_types=("hashtag",),
    )
    events = [event_a, event_b]

    campaigns, _ = detect_campaigns(events, campaign_params)
    assert len(campaigns) == 2


def test_campaign_post_ids_deduplicated(
    campaign_params: CampaignDetectionConfig,
) -> None:
    """Campaign post_ids contain no duplicates across merged events."""
    event_a = _make_event(
        "evt_a",
        post_ids=("p_shared", "p_a2"),
        account_ids=("acct_1", "acct_2"),
        shared_keys=("url_exact:x",),
    )
    event_b = _make_event(
        "evt_b",
        post_ids=("p_shared", "p_b2"),
        account_ids=("acct_1", "acct_2"),
        shared_keys=("url_exact:y",),
    )
    events = [event_a, event_b]

    campaigns, _ = detect_campaigns(events, campaign_params)
    assert len(campaigns) == 1
    campaign = campaigns[0]
    assert len(campaign.post_ids) == len(set(campaign.post_ids))
    assert set(campaign.post_ids) == {"p_shared", "p_a2", "p_b2"}


def test_campaigns_sorted_by_preliminary_score(
    campaign_params: CampaignDetectionConfig,
) -> None:
    """Campaigns are returned sorted by preliminary score descending."""
    event_a = _make_event(
        "evt_a",
        post_ids=("p_a1",),
        account_ids=("acct_1",),
        mean_edge_score=0.9,
    )
    event_b = _make_event(
        "evt_b",
        post_ids=("p_b1", "p_b2", "p_b3"),
        account_ids=("acct_2", "acct_3", "acct_4"),
        mean_edge_score=0.3,
    )
    events = [event_a, event_b]

    campaigns, _ = detect_campaigns(events, campaign_params)
    assert len(campaigns) == 2
    scores = [c.campaign_score_preliminary for c in campaigns]
    assert scores == sorted(scores, reverse=True)


def test_single_event_campaign_has_no_recurrence(
    campaign_params: CampaignDetectionConfig,
) -> None:
    """A one-event campaign must not claim recurrence."""
    event = _make_event(
        "evt_single",
        post_ids=("p_1", "p_2"),
        account_ids=("acct_1", "acct_2"),
    )
    campaigns, _ = detect_campaigns([event], campaign_params)
    assert len(campaigns) == 1
    campaign = campaigns[0]
    assert campaign.event_count == 1
    assert campaign.recurrent_account_pair_count == 0
    assert campaign.repeated_core_account_count == 0
    assert campaign.core_account_overlap_score == 0.0
