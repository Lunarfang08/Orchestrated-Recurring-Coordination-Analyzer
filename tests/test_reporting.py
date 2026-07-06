"""Tests for audit reporting output."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.campaign_detection import Campaign
from src.config import ReportingConfig, ScoringConfig
from src.event_detection import AtomicEvent
from src.preprocessing import (
    ArtifactKeys,
    PreprocessedPost,
    RarityTables,
    TextFingerprints,
    build_rarity_tables,
)
from src.reporting import (
    write_campaign_audit_csv,
    write_campaign_audit_html,
)
from src.scoring import (
    CampaignScore,
    read_campaign_scores_csv,
    score_campaigns,
    write_campaign_scores_csv,
)
from src.types import Post


def _pp(
    post_id: str,
    account_id: str,
    created_at: datetime,
    urls: tuple[str, ...] = (),
) -> PreprocessedPost:
    """Build a minimal PreprocessedPost."""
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
            urls=tuple(f"url_exact:{u}" for u in urls),
            hashtags=(),
            mentions=(),
            reply=None,
            thread=None,
            quote=None,
            all_keys=tuple(f"url_exact:{u}" for u in urls),
        ),
    )


def _make_posts() -> list[Post]:
    """Build original Post objects for audit sample output."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    return [
        Post(
            post_id="p1",
            account_id="a1",
            created_at=base,
            text="Post one",
            language="English",
            hashtags=("tag",),
            urls=("http://x.com",),
            mentions=(),
            reply_to_post_id=None,
            thread_id=None,
            quoted_post_id=None,
            platform="twitter",
        ),
        Post(
            post_id="p2",
            account_id="a2",
            created_at=base + timedelta(minutes=1),
            text="Post two",
            language="English",
            hashtags=("tag",),
            urls=("http://x.com",),
            mentions=(),
            reply_to_post_id=None,
            thread_id=None,
            quoted_post_id=None,
            platform="twitter",
        ),
    ]


@pytest.fixture
def scoring_cfg() -> ScoringConfig:
    """Default scoring config."""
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
def reporting_cfg() -> ReportingConfig:
    """Default reporting config."""
    return ReportingConfig(
        top_k_html=10,
        sample_posts_per_campaign=5,
        text_preview_chars=240,
        max_results_clusters=100,
    )


def _build_scored_campaign(
    scoring_cfg: ScoringConfig,
) -> tuple[list[CampaignScore], list[Campaign], list[AtomicEvent], list[Post], RarityTables, list[PreprocessedPost]]:
    """Create a minimal scored campaign and all supporting objects."""
    base = datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc)
    pps = [
        _pp("p1", "a1", base, urls=("http://x.com",)),
        _pp("p2", "a2", base + timedelta(minutes=1), urls=("http://x.com",)),
    ]
    tables = build_rarity_tables(pps)
    post_info = {pp.post_id: pp for pp in pps}

    campaign = Campaign(
        campaign_id="c1",
        event_ids=("e1",),
        post_ids=("p1", "p2"),
        account_ids=("a1", "a2"),
        recurrent_account_pairs=(),
        event_count=1,
        recurrent_account_pair_count=0,
        repeated_core_account_count=0,
        core_account_overlap_score=0.0,
        evidence_types=("url",),
        shared_keys=("url_exact:http://x.com",),
        campaign_score_preliminary=40.0,
    )
    event = AtomicEvent(
        event_id="e1",
        post_ids=("p1", "p2"),
        account_ids=("a1", "a2"),
        start_time=base,
        end_time=base + timedelta(minutes=1),
        duration_seconds=60,
        shared_keys=("url_exact:http://x.com",),
        evidence_types=("url",),
        mean_edge_score=0.5,
        mean_cosine_similarity=0.7,
        artifact_rarity_score=1.0,
        is_crowd_like=False,
        rejection_reason=None,
    )
    posts = _make_posts()
    scores = score_campaigns([campaign], [event], post_info, tables, scoring_cfg)
    return scores, [campaign], [event], posts, tables, pps


def test_campaign_scores_csv_roundtrip(
    tmp_path: Path, scoring_cfg: ScoringConfig
) -> None:
    """Scores written to CSV can be read back."""
    scores, *_ = _build_scored_campaign(scoring_cfg)
    path = tmp_path / "campaign_scores.csv"
    write_campaign_scores_csv(scores, path)
    loaded = read_campaign_scores_csv(path)
    assert len(loaded) == len(scores)
    assert loaded[0].campaign_id == scores[0].campaign_id
    assert loaded[0].preliminary_score == pytest.approx(scores[0].preliminary_score)


def test_audit_csv_and_html_created(
    tmp_path: Path, scoring_cfg: ScoringConfig, reporting_cfg: ReportingConfig
) -> None:
    """Audit CSV and HTML files are produced with expected columns."""
    scores, campaigns, events, posts, tables, _ = _build_scored_campaign(scoring_cfg)
    csv_path = tmp_path / "campaign_audit.csv"
    html_path = tmp_path / "campaign_audit.html"

    write_campaign_audit_csv(scores, campaigns, events, posts, tables, reporting_cfg, csv_path)
    write_campaign_audit_html(scores, campaigns, events, posts, tables, reporting_cfg, html_path)

    assert csv_path.is_file()
    assert html_path.is_file()

    text = csv_path.read_text(encoding="utf-8")
    assert "rank" in text
    assert "campaign_id" in text
    assert "calibrated_score" in text
    assert "sample_posts" in text
    assert "score_component_breakdown" in text
    assert scores[0].campaign_id in text

    html = html_path.read_text(encoding="utf-8")
    assert "<table>" in html
    assert scores[0].campaign_id in html
