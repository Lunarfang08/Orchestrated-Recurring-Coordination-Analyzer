"""Tests for src/output_writer.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.campaign_detection import Campaign
from src.config import ManualReviewConfig, ReportingConfig
from src.output_writer import validate_results_json, write_results_json
from src.scoring import CampaignScore
from src.types import Post


@pytest.fixture
def reporting_config() -> ReportingConfig:
    return ReportingConfig(
        top_k_html=5,
        sample_posts_per_campaign=3,
        text_preview_chars=120,
        max_results_clusters=100,
    )


@pytest.fixture
def small_posts() -> list[Post]:
    return [
        Post(
            post_id=f"p_{i}",
            account_id=f"acct_{(i % 3) + 1}",
            created_at=None,  # type: ignore[arg-type]
            text="",
            language="English",
            hashtags=(),
            urls=(),
            mentions=(),
            reply_to_post_id=None,
            thread_id=None,
            quoted_post_id=None,
            platform="twitter",
        )
        for i in range(1, 7)
    ]


def _campaign(cid: str, post_ids: tuple[str, ...]) -> Campaign:
    return Campaign(
        campaign_id=cid,
        event_ids=("e1",),
        post_ids=post_ids,
        account_ids=tuple({f"acct_{int(pid.split('_')[1]) % 3 + 1}" for pid in post_ids}),
        recurrent_account_pairs=(),
        event_count=1,
        recurrent_account_pair_count=0,
        repeated_core_account_count=0,
        core_account_overlap_score=0.0,
        evidence_types=("hashtag",),
        shared_keys=(),
        campaign_score_preliminary=50.0,
    )


def _score(cid: str, calibrated: float, decision: str) -> CampaignScore:
    return CampaignScore(
        campaign_id=cid,
        semantic_cohesion=0.5,
        temporal_burstiness=0.5,
        rare_artifact_score=0.5,
        repeated_comembership_score=0.5,
        multi_signal_consistency=0.5,
        crowd_penalty=0.0,
        event_count=1,
        distinct_account_count=3,
        preliminary_score=calibrated,
        calibrated_score=calibrated,
        null_percentile=50.0,
        empirical_p_value=0.5,
        suggested_decision=decision,
        crowd_penalty_explanation=(),
    )


def test_write_results_json_schema(
    tmp_path: Path, small_posts: list[Post], reporting_config: ReportingConfig
) -> None:
    campaigns = [
        _campaign("c1", ("p_1", "p_2")),
        _campaign("c2", ("p_3", "p_4")),
    ]
    scores = [
        _score("c1", 80.0, "HIGH_CONFIDENCE"),
        _score("c2", 60.0, "REVIEW"),
    ]
    path = tmp_path / "results.json"
    write_results_json(scores, campaigns, small_posts, reporting_config, path)

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    assert set(data.keys()) == {"clusters"}
    assert len(data["clusters"]) == 2
    for cluster in data["clusters"]:
        assert set(cluster.keys()) == {"post_ids", "is_coordinated", "coordination_score"}
        assert isinstance(cluster["post_ids"], list)
        assert isinstance(cluster["is_coordinated"], bool)
        assert isinstance(cluster["coordination_score"], float)


def test_score_normalization_and_sorting(
    tmp_path: Path, small_posts: list[Post], reporting_config: ReportingConfig
) -> None:
    campaigns = [
        _campaign("c1", ("p_1", "p_2")),
        _campaign("c2", ("p_3", "p_4")),
    ]
    scores = [
        _score("c1", 75.0, "HIGH_CONFIDENCE"),
        _score("c2", 90.0, "HIGH_CONFIDENCE"),
    ]
    path = tmp_path / "results.json"
    write_results_json(scores, campaigns, small_posts, reporting_config, path)

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    scores_out = [c["coordination_score"] for c in data["clusters"]]
    assert scores_out == sorted(scores_out, reverse=True)
    assert scores_out[0] == pytest.approx(0.9, abs=1e-6)
    assert scores_out[1] == pytest.approx(0.75, abs=1e-6)


def test_deduplication_across_clusters(
    tmp_path: Path, small_posts: list[Post], reporting_config: ReportingConfig
) -> None:
    campaigns = [
        _campaign("c1", ("p_1", "p_2", "p_3")),
        _campaign("c2", ("p_3", "p_4", "p_5")),
    ]
    scores = [
        _score("c1", 90.0, "HIGH_CONFIDENCE"),
        _score("c2", 80.0, "REVIEW"),
    ]
    path = tmp_path / "results.json"
    write_results_json(scores, campaigns, small_posts, reporting_config, path)

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    assert len(data["clusters"]) == 2
    all_post_ids = []
    for cluster in data["clusters"]:
        all_post_ids.extend(cluster["post_ids"])
    assert len(all_post_ids) == len(set(all_post_ids))
    assert "p_3" in data["clusters"][0]["post_ids"]
    assert "p_3" not in data["clusters"][1]["post_ids"]


def test_drop_cluster_below_two_accounts(
    tmp_path: Path, small_posts: list[Post], reporting_config: ReportingConfig
) -> None:
    # p_1 and p_4 map to the same account (acct_2), so this campaign has only
    # one distinct account and must be dropped.
    campaigns = [_campaign("c1", ("p_1", "p_4"))]
    scores = [_score("c1", 95.0, "HIGH_CONFIDENCE")]
    path = tmp_path / "results.json"
    write_results_json(scores, campaigns, small_posts, reporting_config, path)

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    assert data["clusters"] == []


def test_max_results_clusters(
    tmp_path: Path, small_posts: list[Post], reporting_config: ReportingConfig
) -> None:
    campaigns = [
        _campaign(f"c{i}", (f"p_{2*i-1}", f"p_{2*i}"))
        for i in range(1, 5)
    ]
    scores = [
        _score(f"c{i}", float(100 - i), "REVIEW")
        for i in range(1, 5)
    ]
    cfg = ReportingConfig(
        top_k_html=5,
        sample_posts_per_campaign=3,
        text_preview_chars=120,
        max_results_clusters=2,
    )
    path = tmp_path / "results.json"
    write_results_json(scores, campaigns, small_posts, cfg, path)

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    assert len(data["clusters"]) == 2


def test_validate_passes(
    tmp_path: Path, small_posts: list[Post], reporting_config: ReportingConfig
) -> None:
    campaigns = [
        _campaign("c1", ("p_1", "p_2")),
        _campaign("c2", ("p_3", "p_4")),
    ]
    scores = [
        _score("c1", 90.0, "HIGH_CONFIDENCE"),
        _score("c2", 80.0, "REVIEW"),
    ]
    path = tmp_path / "results.json"
    write_results_json(scores, campaigns, small_posts, reporting_config, path)

    valid, issues = validate_results_json(path, small_posts)
    assert valid is True
    assert all(i["severity"] != "error" for i in issues)


def test_validate_detects_unknown_post_id(
    tmp_path: Path, small_posts: list[Post]
) -> None:
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            {
                "clusters": [
                    {
                        "post_ids": ["unknown_post"],
                        "is_coordinated": True,
                        "coordination_score": 0.8,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    valid, issues = validate_results_json(path, small_posts)
    assert valid is False
    messages = " ".join(i["message"] for i in issues)
    assert "Unknown post_id" in messages
    assert "fewer than 2 distinct accounts" in messages


def test_validate_detects_duplicate_post_id(
    tmp_path: Path, small_posts: list[Post]
) -> None:
    path = tmp_path / "results.json"
    path.write_text(
        json.dumps(
            {
                "clusters": [
                    {
                        "post_ids": ["p_1", "p_2"],
                        "is_coordinated": True,
                        "coordination_score": 0.9,
                    },
                    {
                        "post_ids": ["p_1", "p_3"],
                        "is_coordinated": False,
                        "coordination_score": 0.7,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    valid, issues = validate_results_json(path, small_posts)
    assert valid is False
    assert any("Duplicate post_id" in i["message"] for i in issues)


def test_validate_detects_malformed_schema(
    tmp_path: Path, small_posts: list[Post]
) -> None:
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"clusters": [{}]}), encoding="utf-8")
    valid, issues = validate_results_json(path, small_posts)
    assert valid is False
    messages = " ".join(i["message"] for i in issues)
    assert "post_ids" in messages
    assert "is_coordinated" in messages
    assert "coordination_score" in messages


def test_manual_review_demotion_and_cap(
    tmp_path: Path, small_posts: list[Post], reporting_config: ReportingConfig
) -> None:
    """Demoted campaigns are forced false and capped, then re-sorted."""
    campaigns = [
        _campaign("c1", ("p_1", "p_2")),
        _campaign("c2", ("p_3", "p_4")),
    ]
    # c1 would otherwise be the top true cluster.
    scores = [
        _score("c1", 90.0, "HIGH_CONFIDENCE"),
        _score("c2", 70.0, "HIGH_CONFIDENCE"),
    ]
    manual_review = ManualReviewConfig(
        demoted_campaign_ids=("c1",),
        demoted_score_cap=0.49,
        note="test demotion",
    )
    path = tmp_path / "results.json"
    write_results_json(
        scores, campaigns, small_posts, reporting_config, path, manual_review
    )

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)

    assert len(data["clusters"]) == 2
    top, second = data["clusters"]
    # c2 should now outrank the demoted c1.
    assert top["coordination_score"] == pytest.approx(0.7, abs=1e-6)
    assert top["is_coordinated"] is True
    assert second["coordination_score"] == pytest.approx(0.49, abs=1e-6)
    assert second["is_coordinated"] is False
