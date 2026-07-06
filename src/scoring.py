"""Final coordination scoring for detected campaigns.

This module turns the structural output of campaign detection into a calibrated
0-100 score that reflects how strongly a group of posts/account co-activity
deviates from ordinary crowd behaviour.

Design principles:

* Reward recurring account co-membership across independent atomic events.
* Reward campaigns supported by multiple evidence types.
* Reward tight time bursts and high semantic cohesion.
* Reward rare shared URLs, reply targets, quote targets and mentions.
* Penalize single-event campaigns with no recurrent membership.
* Penalize hashtag-only groups.
* Penalize large shared thread/reply/mention hubs.
* Penalize artifact-only groups with weak semantic similarity.
* Penalize campaigns with no recurring account membership.
* Do not treat broad topic similarity as coordination.

All weights and thresholds are configurable via ``ScoringConfig``.
"""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from .campaign_detection import Campaign
from .config import ScoringConfig
from .event_detection import AtomicEvent
from .preprocessing import PreprocessedPost, RarityTables, rarity_for_key

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CampaignScore:
    """Scored and calibrated campaign record.

    Attributes:
        campaign_id: Identifier of the campaign being scored.
        semantic_cohesion: 0-1 normalized semantic similarity.
        temporal_burstiness: 0-1 event-level time tightness.
        rare_artifact_score: 0-1 rarity of shared artifact keys.
        repeated_comembership_score: 0-1 recurrence of account pairs/core.
        multi_signal_consistency: 0-1 diversity of evidence types.
        crowd_penalty: Aggregate crowd-penalty points (0-100 scale).
        event_count: Number of atomic events in the campaign.
        distinct_account_count: Number of distinct accounts in the campaign.
        preliminary_score: 0-100 score before null-model calibration.
        calibrated_score: 0-100 score after null-model calibration.
        null_percentile: Percentile of the observed score vs. null scores.
        empirical_p_value: Approximate empirical p-value from the null.
        suggested_decision: HIGH_CONFIDENCE, REVIEW, or REJECT.
        crowd_penalty_explanation: Human-readable penalty reasons.
    """

    campaign_id: str
    semantic_cohesion: float
    temporal_burstiness: float
    rare_artifact_score: float
    repeated_comembership_score: float
    multi_signal_consistency: float
    crowd_penalty: float
    event_count: int
    distinct_account_count: int
    preliminary_score: float
    calibrated_score: float
    null_percentile: float
    empirical_p_value: float
    suggested_decision: str
    crowd_penalty_explanation: tuple[str, ...] = ()


_INTERACTION_EVIDENCE = {"reply", "thread", "mention", "quote"}


def _normalize_semantic(raw: float, cfg: ScoringConfig) -> float:
    """Normalize cosine similarity so broad-topic similarity is low."""
    span = cfg.semantic_high_reference - cfg.semantic_min_reference
    if span <= 0:
        return float(np.clip(raw, 0.0, 1.0))
    normalized = (raw - cfg.semantic_min_reference) / span
    return float(np.clip(normalized, 0.0, 1.0))


def _semantic_cohesion(events: list[AtomicEvent], cfg: ScoringConfig) -> float:
    """Posts-weighted mean cosine similarity, normalized."""
    total_posts = sum(len(e.post_ids) for e in events)
    if total_posts == 0:
        return 0.0
    raw = sum(e.mean_cosine_similarity * len(e.post_ids) for e in events) / total_posts
    return _normalize_semantic(raw, cfg)


def _temporal_burstiness(events: list[AtomicEvent], cfg: ScoringConfig) -> float:
    """Event-level temporal burstiness (1 = very tight, 0 = spread out)."""
    if not events:
        return 0.0

    tight = cfg.tight_burst_minutes
    spread = cfg.max_burst_minutes
    span = spread - tight

    bursts: list[float] = []
    weights: list[float] = []
    for event in events:
        minutes = event.duration_seconds / 60.0
        if minutes <= tight:
            bursts.append(1.0)
        elif minutes >= spread or span <= 0:
            bursts.append(0.0)
        else:
            bursts.append(max(0.0, 1.0 - (minutes - tight) / span))
        weights.append(float(len(event.post_ids)))

    return float(np.average(bursts, weights=weights))


def _key_type_weight(key: str) -> float:
    """Weight artifact types so URLs/reply/quote/mention matter more than hashtags."""
    if key.startswith("hashtag:"):
        return 0.5
    if key.startswith(("reply:", "thread:", "mention:", "quote:")):
        return 1.2
    return 1.0


def _rare_artifact_score(
    campaign: Campaign, tables: RarityTables, cfg: ScoringConfig
) -> float:
    """Weighted mean rarity of shared artifact keys."""
    if not campaign.shared_keys:
        return 0.0
    rarities = [rarity_for_key(tables, key) for key in campaign.shared_keys]
    weights = [_key_type_weight(key) for key in campaign.shared_keys]
    weighted_rarity = float(np.average(rarities, weights=weights))
    return float(np.clip(weighted_rarity / max(cfg.rarity_reference, 1e-9), 0.0, 1.0))


def _repeated_comembership_score(campaign: Campaign, cfg: ScoringConfig) -> float:
    """Score based on recurrent pairs, repeated core accounts, and event count."""
    pair_score = min(campaign.recurrent_account_pair_count / 5.0, 1.0)
    core_score = min(campaign.repeated_core_account_count / 5.0, 1.0)
    overlap_score = float(np.clip(campaign.core_account_overlap_score, 0.0, 1.0))
    event_bonus = min(max(campaign.event_count - 1, 0) / 4.0, 1.0)
    return float(np.clip(
        0.40 * pair_score + 0.30 * core_score + 0.15 * overlap_score + 0.15 * event_bonus,
        0.0,
        1.0,
    ))


def _multi_signal_consistency(campaign: Campaign, cfg: ScoringConfig) -> float:
    """Reward multiple evidence types, but let crowd penalties police weak combos."""
    return min(len(campaign.evidence_types) / max(cfg.max_signal_types, 1), 1.0)


def _crowd_penalty_and_explanations(
    campaign: Campaign,
    semantic: float,
    rare_artifact_score: float,
    cfg: ScoringConfig,
) -> tuple[float, tuple[str, ...]]:
    """Compute crowd-penalty points and human-readable explanations."""
    penalties: list[tuple[str, float]] = []
    evidence_set = set(campaign.evidence_types)

    if evidence_set == {"hashtag"}:
        penalties.append(("hashtag-only evidence", cfg.hashtag_only_penalty))

    if campaign.event_count == 1 and campaign.recurrent_account_pair_count == 0:
        penalties.append(
            ("single-event campaign with no recurrent membership",
             cfg.single_event_no_recurrence_penalty)
        )

    if campaign.recurrent_account_pair_count == 0:
        penalties.append(
            ("no recurring account membership", cfg.no_recurring_membership_penalty)
        )

    interaction_only = bool(evidence_set) and evidence_set <= _INTERACTION_EVIDENCE
    if (
        interaction_only
        and len(campaign.post_ids) > cfg.large_hub_key_count_threshold
        and semantic < cfg.weak_semantic_threshold
    ):
        penalties.append(
            ("large shared thread/reply/mention hub with weak semantics",
             cfg.thread_or_reply_hub_penalty)
        )

    artifact_only = "semantic" not in evidence_set
    if artifact_only and semantic < cfg.weak_semantic_threshold:
        penalties.append(
            ("artifact-only group with weak semantic cohesion",
             cfg.artifact_only_weak_semantic_penalty)
        )

    # Broad topic similarity without supporting evidence is not coordination.
    if (
        evidence_set == {"semantic"}
        and campaign.recurrent_account_pair_count == 0
        and rare_artifact_score < 0.3
    ):
        penalties.append(
            ("broad topic similarity without rare or recurrent support",
             cfg.no_recurring_membership_penalty)
        )

    total = sum(penalty for _, penalty in penalties)
    explanations = tuple(reason for reason, _ in penalties)
    return float(np.clip(total, 0.0, cfg.score_scale)), explanations


def _apply_score_caps(
    preliminary: float,
    campaign: Campaign,
    semantic: float,
    rare_artifact_score: float,
    evidence_set: set[str],
    cfg: ScoringConfig,
) -> float:
    """Cap scores for inherently weak campaign structures."""
    strong_multi_signal = (
        len(evidence_set) >= 3
        and semantic >= cfg.weak_semantic_threshold
        and rare_artifact_score >= 0.5
    )

    if (
        campaign.event_count == 1
        and campaign.recurrent_account_pair_count == 0
        and not strong_multi_signal
    ):
        preliminary = min(preliminary, cfg.single_event_score_cap)

    if evidence_set == {"hashtag"}:
        preliminary = min(preliminary, cfg.hashtag_only_score_cap)

    artifact_only = "semantic" not in evidence_set
    if artifact_only and semantic < cfg.weak_semantic_threshold:
        preliminary = min(preliminary, cfg.artifact_only_weak_semantic_cap)

    return float(np.clip(preliminary, 0.0, cfg.score_scale))


def score_campaign(
    campaign: Campaign,
    events: list[AtomicEvent],
    post_info: dict[str, PreprocessedPost],
    tables: RarityTables,
    cfg: ScoringConfig,
    *,
    calibrated: bool = False,
) -> CampaignScore:
    """Compute the score for a single campaign.

    Args:
        campaign: Campaign to score.
        events: Atomic events belonging to the campaign (in any order).
        post_info: Mapping from post_id to PreprocessedPost.
        tables: Rarity tables for artifact keys.
        cfg: Scoring configuration.
        calibrated: If True, treat the campaign as already calibrated (used only
            when the calling code supplies null values).

    Returns:
        A ``CampaignScore`` record.
    """
    semantic = _semantic_cohesion(events, cfg)
    temporal = _temporal_burstiness(events, cfg)
    rare = _rare_artifact_score(campaign, tables, cfg)
    recurrence = _repeated_comembership_score(campaign, cfg)
    consistency = _multi_signal_consistency(campaign, cfg)

    weights = cfg.weights
    base_score = cfg.score_scale * (
        weights.get("semantic", 0.0) * semantic
        + weights.get("temporal", 0.0) * temporal
        + weights.get("rarity", 0.0) * rare
        + weights.get("recurrence", 0.0) * recurrence
        + weights.get("consistency", 0.0) * consistency
    )

    crowd_penalty, explanations = _crowd_penalty_and_explanations(
        campaign, semantic, rare, cfg
    )

    preliminary = float(np.clip(base_score - crowd_penalty, 0.0, cfg.score_scale))
    preliminary = _apply_score_caps(
        preliminary, campaign, semantic, rare, set(campaign.evidence_types), cfg
    )

    if calibrated:
        calibrated_score = preliminary
        null_percentile = 100.0
        empirical_p_value = 0.0
    else:
        calibrated_score = preliminary
        null_percentile = 0.0
        empirical_p_value = 1.0

    decision = assign_decision(
        account_count=len(campaign.account_ids),
        crowd_penalty=crowd_penalty,
        calibrated_score=calibrated_score,
        null_percentile=null_percentile,
        cfg=cfg,
        is_calibrated=calibrated,
        percentile_threshold=99.0,
        event_count=campaign.event_count,
        recurrent_account_pair_count=campaign.recurrent_account_pair_count,
        repeated_core_account_count=campaign.repeated_core_account_count,
    )

    return CampaignScore(
        campaign_id=campaign.campaign_id,
        semantic_cohesion=semantic,
        temporal_burstiness=temporal,
        rare_artifact_score=rare,
        repeated_comembership_score=recurrence,
        multi_signal_consistency=consistency,
        crowd_penalty=crowd_penalty,
        event_count=campaign.event_count,
        distinct_account_count=len(campaign.account_ids),
        preliminary_score=preliminary,
        calibrated_score=calibrated_score,
        null_percentile=null_percentile,
        empirical_p_value=empirical_p_value,
        suggested_decision=decision,
        crowd_penalty_explanation=explanations,
    )


def score_campaigns(
    campaigns: Iterable[Campaign],
    events: Iterable[AtomicEvent],
    post_info: dict[str, PreprocessedPost],
    tables: RarityTables,
    cfg: ScoringConfig,
    *,
    calibrated: bool = False,
) -> list[CampaignScore]:
    """Compute preliminary scores for all campaigns.

    When ``calibrated`` is False, the returned records have placeholder null
    values (percentile 0, p-value 1.0) and no campaign is marked
    HIGH_CONFIDENCE.  The null-model calibration step fills in the calibrated
    fields and decision.
    """
    events_by_id = {e.event_id: e for e in events}
    scored: list[CampaignScore] = []

    for campaign in campaigns:
        campaign_events = [
            events_by_id[eid] for eid in campaign.event_ids if eid in events_by_id
        ]
        scored.append(
            score_campaign(
                campaign,
                campaign_events,
                post_info,
                tables,
                cfg,
                calibrated=calibrated,
            )
        )

    scored.sort(key=lambda s: s.preliminary_score, reverse=True)
    return scored


def assign_decision(
    account_count: int,
    crowd_penalty: float,
    calibrated_score: float,
    null_percentile: float,
    cfg: ScoringConfig,
    *,
    is_calibrated: bool,
    percentile_threshold: float = 99.0,
    event_count: int = 1,
    recurrent_account_pair_count: int = 0,
    repeated_core_account_count: int = 0,
    null_is_degenerate: bool = False,
) -> str:
    """Return the suggested review decision.

    HIGH_CONFIDENCE is only possible after calibration and still requires a
    human reviewer before any final ``is_coordinated=true`` label.
    """
    if account_count < cfg.high_confidence_min_accounts:
        return "REJECT"
    if crowd_penalty > cfg.high_confidence_max_crowd_penalty:
        return "REJECT"

    if is_calibrated:
        has_recurrence_evidence = (
            recurrent_account_pair_count >= 1
            or repeated_core_account_count >= 2
            or event_count >= 2
        )

        if null_is_degenerate:
            # Degenerate nulls cannot provide useful percentile separation.
            # In that case, allow HIGH_CONFIDENCE only with stronger
            # structural recurrence evidence.
            if (
                has_recurrence_evidence
                and event_count >= 2
                and recurrent_account_pair_count >= 1
                and calibrated_score >= (cfg.calibrated_score_threshold + 5.0)
            ):
                return "HIGH_CONFIDENCE"
            if calibrated_score < cfg.review_score_threshold:
                return "REJECT"
            return "REVIEW"

        if (
            has_recurrence_evidence
            and
            null_percentile >= percentile_threshold
            and calibrated_score >= cfg.calibrated_score_threshold
        ):
            return "HIGH_CONFIDENCE"
        if calibrated_score < cfg.review_score_threshold:
            return "REJECT"
        return "REVIEW"

    # Before calibration: never HIGH_CONFIDENCE.
    if calibrated_score < cfg.review_score_threshold:
        return "REJECT"
    return "REVIEW"


def write_campaign_scores_csv(scores: list[CampaignScore], path: Path) -> None:
    """Write campaign scores to a CSV with the required core fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "campaign_id",
        "semantic_cohesion",
        "temporal_burstiness",
        "rare_artifact_score",
        "repeated_comembership_score",
        "multi_signal_consistency",
        "crowd_penalty",
        "event_count",
        "distinct_account_count",
        "preliminary_score",
        "calibrated_score",
        "null_percentile",
        "empirical_p_value",
        "suggested_decision",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for score in scores:
            writer.writerow({k: getattr(score, k) for k in fieldnames})
    logger.info("Wrote %d campaign scores to %s", len(scores), path)


def read_campaign_scores_csv(path: Path) -> list[CampaignScore]:
    """Read campaign scores from a CSV written by ``write_campaign_scores_csv``."""
    scores: list[CampaignScore] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            scores.append(
                CampaignScore(
                    campaign_id=row["campaign_id"],
                    semantic_cohesion=float(row["semantic_cohesion"]),
                    temporal_burstiness=float(row["temporal_burstiness"]),
                    rare_artifact_score=float(row["rare_artifact_score"]),
                    repeated_comembership_score=float(row["repeated_comembership_score"]),
                    multi_signal_consistency=float(row["multi_signal_consistency"]),
                    crowd_penalty=float(row["crowd_penalty"]),
                    event_count=int(row["event_count"]),
                    distinct_account_count=int(row["distinct_account_count"]),
                    preliminary_score=float(row["preliminary_score"]),
                    calibrated_score=float(row["calibrated_score"]),
                    null_percentile=float(row["null_percentile"]),
                    empirical_p_value=float(row["empirical_p_value"]),
                    suggested_decision=row["suggested_decision"],
                    crowd_penalty_explanation=(),
                )
            )
    return scores
