"""Deterministic null-model calibration for campaign scores.

This module provides two efficient, approximate null models:

1. Timestamp-shift null model
   For every account, post timestamps are circularly shifted by a seeded random
   offset within the observation window.  Each account keeps its original
   posting volume, text, artifacts and embeddings, but cross-account timing
   synchrony is broken.  The temporal-burstiness component is recomputed for
   the observed campaign groupings under the shifted times.

2. Conditional account-permutation null model
   Account identifiers are shuffled only within strata (dominant language,
   coarse time bucket, and dominant artifact/evidence type).  This preserves
   local crowd conditions as much as possible while breaking recurrent team
   membership.  The repeated-co-membership component is recomputed for the
   observed campaign groupings under the permuted accounts.

Approximation note
------------------
The null models do **not** re-run the full candidate-generation,
atomic-event-detection and campaign-merging pipeline for every permutation.
They keep the detected campaign/event membership (post sets and event IDs)
fixed and only recompute the score components that are sensitive to the
perturbation.  This makes 20-permutation calibration feasible on dev-sized
data, but the resulting p-values and percentiles are approximate calibration
aids, not formal statistical tests.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from itertools import combinations
from typing import Any

import numpy as np

from .campaign_detection import Campaign
from .config import NullModelConfig, ScoringConfig
from .event_detection import AtomicEvent
from .preprocessing import PreprocessedPost, RarityTables
from .scoring import CampaignScore, score_campaign, score_campaigns


def _account_posts(
    preprocessed: list[PreprocessedPost],
) -> dict[str, list[PreprocessedPost]]:
    """Group preprocessed posts by account."""
    by_account: dict[str, list[PreprocessedPost]] = defaultdict(list)
    for pp in preprocessed:
        by_account[pp.account_id].append(pp)
    return by_account


def _dominant_language(posts: list[PreprocessedPost]) -> str:
    """Return the most common language among an account's posts."""
    if not posts:
        return "unknown"
    languages = [p.language for p in posts]
    return max(set(languages), key=languages.count)


def _time_bucket(
    posts: list[PreprocessedPost], global_min: datetime, bucket_seconds: float
) -> str:
    """Return a coarse time-bucket label for an account."""
    if not posts or bucket_seconds <= 0:
        return "0"
    first = min(p.created_at for p in posts)
    bucket = int((first - global_min).total_seconds() // bucket_seconds)
    return str(bucket)


def _artifact_type(key: str) -> str:
    """Map an artifact key to its broad evidence/artifact type."""
    if key.startswith("url_exact:"):
        return "url"
    if key.startswith("hashtag:"):
        return "hashtag"
    if key.startswith("mention:"):
        return "mention"
    if key.startswith("reply:"):
        return "reply"
    if key.startswith("thread:"):
        return "thread"
    if key.startswith("quote:"):
        return "quote"
    return "artifact"


def _dominant_artifact_type(posts: list[PreprocessedPost]) -> str:
    """Return the most frequent artifact type for an account's posts."""
    if not posts:
        return "none"
    counts: dict[str, int] = defaultdict(int)
    for pp in posts:
        seen: set[str] = set()
        for key in pp.artifacts.all_keys:
            t = _artifact_type(key)
            if t not in seen:
                counts[t] += 1
                seen.add(t)
    if not counts:
        return "none"
    return max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]


def _account_stratum(
    account_id: str,
    posts_by_account: dict[str, list[PreprocessedPost]],
    global_min: datetime,
    bucket_seconds: float,
) -> tuple[str, str, str]:
    """Return (language, time_bucket, dominant_artifact_type) for an account."""
    posts = posts_by_account.get(account_id, [])
    return (
        _dominant_language(posts),
        _time_bucket(posts, global_min, bucket_seconds),
        _dominant_artifact_type(posts),
    )


def shift_timestamps_by_account(
    preprocessed: list[PreprocessedPost], seed: int
) -> dict[str, PreprocessedPost]:
    """Return a post-id -> PreprocessedPost map with circularly shifted times.

    Each account's timestamps are shifted by a random offset within the
    account's own time span and wrapped around, preserving posting volume,
    intervals, and content.
    """
    rng = np.random.default_rng(seed)
    by_account = _account_posts(preprocessed)
    shifted: dict[str, PreprocessedPost] = {}

    for posts in by_account.values():
        if len(posts) < 2:
            for pp in posts:
                shifted[pp.post_id] = pp
            continue

        sorted_posts = sorted(posts, key=lambda p: p.created_at)
        times = [pp.created_at for pp in sorted_posts]
        min_ts = times[0]
        max_ts = times[-1]
        span = (max_ts - min_ts).total_seconds()
        if span <= 0:
            for pp in sorted_posts:
                shifted[pp.post_id] = pp
            continue

        offset = int(rng.integers(1, max(int(span) + 1, 2)))
        for pp in sorted_posts:
            seconds = (pp.created_at - min_ts).total_seconds() + offset
            if seconds > span:
                seconds -= span
            new_ts = min_ts + timedelta(seconds=seconds)
            shifted[pp.post_id] = PreprocessedPost(
                post_id=pp.post_id,
                account_id=pp.account_id,
                created_at=new_ts,
                language=pp.language,
                fingerprints=pp.fingerprints,
                artifacts=pp.artifacts,
            )

    return shifted


def permute_accounts_conditionally(
    preprocessed: list[PreprocessedPost],
    events: list[AtomicEvent],
    campaigns: list[Campaign],
    seed: int,
    time_bucket_hours: float,
) -> dict[str, dict[str, str]]:
    """Return an event-local, deterministic account-id permutation within strata.

    For every event, each participating account is mapped to a different
    account drawn from the same stratum (dominant language, coarse time bucket,
    and dominant artifact/evidence type).  Because the permutation is local to
    each event, recurrent co-membership across independent events is broken
    while the account count inside every event is preserved.

    The permutation is seeded so results are reproducible.
    """
    rng = np.random.default_rng(seed)
    by_account = _account_posts(preprocessed)

    if preprocessed:
        global_min = min(pp.created_at for pp in preprocessed)
    else:
        global_min = datetime(2026, 1, 1, tzinfo=timezone.utc)
    bucket_seconds = time_bucket_hours * 3600.0

    all_accounts = sorted(by_account)
    stratum_by_account: dict[str, tuple[str, str, str]] = {
        account_id: _account_stratum(account_id, by_account, global_min, bucket_seconds)
        for account_id in all_accounts
    }
    accounts_by_stratum: dict[tuple[str, str, str], list[str]] = defaultdict(list)
    for account_id in all_accounts:
        accounts_by_stratum[stratum_by_account[account_id]].append(account_id)

    event_maps: dict[str, dict[str, str]] = {}
    for event in events:
        mapping: dict[str, str] = {}
        event_by_stratum: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        for account_id in event.account_ids:
            event_by_stratum[stratum_by_account[account_id]].append(account_id)

        for stratum, source_accounts in event_by_stratum.items():
            pool = sorted(accounts_by_stratum[stratum])
            original = sorted(source_accounts)
            if len(pool) < 2:
                for acct in original:
                    mapping[acct] = acct
                continue

            # Prefer targets that are not already in this event, to actually
            # break co-membership.
            outside_pool = [a for a in pool if a not in set(original)]
            if len(outside_pool) >= len(original):
                targets = _derange(rng, original, outside_pool)
            else:
                # Fall back to the full stratum pool if too few outside accounts.
                targets = _derange(rng, original, pool)

            for old, new in zip(original, targets):
                mapping[old] = new

        event_maps[event.event_id] = mapping

    return event_maps


def _derange(
    rng: np.random.Generator,
    source: list[str],
    pool: list[str],
) -> list[str]:
    """Return an injection from source into pool with no fixed points.

    Falls back to a random injection if a fixed-point-free one cannot be found
    after a few attempts.
    """
    if len(pool) < len(source):
        raise ValueError("pool must be at least as large as source")

    for _ in range(20):
        targets = list(rng.choice(pool, size=len(source), replace=False))
        if not any(a == b for a, b in zip(source, targets)):
            return targets

    return list(rng.choice(pool, size=len(source), replace=False))


def _map_event_accounts(
    event: AtomicEvent, account_map: dict[str, str]
) -> AtomicEvent:
    """Return an event whose account IDs have been replaced by the map."""
    mapped = tuple(sorted({account_map.get(a, a) for a in event.account_ids}))
    return AtomicEvent(
        event_id=event.event_id,
        post_ids=event.post_ids,
        account_ids=mapped,
        start_time=event.start_time,
        end_time=event.end_time,
        duration_seconds=event.duration_seconds,
        shared_keys=event.shared_keys,
        evidence_types=event.evidence_types,
        mean_edge_score=event.mean_edge_score,
        mean_cosine_similarity=event.mean_cosine_similarity,
        artifact_rarity_score=event.artifact_rarity_score,
        is_crowd_like=event.is_crowd_like,
        rejection_reason=event.rejection_reason,
    )


def _recompute_event_timing(
    event: AtomicEvent,
    post_info: dict[str, PreprocessedPost],
) -> AtomicEvent:
    """Return an event whose timing fields are recomputed from post_info."""
    times = [
        post_info[pid].created_at
        for pid in event.post_ids
        if pid in post_info
    ]
    if not times:
        return event
    start_time = min(times)
    end_time = max(times)
    duration_seconds = int((end_time - start_time).total_seconds())
    return AtomicEvent(
        event_id=event.event_id,
        post_ids=event.post_ids,
        account_ids=event.account_ids,
        start_time=start_time,
        end_time=end_time,
        duration_seconds=duration_seconds,
        shared_keys=event.shared_keys,
        evidence_types=event.evidence_types,
        mean_edge_score=event.mean_edge_score,
        mean_cosine_similarity=event.mean_cosine_similarity,
        artifact_rarity_score=event.artifact_rarity_score,
        is_crowd_like=event.is_crowd_like,
        rejection_reason=event.rejection_reason,
    )


def _campaign_from_mapped_events(
    campaign: Campaign,
    mapped_events: list[AtomicEvent],
) -> Campaign:
    """Rebuild a campaign's account-derived fields from mapped events."""
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    account_event_count: dict[str, int] = defaultdict(int)
    for event in mapped_events:
        accounts = sorted(event.account_ids)
        for a, b in combinations(accounts, 2):
            pair_counts[(a, b)] += 1
        for a in accounts:
            account_event_count[a] += 1

    recurrent_pairs = tuple(
        sorted(pair for pair, count in pair_counts.items() if count >= 2)
    )
    repeated_core = sum(1 for count in account_event_count.values() if count >= 2)
    all_accounts = sorted({a for e in mapped_events for a in e.account_ids})

    return Campaign(
        campaign_id=campaign.campaign_id,
        event_ids=campaign.event_ids,
        post_ids=campaign.post_ids,
        account_ids=tuple(all_accounts),
        recurrent_account_pairs=recurrent_pairs,
        event_count=campaign.event_count,
        recurrent_account_pair_count=len(recurrent_pairs),
        repeated_core_account_count=repeated_core,
        core_account_overlap_score=campaign.core_account_overlap_score,
        evidence_types=campaign.evidence_types,
        shared_keys=campaign.shared_keys,
        campaign_score_preliminary=campaign.campaign_score_preliminary,
    )


def _campaign_with_mapped_accounts(
    campaign: Campaign,
    events: list[AtomicEvent],
    account_map: dict[str, str],
) -> Campaign:
    """Rebuild a campaign's account-derived fields under a shuffled mapping."""
    mapped_events = [_map_event_accounts(e, account_map) for e in events]
    return _campaign_from_mapped_events(campaign, mapped_events)


def compute_empirical_p_value(
    observed_score: float, null_scores: list[float]
) -> float:
    """Empirical p-value with a +1/+1 continuity correction."""
    n = len(null_scores)
    if n == 0:
        return 0.0
    above_or_equal = sum(1.0 for s in null_scores if s >= observed_score)
    return float((above_or_equal + 1.0) / (n + 1.0))


def compute_null_percentile(
    observed_score: float, null_scores: list[float]
) -> float:
    """Percentage of null scores at or below the observed score."""
    n = len(null_scores)
    if n == 0:
        return 100.0
    at_or_below = sum(1.0 for s in null_scores if s <= observed_score)
    return float(100.0 * at_or_below / n)


def _null_preliminary_score(
    campaign: Campaign,
    events: list[AtomicEvent],
    post_info: dict[str, PreprocessedPost],
    tables: RarityTables,
    cfg: ScoringConfig,
    account_maps: dict[str, dict[str, str]] | None,
) -> float:
    """Compute a preliminary score for a campaign under a null perturbation."""
    # Recompute timing from the (possibly shifted) post_info so the timestamp
    # null model actually affects temporal_burstiness.
    null_events = [_recompute_event_timing(e, post_info) for e in events]

    if account_maps is not None:
        # Event-local permutation breaks recurrent co-membership across events.
        null_events = [
            _map_event_accounts(e, account_maps.get(e.event_id, {}))
            for e in null_events
        ]

    null_campaign = _campaign_from_mapped_events(campaign, null_events)

    null_score = score_campaign(
        null_campaign, null_events, post_info, tables, cfg, calibrated=True
    )
    return null_score.preliminary_score


def _score_stats(scores: list[float]) -> dict[str, float]:
    """Return basic statistics for a list of scores."""
    if not scores:
        return {"min": 0.0, "median": 0.0, "mean": 0.0, "max": 0.0}
    arr = np.array(scores)
    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
    }


@dataclass(frozen=True)
class NullCalibrationSummary:
    """Summary of a null-model calibration run."""

    tier: str
    permutations: int
    random_seed: int
    runtime_seconds: float
    model_type: str
    approximation_note: str
    score_count: int
    degenerate_campaign_count: int
    global_null_score_summary: dict[str, float]
    decision_counts: dict[str, int]


def run_null_model_calibration(
    campaigns: list[Campaign],
    events: list[AtomicEvent],
    preprocessed: list[PreprocessedPost],
    tables: RarityTables,
    scoring_cfg: ScoringConfig,
    null_cfg: NullModelConfig,
    tier: str = "dev",
) -> tuple[list[CampaignScore], NullCalibrationSummary]:
    """Calibrate campaign scores against deterministic null models.

    Returns the calibrated ``CampaignScore`` records and a summary object.  The
    calibration is approximate; see the module docstring and
    ``approximation_note`` for details.
    """
    start_time = time.perf_counter()
    post_info = {pp.post_id: pp for pp in preprocessed}
    events_by_id = {e.event_id: e for e in events}

    observed_scores = score_campaigns(campaigns, events, post_info, tables, scoring_cfg)
    observed_by_id = {s.campaign_id: s for s in observed_scores}
    campaigns_by_id = {c.campaign_id: c for c in campaigns}

    null_scores_by_campaign: dict[str, list[float]] = {
        c.campaign_id: [] for c in campaigns
    }

    for perm in range(null_cfg.permutations):
        seed = null_cfg.random_seed + perm
        shifted_post_info = post_info
        account_maps = None

        if null_cfg.use_timestamp_shift:
            shifted_post_info = shift_timestamps_by_account(preprocessed, seed)

        if null_cfg.use_account_permutation:
            account_maps = permute_accounts_conditionally(
                preprocessed,
                events,
                campaigns,
                seed,
                null_cfg.time_bucket_hours,
            )

        for campaign in campaigns:
            campaign_events = [
                events_by_id[eid]
                for eid in campaign.event_ids
                if eid in events_by_id
            ]
            null_score = _null_preliminary_score(
                campaign,
                campaign_events,
                shifted_post_info,
                tables,
                scoring_cfg,
                account_maps,
            )
            null_scores_by_campaign[campaign.campaign_id].append(null_score)

    all_null_scores: list[float] = []
    calibrated: list[CampaignScore] = []
    degenerate_campaign_count = 0
    for score in observed_scores:
        null_scores = null_scores_by_campaign[score.campaign_id]
        all_null_scores.extend(null_scores)
        percentile = compute_null_percentile(score.preliminary_score, null_scores)
        p_value = compute_empirical_p_value(score.preliminary_score, null_scores)
        null_is_degenerate = bool(np.var(null_scores) <= 1e-9) if null_scores else True
        if null_is_degenerate:
            degenerate_campaign_count += 1

        if null_cfg.calibrated_score_formula == "preliminary_times_null_percentile":
            calibrated_score = score.preliminary_score * (percentile / 100.0)
        else:
            calibrated_score = score.preliminary_score * (percentile / 100.0)
        calibrated_score = float(np.clip(calibrated_score, 0.0, scoring_cfg.score_scale))

        from .scoring import assign_decision

        campaign = campaigns_by_id.get(score.campaign_id)
        event_count = campaign.event_count if campaign is not None else score.event_count
        recurrent_pair_count = (
            campaign.recurrent_account_pair_count if campaign is not None else 0
        )
        repeated_core_account_count = (
            campaign.repeated_core_account_count if campaign is not None else 0
        )

        decision = assign_decision(
            account_count=score.distinct_account_count,
            crowd_penalty=score.crowd_penalty,
            calibrated_score=calibrated_score,
            null_percentile=percentile,
            cfg=scoring_cfg,
            is_calibrated=True,
            percentile_threshold=null_cfg.percentile_threshold,
            event_count=event_count,
            recurrent_account_pair_count=recurrent_pair_count,
            repeated_core_account_count=repeated_core_account_count,
            null_is_degenerate=null_is_degenerate,
        )

        calibrated.append(
            CampaignScore(
                campaign_id=score.campaign_id,
                semantic_cohesion=score.semantic_cohesion,
                temporal_burstiness=score.temporal_burstiness,
                rare_artifact_score=score.rare_artifact_score,
                repeated_comembership_score=score.repeated_comembership_score,
                multi_signal_consistency=score.multi_signal_consistency,
                crowd_penalty=score.crowd_penalty,
                event_count=score.event_count,
                distinct_account_count=score.distinct_account_count,
                preliminary_score=score.preliminary_score,
                calibrated_score=calibrated_score,
                null_percentile=percentile,
                empirical_p_value=p_value,
                suggested_decision=decision,
                crowd_penalty_explanation=score.crowd_penalty_explanation,
            )
        )

    calibrated.sort(key=lambda s: s.calibrated_score, reverse=True)
    runtime = time.perf_counter() - start_time

    decision_counts: dict[str, int] = defaultdict(int)
    for s in calibrated:
        decision_counts[s.suggested_decision] += 1

    model_parts: list[str] = []
    if null_cfg.use_timestamp_shift:
        model_parts.append("timestamp_shift")
    if null_cfg.use_account_permutation:
        model_parts.append("account_permutation")
    model_type = "_and_".join(model_parts) if model_parts else "none"

    summary = NullCalibrationSummary(
        tier=tier,
        permutations=null_cfg.permutations,
        random_seed=null_cfg.random_seed,
        runtime_seconds=runtime,
        model_type=model_type,
        approximation_note=null_cfg.approximation_note,
        score_count=len(calibrated),
        degenerate_campaign_count=degenerate_campaign_count,
        global_null_score_summary=_score_stats(all_null_scores),
        decision_counts=dict(decision_counts),
    )
    return calibrated, summary


def write_null_calibration_summary(
    summary: NullCalibrationSummary, path: Path
) -> None:
    """Write the null-model calibration summary to JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(asdict(summary), handle, indent=2, ensure_ascii=False)
