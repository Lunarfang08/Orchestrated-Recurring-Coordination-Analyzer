"""Final results.json writer and validator for the eval tier."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .campaign_detection import Campaign
from .config import ManualReviewConfig, ReportingConfig
from .scoring import CampaignScore
from .types import Post

logger = logging.getLogger(__name__)


def write_results_json(
    scored_campaigns: list[CampaignScore],
    campaigns: list[Campaign],
    posts: list[Post],
    cfg: ReportingConfig,
    path: Path,
    manual_review: ManualReviewConfig | None = None,
) -> Path:
    """Write the final eval results.json file.

    The output schema is a JSON object with a single ``clusters`` key.  Each
    cluster contains ``post_ids``, ``is_coordinated``, and
    ``coordination_score`` (0-1).  Clusters are sorted by coordination score
    descending, post IDs are deduplicated across clusters, and any cluster
    falling below two distinct accounts after deduplication is dropped.

    If ``manual_review`` is provided, listed campaign IDs are demoted to
    ``is_coordinated=false`` and their coordination scores are capped, then the
    clusters are re-sorted so the final ordering matches the manual review.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    campaigns_by_id = {c.campaign_id: c for c in campaigns}
    post_account = {p.post_id: p.account_id for p in posts}

    demoted_ids = set()
    demoted_cap = 0.49
    if manual_review is not None:
        demoted_ids = set(manual_review.demoted_campaign_ids)
        demoted_cap = float(manual_review.demoted_score_cap)

    # Pre-compute effective (possibly capped) score so sorting is stable and
    # deterministic.
    scored_with_effective = []
    for score in scored_campaigns:
        raw_score = score.calibrated_score / 100.0
        is_demoted = score.campaign_id in demoted_ids
        effective_score = min(raw_score, demoted_cap) if is_demoted else raw_score
        scored_with_effective.append((effective_score, is_demoted, score))

    seen_post_ids: set[str] = set()
    clusters: list[dict[str, Any]] = []

    for effective_score, is_demoted, score in sorted(
        scored_with_effective, key=lambda x: x[0], reverse=True
    ):
        campaign = campaigns_by_id.get(score.campaign_id)
        if campaign is None:
            continue

        remaining = [pid for pid in campaign.post_ids if pid not in seen_post_ids]
        if not remaining:
            continue

        account_ids = {post_account.get(pid) for pid in remaining if pid in post_account}
        account_ids.discard(None)
        if len(account_ids) < 2:
            continue

        seen_post_ids.update(remaining)
        is_coordinated = (
            score.suggested_decision == "HIGH_CONFIDENCE" and not is_demoted
        )
        clusters.append(
            {
                "post_ids": remaining,
                "is_coordinated": is_coordinated,
                "coordination_score": round(effective_score, 6),
            }
        )

    clusters = clusters[: cfg.max_results_clusters]

    payload = {"clusters": clusters}
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    logger.info(
        "Wrote %d clusters (%d coordinated) to %s",
        len(clusters),
        sum(1 for c in clusters if c["is_coordinated"]),
        path,
    )
    return path


def _error(message: str) -> dict[str, Any]:
    return {"severity": "error", "message": message}


def _warning(message: str) -> dict[str, Any]:
    return {"severity": "warning", "message": message}


def validate_results_json(
    path: Path,
    posts: list[Post],
    accounts: list[Any] | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    """Validate a results.json file against the required schema and integrity rules.

    Returns ``(is_valid, issues)``.  Warnings do not make the result invalid.
    """
    issues: list[dict[str, Any]] = []
    post_account = {p.post_id: p.account_id for p in posts}

    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (json.JSONDecodeError, FileNotFoundError, OSError) as exc:
        return False, [_error(f"Cannot read or parse results.json: {exc}")]

    if not isinstance(data, dict):
        return False, [_error("Top-level value must be an object")]
    if "clusters" not in data:
        return False, [_error("Missing top-level 'clusters' key")]
    clusters = data["clusters"]
    if not isinstance(clusters, list):
        return False, [_error("'clusters' must be a list")]
    if not clusters:
        return False, [_error("At least one cluster is required")]

    required_keys = {"post_ids", "is_coordinated", "coordination_score"}
    seen_post_ids: set[str] = set()
    previous_score: float | None = None
    true_count = 0

    for idx, cluster in enumerate(clusters):
        if not isinstance(cluster, dict):
            issues.append(_error(f"Cluster {idx} is not an object"))
            continue
        extra = set(cluster.keys()) - required_keys
        if extra:
            issues.append(_error(f"Cluster {idx} has extra keys: {sorted(extra)}"))
        missing = required_keys - set(cluster.keys())
        if missing:
            issues.append(_error(f"Cluster {idx} missing keys: {sorted(missing)}"))
            continue

        post_ids = cluster["post_ids"]
        if not isinstance(post_ids, list) or not post_ids:
            issues.append(_error(f"Cluster {idx} post_ids must be a non-empty list"))
            continue
        if not all(isinstance(pid, str) for pid in post_ids):
            issues.append(_error(f"Cluster {idx} contains non-string post_id"))
            continue

        for pid in post_ids:
            if pid in seen_post_ids:
                issues.append(_error(f"Duplicate post_id across clusters: {pid}"))
            seen_post_ids.add(pid)
            if pid not in post_account:
                issues.append(_error(f"Unknown post_id in results: {pid}"))

        account_ids = {post_account.get(pid) for pid in post_ids if pid in post_account}
        account_ids.discard(None)
        if len(account_ids) < 2:
            issues.append(
                _error(f"Cluster {idx} has fewer than 2 distinct accounts")
            )

        if not isinstance(cluster["is_coordinated"], bool):
            issues.append(_error(f"Cluster {idx} is_coordinated must be boolean"))
        elif cluster["is_coordinated"]:
            true_count += 1

        score = cluster["coordination_score"]
        if not isinstance(score, (int, float)):
            issues.append(_error(f"Cluster {idx} coordination_score must be numeric"))
        elif not (0.0 <= score <= 1.0):
            issues.append(
                _error(f"Cluster {idx} coordination_score must be in [0,1]")
            )
        else:
            if previous_score is not None and score > previous_score + 1e-9:
                issues.append(_error(f"Cluster {idx} breaks descending score order"))
            previous_score = float(score)

    if true_count == 0:
        issues.append(_warning("Zero clusters flagged is_coordinated=true"))

    is_valid = all(issue["severity"] == "warning" for issue in issues)
    return is_valid, issues
