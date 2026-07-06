"""Audit reporting for scored and calibrated campaigns.

Produces:

* ``campaign_audit.csv`` - all campaigns, human-readable audit with sample posts.
* ``campaign_audit.html`` - top-K HTML audit table.
* ``null_calibration_summary.json`` - written by ``src.null_models``.
"""

from __future__ import annotations

import csv
import html
import json
import logging
from pathlib import Path
from typing import Any

from .campaign_detection import Campaign
from .config import ReportingConfig
from .event_detection import AtomicEvent
from .preprocessing import RarityTables, rarity_for_key
from .scoring import CampaignScore
from .types import Post

logger = logging.getLogger(__name__)


def _format_shared_keys_with_rarity(
    campaign: Campaign, tables: RarityTables
) -> str:
    """Return ``key (rarity=X)`` entries joined by semicolons."""
    if not campaign.shared_keys:
        return ""
    items = []
    for key in sorted(campaign.shared_keys):
        items.append(f"{key} (rarity={rarity_for_key(tables, key):.2f})")
    return "; ".join(items)


def _format_component_breakdown(score: CampaignScore) -> str:
    """Return a human-readable breakdown of score components."""
    parts = [
        f"semantic={score.semantic_cohesion:.3f}",
        f"temporal={score.temporal_burstiness:.3f}",
        f"rarity={score.rare_artifact_score:.3f}",
        f"recurrence={score.repeated_comembership_score:.3f}",
        f"consistency={score.multi_signal_consistency:.3f}",
        f"crowd_penalty={score.crowd_penalty:.2f}",
    ]
    return "; ".join(parts)


def _format_sample_posts(
    post_ids: tuple[str, ...],
    posts_by_id: dict[str, Post],
    limit: int,
    preview_chars: int,
) -> list[dict[str, Any]]:
    """Return sample-post dictionaries for audit output."""
    samples: list[dict[str, Any]] = []
    for pid in post_ids:
        post = posts_by_id.get(pid)
        if post is None:
            continue
        text = post.text
        if len(text) > preview_chars:
            text = text[:preview_chars] + "..."
        samples.append(
            {
                "post_id": post.post_id,
                "timestamp": post.created_at.isoformat(),
                "account_id": post.account_id,
                "language": post.language,
                "text": text,
                "urls": list(post.urls),
                "hashtags": list(post.hashtags),
            }
        )
    samples.sort(key=lambda d: d["timestamp"])
    return samples[:limit]


def _campaign_time_bounds(
    campaign: Campaign, posts_by_id: dict[str, Post]
) -> tuple[str, str, float]:
    """Return (start_time, end_time, duration_minutes) for a campaign."""
    times = [
        posts_by_id[pid].created_at
        for pid in campaign.post_ids
        if pid in posts_by_id
    ]
    if not times:
        return "", "", 0.0
    start = min(times)
    end = max(times)
    duration = (end - start).total_seconds() / 60.0
    return start.isoformat(), end.isoformat(), duration


def write_campaign_audit_csv(
    scores: list[CampaignScore],
    campaigns: list[Campaign],
    events: list[AtomicEvent],
    posts: list[Post],
    tables: RarityTables,
    cfg: ReportingConfig,
    path: Path,
) -> None:
    """Write a detailed audit CSV for all campaigns sorted by calibrated score."""
    path.parent.mkdir(parents=True, exist_ok=True)
    campaigns_by_id = {c.campaign_id: c for c in campaigns}
    posts_by_id = {p.post_id: p for p in posts}

    fieldnames = [
        "rank",
        "campaign_id",
        "preliminary_score",
        "calibrated_score",
        "null_percentile",
        "empirical_p_value",
        "suggested_decision",
        "number_of_posts",
        "number_of_distinct_accounts",
        "event_count",
        "recurrent_account_pair_count",
        "evidence_types",
        "shared_keys_with_rarity_values",
        "crowd_penalty_explanation",
        "score_component_breakdown",
        "campaign_start_time",
        "campaign_end_time",
        "campaign_duration_minutes",
        "sample_posts",
        "post_ids",
        "account_ids",
    ]

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, score in enumerate(scores, start=1):
            campaign = campaigns_by_id.get(score.campaign_id)
            if campaign is None:
                continue
            start, end, duration = _campaign_time_bounds(campaign, posts_by_id)
            samples = _format_sample_posts(
                campaign.post_ids,
                posts_by_id,
                cfg.sample_posts_per_campaign,
                cfg.text_preview_chars,
            )
            writer.writerow(
                {
                    "rank": rank,
                    "campaign_id": score.campaign_id,
                    "preliminary_score": f"{score.preliminary_score:.4f}",
                    "calibrated_score": f"{score.calibrated_score:.4f}",
                    "null_percentile": f"{score.null_percentile:.2f}",
                    "empirical_p_value": f"{score.empirical_p_value:.4f}",
                    "suggested_decision": score.suggested_decision,
                    "number_of_posts": len(campaign.post_ids),
                    "number_of_distinct_accounts": score.distinct_account_count,
                    "event_count": score.event_count,
                    "recurrent_account_pair_count": campaign.recurrent_account_pair_count,
                    "evidence_types": ";".join(campaign.evidence_types),
                    "shared_keys_with_rarity_values": _format_shared_keys_with_rarity(
                        campaign, tables
                    ),
                    "crowd_penalty_explanation": " | ".join(
                        score.crowd_penalty_explanation
                    ),
                    "score_component_breakdown": _format_component_breakdown(score),
                    "campaign_start_time": start,
                    "campaign_end_time": end,
                    "campaign_duration_minutes": f"{duration:.2f}",
                    "sample_posts": json.dumps(samples, ensure_ascii=False),
                    "post_ids": ";".join(campaign.post_ids),
                    "account_ids": ";".join(campaign.account_ids),
                }
            )
    logger.info("Wrote audit CSV (%d rows) to %s", len(scores), path)


def _html_table_row(
    rank: int,
    score: CampaignScore,
    campaign: Campaign,
    samples: list[dict[str, Any]],
    tables: RarityTables,
    start: str,
    end: str,
    duration: float,
) -> str:
    """Render one audit row with an expandable sample-post panel."""
    decision_class = {
        "HIGH_CONFIDENCE": "high",
        "REVIEW": "review",
        "REJECT": "reject",
    }.get(score.suggested_decision, "review")

    sample_rows = []
    for sample in samples:
        sample_rows.append(
            "<li><b>{ts}</b> | {acct} | {lang}<br/>{text}<br/>urls={urls}, hashtags={tags}</li>".format(
                ts=html.escape(sample["timestamp"]),
                acct=html.escape(sample["account_id"]),
                lang=html.escape(sample["language"]),
                text=html.escape(sample["text"]),
                urls=html.escape(str(sample["urls"])),
                tags=html.escape(str(sample["hashtags"])),
            )
        )
    samples_html = "<ul>" + "".join(sample_rows) + "</ul>"

    return """
    <tr class="{decision_class}">
      <td>{rank}</td>
      <td>{campaign_id}</td>
      <td>{preliminary:.2f}</td>
      <td>{calibrated:.2f}</td>
      <td>{percentile:.2f}</td>
      <td>{pvalue:.4f}</td>
      <td class="decision">{decision}</td>
      <td>{post_count}</td>
      <td>{account_count}</td>
      <td>{event_count}</td>
      <td>{recurrent_pairs}</td>
      <td>{evidence}</td>
      <td>{keys}</td>
      <td>{penalty}</td>
      <td>{breakdown}</td>
      <td>{start}<br/>{end}<br/>{duration:.1f} min</td>
      <td>
        <details>
          <summary>Sample posts ({n_samples})</summary>
          {samples}
        </details>
      </td>
    </tr>
    """.format(
        decision_class=decision_class,
        rank=rank,
        campaign_id=html.escape(score.campaign_id),
        preliminary=score.preliminary_score,
        calibrated=score.calibrated_score,
        percentile=score.null_percentile,
        pvalue=score.empirical_p_value,
        decision=html.escape(score.suggested_decision),
        post_count=len(campaign.post_ids),
        account_count=score.distinct_account_count,
        event_count=score.event_count,
        recurrent_pairs=campaign.recurrent_account_pair_count,
        evidence=html.escape(";".join(campaign.evidence_types)),
        keys=html.escape(_format_shared_keys_with_rarity(campaign, tables)),
        penalty=html.escape(" | ".join(score.crowd_penalty_explanation) or "none"),
        breakdown=html.escape(_format_component_breakdown(score)),
        start=html.escape(start),
        end=html.escape(end),
        duration=duration,
        n_samples=len(samples),
        samples=samples_html,
    )


def write_campaign_audit_html(
    scores: list[CampaignScore],
    campaigns: list[Campaign],
    events: list[AtomicEvent],
    posts: list[Post],
    tables: RarityTables,
    cfg: ReportingConfig,
    path: Path,
) -> None:
    """Write a top-K HTML audit report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    campaigns_by_id = {c.campaign_id: c for c in campaigns}
    posts_by_id = {p.post_id: p for p in posts}

    rows: list[str] = []
    for rank, score in enumerate(scores[: cfg.top_k_html], start=1):
        campaign = campaigns_by_id.get(score.campaign_id)
        if campaign is None:
            continue
        start, end, duration = _campaign_time_bounds(campaign, posts_by_id)
        samples = _format_sample_posts(
            campaign.post_ids,
            posts_by_id,
            cfg.sample_posts_per_campaign,
            cfg.text_preview_chars,
        )
        rows.append(
            _html_table_row(
                rank, score, campaign, samples, tables, start, end, duration
            )
        )

    html_doc = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8"/>
<title>Campaign Audit Report</title>
<style>
  body {{ font-family: sans-serif; margin: 20px; }}
  table {{ border-collapse: collapse; font-size: 0.85em; }}
  th, td {{ border: 1px solid #ccc; padding: 6px; text-align: left; vertical-align: top; }}
  th {{ background: #f4f4f4; }}
  tr.high {{ background: #d4edda; }}
  tr.review {{ background: #fff3cd; }}
  tr.reject {{ background: #f8d7da; }}
  td.decision {{ font-weight: bold; }}
  details {{ max-width: 500px; }}
  ul {{ margin: 4px 0; padding-left: 18px; }}
</style>
</head>
<body>
<h1>Campaign Audit Report (top {top_k})</h1>
<table>
<thead>
<tr>
  <th>Rank</th>
  <th>Campaign ID</th>
  <th>Preliminary</th>
  <th>Calibrated</th>
  <th>Null %ile</th>
  <th>p-value</th>
  <th>Decision</th>
  <th>Posts</th>
  <th>Accounts</th>
  <th>Events</th>
  <th>Recurrent pairs</th>
  <th>Evidence</th>
  <th>Shared keys (rarity)</th>
  <th>Crowd penalty</th>
  <th>Component breakdown</th>
  <th>Time window</th>
  <th>Sample posts</th>
</tr>
</thead>
<tbody>
{rows}
</tbody>
</table>
<p><b>Approximation note:</b> {approx}</p>
</body>
</html>
""".format(
        top_k=min(cfg.top_k_html, len(scores)),
        rows="\n".join(rows),
        approx=html.escape(
            "Null percentiles and p-values are approximate calibration aids, not formal "
            "hypothesis-test p-values. See null_calibration_summary.json for details."
        ),
    )

    path.write_text(html_doc, encoding="utf-8")
    logger.info("Wrote audit HTML (top %d) to %s", min(cfg.top_k_html, len(scores)), path)
