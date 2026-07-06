"""Campaign-level merging of atomic coordination events."""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from typing import Iterable

import numpy as np

from .config import CampaignDetectionConfig
from .event_detection import AtomicEvent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Campaign:
    """A set of atomic events that appear to belong to the same campaign.

    Attributes:
        campaign_id: Unique identifier.
        event_ids: Atomic events composing the campaign.
        post_ids: Deduplicated posts across all events.
        account_ids: Deduplicated accounts across all events.
        recurrent_account_pairs: Account pairs recurring across multiple events.
        event_count: Number of atomic events in the campaign.
        recurrent_account_pair_count: Number of recurrent account pairs.
        repeated_core_account_count: Accounts appearing in at least two events.
        core_account_overlap_score: Mean pairwise Jaccard overlap of event
            account sets (0.0 for single-event campaigns).
        evidence_types: Union of evidence types across events.
        shared_keys: Union of shared artifact keys across events.
        campaign_score_preliminary: Preliminary 0-100 coordination score.
    """

    campaign_id: str
    event_ids: tuple[str, ...]
    post_ids: tuple[str, ...]
    account_ids: tuple[str, ...]
    recurrent_account_pairs: tuple[tuple[str, str], ...]
    event_count: int
    recurrent_account_pair_count: int
    repeated_core_account_count: int
    core_account_overlap_score: float
    evidence_types: tuple[str, ...]
    shared_keys: tuple[str, ...]
    campaign_score_preliminary: float


@dataclass(frozen=True)
class CampaignDetectionSummary:
    """Summary statistics for campaign detection."""

    total_campaigns: int
    single_event_campaigns: int
    multi_event_campaigns: int
    mean_events_per_campaign: float
    mean_accounts_per_campaign: float


def _account_pairs(account_ids: Iterable[str]) -> set[tuple[str, str]]:
    """Return the set of unordered account pairs."""
    accounts = sorted(set(account_ids))
    return {tuple(sorted(pair)) for pair in combinations(accounts, 2)}


def _make_campaign_id(event_ids: Iterable[str]) -> str:
    """Create a deterministic campaign identifier from stable event IDs."""
    payload = "|".join(sorted(set(event_ids))).encode("utf-8")
    return "cmp_" + sha256(payload).hexdigest()[:12]


def _count_recurrent_pairs(events: list[AtomicEvent]) -> dict[tuple[str, str], int]:
    """Count how many distinct events each account pair appears in."""
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for event in events:
        for pair in _account_pairs(event.account_ids):
            counts[pair] += 1
    return counts


def _build_event_merge_graph(
    events: list[AtomicEvent],
    recurrent_pairs: set[tuple[str, str]],
    params: CampaignDetectionConfig,
) -> list[tuple[int, int]]:
    """Build edges between atomic events that should be merged into a campaign."""
    merge_edges: list[tuple[int, int]] = []
    n_events = len(events)
    event_pairs = _account_pairs

    for i in range(n_events):
        for j in range(i + 1, n_events):
            event_a, event_b = events[i], events[j]

            # Condition 1: shared recurring account pairs.
            shared_recurrent = [
                pair
                for pair in event_pairs(event_a.account_ids)
                & event_pairs(event_b.account_ids)
                if pair in recurrent_pairs
            ]
            if len(shared_recurrent) >= params.min_recurrent_pairs:
                merge_edges.append((i, j))
                continue

            # Condition 2: strong core account overlap.
            overlap = len(
                set(event_a.account_ids) & set(event_b.account_ids)
            )
            min_size = min(len(event_a.account_ids), len(event_b.account_ids))
            if (
                min_size > 0
                and overlap / min_size >= params.core_overlap_threshold
            ):
                merge_edges.append((i, j))
                continue

            # Condition 3: shared rare artifacts with semantic support.
            shared_keys = set(event_a.shared_keys) & set(event_b.shared_keys)
            if len(shared_keys) >= params.min_shared_rare_keys:
                mean_cosine = (
                    event_a.mean_cosine_similarity
                    + event_b.mean_cosine_similarity
                ) / 2.0
                if mean_cosine >= 0.5:
                    merge_edges.append((i, j))

    return merge_edges


def _connected_components(
    n_nodes: int, merge_edges: list[tuple[int, int]]
) -> list[list[int]]:
    """Return connected components of an undirected graph."""
    adjacency: dict[int, set[int]] = defaultdict(set)
    for a, b in merge_edges:
        adjacency[a].add(b)
        adjacency[b].add(a)

    visited: set[int] = set()
    components: list[list[int]] = []
    for node in range(n_nodes):
        if node in visited:
            continue
        component: list[int] = []
        stack = [node]
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component.append(current)
            for neighbor in adjacency[current]:
                if neighbor not in visited:
                    stack.append(neighbor)
        components.append(component)
    return components


def _repeated_core_account_count(events: list[AtomicEvent]) -> int:
    """Count accounts that appear in at least two events."""
    account_event_count: dict[str, int] = defaultdict(int)
    for event in events:
        for account in event.account_ids:
            account_event_count[account] += 1
    return sum(1 for count in account_event_count.values() if count >= 2)


def _core_account_overlap_score(events: list[AtomicEvent]) -> float:
    """Mean pairwise Jaccard overlap of event account sets."""
    if len(events) < 2:
        return 0.0
    overlaps: list[float] = []
    for i in range(len(events)):
        accounts_a = set(events[i].account_ids)
        for j in range(i + 1, len(events)):
            accounts_b = set(events[j].account_ids)
            union = accounts_a | accounts_b
            if not union:
                continue
            overlaps.append(len(accounts_a & accounts_b) / len(union))
    return float(np.mean(overlaps)) if overlaps else 0.0


def _score_campaign(
    component_events: list[AtomicEvent],
    campaign_recurrent_pairs: list[tuple[str, str]],
) -> float:
    """Compute a preliminary 0-100 campaign score."""
    n_events = len(component_events)
    account_set = {a for e in component_events for a in e.account_ids}
    post_set = {p for e in component_events for p in e.post_ids}
    evidence_types = {et for e in component_events for et in e.evidence_types}
    mean_event_score = float(
        np.mean([e.mean_edge_score for e in component_events])
    )

    score = (
        25.0 * min(n_events / 5.0, 1.0)
        + 20.0 * min(len(account_set) / 10.0, 1.0)
        + 20.0 * min(len(campaign_recurrent_pairs) / 5.0, 1.0)
        + 20.0 * (len(evidence_types) / 7.0)
        + 15.0 * mean_event_score
    )
    return max(0.0, min(score, 100.0))


def detect_campaigns(
    events: list[AtomicEvent], params: CampaignDetectionConfig
) -> tuple[list[Campaign], CampaignDetectionSummary]:
    """Merge atomic events into campaigns.

    Events are merged when they share recurring account pairs, have strong
    core participant overlap, or reuse rare artifacts with semantic support.
    Merges based solely on broad topic or hashtag are not performed.

    Args:
        events: Accepted atomic events.
        params: Campaign detection hyperparameters.

    Returns:
        Tuple of ``(campaigns, summary)``. Campaigns are sorted by
        ``campaign_score_preliminary`` descending.
    """
    if not events:
        logger.warning("No atomic events supplied; no campaigns detected")
        return [], CampaignDetectionSummary(0, 0, 0, 0.0, 0.0)

    pair_counts = _count_recurrent_pairs(events)
    recurrent_pairs = {pair for pair, count in pair_counts.items() if count >= 2}

    merge_edges = _build_event_merge_graph(events, recurrent_pairs, params)
    components = _connected_components(len(events), merge_edges)

    campaigns: list[Campaign] = []
    for component in components:
        component_events = [events[idx] for idx in component]
        event_ids = tuple(sorted(e.event_id for e in component_events))
        post_ids = tuple(sorted({p for e in component_events for p in e.post_ids}))
        account_ids = tuple(
            sorted({a for e in component_events for a in e.account_ids})
        )
        evidence_types = tuple(
            sorted({et for e in component_events for et in e.evidence_types})
        )
        shared_keys = tuple(
            sorted({k for e in component_events for k in e.shared_keys})
        )

        campaign_pairs = _account_pairs(account_ids) & recurrent_pairs
        campaign_recurrent = sorted(campaign_pairs)

        score = _score_campaign(component_events, campaign_recurrent)
        if score < params.min_campaign_score:
            continue

        repeated_core = _repeated_core_account_count(component_events)
        overlap_score = _core_account_overlap_score(component_events)

        campaigns.append(
            Campaign(
                campaign_id=_make_campaign_id(event_ids),
                event_ids=event_ids,
                post_ids=post_ids,
                account_ids=account_ids,
                recurrent_account_pairs=tuple(campaign_recurrent),
                event_count=len(component_events),
                recurrent_account_pair_count=len(campaign_recurrent),
                repeated_core_account_count=repeated_core,
                core_account_overlap_score=overlap_score,
                evidence_types=evidence_types,
                shared_keys=shared_keys,
                campaign_score_preliminary=score,
            )
        )

    campaigns.sort(key=lambda c: c.campaign_score_preliminary, reverse=True)

    multi_event = sum(1 for c in campaigns if c.event_count > 1)
    single_event = len(campaigns) - multi_event
    summary = CampaignDetectionSummary(
        total_campaigns=len(campaigns),
        single_event_campaigns=single_event,
        multi_event_campaigns=multi_event,
        mean_events_per_campaign=(
            float(np.mean([c.event_count for c in campaigns]))
            if campaigns
            else 0.0
        ),
        mean_accounts_per_campaign=(
            float(np.mean([len(c.account_ids) for c in campaigns]))
            if campaigns
            else 0.0
        ),
    )

    logger.info(
        "Campaigns: %d total (%d multi-event), mean events=%.1f, accounts=%.1f",
        summary.total_campaigns,
        summary.multi_event_campaigns,
        summary.mean_events_per_campaign,
        summary.mean_accounts_per_campaign,
    )
    return campaigns, summary


def write_campaigns_csv(campaigns: list[Campaign], path: Path) -> None:
    """Write campaigns to an audit CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "campaign_id",
        "event_ids",
        "post_ids",
        "account_ids",
        "recurrent_account_pairs",
        "event_count",
        "recurrent_account_pair_count",
        "repeated_core_account_count",
        "core_account_overlap_score",
        "evidence_types",
        "shared_keys",
        "campaign_score_preliminary",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for campaign in campaigns:
            writer.writerow(
                {
                    "campaign_id": campaign.campaign_id,
                    "event_ids": ";".join(campaign.event_ids),
                    "post_ids": ";".join(campaign.post_ids),
                    "account_ids": ";".join(campaign.account_ids),
                    "recurrent_account_pairs": ";".join(
                        f"{a}-{b}" for a, b in campaign.recurrent_account_pairs
                    ),
                    "event_count": campaign.event_count,
                    "recurrent_account_pair_count": campaign.recurrent_account_pair_count,
                    "repeated_core_account_count": campaign.repeated_core_account_count,
                    "core_account_overlap_score": f"{campaign.core_account_overlap_score:.4f}",
                    "evidence_types": ";".join(campaign.evidence_types),
                    "shared_keys": ";".join(campaign.shared_keys),
                    "campaign_score_preliminary": f"{campaign.campaign_score_preliminary:.4f}",
                }
            )
    logger.info("Wrote %d campaigns to %s", len(campaigns), path)
