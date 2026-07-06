"""Atomic event detection from candidate edges."""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from hashlib import sha256
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np

from .candidate_generation import CandidateEdge, _evidence_type_for_key
from .config import EventDetectionConfig
from .preprocessing import PreprocessedPost, RarityTables

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AtomicEvent:
    """A small, time-bounded group of posts exhibiting coordinated behaviour.

    Attributes:
        event_id: Unique identifier.
        post_ids: Posts belonging to the event.
        account_ids: Distinct accounts that authored those posts.
        start_time: Earliest post timestamp in the event.
        end_time: Latest post timestamp in the event.
        duration_seconds: Time span between first and last post.
        shared_keys: Artifact keys shared by at least two event posts.
        evidence_types: Evidence types present in the event.
        mean_edge_score: Mean score of internal candidate edges.
        mean_cosine_similarity: Mean cosine similarity of internal edges.
        artifact_rarity_score: Maximum rarity among shared artifact keys.
        is_crowd_like: ``True`` if the event looks like an organic crowd.
        rejection_reason: Short explanation when ``is_crowd_like`` is true.
    """

    event_id: str
    post_ids: tuple[str, ...]
    account_ids: tuple[str, ...]
    start_time: datetime
    end_time: datetime
    duration_seconds: int
    shared_keys: tuple[str, ...]
    evidence_types: tuple[str, ...]
    mean_edge_score: float
    mean_cosine_similarity: float
    artifact_rarity_score: float
    is_crowd_like: bool
    rejection_reason: str | None


@dataclass(frozen=True)
class EventDetectionSummary:
    """Summary statistics for atomic event detection."""

    total_events: int
    crowd_rejected_events: int
    accepted_events: int
    mean_posts_per_event: float
    mean_accounts_per_event: float


def _make_event_id(post_ids: Iterable[str]) -> str:
    """Create a deterministic, order-independent event identifier."""
    payload = "|".join(sorted(set(post_ids))).encode("utf-8")
    return "evt_" + sha256(payload).hexdigest()[:12]


def _post_id_to_preprocessed(
    preprocessed: Iterable[PreprocessedPost],
) -> dict[str, PreprocessedPost]:
    """Build a lookup from post identifier to preprocessed post."""
    return {pp.post_id: pp for pp in preprocessed}


def _duration_seconds(post_ids: set[str], post_info: dict[str, PreprocessedPost]) -> int:
    """Compute the time span in seconds covered by a set of posts."""
    times = [post_info[pid].created_at for pid in post_ids]
    return int((max(times) - min(times)).total_seconds())


def _fits_time_window(
    post_ids: set[str],
    post_info: dict[str, PreprocessedPost],
    max_duration_minutes: float,
) -> bool:
    """Return ``True`` if the post set fits inside the configured duration."""
    if not post_ids:
        return True
    max_duration_seconds = max_duration_minutes * 60.0
    return _duration_seconds(post_ids, post_info) <= max_duration_seconds


def _build_atomic_event(
    post_ids: set[str],
    edge_lookup: dict[tuple[str, str], CandidateEdge],
    post_info: dict[str, PreprocessedPost],
    tables: RarityTables,
    params: EventDetectionConfig,
) -> AtomicEvent:
    """Construct an ``AtomicEvent`` from a set of posts and internal edges."""
    post_list = sorted(post_ids)
    account_ids = sorted({post_info[pid].account_id for pid in post_ids})
    times = [post_info[pid].created_at for pid in post_list]
    start_time = min(times)
    end_time = max(times)
    duration = int((end_time - start_time).total_seconds())

    shared_keys: set[str] = set()
    evidence_types: set[str] = set()
    edge_scores: list[float] = []
    cosine_similarities: list[float] = []

    for i, pid_a in enumerate(post_list):
        for pid_b in post_list[i + 1 :]:
            key = (pid_a, pid_b)
            edge = edge_lookup.get(key)
            if edge is None:
                continue
            edge_scores.append(edge.edge_score)
            cosine_similarities.append(edge.cosine_similarity)
            shared_keys.update(edge.shared_keys)
            evidence_types.update(edge.evidence_types)

    mean_edge_score = float(np.mean(edge_scores)) if edge_scores else 0.0
    mean_cosine = float(np.mean(cosine_similarities)) if cosine_similarities else 0.0

    artifact_rarity_score = 0.0
    for key in shared_keys:
        artifact_rarity_score = max(artifact_rarity_score, tables.combined.get(key, 0.0))

    is_crowd, reason = _assess_crowd_like(
        post_ids, shared_keys, evidence_types, mean_cosine, params, post_info
    )

    return AtomicEvent(
        event_id=_make_event_id(post_list),
        post_ids=tuple(post_list),
        account_ids=tuple(account_ids),
        start_time=start_time,
        end_time=end_time,
        duration_seconds=duration,
        shared_keys=tuple(sorted(shared_keys)),
        evidence_types=tuple(sorted(evidence_types)),
        mean_edge_score=mean_edge_score,
        mean_cosine_similarity=mean_cosine,
        artifact_rarity_score=artifact_rarity_score,
        is_crowd_like=is_crowd,
        rejection_reason=reason,
    )


def _assess_crowd_like(
    post_ids: set[str],
    shared_keys: set[str],
    evidence_types: set[str],
    mean_cosine: float,
    params: EventDetectionConfig,
    post_info: dict[str, PreprocessedPost],
) -> tuple[bool, str | None]:
    """Decide whether an event is better explained by an organic crowd."""
    if evidence_types == {"hashtag"}:
        return True, "hashtag-only"

    interaction_types = {"reply", "thread", "quote", "mention"}
    for key in shared_keys:
        ev_type = _evidence_type_for_key(key)
        if ev_type not in interaction_types:
            continue
        count = sum(
            1 for pid in post_ids if key in post_info[pid].artifacts.all_keys
        )
        if count > params.crowd_thread_max_posts and mean_cosine < params.crowd_thread_semantic_min:
            return True, f"large-{ev_type}-hub"

    return False, None


def _validate_event(
    event: AtomicEvent, params: EventDetectionConfig
) -> bool:
    """Check whether an event satisfies the minimum atomic-event criteria."""
    if event.is_crowd_like:
        return False
    if len(event.account_ids) < params.min_accounts:
        return False
    if event.duration_seconds > params.max_duration_minutes * 60:
        return False
    if len(event.evidence_types) >= params.min_evidence_types:
        return True
    # Allow single-modality events only when artifact evidence is very strong.
    if event.artifact_rarity_score >= 4.0:
        return True
    return False


def detect_atomic_events(
    candidate_edges: list[CandidateEdge],
    preprocessed: list[PreprocessedPost],
    tables: RarityTables,
    params: EventDetectionConfig,
) -> tuple[list[AtomicEvent], EventDetectionSummary]:
    """Detect atomic coordination events from candidate edges.

    Uses a greedy seed-and-expand strategy: high-score candidate edges seed
    events, and additional posts are added only when they connect strongly to
    the existing event and keep the group inside the maximum duration window.

    Args:
        candidate_edges: Candidate edges from Phase 3.
        preprocessed: Preprocessed posts, aligned with the edge post IDs.
        tables: Rarity tables for shared artifact keys.
        params: Atomic-event hyperparameters.

    Returns:
        Tuple of ``(accepted_events, summary)``. Accepted events are sorted by
        mean edge score descending.
    """
    post_info = _post_id_to_preprocessed(preprocessed)

    strong_edges = [
        e for e in candidate_edges if e.edge_score >= params.min_edge_score
    ]
    if not strong_edges:
        logger.warning("No edges pass the minimum edge score threshold")
        return [], EventDetectionSummary(0, 0, 0, 0.0, 0.0)

    adjacency: dict[str, list[CandidateEdge]] = defaultdict(list)
    edge_lookup: dict[tuple[str, str], CandidateEdge] = {}
    for edge in strong_edges:
        adjacency[edge.post_id_a].append(edge)
        adjacency[edge.post_id_b].append(edge)
        key = tuple(sorted([edge.post_id_a, edge.post_id_b]))
        edge_lookup[key] = edge

    # Seed from posts involved in the strongest edges.
    post_max_score: dict[str, float] = defaultdict(float)
    for edge in strong_edges:
        post_max_score[edge.post_id_a] = max(
            post_max_score[edge.post_id_a], edge.edge_score
        )
        post_max_score[edge.post_id_b] = max(
            post_max_score[edge.post_id_b], edge.edge_score
        )
    seed_posts = sorted(
        post_max_score.keys(),
        key=lambda p: (-post_max_score[p], p),
    )

    used_posts: set[str] = set()
    accepted_events: list[AtomicEvent] = []
    rejected_crowd = 0

    for seed_post_id in seed_posts:
        if seed_post_id in used_posts:
            continue

        # Pick the strongest unused neighbour to form an initial pair.
        best_neighbor: str | None = None
        best_score = -1.0
        for edge in adjacency[seed_post_id]:
            other = (
                edge.post_id_b
                if edge.post_id_a == seed_post_id
                else edge.post_id_a
            )
            if other in used_posts:
                continue
            if edge.edge_score > best_score or (
                edge.edge_score == best_score
                and (best_neighbor is None or other < best_neighbor)
            ):
                best_score = edge.edge_score
                best_neighbor = other
        if best_neighbor is None:
            continue

        # Deterministic ordering of the initial pair.
        event_posts: set[str] = {seed_post_id, best_neighbor}

        # Greedy expansion with a complete-link constraint.
        while True:
            candidate_scores: dict[str, float] = defaultdict(float)
            for pid in sorted(event_posts):
                for edge in adjacency[pid]:
                    other = (
                        edge.post_id_b
                        if edge.post_id_a == pid
                        else edge.post_id_a
                    )
                    if other in used_posts or other in event_posts:
                        continue
                    candidate_scores[other] += edge.edge_score

            if not candidate_scores:
                break

            # Choose the best candidate with deterministic tie-breaking.
            best_candidate: str | None = None
            best_candidate_score = -1.0
            for candidate, score in sorted(
                candidate_scores.items(), key=lambda kv: (-kv[1], kv[0])
            ):
                proposed = event_posts | {candidate}
                if not _fits_time_window(
                    proposed, post_info, params.max_duration_minutes
                ):
                    continue
                links = sum(
                    1
                    for pid in event_posts
                    if tuple(sorted([candidate, pid])) in edge_lookup
                )
                if links / len(event_posts) < params.min_event_link_ratio:
                    continue
                if score > best_candidate_score or (
                    score == best_candidate_score
                    and (best_candidate is None or candidate < best_candidate)
                ):
                    best_candidate_score = score
                    best_candidate = candidate

            if best_candidate is None:
                break
            event_posts.add(best_candidate)

        event = _build_atomic_event(
            event_posts, edge_lookup, post_info, tables, params
        )

        if event.is_crowd_like:
            rejected_crowd += 1
            continue

        if _validate_event(event, params):
            accepted_events.append(event)
            used_posts.update(event_posts)

    accepted_events.sort(key=lambda e: e.mean_edge_score, reverse=True)

    total = len(accepted_events) + rejected_crowd
    summary = EventDetectionSummary(
        total_events=total,
        crowd_rejected_events=rejected_crowd,
        accepted_events=len(accepted_events),
        mean_posts_per_event=(
            float(np.mean([len(e.post_ids) for e in accepted_events]))
            if accepted_events
            else 0.0
        ),
        mean_accounts_per_event=(
            float(np.mean([len(e.account_ids) for e in accepted_events]))
            if accepted_events
            else 0.0
        ),
    )

    logger.info(
        "Atomic events: %d accepted, %d crowd-rejected (mean posts=%.1f, accounts=%.1f)",
        summary.accepted_events,
        summary.crowd_rejected_events,
        summary.mean_posts_per_event,
        summary.mean_accounts_per_event,
    )
    return accepted_events, summary


def write_atomic_events_csv(events: list[AtomicEvent], path: Path) -> None:
    """Write atomic events to an audit CSV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "event_id",
        "post_ids",
        "account_ids",
        "start_time",
        "end_time",
        "duration_seconds",
        "shared_keys",
        "evidence_types",
        "mean_edge_score",
        "mean_cosine_similarity",
        "artifact_rarity_score",
        "is_crowd_like",
        "rejection_reason",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for event in events:
            writer.writerow(
                {
                    "event_id": event.event_id,
                    "post_ids": ";".join(event.post_ids),
                    "account_ids": ";".join(event.account_ids),
                    "start_time": event.start_time.isoformat(),
                    "end_time": event.end_time.isoformat(),
                    "duration_seconds": event.duration_seconds,
                    "shared_keys": ";".join(event.shared_keys),
                    "evidence_types": ";".join(event.evidence_types),
                    "mean_edge_score": f"{event.mean_edge_score:.6f}",
                    "mean_cosine_similarity": f"{event.mean_cosine_similarity:.6f}",
                    "artifact_rarity_score": f"{event.artifact_rarity_score:.6f}",
                    "is_crowd_like": event.is_crowd_like,
                    "rejection_reason": event.rejection_reason or "",
                }
            )
    logger.info("Wrote %d atomic events to %s", len(events), path)
