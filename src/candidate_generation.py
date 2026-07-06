"""Candidate edge generation for coordination detection.

Candidate edges connect pairs of posts that may be part of the same
coordinated action. Two sources produce edges:

1. Semantic similarity: nearest-neighbour search on cosine-normalised
   embeddings restricted to a time window and excluding same-account pairs.
2. Shared rare artifacts: pairs of posts sharing the same high-rarity key
   (URL, hashtag, mention, reply/thread/quote target) within the time window.

Edges are merged when both signals connect the same post pair, and a
continuous edge score is computed from similarity, rarity, temporal closeness,
and evidence diversity.
"""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .config import CandidateGenerationConfig
from .preprocessing import PreprocessedPost, RarityTables
from .types import EmbeddingMatrix

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CandidateEdge:
    """A potential coordination link between two posts.

    Attributes:
        post_id_a: Identifier of the first post.
        post_id_b: Identifier of the second post.
        account_id_a: Author of the first post.
        account_id_b: Author of the second post.
        time_gap_seconds: Absolute time difference between the two posts.
        cosine_similarity: Maximum cosine similarity observed for the pair.
        shared_keys: Tuple of shared artifact keys (e.g. ``url_exact:...``).
        shared_key_rarity: Maximum rarity among ``shared_keys``.
        evidence_types: Tuple of evidence labels (e.g. ``"semantic"``, ``"url"``).
        edge_score: Combined coordination signal score (higher is stronger).
    """

    post_id_a: str
    post_id_b: str
    account_id_a: str
    account_id_b: str
    time_gap_seconds: int
    cosine_similarity: float
    shared_keys: tuple[str, ...]
    shared_key_rarity: float
    evidence_types: tuple[str, ...]
    edge_score: float


@dataclass
class _EdgeAccumulator:
    """Mutable accumulator used while merging edges from multiple signals."""

    post_id_a: str
    post_id_b: str
    account_id_a: str
    account_id_b: str
    time_gap_seconds: int
    cosine_similarity: float = 0.0
    shared_key_rarity: float = 0.0
    shared_keys: set[str] = field(default_factory=set)
    evidence_types: set[str] = field(default_factory=set)


@dataclass(frozen=True)
class CandidateGenerationSummary:
    """Summary statistics returned after candidate generation."""

    total_edges: int
    semantic_only_edges: int
    artifact_only_edges: int
    mixed_edges: int
    edges_by_evidence_type: dict[str, int]
    mean_edge_score: float


def _max_time_gap_seconds(params: CandidateGenerationConfig) -> float:
    """Convert the configured time window from hours to seconds."""
    return params.max_time_gap_hours * 3600.0


def _evidence_type_for_key(key: str) -> str:
    """Map an artifact key to its evidence type label."""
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


def _score_edge(
    cosine_similarity: float,
    shared_key_rarity: float,
    time_gap_seconds: float,
    evidence_types: set[str],
    params: CandidateGenerationConfig,
) -> float:
    """Compute a candidate edge score from its evidence features."""
    weights = params.score_weights
    rarity_score = min(shared_key_rarity / params.rarity_reference, 1.0)

    max_gap = _max_time_gap_seconds(params)
    temporal_score = (
        max(0.0, 1.0 - time_gap_seconds / max_gap) if max_gap > 0 else 0.0
    )

    diversity_score = min(len(evidence_types) / params.max_evidence_types, 1.0)

    return (
        weights["semantic"] * cosine_similarity
        + weights["rarity"] * rarity_score
        + weights["temporal"] * temporal_score
        + weights["diversity"] * diversity_score
    )


def _build_index(
    embeddings: EmbeddingMatrix,
    params: CandidateGenerationConfig,
) -> tuple[NearestNeighbors, np.ndarray]:
    """Build a nearest-neighbour index over normalised embeddings."""
    n_posts = embeddings.vectors.shape[0]
    n_neighbors = min(params.semantic_top_k + 1, n_posts)
    logger.info(
        "Building semantic nearest-neighbour index (n_posts=%d, n_neighbors=%d)",
        n_posts,
        n_neighbors,
    )
    index = NearestNeighbors(
        n_neighbors=n_neighbors,
        metric="cosine",
        algorithm="brute",
    )
    index.fit(embeddings.vectors)
    return index, embeddings.vectors


def _semantic_candidates(
    preprocessed: list[PreprocessedPost],
    embeddings: EmbeddingMatrix,
    params: CandidateGenerationConfig,
) -> dict[tuple[int, int], _EdgeAccumulator]:
    """Generate candidate edges from cosine similarity inside the time window."""
    accumulators: dict[tuple[int, int], _EdgeAccumulator] = {}
    if len(preprocessed) < 2:
        return accumulators

    index, vectors = _build_index(embeddings, params)
    distances, neighbor_indices = index.kneighbors(vectors)

    max_gap = _max_time_gap_seconds(params)
    n_posts = len(preprocessed)

    for i in range(n_posts):
        post_a = preprocessed[i]
        for neighbor_rank, j in enumerate(neighbor_indices[i]):
            if i == j:
                continue
            # Keep each unordered pair once using sorted indices.
            pair = (i, j) if i < j else (j, i)
            if pair in accumulators:
                continue

            cosine_similarity = float(1.0 - distances[i][neighbor_rank])
            if cosine_similarity < params.semantic_min_cosine:
                continue

            post_b = preprocessed[j]
            if post_a.account_id == post_b.account_id:
                continue

            time_gap = abs((post_a.created_at - post_b.created_at).total_seconds())
            if time_gap > max_gap:
                continue

            acc = _EdgeAccumulator(
                post_id_a=post_a.post_id,
                post_id_b=post_b.post_id,
                account_id_a=post_a.account_id,
                account_id_b=post_b.account_id,
                time_gap_seconds=int(time_gap),
                cosine_similarity=cosine_similarity,
            )
            acc.evidence_types.add("semantic")
            accumulators[pair] = acc

    logger.info("Generated %d semantic candidate edges", len(accumulators))
    return accumulators


def _artifact_candidates(
    preprocessed: list[PreprocessedPost],
    tables: RarityTables,
    params: CandidateGenerationConfig,
) -> dict[tuple[int, int], _EdgeAccumulator]:
    """Generate candidate edges from shared rare artifact keys."""
    accumulators: dict[tuple[int, int], _EdgeAccumulator] = {}
    if len(preprocessed) < 2:
        return accumulators

    max_gap = _max_time_gap_seconds(params)
    key_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, pp in enumerate(preprocessed):
        for key in pp.artifacts.all_keys:
            key_to_indices[key].append(idx)

    for key, indices in key_to_indices.items():
        rarity = tables.combined.get(key, 0.0)
        if rarity < params.min_shared_key_rarity:
            continue

        evidence_type = _evidence_type_for_key(key)
        for rank_a in range(len(indices)):
            i = indices[rank_a]
            post_a = preprocessed[i]
            for rank_b in range(rank_a + 1, len(indices)):
                j = indices[rank_b]
                post_b = preprocessed[j]

                if post_a.account_id == post_b.account_id:
                    continue

                time_gap = abs((post_a.created_at - post_b.created_at).total_seconds())
                if time_gap > max_gap:
                    continue

                pair = (i, j) if i < j else (j, i)
                if pair not in accumulators:
                    accumulators[pair] = _EdgeAccumulator(
                        post_id_a=post_a.post_id,
                        post_id_b=post_b.post_id,
                        account_id_a=post_a.account_id,
                        account_id_b=post_b.account_id,
                        time_gap_seconds=int(time_gap),
                    )

                acc = accumulators[pair]
                acc.shared_keys.add(key)
                acc.evidence_types.add(evidence_type)
                acc.shared_key_rarity = max(acc.shared_key_rarity, rarity)

    logger.info("Generated %d artifact candidate edges", len(accumulators))
    return accumulators


def _merge_accumulators(
    semantic: dict[tuple[int, int], _EdgeAccumulator],
    artifact: dict[tuple[int, int], _EdgeAccumulator],
) -> dict[tuple[int, int], _EdgeAccumulator]:
    """Merge semantic and artifact accumulators, keeping the strongest signal."""
    merged = dict(semantic)
    for pair, acc in artifact.items():
        if pair not in merged:
            merged[pair] = acc
        else:
            existing = merged[pair]
            existing.shared_keys.update(acc.shared_keys)
            existing.evidence_types.update(acc.evidence_types)
            existing.cosine_similarity = max(
                existing.cosine_similarity, acc.cosine_similarity
            )
            existing.shared_key_rarity = max(
                existing.shared_key_rarity, acc.shared_key_rarity
            )
    return merged


def _apply_max_edges_per_post(
    edges: list[CandidateEdge], max_edges: int
) -> list[CandidateEdge]:
    """Greedy selection keeping the strongest edges under a per-post budget."""
    if max_edges <= 0:
        return edges

    sorted_edges = sorted(edges, key=lambda e: e.edge_score, reverse=True)
    counts: dict[str, int] = defaultdict(int)
    result: list[CandidateEdge] = []
    for edge in sorted_edges:
        if (
            counts[edge.post_id_a] < max_edges
            and counts[edge.post_id_b] < max_edges
        ):
            result.append(edge)
            counts[edge.post_id_a] += 1
            counts[edge.post_id_b] += 1
    return result


def _finalize_edges(
    accumulators: dict[tuple[int, int], _EdgeAccumulator],
    params: CandidateGenerationConfig,
) -> list[CandidateEdge]:
    """Convert accumulators into sorted ``CandidateEdge`` records."""
    edges: list[CandidateEdge] = []
    for acc in accumulators.values():
        score = _score_edge(
            cosine_similarity=acc.cosine_similarity,
            shared_key_rarity=acc.shared_key_rarity,
            time_gap_seconds=float(acc.time_gap_seconds),
            evidence_types=acc.evidence_types,
            params=params,
        )
        edges.append(
            CandidateEdge(
                post_id_a=acc.post_id_a,
                post_id_b=acc.post_id_b,
                account_id_a=acc.account_id_a,
                account_id_b=acc.account_id_b,
                time_gap_seconds=acc.time_gap_seconds,
                cosine_similarity=acc.cosine_similarity,
                shared_keys=tuple(sorted(acc.shared_keys)),
                shared_key_rarity=acc.shared_key_rarity,
                evidence_types=tuple(sorted(acc.evidence_types)),
                edge_score=score,
            )
        )

    edges.sort(key=lambda e: e.edge_score, reverse=True)
    return edges


def _align_preprocessed_to_embeddings(
    preprocessed: list[PreprocessedPost],
    embeddings: EmbeddingMatrix,
) -> list[PreprocessedPost]:
    """Return preprocessed posts aligned to ``embeddings.post_ids``.

    Candidate generation indexes both arrays by row position. This helper
    enforces a strict one-to-one mapping by post_id and reorders preprocessed
    rows to match the embedding matrix order.
    """
    if len(preprocessed) != embeddings.vectors.shape[0]:
        raise ValueError(
            f"Preprocessed posts ({len(preprocessed)}) must match "
            f"embeddings rows ({embeddings.vectors.shape[0]})"
        )

    preprocessed_by_id: dict[str, PreprocessedPost] = {}
    for pp in preprocessed:
        if pp.post_id in preprocessed_by_id:
            raise ValueError(f"Duplicate post_id in preprocessed posts: {pp.post_id}")
        preprocessed_by_id[pp.post_id] = pp

    seen_embedding_ids: set[str] = set()
    for post_id in embeddings.post_ids:
        if post_id in seen_embedding_ids:
            raise ValueError(f"Duplicate post_id in embeddings: {post_id}")
        seen_embedding_ids.add(post_id)

    preprocessed_ids = set(preprocessed_by_id)
    embedding_ids = set(embeddings.post_ids)
    missing_in_embeddings = sorted(preprocessed_ids - embedding_ids)
    missing_in_posts = sorted(embedding_ids - preprocessed_ids)
    if missing_in_embeddings or missing_in_posts:
        details: list[str] = []
        if missing_in_embeddings:
            details.append(
                f"missing embeddings for posts (sample: {missing_in_embeddings[:5]})"
            )
        if missing_in_posts:
            details.append(
                f"embeddings without posts (sample: {missing_in_posts[:5]})"
            )
        raise ValueError("Post/embedding post_id mismatch: " + "; ".join(details))

    return [preprocessed_by_id[post_id] for post_id in embeddings.post_ids]


def generate_candidate_edges(
    preprocessed: list[PreprocessedPost],
    embeddings: EmbeddingMatrix,
    tables: RarityTables,
    params: CandidateGenerationConfig,
) -> tuple[list[CandidateEdge], CandidateGenerationSummary]:
    """Generate and score candidate edges from semantic and artifact signals.

    Args:
        preprocessed: Preprocessed posts in the same order as ``embeddings``.
        embeddings: Cosine-normalised embedding matrix.
        tables: Rarity tables for artifact keys.
        params: Candidate generation hyperparameters.

    Returns:
        Tuple of ``(edges, summary)``. Edges are sorted by ``edge_score``
        descending.
    """
    aligned_preprocessed = _align_preprocessed_to_embeddings(preprocessed, embeddings)

    semantic = _semantic_candidates(aligned_preprocessed, embeddings, params)
    artifact = _artifact_candidates(aligned_preprocessed, tables, params)
    merged = _merge_accumulators(semantic, artifact)
    edges = _finalize_edges(merged, params)
    edges = _apply_max_edges_per_post(edges, params.max_edges_per_post)

    summary = _summarize_edges(edges)
    logger.info(
        "Candidate generation complete: %d edges (%.3f mean score)",
        summary.total_edges,
        summary.mean_edge_score,
    )
    return edges, summary


def _summarize_edges(edges: list[CandidateEdge]) -> CandidateGenerationSummary:
    """Compute summary statistics for a list of candidate edges."""
    total = len(edges)
    semantic_only = sum(
        1 for e in edges if "semantic" in e.evidence_types and not e.shared_keys
    )
    artifact_only = sum(
        1 for e in edges if "semantic" not in e.evidence_types and e.shared_keys
    )
    mixed = sum(
        1 for e in edges if "semantic" in e.evidence_types and e.shared_keys
    )

    by_type: dict[str, int] = defaultdict(int)
    for edge in edges:
        for et in edge.evidence_types:
            by_type[et] += 1

    mean_score = (
        sum(e.edge_score for e in edges) / total if total > 0 else 0.0
    )

    return CandidateGenerationSummary(
        total_edges=total,
        semantic_only_edges=semantic_only,
        artifact_only_edges=artifact_only,
        mixed_edges=mixed,
        edges_by_evidence_type=dict(by_type),
        mean_edge_score=mean_score,
    )


def write_candidate_edges_csv(
    edges: list[CandidateEdge], path: Path
) -> None:
    """Write candidate edges to an audit CSV file.

    Args:
        edges: Candidate edges to persist.
        path: Destination CSV path. Parent directories are created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "post_id_a",
        "post_id_b",
        "account_id_a",
        "account_id_b",
        "time_gap_seconds",
        "cosine_similarity",
        "shared_keys",
        "shared_key_rarity",
        "evidence_types",
        "edge_score",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for edge in edges:
            writer.writerow(
                {
                    "post_id_a": edge.post_id_a,
                    "post_id_b": edge.post_id_b,
                    "account_id_a": edge.account_id_a,
                    "account_id_b": edge.account_id_b,
                    "time_gap_seconds": edge.time_gap_seconds,
                    "cosine_similarity": f"{edge.cosine_similarity:.6f}",
                    "shared_keys": ";".join(edge.shared_keys),
                    "shared_key_rarity": f"{edge.shared_key_rarity:.6f}",
                    "evidence_types": ";".join(edge.evidence_types),
                    "edge_score": f"{edge.edge_score:.6f}",
                }
            )

    logger.info("Wrote %d candidate edges to %s", len(edges), path)
