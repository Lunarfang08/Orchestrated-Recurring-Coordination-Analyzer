"""Command-line interface for the coordination detector."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections import Counter
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from . import config as config_module
from . import logging_config
from .data_loader import load_tier
from .candidate_generation import (
    CandidateEdge,
    CandidateGenerationSummary,
    generate_candidate_edges,
    write_candidate_edges_csv,
)
from .campaign_detection import (
    Campaign,
    CampaignDetectionSummary,
    detect_campaigns,
    write_campaigns_csv,
)
from .event_detection import (
    AtomicEvent,
    EventDetectionSummary,
    detect_atomic_events,
    write_atomic_events_csv,
)
from .manifest import write_run_manifest
from .null_models import (
    NullCalibrationSummary,
    run_null_model_calibration,
    write_null_calibration_summary,
)
from .output_writer import validate_results_json, write_results_json
from .preprocessing import (
    PreprocessedPost,
    RarityTables,
    preprocess_posts,
    build_rarity_tables,
)
from .reporting import (
    write_campaign_audit_csv,
    write_campaign_audit_html,
)
from .scoring import (
    CampaignScore,
    read_campaign_scores_csv,
    score_campaign,
    score_campaigns,
    write_campaign_scores_csv,
)
from .types import EmbeddingMatrix, Post
from .validation import (
    ValidationIssue,
    validate_dataset,
    validate_disjointness,
    has_errors,
)

logger = logging.getLogger(__name__)


def _build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="Detect coordinated account groups in social-media data.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    profile_parser = subparsers.add_parser(
        "profile", help="Print summary statistics for a data tier."
    )
    profile_parser.add_argument(
        "--tier",
        required=True,
        choices=["dev", "eval"],
        help="Dataset tier to profile.",
    )

    validate_parser = subparsers.add_parser(
        "validate", help="Validate a single data tier."
    )
    validate_parser.add_argument(
        "--tier",
        required=True,
        choices=["dev", "eval"],
        help="Dataset tier to validate.",
    )

    subparsers.add_parser(
        "validate-disjoint",
        help="Check that dev and eval accounts are disjoint.",
    )

    preprocess_parser = subparsers.add_parser(
        "preprocess", help="Preprocess posts and build rarity tables."
    )
    preprocess_parser.add_argument(
        "--tier",
        required=True,
        choices=["dev", "eval"],
        help="Dataset tier to preprocess.",
    )

    candidates_parser = subparsers.add_parser(
        "candidates", help="Generate candidate coordination edges."
    )
    candidates_parser.add_argument(
        "--tier",
        required=True,
        choices=["dev", "eval"],
        help="Dataset tier to process.",
    )
    candidates_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where candidate_edges.csv will be written.",
    )

    events_parser = subparsers.add_parser(
        "events", help="Detect atomic coordination events."
    )
    events_parser.add_argument(
        "--tier",
        required=True,
        choices=["dev", "eval"],
        help="Dataset tier to process.",
    )
    events_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where atomic_events.csv will be written.",
    )

    campaigns_parser = subparsers.add_parser(
        "campaigns", help="Merge atomic events into campaigns."
    )
    campaigns_parser.add_argument(
        "--tier",
        required=True,
        choices=["dev", "eval"],
        help="Dataset tier to process.",
    )
    campaigns_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where campaigns.csv will be written.",
    )

    score_parser = subparsers.add_parser(
        "score", help="Score detected campaigns and write campaign_scores.csv."
    )
    score_parser.add_argument(
        "--tier",
        required=True,
        choices=["dev", "eval"],
        help="Dataset tier to process.",
    )
    score_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory where campaign_scores.csv will be written.",
    )

    calibrate_parser = subparsers.add_parser(
        "calibrate", help="Run null-model calibration on campaign scores."
    )
    calibrate_parser.add_argument(
        "--tier",
        required=True,
        choices=["dev", "eval"],
        help="Dataset tier to process.",
    )
    calibrate_parser.add_argument(
        "--permutations",
        type=int,
        default=None,
        help="Number of null permutations (overrides config if set).",
    )
    calibrate_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory containing campaigns.csv and atomic_events.csv.",
    )

    audit_parser = subparsers.add_parser(
        "audit", help="Generate campaign_audit.csv and campaign_audit.html."
    )
    audit_parser.add_argument(
        "--tier",
        required=True,
        choices=["dev", "eval"],
        help="Dataset tier to process.",
    )
    audit_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory containing campaign_scores.csv.",
    )

    results_parser = subparsers.add_parser(
        "results", help="Run full eval pipeline and write results.json."
    )
    results_parser.add_argument(
        "--tier",
        required=True,
        choices=["dev", "eval"],
        help="Dataset tier to process.",
    )
    results_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for intermediate eval outputs.",
    )
    results_parser.add_argument(
        "--results",
        type=Path,
        default=Path("results.json"),
        help="Path for the final results.json file.",
    )
    results_parser.add_argument(
        "--allow-dev",
        action="store_true",
        help="Allow generating results.json for the dev tier (for testing).",
    )

    validate_results_parser = subparsers.add_parser(
        "validate-results", help="Validate a results.json file."
    )
    validate_results_parser.add_argument(
        "--tier",
        required=True,
        choices=["dev", "eval"],
        help="Dataset tier the results are for.",
    )
    validate_results_parser.add_argument(
        "--results",
        type=Path,
        default=Path("results.json"),
        help="Path to results.json.",
    )

    return parser


def _data_dir_for_tier(cfg: config_module.Config, tier: str) -> Path:
    """Return the configured directory for a tier."""
    return cfg.data.dev_dir if tier == "dev" else cfg.data.eval_dir


def _print_issues(issues: list[ValidationIssue]) -> None:
    """Log validation issues in order."""
    if not issues:
        logger.info("No issues found.")
        return
    for issue in issues:
        if issue.severity == "error":
            logger.error(issue.message)
        else:
            logger.warning(issue.message)


def _print_profile(posts: list[Post], embeddings: EmbeddingMatrix) -> None:
    """Print concise statistics for a dataset tier."""
    languages = Counter(p.language for p in posts)
    top_languages = languages.most_common(5)

    logger.info("Posts: %d", len(posts))
    logger.info("Distinct accounts: %d", len({p.account_id for p in posts}))
    logger.info("Embeddings: %d rows, dimension %d", *embeddings.vectors.shape)
    logger.info("Time span: %s to %s", min(p.created_at for p in posts), max(p.created_at for p in posts))
    logger.info("Top languages: %s", top_languages)


def _top_rare_keys(tables: RarityTables, n: int = 5) -> dict[str, list[tuple[str, float]]]:
    """Return the ``n`` rarest keys per artifact type."""
    return {
        "url": sorted(tables.url.items(), key=lambda kv: kv[1], reverse=True)[:n],
        "hashtag": sorted(tables.hashtag.items(), key=lambda kv: kv[1], reverse=True)[:n],
        "mention": sorted(tables.mention.items(), key=lambda kv: kv[1], reverse=True)[:n],
        "reply": sorted(tables.reply.items(), key=lambda kv: kv[1], reverse=True)[:n],
        "thread": sorted(tables.thread.items(), key=lambda kv: kv[1], reverse=True)[:n],
        "quote": sorted(tables.quote.items(), key=lambda kv: kv[1], reverse=True)[:n],
    }


def _print_preprocess_summary(
    preprocessed: list[PreprocessedPost], tables: RarityTables
) -> None:
    """Print concise preprocessing and rarity statistics."""
    logger.info("Preprocessed posts: %d", len(preprocessed))
    logger.info("Unique URL keys: %d", len(tables.url))
    logger.info("Unique hashtag keys: %d", len(tables.hashtag))
    logger.info("Unique mention keys: %d", len(tables.mention))
    logger.info("Unique reply targets: %d", len(tables.reply))
    logger.info("Unique thread targets: %d", len(tables.thread))
    logger.info("Unique quote targets: %d", len(tables.quote))
    logger.info("Unique combined keys: %d", len(tables.combined))

    top_rare = _top_rare_keys(tables, n=5)
    for key_type, items in top_rare.items():
        if items:
            logger.info("Top rare %s keys: %s", key_type, items)


def cmd_profile(args: argparse.Namespace) -> int:
    """Run the ``profile`` command."""
    cfg = config_module.load_config(args.config)
    data_dir = _data_dir_for_tier(cfg, args.tier)
    posts, accounts, embeddings = load_tier(
        data_dir, dimension=cfg.data.embedding_dimension
    )
    _print_profile(posts, embeddings)
    logger.info("Accounts file rows: %d", len(accounts))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """Run the ``validate`` command."""
    cfg = config_module.load_config(args.config)
    data_dir = _data_dir_for_tier(cfg, args.tier)
    posts, accounts, embeddings = load_tier(
        data_dir, dimension=cfg.data.embedding_dimension
    )
    issues = validate_dataset(
        posts,
        accounts,
        embeddings,
        expected_dimension=cfg.data.embedding_dimension,
    )
    _print_issues(issues)
    if has_errors(issues):
        logger.error("Validation failed for tier %s", args.tier)
        return 1
    logger.info("Validation passed for tier %s", args.tier)
    return 0


def cmd_preprocess(args: argparse.Namespace) -> int:
    """Run the ``preprocess`` command."""
    cfg = config_module.load_config(args.config)
    data_dir = _data_dir_for_tier(cfg, args.tier)
    posts, _, _ = load_tier(data_dir, dimension=cfg.data.embedding_dimension)
    preprocessed = preprocess_posts(posts)
    tables = build_rarity_tables(preprocessed)
    _print_preprocess_summary(preprocessed, tables)
    return 0


def _print_candidate_summary(summary: CandidateGenerationSummary) -> None:
    """Print concise candidate-edge statistics."""
    logger.info("Total candidate edges: %d", summary.total_edges)
    logger.info("Semantic-only edges: %d", summary.semantic_only_edges)
    logger.info("Artifact-only edges: %d", summary.artifact_only_edges)
    logger.info("Mixed edges: %d", summary.mixed_edges)
    logger.info("Mean edge score: %.4f", summary.mean_edge_score)
    logger.info("Edges by evidence type: %s", summary.edges_by_evidence_type)


def cmd_candidates(args: argparse.Namespace) -> int:
    """Run the ``candidates`` command."""
    cfg = config_module.load_config(args.config)
    data_dir = _data_dir_for_tier(cfg, args.tier)
    posts, accounts, embeddings = load_tier(
        data_dir, dimension=cfg.data.embedding_dimension
    )
    preprocessed = preprocess_posts(posts)
    tables = build_rarity_tables(preprocessed)
    edges, summary = generate_candidate_edges(
        preprocessed,
        embeddings,
        tables,
        cfg.candidate_generation,
    )

    output_path = args.output_dir / args.tier / "candidate_edges.csv"
    write_candidate_edges_csv(edges, output_path)
    write_run_manifest(
        args.output_dir / args.tier,
        args.tier,
        args.config,
        cfg.project.random_seed,
        posts,
        accounts,
        embeddings,
        [output_path],
    )
    _print_candidate_summary(summary)
    return 0


def _print_event_summary(summary: EventDetectionSummary) -> None:
    """Print concise atomic-event statistics."""
    logger.info("Atomic events accepted: %d", summary.accepted_events)
    logger.info("Atomic events crowd-rejected: %d", summary.crowd_rejected_events)
    logger.info("Mean posts per event: %.1f", summary.mean_posts_per_event)
    logger.info("Mean accounts per event: %.1f", summary.mean_accounts_per_event)


def cmd_events(args: argparse.Namespace) -> int:
    """Run the ``events`` command."""
    cfg = config_module.load_config(args.config)
    data_dir = _data_dir_for_tier(cfg, args.tier)
    posts, accounts, embeddings = load_tier(
        data_dir, dimension=cfg.data.embedding_dimension
    )
    preprocessed = preprocess_posts(posts)
    tables = build_rarity_tables(preprocessed)
    edges, _ = generate_candidate_edges(
        preprocessed,
        embeddings,
        tables,
        cfg.candidate_generation,
    )
    events, summary = detect_atomic_events(
        edges, preprocessed, tables, cfg.event_detection
    )

    output_path = args.output_dir / args.tier / "atomic_events.csv"
    write_atomic_events_csv(events, output_path)
    write_run_manifest(
        args.output_dir / args.tier,
        args.tier,
        args.config,
        cfg.project.random_seed,
        posts,
        accounts,
        embeddings,
        [output_path],
    )
    _print_event_summary(summary)
    return 0


def _print_campaign_summary(summary: CampaignDetectionSummary) -> None:
    """Print concise campaign statistics."""
    logger.info("Campaigns detected: %d", summary.total_campaigns)
    logger.info("Multi-event campaigns: %d", summary.multi_event_campaigns)
    logger.info("Single-event campaigns: %d", summary.single_event_campaigns)
    logger.info("Mean events per campaign: %.1f", summary.mean_events_per_campaign)
    logger.info("Mean accounts per campaign: %.1f", summary.mean_accounts_per_campaign)


def cmd_campaigns(args: argparse.Namespace) -> int:
    """Run the ``campaigns`` command."""
    cfg = config_module.load_config(args.config)
    data_dir = _data_dir_for_tier(cfg, args.tier)
    posts, accounts, embeddings = load_tier(
        data_dir, dimension=cfg.data.embedding_dimension
    )
    preprocessed = preprocess_posts(posts)
    tables = build_rarity_tables(preprocessed)
    edges, _ = generate_candidate_edges(
        preprocessed,
        embeddings,
        tables,
        cfg.candidate_generation,
    )
    events, _ = detect_atomic_events(
        edges, preprocessed, tables, cfg.event_detection
    )
    campaigns, summary = detect_campaigns(events, cfg.campaign_detection)

    output_path = args.output_dir / args.tier / "campaigns.csv"
    write_campaigns_csv(campaigns, output_path)
    write_run_manifest(
        args.output_dir / args.tier,
        args.tier,
        args.config,
        cfg.project.random_seed,
        posts,
        accounts,
        embeddings,
        [
            args.output_dir / args.tier / "candidate_edges.csv",
            args.output_dir / args.tier / "atomic_events.csv",
            output_path,
        ],
    )
    _print_campaign_summary(summary)
    return 0


def cmd_validate_disjoint(args: argparse.Namespace) -> int:
    """Run the ``validate-disjoint`` command."""
    cfg = config_module.load_config(args.config)
    dev_posts, _, _ = load_tier(
        cfg.data.dev_dir, dimension=cfg.data.embedding_dimension
    )
    eval_posts, _, _ = load_tier(
        cfg.data.eval_dir, dimension=cfg.data.embedding_dimension
    )
    issues = validate_disjointness(dev_posts, eval_posts)
    _print_issues(issues)
    if has_errors(issues):
        logger.error("Dev and eval accounts are not disjoint")
        return 1
    logger.info("Dev and eval accounts are disjoint")
    return 0


def _load_events_csv(path: Path) -> list[AtomicEvent]:
    """Load atomic events from a CSV written by ``write_atomic_events_csv``."""
    events: list[AtomicEvent] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            events.append(
                AtomicEvent(
                    event_id=row["event_id"],
                    post_ids=tuple(row["post_ids"].split(";") if row["post_ids"] else []),
                    account_ids=tuple(row["account_ids"].split(";") if row["account_ids"] else []),
                    start_time=datetime.fromisoformat(row["start_time"]),
                    end_time=datetime.fromisoformat(row["end_time"]),
                    duration_seconds=int(row["duration_seconds"]),
                    shared_keys=tuple(row["shared_keys"].split(";") if row["shared_keys"] else []),
                    evidence_types=tuple(row["evidence_types"].split(";") if row["evidence_types"] else []),
                    mean_edge_score=float(row["mean_edge_score"]),
                    mean_cosine_similarity=float(row["mean_cosine_similarity"]),
                    artifact_rarity_score=float(row["artifact_rarity_score"]),
                    is_crowd_like=row["is_crowd_like"].strip().lower() == "true",
                    rejection_reason=row["rejection_reason"] or None,
                )
            )
    return events


def _load_campaigns_csv(path: Path) -> list[Campaign]:
    """Load campaigns from a CSV written by ``write_campaigns_csv``."""
    campaigns: list[Campaign] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            pair_strs = row["recurrent_account_pairs"].split(";") if row["recurrent_account_pairs"] else []
            pairs = tuple(
                tuple(sorted(pair.split("-", 1)))
                for pair in pair_strs
                if pair and "-" in pair
            )
            campaigns.append(
                Campaign(
                    campaign_id=row["campaign_id"],
                    event_ids=tuple(row["event_ids"].split(";") if row["event_ids"] else []),
                    post_ids=tuple(row["post_ids"].split(";") if row["post_ids"] else []),
                    account_ids=tuple(row["account_ids"].split(";") if row["account_ids"] else []),
                    recurrent_account_pairs=pairs,
                    event_count=int(row["event_count"]),
                    recurrent_account_pair_count=int(row["recurrent_account_pair_count"]),
                    repeated_core_account_count=int(row["repeated_core_account_count"]),
                    core_account_overlap_score=float(row["core_account_overlap_score"]),
                    evidence_types=tuple(row["evidence_types"].split(";") if row["evidence_types"] else []),
                    shared_keys=tuple(row["shared_keys"].split(";") if row["shared_keys"] else []),
                    campaign_score_preliminary=float(row["campaign_score_preliminary"]),
                )
            )
    return campaigns


def _scoring_config(cfg: config_module.Config) -> config_module.ScoringConfig:
    """Return the scoring config, falling back to defaults if absent."""
    return cfg.scoring if cfg.scoring is not None else config_module._build_scoring_config(None)


def _null_model_config(
    cfg: config_module.Config, override_permutations: int | None
) -> config_module.NullModelConfig:
    """Return the null-model config, applying any CLI override."""
    null_cfg = cfg.null_model if cfg.null_model is not None else config_module._build_null_model_config(None)
    if override_permutations is not None:
        from dataclasses import replace
        null_cfg = replace(null_cfg, permutations=override_permutations)
    return null_cfg


def _reporting_config(cfg: config_module.Config) -> config_module.ReportingConfig:
    """Return the reporting config, falling back to defaults if absent."""
    return cfg.reporting if cfg.reporting is not None else config_module._build_reporting_config(None)


def _manual_review_config(cfg: config_module.Config) -> config_module.ManualReviewConfig:
    """Return the manual-review config, falling back to defaults if absent."""
    return (
        cfg.manual_review
        if cfg.manual_review is not None
        else config_module._build_manual_review_config(None)
    )


def _run_detection_pipeline(
    cfg: config_module.Config, tier: str, output_dir: Path
) -> tuple[list[Post], list[Any], EmbeddingMatrix, list[AtomicEvent], list[Campaign]]:
    """Run candidate/event/campaign detection and return loaded objects."""
    data_dir = _data_dir_for_tier(cfg, tier)
    posts, accounts, embeddings = load_tier(
        data_dir, dimension=cfg.data.embedding_dimension
    )
    preprocessed = preprocess_posts(posts)
    tables = build_rarity_tables(preprocessed)
    edges, _ = generate_candidate_edges(
        preprocessed, embeddings, tables, cfg.candidate_generation
    )
    events, _ = detect_atomic_events(
        edges, preprocessed, tables, cfg.event_detection
    )
    campaigns, _ = detect_campaigns(events, cfg.campaign_detection)

    write_candidate_edges_csv(edges, output_dir / tier / "candidate_edges.csv")
    write_atomic_events_csv(events, output_dir / tier / "atomic_events.csv")
    write_campaigns_csv(campaigns, output_dir / tier / "campaigns.csv")
    return posts, accounts, embeddings, events, campaigns


def _print_score_summary(scores: list[CampaignScore]) -> None:
    """Print concise scoring summary."""
    decisions: dict[str, int] = {}
    for s in scores:
        decisions[s.suggested_decision] = decisions.get(s.suggested_decision, 0) + 1
    logger.info("Scored %d campaigns", len(scores))
    logger.info("Decision distribution: %s", decisions)
    if scores:
        top = max(scores, key=lambda s: s.calibrated_score)
        logger.info(
            "Top calibrated campaign: %s (score=%.2f, percentile=%.2f)",
            top.campaign_id,
            top.calibrated_score,
            top.null_percentile,
        )


def cmd_score(args: argparse.Namespace) -> int:
    """Run the ``score`` command."""
    cfg = config_module.load_config(args.config)
    scoring_cfg = _scoring_config(cfg)
    data_dir = _data_dir_for_tier(cfg, args.tier)
    posts, accounts, embeddings = load_tier(
        data_dir, dimension=cfg.data.embedding_dimension
    )
    preprocessed = preprocess_posts(posts)
    tables = build_rarity_tables(preprocessed)
    edges, _ = generate_candidate_edges(
        preprocessed, embeddings, tables, cfg.candidate_generation
    )
    events, _ = detect_atomic_events(
        edges, preprocessed, tables, cfg.event_detection
    )
    campaigns, _ = detect_campaigns(events, cfg.campaign_detection)

    post_info = {pp.post_id: pp for pp in preprocessed}
    scores = score_campaigns(campaigns, events, post_info, tables, scoring_cfg)

    output_path = args.output_dir / args.tier / "campaign_scores.csv"
    write_campaign_scores_csv(scores, output_path)
    write_run_manifest(
        args.output_dir / args.tier,
        args.tier,
        args.config,
        cfg.project.random_seed,
        posts,
        accounts,
        embeddings,
        [
            args.output_dir / args.tier / "candidate_edges.csv",
            args.output_dir / args.tier / "atomic_events.csv",
            args.output_dir / args.tier / "campaigns.csv",
            output_path,
        ],
    )
    _print_score_summary(scores)
    return 0


def cmd_calibrate(args: argparse.Namespace) -> int:
    """Run the ``calibrate`` command."""
    if args.tier == "eval":
        logger.error(
            "Calibration is disabled for the eval tier. "
            "Use dev only for threshold tuning and inspection."
        )
        return 1

    cfg = config_module.load_config(args.config)
    scoring_cfg = _scoring_config(cfg)
    null_cfg = _null_model_config(cfg, args.permutations)
    data_dir = _data_dir_for_tier(cfg, args.tier)
    posts, accounts, embeddings = load_tier(
        data_dir, dimension=cfg.data.embedding_dimension
    )
    preprocessed = preprocess_posts(posts)
    tables = build_rarity_tables(preprocessed)

    events_path = args.output_dir / args.tier / "atomic_events.csv"
    campaigns_path = args.output_dir / args.tier / "campaigns.csv"
    if not events_path.is_file():
        logger.error("Atomic events CSV not found: %s", events_path)
        return 1
    if not campaigns_path.is_file():
        logger.error("Campaigns CSV not found: %s", campaigns_path)
        return 1

    events = _load_events_csv(events_path)
    campaigns = _load_campaigns_csv(campaigns_path)

    scores, summary = run_null_model_calibration(
        campaigns,
        events,
        preprocessed,
        tables,
        scoring_cfg,
        null_cfg,
        tier=args.tier,
    )

    scores_path = args.output_dir / args.tier / "campaign_scores.csv"
    summary_path = args.output_dir / args.tier / "null_calibration_summary.json"
    write_campaign_scores_csv(scores, scores_path)
    write_null_calibration_summary(summary, summary_path)
    write_run_manifest(
        args.output_dir / args.tier,
        args.tier,
        args.config,
        cfg.project.random_seed,
        posts,
        accounts,
        embeddings,
        [
            args.output_dir / args.tier / "candidate_edges.csv",
            args.output_dir / args.tier / "atomic_events.csv",
            args.output_dir / args.tier / "campaigns.csv",
            scores_path,
            summary_path,
        ],
        extra={"null_model_calibration": asdict(summary)},
    )
    _print_score_summary(scores)
    logger.info("Null calibration runtime: %.2fs", summary.runtime_seconds)
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    """Run the ``audit`` command."""
    cfg = config_module.load_config(args.config)
    reporting_cfg = _reporting_config(cfg)
    scoring_cfg = _scoring_config(cfg)

    scores_path = args.output_dir / args.tier / "campaign_scores.csv"
    campaigns_path = args.output_dir / args.tier / "campaigns.csv"
    events_path = args.output_dir / args.tier / "atomic_events.csv"

    if scores_path.is_file() and campaigns_path.is_file() and events_path.is_file():
        posts, accounts, embeddings = load_tier(
            _data_dir_for_tier(cfg, args.tier),
            dimension=cfg.data.embedding_dimension,
        )
        preprocessed = preprocess_posts(posts)
        tables = build_rarity_tables(preprocessed)
        scores = read_campaign_scores_csv(scores_path)
        campaigns = _load_campaigns_csv(campaigns_path)
        events = _load_events_csv(events_path)
    else:
        logger.info(
            "Campaign scores not found at %s; running detection/scoring first.",
            scores_path,
        )
        posts, accounts, embeddings, events, campaigns = _run_detection_pipeline(
            cfg, args.tier, args.output_dir
        )
        preprocessed = preprocess_posts(posts)
        tables = build_rarity_tables(preprocessed)
        post_info = {pp.post_id: pp for pp in preprocessed}
        scores = score_campaigns(campaigns, events, post_info, tables, scoring_cfg)
        write_campaign_scores_csv(scores, scores_path)

    # Enrich penalty explanations because they are not persisted in the CSV.
    post_info = {pp.post_id: pp for pp in preprocessed}
    events_by_id = {e.event_id: e for e in events}
    campaigns_by_id = {c.campaign_id: c for c in campaigns}
    enriched_scores: list[CampaignScore] = []
    for score in scores:
        campaign = campaigns_by_id.get(score.campaign_id)
        if campaign is None:
            enriched_scores.append(score)
            continue
        campaign_events = [
            events_by_id[eid] for eid in campaign.event_ids if eid in events_by_id
        ]
        fresh = score_campaign(
            campaign, campaign_events, post_info, tables, scoring_cfg
        )
        enriched_scores.append(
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
                calibrated_score=score.calibrated_score,
                null_percentile=score.null_percentile,
                empirical_p_value=score.empirical_p_value,
                suggested_decision=score.suggested_decision,
                crowd_penalty_explanation=fresh.crowd_penalty_explanation,
            )
        )

    audit_csv_path = args.output_dir / args.tier / "campaign_audit.csv"
    audit_html_path = args.output_dir / args.tier / "campaign_audit.html"
    write_campaign_audit_csv(
        enriched_scores, campaigns, events, posts, tables, reporting_cfg, audit_csv_path
    )
    write_campaign_audit_html(
        enriched_scores, campaigns, events, posts, tables, reporting_cfg, audit_html_path
    )
    write_run_manifest(
        args.output_dir / args.tier,
        args.tier,
        args.config,
        cfg.project.random_seed,
        posts,
        accounts,
        embeddings,
        [
            args.output_dir / args.tier / "candidate_edges.csv",
            args.output_dir / args.tier / "atomic_events.csv",
            args.output_dir / args.tier / "campaigns.csv",
            scores_path,
            args.output_dir / args.tier / "null_calibration_summary.json",
            audit_csv_path,
            audit_html_path,
        ],
    )
    logger.info("Wrote audit files to %s", args.output_dir / args.tier)
    return 0


def _print_results_summary(results_path: Path) -> None:
    """Print concise final-results summary."""
    with open(results_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    clusters = data.get("clusters", [])
    total = len(clusters)
    coordinated = sum(1 for c in clusters if c.get("is_coordinated"))
    logger.info("Wrote %d clusters to %s (%d coordinated)", total, results_path, coordinated)


def cmd_results(args: argparse.Namespace) -> int:
    """Run the full eval pipeline and write results.json."""
    if args.tier == "dev" and not args.allow_dev:
        logger.error(
            "results.json generation is intended for eval. Use --allow-dev for testing."
        )
        return 1

    cfg = config_module.load_config(args.config)
    scoring_cfg = _scoring_config(cfg)
    null_cfg = _null_model_config(cfg, None)
    reporting_cfg = _reporting_config(cfg)

    posts, accounts, embeddings, events, campaigns = _run_detection_pipeline(
        cfg, args.tier, args.output_dir
    )
    preprocessed = preprocess_posts(posts)
    tables = build_rarity_tables(preprocessed)
    post_info = {pp.post_id: pp for pp in preprocessed}

    scores = score_campaigns(campaigns, events, post_info, tables, scoring_cfg)
    calibrated, summary = run_null_model_calibration(
        campaigns,
        events,
        preprocessed,
        tables,
        scoring_cfg,
        null_cfg,
        tier=args.tier,
    )

    scores_path = args.output_dir / args.tier / "campaign_scores.csv"
    summary_path = args.output_dir / args.tier / "null_calibration_summary.json"
    audit_csv_path = args.output_dir / args.tier / "campaign_audit.csv"
    audit_html_path = args.output_dir / args.tier / "campaign_audit.html"

    write_campaign_scores_csv(calibrated, scores_path)
    write_null_calibration_summary(summary, summary_path)
    write_campaign_audit_csv(
        calibrated, campaigns, events, posts, tables, reporting_cfg, audit_csv_path
    )
    write_campaign_audit_html(
        calibrated, campaigns, events, posts, tables, reporting_cfg, audit_html_path
    )

    manual_review_cfg = _manual_review_config(cfg)
    results_path = write_results_json(
        calibrated, campaigns, posts, reporting_cfg, args.results, manual_review_cfg
    )

    valid, issues = validate_results_json(results_path, posts)
    for issue in issues:
        if issue["severity"] == "error":
            logger.error("Validation: %s", issue["message"])
        else:
            logger.warning("Validation: %s", issue["message"])
    if not valid:
        logger.error("results.json validation failed")
        return 1

    write_run_manifest(
        args.output_dir / args.tier,
        args.tier,
        args.config,
        cfg.project.random_seed,
        posts,
        accounts,
        embeddings,
        [
            args.output_dir / args.tier / "candidate_edges.csv",
            args.output_dir / args.tier / "atomic_events.csv",
            args.output_dir / args.tier / "campaigns.csv",
            scores_path,
            summary_path,
            audit_csv_path,
            audit_html_path,
            results_path,
        ],
        extra={"results_path": str(results_path)},
    )
    _print_results_summary(results_path)
    return 0


def cmd_validate_results(args: argparse.Namespace) -> int:
    """Validate a results.json file."""
    cfg = config_module.load_config(args.config)
    data_dir = _data_dir_for_tier(cfg, args.tier)
    posts, accounts, _ = load_tier(data_dir, dimension=cfg.data.embedding_dimension)

    valid, issues = validate_results_json(args.results, posts, accounts)
    for issue in issues:
        if issue["severity"] == "error":
            logger.error("Validation: %s", issue["message"])
        else:
            logger.warning("Validation: %s", issue["message"])
    if valid:
        logger.info("Validation passed for %s", args.results)
        return 0
    logger.error("Validation failed for %s", args.results)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    cfg = config_module.load_config(args.config)
    logging_config.setup_logging(cfg.logging.level, cfg.logging.format)

    command_map = {
        "profile": cmd_profile,
        "validate": cmd_validate,
        "validate-disjoint": cmd_validate_disjoint,
        "preprocess": cmd_preprocess,
        "candidates": cmd_candidates,
        "events": cmd_events,
        "campaigns": cmd_campaigns,
        "score": cmd_score,
        "calibrate": cmd_calibrate,
        "audit": cmd_audit,
        "results": cmd_results,
        "validate-results": cmd_validate_results,
    }

    return command_map[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
