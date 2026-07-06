"""Configuration loading and dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ProjectConfig:
    """High-level project settings."""

    name: str
    random_seed: int


@dataclass(frozen=True)
class DataConfig:
    """Paths and constants for the input datasets."""

    dev_dir: Path
    eval_dir: Path
    posts_file: str
    accounts_file: str
    embeddings_file: str
    embedding_dimension: int


@dataclass(frozen=True)
class LoggingConfig:
    """Logging format and level."""

    level: str
    format: str


@dataclass(frozen=True)
class CandidateGenerationConfig:
    """Hyperparameters for candidate edge generation."""

    semantic_top_k: int
    semantic_min_cosine: float
    max_time_gap_hours: float
    min_shared_key_rarity: float
    max_edges_per_post: int
    score_weights: dict[str, float]
    rarity_reference: float
    max_evidence_types: int


@dataclass(frozen=True)
class EventDetectionConfig:
    """Hyperparameters for atomic event detection."""

    min_accounts: int
    max_duration_minutes: float
    min_evidence_types: int
    min_event_link_ratio: float
    min_edge_score: float
    crowd_thread_max_posts: int
    crowd_thread_semantic_min: float


@dataclass(frozen=True)
class CampaignDetectionConfig:
    """Hyperparameters for campaign-level merging."""

    min_recurrent_pairs: int
    core_overlap_threshold: float
    min_shared_rare_keys: int
    min_campaign_score: float


@dataclass(frozen=True)
class ScoringConfig:
    """Hyperparameters for final campaign scoring and decision rules."""

    score_scale: float
    weights: dict[str, float]
    semantic_min_reference: float
    semantic_high_reference: float
    rarity_reference: float
    tight_burst_minutes: float
    max_burst_minutes: float
    max_signal_types: int
    single_event_no_recurrence_penalty: float
    no_recurring_membership_penalty: float
    hashtag_only_penalty: float
    thread_or_reply_hub_penalty: float
    artifact_only_weak_semantic_penalty: float
    weak_semantic_threshold: float
    large_hub_key_count_threshold: int
    single_event_score_cap: float
    artifact_only_weak_semantic_cap: float
    hashtag_only_score_cap: float
    calibrated_score_threshold: float
    review_score_threshold: float
    high_confidence_min_accounts: int
    high_confidence_max_crowd_penalty: float


@dataclass(frozen=True)
class NullModelConfig:
    """Hyperparameters for null-model calibration."""

    permutations: int
    random_seed: int
    percentile_threshold: float
    time_bucket_hours: float
    use_timestamp_shift: bool
    use_account_permutation: bool
    calibrated_score_formula: str
    approximation_note: str


@dataclass(frozen=True)
class ReportingConfig:
    """Hyperparameters for audit reporting."""

    top_k_html: int
    sample_posts_per_campaign: int
    text_preview_chars: int
    max_results_clusters: int


@dataclass(frozen=True)
class ManualReviewConfig:
    """Post-hoc manual-review demotions encoded for reproducibility."""

    demoted_campaign_ids: tuple[str, ...]
    demoted_score_cap: float
    note: str


@dataclass(frozen=True)
class Config:
    """Top-level configuration object."""

    project: ProjectConfig
    data: DataConfig
    logging: LoggingConfig
    candidate_generation: CandidateGenerationConfig
    event_detection: EventDetectionConfig
    campaign_detection: CampaignDetectionConfig
    scoring: ScoringConfig | None = None
    null_model: NullModelConfig | None = None
    reporting: ReportingConfig | None = None
    manual_review: ManualReviewConfig | None = None


def _build_data_config(raw: dict[str, Any]) -> DataConfig:
    """Construct a ``DataConfig`` from a parsed YAML mapping."""
    return DataConfig(
        dev_dir=Path(raw["dev_dir"]),
        eval_dir=Path(raw["eval_dir"]),
        posts_file=raw["posts_file"],
        accounts_file=raw["accounts_file"],
        embeddings_file=raw["embeddings_file"],
        embedding_dimension=int(raw["embedding_dimension"]),
    )


def _build_candidate_generation_config(
    raw: dict[str, Any] | None,
) -> CandidateGenerationConfig:
    """Construct a ``CandidateGenerationConfig`` from a YAML mapping."""
    if raw is None:
        raw = {}
    weights_raw = raw.get(
        "score_weights",
        {"semantic": 0.35, "rarity": 0.25, "temporal": 0.20, "diversity": 0.20},
    )
    return CandidateGenerationConfig(
        semantic_top_k=int(raw.get("semantic_top_k", 50)),
        semantic_min_cosine=float(raw.get("semantic_min_cosine", 0.75)),
        max_time_gap_hours=float(raw.get("max_time_gap_hours", 24.0)),
        min_shared_key_rarity=float(raw.get("min_shared_key_rarity", 2.0)),
        max_edges_per_post=int(raw.get("max_edges_per_post", 100)),
        score_weights={
            "semantic": float(weights_raw.get("semantic", 0.35)),
            "rarity": float(weights_raw.get("rarity", 0.25)),
            "temporal": float(weights_raw.get("temporal", 0.20)),
            "diversity": float(weights_raw.get("diversity", 0.20)),
        },
        rarity_reference=float(raw.get("rarity_reference", 5.0)),
        max_evidence_types=int(raw.get("max_evidence_types", 7)),
    )


def _build_event_detection_config(
    raw: dict[str, Any] | None,
) -> EventDetectionConfig:
    """Construct an ``EventDetectionConfig`` from a YAML mapping."""
    if raw is None:
        raw = {}
    return EventDetectionConfig(
        min_accounts=int(raw.get("min_accounts", 3)),
        max_duration_minutes=float(raw.get("max_duration_minutes", 360.0)),
        min_evidence_types=int(raw.get("min_evidence_types", 2)),
        min_event_link_ratio=float(raw.get("min_event_link_ratio", 0.5)),
        min_edge_score=float(raw.get("min_edge_score", 0.3)),
        crowd_thread_max_posts=int(raw.get("crowd_thread_max_posts", 20)),
        crowd_thread_semantic_min=float(raw.get("crowd_thread_semantic_min", 0.6)),
    )


def _build_campaign_detection_config(
    raw: dict[str, Any] | None,
) -> CampaignDetectionConfig:
    """Construct a ``CampaignDetectionConfig`` from a YAML mapping."""
    if raw is None:
        raw = {}
    return CampaignDetectionConfig(
        min_recurrent_pairs=int(raw.get("min_recurrent_pairs", 2)),
        core_overlap_threshold=float(raw.get("core_overlap_threshold", 0.5)),
        min_shared_rare_keys=int(raw.get("min_shared_rare_keys", 2)),
        min_campaign_score=float(raw.get("min_campaign_score", 0.0)),
    )


def _build_scoring_config(raw: dict[str, Any] | None) -> ScoringConfig:
    """Construct a ``ScoringConfig`` from a YAML mapping."""
    if raw is None:
        raw = {}
    weights_raw = raw.get(
        "weights",
        {"semantic": 0.25, "temporal": 0.20, "rarity": 0.20, "recurrence": 0.25, "consistency": 0.10},
    )
    return ScoringConfig(
        score_scale=float(raw.get("score_scale", 100.0)),
        weights={
            "semantic": float(weights_raw.get("semantic", 0.25)),
            "temporal": float(weights_raw.get("temporal", 0.20)),
            "rarity": float(weights_raw.get("rarity", 0.20)),
            "recurrence": float(weights_raw.get("recurrence", 0.25)),
            "consistency": float(weights_raw.get("consistency", 0.10)),
        },
        semantic_min_reference=float(raw.get("semantic_min_reference", 0.60)),
        semantic_high_reference=float(raw.get("semantic_high_reference", 0.92)),
        rarity_reference=float(raw.get("rarity_reference", 5.0)),
        tight_burst_minutes=float(raw.get("tight_burst_minutes", 60.0)),
        max_burst_minutes=float(raw.get("max_burst_minutes", 360.0)),
        max_signal_types=int(raw.get("max_signal_types", 5)),
        single_event_no_recurrence_penalty=float(raw.get("single_event_no_recurrence_penalty", 18.0)),
        no_recurring_membership_penalty=float(raw.get("no_recurring_membership_penalty", 16.0)),
        hashtag_only_penalty=float(raw.get("hashtag_only_penalty", 35.0)),
        thread_or_reply_hub_penalty=float(raw.get("thread_or_reply_hub_penalty", 25.0)),
        artifact_only_weak_semantic_penalty=float(raw.get("artifact_only_weak_semantic_penalty", 25.0)),
        weak_semantic_threshold=float(raw.get("weak_semantic_threshold", 0.68)),
        large_hub_key_count_threshold=int(raw.get("large_hub_key_count_threshold", 20)),
        single_event_score_cap=float(raw.get("single_event_score_cap", 58.0)),
        artifact_only_weak_semantic_cap=float(raw.get("artifact_only_weak_semantic_cap", 35.0)),
        hashtag_only_score_cap=float(raw.get("hashtag_only_score_cap", 25.0)),
        calibrated_score_threshold=float(raw.get("calibrated_score_threshold", 60.0)),
        review_score_threshold=float(raw.get("review_score_threshold", 35.0)),
        high_confidence_min_accounts=int(raw.get("high_confidence_min_accounts", 3)),
        high_confidence_max_crowd_penalty=float(raw.get("high_confidence_max_crowd_penalty", 25.0)),
    )


def _build_null_model_config(raw: dict[str, Any] | None) -> NullModelConfig:
    """Construct a ``NullModelConfig`` from a YAML mapping."""
    if raw is None:
        raw = {}
    return NullModelConfig(
        permutations=int(raw.get("permutations", 20)),
        random_seed=int(raw.get("random_seed", 42)),
        percentile_threshold=float(raw.get("percentile_threshold", 99.0)),
        time_bucket_hours=float(raw.get("time_bucket_hours", 6.0)),
        use_timestamp_shift=bool(raw.get("use_timestamp_shift", True)),
        use_account_permutation=bool(raw.get("use_account_permutation", True)),
        calibrated_score_formula=str(raw.get("calibrated_score_formula", "preliminary_times_null_percentile")),
        approximation_note=str(
            raw.get(
                "approximation_note",
                "Calibration keeps detected campaign/event membership fixed and recomputes scoring components under timestamp-shift and conditional account-permutation perturbations. It is an efficient Phase-5 approximation, not a full statistical rerun of candidate/event/campaign detection.",
            )
        ),
    )


def _build_reporting_config(raw: dict[str, Any] | None) -> ReportingConfig:
    """Construct a ``ReportingConfig`` from a YAML mapping."""
    if raw is None:
        raw = {}
    return ReportingConfig(
        top_k_html=int(raw.get("top_k_html", 100)),
        sample_posts_per_campaign=int(raw.get("sample_posts_per_campaign", 5)),
        text_preview_chars=int(raw.get("text_preview_chars", 240)),
        max_results_clusters=int(raw.get("max_results_clusters", 100)),
    )


def _build_manual_review_config(raw: dict[str, Any] | None) -> ManualReviewConfig:
    """Construct a ``ManualReviewConfig`` from a YAML mapping."""
    if raw is None:
        raw = {}
    ids = raw.get("demoted_campaign_ids", [])
    return ManualReviewConfig(
        demoted_campaign_ids=tuple(str(x) for x in ids),
        demoted_score_cap=float(raw.get("demoted_score_cap", 0.49)),
        note=str(raw.get("note", "")),
    )


def _build_config(data: dict[str, Any]) -> Config:
    """Construct a ``Config`` from a parsed YAML document."""
    project_raw = data["project"]
    data_raw = data["data"]
    logging_raw = data["logging"]
    return Config(
        project=ProjectConfig(
            name=project_raw["name"],
            random_seed=int(project_raw["random_seed"]),
        ),
        data=_build_data_config(data_raw),
        logging=LoggingConfig(
            level=logging_raw["level"],
            format=logging_raw["format"],
        ),
        candidate_generation=_build_candidate_generation_config(
            data.get("candidate_generation")
        ),
        event_detection=_build_event_detection_config(data.get("event_detection")),
        campaign_detection=_build_campaign_detection_config(
            data.get("campaign_detection")
        ),
        scoring=_build_scoring_config(data.get("scoring")),
        null_model=_build_null_model_config(data.get("null_model")),
        reporting=_build_reporting_config(data.get("reporting")),
        manual_review=_build_manual_review_config(data.get("manual_review")),
    )


def load_config(path: Path | str) -> Config:
    """Load and validate a YAML configuration file.

    Args:
        path: Filesystem path to the YAML config file.

    Returns:
        A frozen ``Config`` dataclass.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If a required key is missing.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    required_top = {"project", "data", "logging"}
    missing = required_top - set(data.keys())
    if missing:
        raise ValueError(f"Config missing top-level sections: {sorted(missing)}")

    return _build_config(data)
