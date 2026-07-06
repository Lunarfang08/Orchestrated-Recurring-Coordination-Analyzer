"""Preprocessing: text fingerprints, artifact keys, and rarity tables."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import numpy as np

from .types import Post

logger = logging.getLogger(__name__)

_WHITESPACE_PATTERN = re.compile(r"\s+")


@dataclass(frozen=True)
class TextFingerprints:
    """Normalised text representations of a single post."""

    raw: str
    lowercased: str
    whitespace_normalized: str
    mentions_replaced: str
    urls_replaced: str


@dataclass(frozen=True)
class ArtifactKeys:
    """Interaction and content artifact keys extracted from a post.

    When ``reply_to_post_id`` equals ``thread_id``, only the thread key is
    retained so the same target is not double-counted.
    """

    urls: tuple[str, ...]
    hashtags: tuple[str, ...]
    mentions: tuple[str, ...]
    reply: str | None
    thread: str | None
    quote: str | None
    all_keys: tuple[str, ...]


@dataclass(frozen=True)
class PreprocessedPost:
    """A post together with its derived fingerprints and artifact keys."""

    post_id: str
    account_id: str
    created_at: datetime
    language: str
    fingerprints: TextFingerprints
    artifacts: ArtifactKeys


@dataclass(frozen=True)
class RarityTables:
    """Inverse-document-frequency style rarity scores per artifact type.

    Rarity is computed as ``log((1 + N) / (1 + df))`` where ``N`` is the
    total number of posts and ``df`` is the number of distinct posts that
    contain the key at least once.
    """

    total_posts: int
    url: dict[str, float]
    hashtag: dict[str, float]
    mention: dict[str, float]
    reply: dict[str, float]
    thread: dict[str, float]
    quote: dict[str, float]
    combined: dict[str, float]


def _whitespace_normalize(text: str) -> str:
    """Collapse runs of whitespace into a single space and strip edges."""
    return _WHITESPACE_PATTERN.sub(" ", text).strip()


def _replace_tokens(text: str, tokens: Iterable[str], replacement: str) -> str:
    """Replace whole tokens in ``text`` with ``replacement``.

    A token is recognised by a leading whitespace/string boundary and a
    trailing whitespace, punctuation, or string boundary. This avoids partial
    matches such as ``@user`` inside ``@username`` while still replacing
    ``@user`` in ``Hi @user,``.
    """
    result = text
    trailing_boundary = r"(?=[\s.,;:!?]|$)"
    for token in sorted(tokens, key=len, reverse=True):
        escaped = re.escape(token)
        pattern = rf"(?<!\S){escaped}{trailing_boundary}"
        result = re.sub(pattern, replacement, result)
    return result


def build_text_fingerprints(text: str, urls: Iterable[str], mentions: Iterable[str]) -> TextFingerprints:
    """Build all normalised text fingerprints for a post.

    Args:
        text: Original post text.
        urls: Full URLs known to appear in the post.
        mentions: Account mentions known to appear in the post.

    Returns:
        A ``TextFingerprints`` dataclass.
    """
    url_list = tuple(urls)
    mention_list = tuple(mentions)

    lowercased = text.lower()
    whitespace_normalized = _whitespace_normalize(text)
    mentions_replaced = _replace_tokens(text, mention_list, "@USER")
    urls_replaced = _replace_tokens(mentions_replaced, url_list, "URL")

    return TextFingerprints(
        raw=text,
        lowercased=lowercased,
        whitespace_normalized=whitespace_normalized,
        mentions_replaced=_whitespace_normalize(mentions_replaced),
        urls_replaced=_whitespace_normalize(urls_replaced),
    )


def _build_url_keys(urls: Iterable[str]) -> tuple[str, ...]:
    """Return ``url_exact:<full_url>`` keys, preserving opaque link tokens."""
    return tuple(f"url_exact:{url}" for url in urls)


def _build_hashtag_keys(hashtags: Iterable[str]) -> tuple[str, ...]:
    """Return ``hashtag:<lowercase>`` keys."""
    return tuple(f"hashtag:{tag.lower()}" for tag in hashtags)


def _build_mention_keys(mentions: Iterable[str]) -> tuple[str, ...]:
    """Return ``mention:<handle>`` keys."""
    return tuple(f"mention:{handle}" for handle in mentions)


def build_artifact_keys(post: Post) -> ArtifactKeys:
    """Extract artifact keys from a post, preventing reply/thread double-counts.

    Args:
        post: Source post.

    Returns:
        ``ArtifactKeys`` with deduplicated interaction targets.
    """
    url_keys = _build_url_keys(post.urls)
    hashtag_keys = _build_hashtag_keys(post.hashtags)
    mention_keys = _build_mention_keys(post.mentions)

    # Count reply and thread as a single target when they are identical.
    same_target = (
        post.reply_to_post_id is not None
        and post.thread_id is not None
        and post.reply_to_post_id == post.thread_id
    )
    reply_key = f"reply:{post.reply_to_post_id}" if post.reply_to_post_id else None
    thread_key = f"thread:{post.thread_id}" if post.thread_id else None
    if same_target:
        reply_key = None

    quote_key = f"quote:{post.quoted_post_id}" if post.quoted_post_id else None

    all_keys_list: list[str] = [
        *url_keys,
        *hashtag_keys,
        *mention_keys,
    ]
    if reply_key:
        all_keys_list.append(reply_key)
    if thread_key:
        all_keys_list.append(thread_key)
    if quote_key:
        all_keys_list.append(quote_key)

    return ArtifactKeys(
        urls=url_keys,
        hashtags=hashtag_keys,
        mentions=mention_keys,
        reply=reply_key,
        thread=thread_key,
        quote=quote_key,
        all_keys=tuple(all_keys_list),
    )


def preprocess_post(post: Post) -> PreprocessedPost:
    """Convert a ``Post`` into a ``PreprocessedPost``."""
    fingerprints = build_text_fingerprints(
        text=post.text,
        urls=post.urls,
        mentions=post.mentions,
    )
    artifacts = build_artifact_keys(post)
    return PreprocessedPost(
        post_id=post.post_id,
        account_id=post.account_id,
        created_at=post.created_at,
        language=post.language,
        fingerprints=fingerprints,
        artifacts=artifacts,
    )


def preprocess_posts(posts: Iterable[Post]) -> list[PreprocessedPost]:
    """Preprocess a collection of posts."""
    logger.info("Preprocessing %d posts", len(posts) if hasattr(posts, "__len__") else "?")
    result = [preprocess_post(post) for post in posts]
    logger.info("Preprocessed %d posts", len(result))
    return result


def _document_frequencies(
    preprocessed: Iterable[PreprocessedPost],
    extractor,
) -> dict[str, int]:
    """Count how many distinct posts contain each extracted key."""
    counts: dict[str, int] = {}
    for pp in preprocessed:
        seen: set[str] = set()
        for key in extractor(pp):
            if key not in seen:
                counts[key] = counts.get(key, 0) + 1
                seen.add(key)
    return counts


def _compute_rarity(df: dict[str, int], total_posts: int) -> dict[str, float]:
    """Apply smoothed IDF rarity to a document-frequency map."""
    return {
        key: float(np.log((1 + total_posts) / (1 + frequency)))
        for key, frequency in df.items()
    }


def build_rarity_tables(preprocessed: Iterable[PreprocessedPost]) -> RarityTables:
    """Build rarity tables from preprocessed posts.

    Rarity increases as a key appears in fewer posts. Keys that appear in
    every post receive a rarity near zero.
    """
    preprocessed_list = list(preprocessed)
    total_posts = len(preprocessed_list)

    url_df = _document_frequencies(preprocessed_list, lambda pp: pp.artifacts.urls)
    hashtag_df = _document_frequencies(preprocessed_list, lambda pp: pp.artifacts.hashtags)
    mention_df = _document_frequencies(preprocessed_list, lambda pp: pp.artifacts.mentions)

    reply_df: dict[str, int] = {}
    thread_df: dict[str, int] = {}
    quote_df: dict[str, int] = {}
    for pp in preprocessed_list:
        if pp.artifacts.reply:
            reply_df[pp.artifacts.reply] = reply_df.get(pp.artifacts.reply, 0) + 1
        if pp.artifacts.thread:
            thread_df[pp.artifacts.thread] = thread_df.get(pp.artifacts.thread, 0) + 1
        if pp.artifacts.quote:
            quote_df[pp.artifacts.quote] = quote_df.get(pp.artifacts.quote, 0) + 1

    combined_df: dict[str, int] = {}
    for pp in preprocessed_list:
        seen: set[str] = set()
        for key in pp.artifacts.all_keys:
            if key not in seen:
                combined_df[key] = combined_df.get(key, 0) + 1
                seen.add(key)

    logger.info(
        "Rarity tables: %d urls, %d hashtags, %d mentions, "
        "%d replies, %d threads, %d quotes, %d combined keys",
        len(url_df),
        len(hashtag_df),
        len(mention_df),
        len(reply_df),
        len(thread_df),
        len(quote_df),
        len(combined_df),
    )

    return RarityTables(
        total_posts=total_posts,
        url=_compute_rarity(url_df, total_posts),
        hashtag=_compute_rarity(hashtag_df, total_posts),
        mention=_compute_rarity(mention_df, total_posts),
        reply=_compute_rarity(reply_df, total_posts),
        thread=_compute_rarity(thread_df, total_posts),
        quote=_compute_rarity(quote_df, total_posts),
        combined=_compute_rarity(combined_df, total_posts),
    )


def rarity_for_key(tables: RarityTables, key: str) -> float:
    """Return the rarity of a key, defaulting to zero when unknown."""
    return tables.combined.get(key, 0.0)
