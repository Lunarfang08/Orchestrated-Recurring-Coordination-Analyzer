"""Tests for preprocessing, fingerprints, artifact keys, and rarity tables."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from src.preprocessing import (
    RarityTables,
    build_artifact_keys,
    build_rarity_tables,
    build_text_fingerprints,
    preprocess_post,
    preprocess_posts,
    rarity_for_key,
)
from src.types import Post


def _make_post(
    post_id: str = "p_1",
    account_id: str = "acct_1",
    text: str = "Hello world",
    language: str = "English",
    hashtags: tuple[str, ...] = (),
    urls: tuple[str, ...] = (),
    mentions: tuple[str, ...] = (),
    reply_to_post_id: str | None = None,
    thread_id: str | None = None,
    quoted_post_id: str | None = None,
) -> Post:
    """Factory for a minimal Post."""
    return Post(
        post_id=post_id,
        account_id=account_id,
        created_at=datetime(2026, 3, 29, 12, 0, 0, tzinfo=timezone.utc),
        text=text,
        language=language,
        hashtags=hashtags,
        urls=urls,
        mentions=mentions,
        reply_to_post_id=reply_to_post_id,
        thread_id=thread_id,
        quoted_post_id=quoted_post_id,
        platform="twitter",
    )


def test_build_text_fingerprints_preserves_raw_and_lowercases() -> None:
    """Raw text is preserved and a lowercased variant is produced."""
    fp = build_text_fingerprints(
        text="Hello WORLD #Tag",
        urls=(),
        mentions=(),
    )
    assert fp.raw == "Hello WORLD #Tag"
    assert fp.lowercased == "hello world #tag"


def test_build_text_fingerprints_normalizes_whitespace() -> None:
    """Multiple whitespace characters are collapsed and edges stripped."""
    fp = build_text_fingerprints(
        text="  Hello   \n\t world  ",
        urls=(),
        mentions=(),
    )
    assert fp.whitespace_normalized == "Hello world"
    assert fp.mentions_replaced == "Hello world"
    assert fp.urls_replaced == "Hello world"


def test_build_text_fingerprints_replaces_mentions() -> None:
    """Known mentions are replaced with @USER."""
    fp = build_text_fingerprints(
        text="Hi @alice, meet @bob here",
        urls=(),
        mentions=("@alice", "@bob"),
    )
    assert fp.mentions_replaced == "Hi @USER, meet @USER here"


def test_build_text_fingerprints_avoids_partial_mention_replacement() -> None:
    """A short mention must not replace a prefix of a longer handle."""
    fp = build_text_fingerprints(
        text="@alice and @alice smith",
        urls=(),
        mentions=("@alice",),
    )
    assert fp.mentions_replaced == "@USER and @USER smith"


def test_build_text_fingerprints_replaces_urls() -> None:
    """Known URLs are replaced with URL."""
    fp = build_text_fingerprints(
        text="See http://example.com and lnk_12345.example for more",
        urls=("http://example.com", "lnk_12345.example"),
        mentions=(),
    )
    assert fp.urls_replaced == "See URL and URL for more"


def test_build_text_fingerprints_replaces_both_urls_and_mentions() -> None:
    """Mentions are replaced first, then URLs, with whitespace cleaned."""
    fp = build_text_fingerprints(
        text="@alice shared http://a.com",
        urls=("http://a.com",),
        mentions=("@alice",),
    )
    assert fp.urls_replaced == "@USER shared URL"


def test_build_artifact_keys_preserves_opaque_urls() -> None:
    """Opaque lnk_*.example URLs are kept as full tokens."""
    post = _make_post(urls=("lnk_35066176516264.example", "unrwausa.org/advocate"))
    artifacts = build_artifact_keys(post)
    assert "url_exact:lnk_35066176516264.example" in artifacts.urls
    assert "url_exact:unrwausa.org/advocate" in artifacts.urls


def test_build_artifact_keys_lowercases_hashtags() -> None:
    """Hashtags are lowercased in artifact keys."""
    post = _make_post(hashtags=("Gaza", "ZFE", "mixedCase"))
    artifacts = build_artifact_keys(post)
    assert set(artifacts.hashtags) == {
        "hashtag:gaza",
        "hashtag:zfe",
        "hashtag:mixedcase",
    }


def test_build_artifact_keys_includes_interaction_targets() -> None:
    """Reply, thread, and quote targets produce prefixed keys."""
    post = _make_post(
        reply_to_post_id="p_parent",
        thread_id="p_thread",
        quoted_post_id="p_quote",
    )
    artifacts = build_artifact_keys(post)
    assert artifacts.reply == "reply:p_parent"
    assert artifacts.thread == "thread:p_thread"
    assert artifacts.quote == "quote:p_quote"


def test_build_artifact_keys_avoids_reply_thread_double_count() -> None:
    """When reply_to_post_id == thread_id, only one key is kept."""
    post = _make_post(
        reply_to_post_id="p_same",
        thread_id="p_same",
    )
    artifacts = build_artifact_keys(post)
    assert artifacts.reply is None
    assert artifacts.thread == "thread:p_same"
    assert artifacts.all_keys.count("thread:p_same") == 1
    assert "reply:p_same" not in artifacts.all_keys


def test_build_artifact_keys_all_keys_unique() -> None:
    """Duplicate artifacts within a post should not duplicate all_keys."""
    post = _make_post(
        urls=("http://a.com",),
        hashtags=("tag",),
        mentions=("@alice",),
    )
    artifacts = build_artifact_keys(post)
    assert len(artifacts.all_keys) == len(set(artifacts.all_keys))


def test_preprocess_post_carries_metadata() -> None:
    """preprocess_post preserves IDs, timestamps, and language."""
    post = _make_post(post_id="p_42", account_id="acct_7", language="French")
    pp = preprocess_post(post)
    assert pp.post_id == "p_42"
    assert pp.account_id == "acct_7"
    assert pp.language == "French"
    assert pp.fingerprints.raw == post.text


def test_preprocess_posts_empty_list() -> None:
    """ preprocess_posts handles an empty input gracefully."""
    assert preprocess_posts([]) == []


def test_build_rarity_tables_computes_smoothed_idf() -> None:
    """Rarity follows log((1+N)/(1+df))."""
    posts = [
        _make_post(post_id="p_1", urls=("http://common.com",), hashtags=("tag",)),
        _make_post(post_id="p_2", urls=("http://common.com",), hashtags=("rare",)),
        _make_post(post_id="p_3", urls=("http://rare.com",), hashtags=("rare",)),
    ]
    preprocessed = preprocess_posts(posts)
    tables = build_rarity_tables(preprocessed)

    assert tables.total_posts == 3
    # common url appears in 2 posts
    common_url_rarity = tables.url["url_exact:http://common.com"]
    expected_common = np.log((1 + 3) / (1 + 2))
    assert np.isclose(common_url_rarity, expected_common)

    # rare url appears in 1 post
    rare_url_rarity = tables.url["url_exact:http://rare.com"]
    expected_rare = np.log((1 + 3) / (1 + 1))
    assert np.isclose(rare_url_rarity, expected_rare)

    # rarity should be ordered
    assert rare_url_rarity > common_url_rarity


def test_build_rarity_tables_per_type_combined_consistency() -> None:
    """Combined rarity matches the per-type tables for the same key."""
    posts = [
        _make_post(post_id="p_1", hashtags=("Tag",)),
        _make_post(post_id="p_2", hashtags=("Tag",)),
    ]
    preprocessed = preprocess_posts(posts)
    tables = build_rarity_tables(preprocessed)
    assert np.isclose(tables.hashtag["hashtag:tag"], tables.combined["hashtag:tag"])


def test_rarity_for_key_unknown_defaults_to_zero() -> None:
    """rarity_for_key returns 0.0 for unknown keys."""
    tables = RarityTables(
        total_posts=0,
        url={},
        hashtag={},
        mention={},
        reply={},
        thread={},
        quote={},
        combined={},
    )
    assert rarity_for_key(tables, "hashtag:unknown") == 0.0


def test_rarity_tables_order_common_low_rare_high() -> None:
    """Keys appearing in every post have near-zero rarity."""
    posts = [
        _make_post(post_id="p_1", hashtags=("universal",)),
        _make_post(post_id="p_2", hashtags=("universal",)),
    ]
    preprocessed = preprocess_posts(posts)
    tables = build_rarity_tables(preprocessed)
    universal_rarity = tables.hashtag["hashtag:universal"]
    assert np.isclose(universal_rarity, np.log((1 + 2) / (1 + 2)))
