"""Centralised logging configuration."""

from __future__ import annotations

import logging
import sys


def setup_logging(level: str = "INFO", fmt: str | None = None) -> None:
    """Configure the root logger to write structured messages to stdout.

    Args:
        level: Minimum log level (default ``INFO``).
        fmt: Log record format. If ``None``, a sensible default is used.
    """
    if fmt is None:
        fmt = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    # On Windows the default console encoding may not support the full
    # multilingual text being logged. Reconfigure stdout to use UTF-8 with
    # replacement characters so logging never crashes the process.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, OSError):
        pass

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=fmt,
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )
