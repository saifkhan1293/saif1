"""FastF1 on-disk cache configuration.

FastF1 requires an explicit cache directory to avoid re-downloading timing
data on every run. This module centralizes that setup so it only needs to
be called once per process.
"""

from __future__ import annotations

import logging
from pathlib import Path

import fastf1

from saif1.config import CACHE_DIR_ENV, CACHE_DIR_FROM_ENV, DEFAULT_CACHE_DIR
from saif1.exceptions import SAIF1Error

logger = logging.getLogger(__name__)

_cache_enabled = False


def enable_cache(cache_dir: Path | str = DEFAULT_CACHE_DIR) -> None:
    """Enable FastF1's on-disk cache, creating the directory if needed.

    Idempotent: safe to call multiple times (e.g. once per script and
    once per test) without side effects beyond the first call.
    """
    global _cache_enabled
    if _cache_enabled:
        return

    cache_path = Path(cache_dir)
    if CACHE_DIR_FROM_ENV and cache_path == DEFAULT_CACHE_DIR and not cache_path.is_dir():
        # An explicit override that points nowhere is almost certainly a typo or an unmounted drive. Creating
        # an empty cache there would silently turn every cached session into a network fetch - which, for
        # F1's live timing, now means an authentication failure, not just a slow download.
        raise SAIF1Error(
            f"{CACHE_DIR_ENV} points at {cache_path}, which does not exist. Mount or correct it; refusing to "
            f"create an empty cache there."
        )
    cache_path.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_path))
    _cache_enabled = True
    logger.info("FastF1 cache enabled at %s", cache_path)
