"""Source records removed for privacy (configs/excluded_sources.txt), skipped by every generator."""

from __future__ import annotations

from functools import lru_cache

from .paths import REPO_ROOT


@lru_cache(maxsize=1)
def excluded_sources() -> frozenset[str]:
    lines = (REPO_ROOT / "configs" / "excluded_sources.txt").read_text(encoding="utf-8").splitlines()
    return frozenset(s.strip() for s in lines if s.strip() and not s.startswith("#"))
