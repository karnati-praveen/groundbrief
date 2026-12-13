"""Keeping Adzuna usage low: a disk cache of responses and a call budget.

The Adzuna key is on a test tier with very few calls, so two mechanisms sit in
front of every HTTP request (used by tools.AdzunaClient):

- ResponseCache saves each successful response to `.cache/adzuna/responses/`,
  keyed by country, title, where, max_days_old and page. The same query is then
  answered from disk at no cost, so repeat runs and demos make no API calls.
- CallTracker counts every real HTTP request (retries included), refuses
  requests once the per-run cap (config.ADZUNA_MAX_CALLS_PER_RUN) or the key's
  total quota (config.ADZUNA_TOTAL_QUOTA) is reached, prints a running total,
  and keeps the all-time total in `.cache/adzuna/usage.json` across runs.

Neither class ever sees or stores the API keys: cache files hold only the
query and Adzuna's JSON response.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


_REPLACE_ATTEMPTS = 5


def _atomic_write_json(path: Path, data: Any) -> None:
    """Write to a temp file, then rename: a crash never leaves half a file behind.

    On Windows the rename fails for a moment while a virus scanner or the search
    indexer has the target open, so it is retried briefly. Without this, a paid
    Adzuna response could go uncached and the next run would pay for it again.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    for attempt in range(1, _REPLACE_ATTEMPTS + 1):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS:
                raise
            time.sleep(0.05 * attempt)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40]


# ===========================================================================
# Response cache
# ===========================================================================
class ResponseCache:
    """One JSON file per Adzuna result page. Entries never expire: delete the
    files in the folder to force fresh data (that will cost API calls)."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)

    @staticmethod
    def make_key(*, country: str, title: str, where: str, max_days_old: int, page: int, page_size: int) -> dict[str, Any]:
        """Normalised query: 'Data  Analyst' and 'data analyst' share a cache entry.
        page_size is part of the key because it decides which postings a page holds
        (the client always asks for full pages of 50, so it rarely varies)."""
        return {
            "country": country.strip().lower(),
            "title": " ".join(title.lower().split()),
            "where": " ".join(where.lower().split()),
            "max_days_old": int(max_days_old),
            "page": int(page),
            "page_size": int(page_size),
        }

    def path_for(self, key: dict[str, Any]) -> Path:
        """Readable file name plus a short hash, so similar titles ('C++ dev' / 'C dev')
        can never collide: e.g. in_data-analyst_bangalore_30d_p1_3f2a9c01d4.json"""
        digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode("utf-8")).hexdigest()[:10]
        name = (
            f"{key['country']}_{_slug(key['title']) or 'any'}_{_slug(key['where']) or 'all'}"
            f"_{key['max_days_old']}d_p{key['page']}_{digest}.json"
        )
        return self.folder / name

    def get(self, key: dict[str, Any]) -> dict[str, Any] | None:
        """Cached entry {"key", "fetched_at", "response"} or None. A damaged file is a miss."""
        path = self.path_for(key)
        if not path.exists():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable cache file %s (%s)", path.name, exc)
            return None
        if not isinstance(entry, dict) or entry.get("key") != key or "response" not in entry:
            return None
        return entry

    def put(self, key: dict[str, Any], response: dict[str, Any], fetched_at: str) -> None:
        """Save a successful response. A failed write is logged, never raised:
        losing a cache entry must not lose the data we just paid a call for."""
        try:
            _atomic_write_json(self.path_for(key), {"key": key, "fetched_at": fetched_at, "response": response})
        except OSError as exc:
            logger.warning("Could not write Adzuna cache file: %s", exc)


# ===========================================================================
# Call budget and persistent counter
# ===========================================================================
class CallTracker:
    """Counts real Adzuna HTTP requests and enforces the limits.

    One tracker is created per run and shared by every request in that run.
    - max_calls_per_run: cap for this run (0 = cache only, None = unlimited).
    - total_quota: calls the key allows in total (None = not enforced).
    - usage_file: where the all-time total is kept (None = not persisted, used in tests).
    - report: how running totals are shown (the CLI passes `print`).
    """

    def __init__(
        self,
        *,
        max_calls_per_run: int | None = None,
        total_quota: int | None = None,
        usage_file: Path | None = None,
        report: Callable[[str], None] | None = None,
    ):
        self.max_calls_per_run = max_calls_per_run
        self.total_quota = total_quota
        self.usage_file = Path(usage_file) if usage_file else None
        self.report = report or logger.info
        self.calls_this_run = 0
        self.cache_hits_this_run = 0
        self.total_calls = self._load_total()

    # --- persistence -----------------------------------------------------------
    def _load_total(self) -> int:
        if not self.usage_file or not self.usage_file.exists():
            return 0
        try:
            return int(json.loads(self.usage_file.read_text(encoding="utf-8"))["real_calls_total"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Could not read %s (%s); counting Adzuna calls from 0", self.usage_file, exc)
            return 0

    def _save_total(self) -> None:
        if not self.usage_file:
            return
        try:
            _atomic_write_json(
                self.usage_file,
                {
                    "real_calls_total": self.total_calls,
                    "total_quota": self.total_quota,
                    "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "note": "Real (non-cached) Adzuna HTTP requests made by this project, retries included.",
                },
            )
        except OSError as exc:
            logger.warning("Could not update %s: %s", self.usage_file, exc)

    # --- limits ----------------------------------------------------------------
    @property
    def run_calls_left(self) -> int | None:
        if self.max_calls_per_run is None:
            return None
        return max(0, self.max_calls_per_run - self.calls_this_run)

    @property
    def quota_left(self) -> int | None:
        if self.total_quota is None:
            return None
        return max(0, self.total_quota - self.total_calls)

    def calls_left(self) -> int | None:
        """Calls this run may still make: the tighter of the two limits (None = unlimited)."""
        limits = [n for n in (self.run_calls_left, self.quota_left) if n is not None]
        return min(limits) if limits else None

    def can_call(self) -> bool:
        left = self.calls_left()
        return left is None or left > 0

    def refusal_reason(self) -> str:
        if self.max_calls_per_run == 0:
            return "cache-only mode: no Adzuna API calls allowed and this page is not cached"
        if self.run_calls_left == 0:
            return f"per-run limit of {self.max_calls_per_run} Adzuna calls reached (ADZUNA_MAX_CALLS_PER_RUN)"
        return (
            f"all {self.total_quota} calls of the Adzuna quota are used according to {self.usage_file} "
            "(ADZUNA_TOTAL_QUOTA; edit that file if your quota was reset)"
        )

    # --- recording ---------------------------------------------------------------
    def record_call(self, what: str) -> None:
        """Count a request BEFORE it is sent and save the total straight away, so the
        count is right even if the request fails or the program crashes."""
        self.calls_this_run += 1
        self.total_calls += 1
        self._save_total()
        cap = f"/{self.max_calls_per_run}" if self.max_calls_per_run is not None else ""
        self.report(f"[adzuna] API call {self.calls_this_run}{cap} this run | {self._total_text()} | {what}")

    def record_cache_hit(self, what: str) -> None:
        self.cache_hits_this_run += 1
        self.report(f"[adzuna] cache hit, no call used | {what}")

    # --- display -----------------------------------------------------------------
    def _total_text(self) -> str:
        if self.total_quota is None:
            return f"{self.total_calls} calls in total"
        return f"{self.total_calls} of {self.total_quota} used in total, {self.quota_left} left"

    def status_line(self) -> str:
        """Shown before a run starts."""
        if self.max_calls_per_run == 0:
            this_run = "This run is cache-only: it makes no API calls."
        elif self.calls_left() == 0:
            this_run = "No API calls are left, so only cached responses can be used."
        else:
            this_run = f"This run may make up to {self.calls_left()} calls; cached pages are free."
        return f"Adzuna usage so far: {self._total_text()}. {this_run}"

    def summary(self) -> str:
        """Shown after a run."""
        return (
            f"Adzuna this run: {self.calls_this_run} API call(s), {self.cache_hits_this_run} page(s) from cache. "
            f"Total: {self._total_text()}."
        )
