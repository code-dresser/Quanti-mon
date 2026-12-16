import threading
import time
from collections import OrderedDict, defaultdict, deque
from datetime import datetime, timezone

from fastapi import HTTPException

from app.config import (
    DAILY_REMASTER_CAP,
    IP_RATE_LIMIT_MAX,
    IP_RATE_LIMIT_WINDOW_S,
    SEED_CACHE_MAX,
)


class Guardrails:
    """Thread-safe per-IP rate limiter, daily OpenRouter cap, and LRU seed cache."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ip_buckets: dict[str, deque[float]] = defaultdict(deque)
        self._daily_date = self._today_utc()
        self._daily_remasters = 0
        self._cache: OrderedDict[tuple[str, bool], dict] = OrderedDict()

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def get_cached(self, seed_key: str, remaster: bool) -> dict | None:
        key = (seed_key, remaster)
        with self._lock:
            val = self._cache.get(key)
            if val is not None:
                self._cache.move_to_end(key)
                return {**val, "cached": True}
        return None

    def put_cached(self, seed_key: str, remaster: bool, payload: dict) -> None:
        key = (seed_key, remaster)
        with self._lock:
            self._cache[key] = payload
            self._cache.move_to_end(key)
            while len(self._cache) > SEED_CACHE_MAX:
                self._cache.popitem(last=False)

    def check_and_reserve(self, client_ip: str, uses_remaster: bool) -> None:
        now = time.monotonic()
        today = self._today_utc()

        with self._lock:
            # 1. Per-IP sliding window
            bucket = self._ip_buckets[client_ip]
            while bucket and (now - bucket[0]) > IP_RATE_LIMIT_WINDOW_S:
                bucket.popleft()
            if len(bucket) >= IP_RATE_LIMIT_MAX:
                raise HTTPException(
                    status_code=429,
                    detail="Your fishing line needs a short breather — wait a moment before casting again.",
                )

            # 2. Container-wide daily OpenRouter safety cap
            if today != self._daily_date:
                self._daily_date = today
                self._daily_remasters = 0
            if uses_remaster and self._daily_remasters >= DAILY_REMASTER_CAP:
                raise HTTPException(
                    status_code=429,
                    detail="Daily Quantum Sea remaster quota reached — check back after UTC midnight!",
                )

            bucket.append(now)
            if uses_remaster:
                self._daily_remasters += 1
