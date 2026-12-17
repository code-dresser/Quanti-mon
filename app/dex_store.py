import base64
import re
import secrets
import shutil
import sqlite3
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
import json
from fastapi import HTTPException
from PIL import Image

from app.config import (
    DAILY_REMASTER_CAP,
    DATA_DIR,
    DEX_START_NUMBER,
    IP_RATE_LIMIT_MAX,
    IP_RATE_LIMIT_WINDOW_S,
    PENDING_TTL_S,
)
from app.schemas import CreatureLore, DexEntry, FishResponse, SpriteStages
from app.config import SEED_DEX_PATH, WEB_DIR


STAGES = ("raw", "crisp", "remastered")
_DEX_ID_RE = re.compile(r"^\d{3,5}$")
_commit_hook: Callable[[], None] | None = None


def set_commit_hook(fn: Callable[[], None]) -> None:
    """Registered by modal_app.py so writes flush cleanly to the Modal Volume."""
    global _commit_hook
    _commit_hook = fn


def _file_to_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _sprite_urls(dex_id: str) -> SpriteStages:
    return SpriteStages(
        raw=f"/api/sprites/raw/{dex_id}.png",
        crisp=f"/api/sprites/crisp/{dex_id}.png",
        remastered=f"/api/sprites/remastered/{dex_id}.png",
    )


class DexStore:
    def __init__(self, data_dir: Path = DATA_DIR) -> None:
        self.data_dir = data_dir
        self.db_path = data_dir / "dex.db"
        self.sprites_dir = data_dir / "sprites"
        self.pending_dir = data_dir / "pending"
        self._lock = threading.Lock()
        self._ip_buckets: dict[str, deque[float]] = defaultdict(deque)

        for stage in STAGES:
            (self.sprites_dir / stage).mkdir(parents=True, exist_ok=True)
        self.pending_dir.mkdir(parents=True, exist_ok=True)

        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15)
        conn.row_factory = sqlite3.Row
        # DELETE journal mode avoids -wal/-shm sidecar files on network volumes
        conn.execute("PRAGMA journal_mode=DELETE;")
        conn.execute("PRAGMA synchronous=FULL;")
        return conn

    def _commit_volume(self) -> None:
        if _commit_hook is not None:
            _commit_hook()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS creatures (
                    dex_number INTEGER PRIMARY KEY AUTOINCREMENT,
                    seed_hash TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    type TEXT NOT NULL,
                    habitat TEXT NOT NULL,
                    description TEXT NOT NULL,
                    has_remastered INTEGER NOT NULL DEFAULT 1,
                    created_utc TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS pending_catches (
                    token TEXT PRIMARY KEY,
                    seed_hash TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    type TEXT NOT NULL,
                    habitat TEXT NOT NULL,
                    description TEXT NOT NULL,
                    has_remastered INTEGER NOT NULL DEFAULT 1,
                    expires_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS daily_usage (
                    day TEXT PRIMARY KEY,
                    remasters INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            if SEED_DEX_PATH.exists():
                raw = json.loads(SEED_DEX_PATH.read_text(encoding="utf-8"))
                items = raw if isinstance(raw, list) else raw.get("creatures", [])
                for idx, item in enumerate(items, start=1):
                    num = int(item.get("dex_number") or item.get("dex_id") or item.get("id") or idx)
                    dex_id = f"{num:03d}"
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO creatures
                            (dex_number, seed_hash, name, type, habitat, description, has_remastered, created_utc)
                        VALUES (?, ?, ?, ?, ?, ?, 1, '2026-12-01T00:00:00+00:00')
                        """,
                        (
                            num,
                            f"static-{dex_id}",
                            item.get("name") or f"Quanti-mon {num}",
                            item.get("type") or "Normal",
                            item.get("habitat") or "starlight-meadow",
                            item.get("description") or "",
                        ),
                    )

            row = conn.execute(
                "SELECT seq FROM sqlite_sequence WHERE name = 'creatures'"
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO sqlite_sequence (name, seq) VALUES ('creatures', ?)",
                    (DEX_START_NUMBER,),
                )
            elif int(row["seq"]) < DEX_START_NUMBER:
                conn.execute(
                    "UPDATE sqlite_sequence SET seq = ? WHERE name = 'creatures'",
                    (DEX_START_NUMBER,),
                )
            conn.commit()
        self._commit_volume()

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def _prune_expired_locked(self, conn: sqlite3.Connection) -> None:
        now = time.time()
        expired = conn.execute(
            "SELECT token FROM pending_catches WHERE expires_at < ?", (now,)
        ).fetchall()
        for r in expired:
            shutil.rmtree(self.pending_dir / r["token"], ignore_errors=True)
        if expired:
            conn.execute("DELETE FROM pending_catches WHERE expires_at < ?", (now,))

    def check_and_reserve(self, client_ip: str, uses_remaster: bool) -> None:
        now_mono = time.monotonic()
        today = self._today_utc()

        with self._lock:
            # 1. Per-IP sliding window
            bucket = self._ip_buckets[client_ip]
            while bucket and (now_mono - bucket[0]) > IP_RATE_LIMIT_WINDOW_S:
                bucket.popleft()
            if len(bucket) >= IP_RATE_LIMIT_MAX:
                raise HTTPException(
                    status_code=429,
                    detail="Your fishing line needs a breather — wait a moment before casting again.",
                )

            # 2. Persistent daily OpenRouter cap
            if uses_remaster:
                with self._connect() as conn:
                    row = conn.execute(
                        "SELECT remasters FROM daily_usage WHERE day = ?", (today,)
                    ).fetchone()
                    used = int(row["remasters"]) if row else 0
                    if used >= DAILY_REMASTER_CAP:
                        raise HTTPException(
                            status_code=429,
                            detail="Daily Quantum Sea remaster quota reached — check back after UTC midnight!",
                        )
                    conn.execute(
                        """
                        INSERT INTO daily_usage (day, remasters) VALUES (?, 1)
                        ON CONFLICT(day) DO UPDATE SET remasters = remasters + 1
                        """,
                        (today,),
                    )
                    conn.commit()
                self._commit_volume()

            bucket.append(now_mono)

    def lookup_existing_seed(self, seed_hash: str) -> FishResponse | None:
        """If this seed was already registered or fished recently, return it without re-billing OpenRouter."""
        with self._lock, self._connect() as conn:
            self._prune_expired_locked(conn)
            conn.commit()

            reg = conn.execute(
                "SELECT * FROM creatures WHERE seed_hash = ?", (seed_hash,)
            ).fetchone()
            if reg is not None:
                dex_id = f"{int(reg['dex_number']):03d}"
                return FishResponse(
                    catch_token=None,
                    registered=True,
                    dex_number=int(reg["dex_number"]),
                    dex_id=dex_id,
                    name=reg["name"],
                    type=reg["type"],
                    habitat=reg["habitat"],
                    description=reg["description"],
                    sprites=_sprite_urls(dex_id),
                )

            pend = conn.execute(
                "SELECT * FROM pending_catches WHERE seed_hash = ?", (seed_hash,)
            ).fetchone()
            if pend is not None:
                pdir = self.pending_dir / pend["token"]
                raw_p, crisp_p, rem_p = pdir / "raw.png", pdir / "crisp.png", pdir / "remastered.png"
                if raw_p.exists() and crisp_p.exists():
                    return FishResponse(
                        catch_token=pend["token"],
                        registered=False,
                        dex_number=None,
                        dex_id=None,
                        name=pend["name"],
                        type=pend["type"],
                        habitat=pend["habitat"],
                        description=pend["description"],
                        sprites=SpriteStages(
                            raw=_file_to_data_uri(raw_p),
                            crisp=_file_to_data_uri(crisp_p),
                            remastered=_file_to_data_uri(rem_p) if rem_p.exists() else None,
                        ),
                    )
        return None

    def stage_pending_catch(
        self,
        seed_hash: str,
        lore: CreatureLore,
        raw_pil: Image.Image,
        crisp_pil: Image.Image,
        remastered_pil: Image.Image | None,
    ) -> FishResponse:
        token = secrets.token_urlsafe(12)
        pdir = self.pending_dir / token
        pdir.mkdir(parents=True, exist_ok=True)

        raw_path = pdir / "raw.png"
        crisp_path = pdir / "crisp.png"
        rem_path = pdir / "remastered.png"

        raw_pil.save(raw_path, format="PNG", optimize=True)
        crisp_pil.save(crisp_path, format="PNG", optimize=True)
        if remastered_pil is not None:
            remastered_pil.save(rem_path, format="PNG", optimize=True)

        expires_at = time.time() + PENDING_TTL_S

        with self._lock, self._connect() as conn:
            self._prune_expired_locked(conn)
            old = conn.execute(
                "SELECT token FROM pending_catches WHERE seed_hash = ?", (seed_hash,)
            ).fetchone()
            if old is not None:
                shutil.rmtree(self.pending_dir / old["token"], ignore_errors=True)
                conn.execute("DELETE FROM pending_catches WHERE seed_hash = ?", (seed_hash,))

            conn.execute(
                """
                INSERT INTO pending_catches
                    (token, seed_hash, name, type, habitat, description, has_remastered, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    token,
                    seed_hash,
                    lore.name,
                    lore.type,
                    lore.habitat,
                    lore.description,
                    1 if remastered_pil is not None else 0,
                    expires_at,
                ),
            )
            conn.commit()
        self._commit_volume()

        return FishResponse(
            catch_token=token,
            registered=False,
            dex_number=None,
            dex_id=None,
            name=lore.name,
            type=lore.type,
            habitat=lore.habitat,
            description=lore.description,
            sprites=SpriteStages(
                raw=_file_to_data_uri(raw_path),
                crisp=_file_to_data_uri(crisp_path),
                remastered=_file_to_data_uri(rem_path) if remastered_pil is not None else None,
            ),
        )

    def register_catch(self, catch_token: str) -> DexEntry:
        with self._lock, self._connect() as conn:
            pend = conn.execute(
                "SELECT * FROM pending_catches WHERE token = ?", (catch_token,)
            ).fetchone()
            if pend is None:
                raise HTTPException(
                    status_code=404,
                    detail="That catch expired or was already registered — cast your line again!",
                )

            # Safety check in case the same seed somehow raced into creatures
            existing = conn.execute(
                "SELECT * FROM creatures WHERE seed_hash = ?", (pend["seed_hash"],)
            ).fetchone()
            if existing is not None:
                dex_id = f"{int(existing['dex_number']):03d}"
                conn.execute("DELETE FROM pending_catches WHERE token = ?", (catch_token,))
                conn.commit()
                shutil.rmtree(self.pending_dir / catch_token, ignore_errors=True)
                self._commit_volume()
                return DexEntry(
                    dex_number=int(existing["dex_number"]),
                    dex_id=dex_id,
                    name=existing["name"],
                    type=existing["type"],
                    habitat=existing["habitat"],
                    description=existing["description"],
                    sprites=_sprite_urls(dex_id),
                )

            cur = conn.execute(
                """
                INSERT INTO creatures
                    (seed_hash, name, type, habitat, description, has_remastered, created_utc)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pend["seed_hash"],
                    pend["name"],
                    pend["type"],
                    pend["habitat"],
                    pend["description"],
                    int(pend["has_remastered"]),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            dex_number = int(cur.lastrowid)
            dex_id = f"{dex_number:03d}"

            pdir = self.pending_dir / catch_token
            for stage in STAGES:
                src = pdir / f"{stage}.png"
                if src.exists():
                    shutil.move(str(src), str(self.sprites_dir / stage / f"{dex_id}.png"))

            conn.execute("DELETE FROM pending_catches WHERE token = ?", (catch_token,))
            conn.commit()
            shutil.rmtree(pdir, ignore_errors=True)

        self._commit_volume()
        return DexEntry(
            dex_number=dex_number,
            dex_id=dex_id,
            name=pend["name"],
            type=pend["type"],
            habitat=pend["habitat"],
            description=pend["description"],
            sprites=_sprite_urls(dex_id),
        )

    def list_creatures(self) -> list[DexEntry]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM creatures ORDER BY dex_number ASC"
            ).fetchall()
        return [
            DexEntry(
                dex_number=int(r["dex_number"]),
                dex_id=f"{int(r['dex_number']):03d}",
                name=r["name"],
                type=r["type"],
                habitat=r["habitat"],
                description=r["description"],
                sprites=_sprite_urls(f"{int(r['dex_number']):03d}"),
            )
            for r in rows
        ]

    def get_sprite_path(self, stage: str, dex_id: str) -> Path:
        if stage not in STAGES or not _DEX_ID_RE.fullmatch(dex_id):
            raise HTTPException(status_code=404, detail="Sprite not found")
        candidates = [
            self.sprites_dir / stage / f"{dex_id}.png",
            WEB_DIR / "assets/sprites" / stage / f"{dex_id}.png",
        ]
        if stage == "remastered":
            candidates.extend([
                self.sprites_dir / "crisp" / f"{dex_id}.png",
                WEB_DIR / "assets/sprites/crisp" / f"{dex_id}.png",
            ])
        for path in candidates:
            if path.exists():
                return path
        raise HTTPException(status_code=404, detail="Sprite not found")
