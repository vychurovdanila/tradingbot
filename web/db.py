"""SQLite data access layer for the ``botbybit.ru`` web portal.

Two collaborators live here:

* :class:`BotStatsReader` — a strictly read-only view over the live trading
  bot's SQLite state (opened in SQLite URI ``mode=ro``). Every method degrades
  gracefully to safe empty defaults when the file or the expected tables are
  absent, so the portal never crashes on a fresh deployment.
* :class:`WebUserStore` — the portal-owned read/write store for Telegram users
  (subscription expiry, deposit and per-user risk settings).

Both use the stdlib :mod:`sqlite3` module only (``AGENTS.md``).
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote

__all__ = ["BotStatsReader", "WebUserStore"]

# --- BotStatsReader ------------------------------------------------------
# Live-bot tables written by ``bot.app.execution.runner`` and
# ``bot.app.notifications.news_guard``.
_POSITIONS_TABLE: Final[str] = "open_positions"
_SEEN_NEWS_TABLE: Final[str] = "seen_news"

# Optional tables the live bot may add over time; the reader tolerates their
# absence and returns safe defaults when they are missing.
_CLOSED_TRADES_TABLE: Final[str] = "closed_trades"
_EQUITY_TABLE: Final[str] = "equity_snapshots"

# Default page size for the closed-trades listing.
_DEFAULT_TRADE_LIMIT: Final[int] = 50
_DEFAULT_NEWS_LIMIT: Final[int] = 20

# Safe empty defaults returned when the bot database is unavailable.
_EMPTY_SUMMARY: Final[dict[str, Any]] = {
    "equity": 0.0,
    "net_pnl": 0.0,
    "win_rate": 0.0,
    "profit_factor": 0.0,
    "total_trades": 0,
}


class BotStatsReader:
    """Read-only accessor for the live trading bot's SQLite state.

    The connection is opened with the SQLite URI ``file:<path>?mode=ro`` so the
    portal can never mutate trading state. When the file is missing or a query
    targets an absent table, the reader returns safe empty defaults instead of
    raising.
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path

    # --- connection ------------------------------------------------------
    def _connect(self) -> sqlite3.Connection | None:
        """Return a read-only connection, or ``None`` if the file is absent."""
        path = Path(self.db_path)
        if not path.exists():
            return None
        uri = f"file:{quote(str(path.resolve()))}?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True)
        except sqlite3.Error:
            return None
        conn.row_factory = sqlite3.Row
        return conn

    def _table_exists(self, conn: sqlite3.Connection, table: str) -> bool:
        """Return ``True`` when ``table`` exists in the connected database."""
        cursor = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table,),
        )
        return cursor.fetchone() is not None

    # --- summary ---------------------------------------------------------
    def get_summary(self) -> dict[str, Any]:
        """Return aggregate performance metrics for the portal dashboard.

        Keys: ``equity``, ``net_pnl``, ``win_rate``, ``profit_factor`` and
        ``total_trades``. Missing tables or an absent database yield the safe
        empty defaults in :data:`_EMPTY_SUMMARY`.
        """
        summary: dict[str, Any] = dict(_EMPTY_SUMMARY)
        conn = self._connect()
        if conn is None:
            return summary
        try:
            equity = self._read_equity(conn)
            if equity is not None:
                summary["equity"] = equity
            trades = self._read_closed_trades(conn, limit=None)
            if trades:
                summary.update(self._aggregate_trades(trades))
            summary["total_trades"] = len(trades)
        finally:
            conn.close()
        return summary

    def _read_equity(self, conn: sqlite3.Connection) -> float | None:
        """Return the latest equity snapshot, or ``None`` when unavailable."""
        if not self._table_exists(conn, _EQUITY_TABLE):
            return None
        try:
            cursor = conn.execute(
                f"SELECT equity FROM {_EQUITY_TABLE} ORDER BY rowid DESC LIMIT 1"
            )
        except sqlite3.Error:
            return None
        row = cursor.fetchone()
        if row is None:
            return None
        try:
            return float(row["equity"])
        except (TypeError, ValueError):
            return None

    def _read_closed_trades(
        self, conn: sqlite3.Connection, limit: int | None
    ) -> list[dict[str, Any]]:
        """Return closed trades (newest first), or ``[]`` when unavailable."""
        if not self._table_exists(conn, _CLOSED_TRADES_TABLE):
            return []
        sql = f"SELECT * FROM {_CLOSED_TRADES_TABLE} ORDER BY rowid DESC"
        params: tuple[Any, ...] = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (int(limit),)
        try:
            cursor = conn.execute(sql, params)
        except sqlite3.Error:
            return []
        return [dict(row) for row in cursor.fetchall()]

    @staticmethod
    def _aggregate_trades(trades: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute net PnL, win rate and profit factor from closed trades.

        A trade's realised PnL is read from the first available of ``pnl``,
        ``net_pnl`` or ``profit``. Profit factor is gross profit divided by the
        absolute gross loss; it is ``0.0`` when there are no losing trades.
        """
        pnls: list[float] = []
        for trade in trades:
            value = trade.get("pnl")
            if value is None:
                value = trade.get("net_pnl")
            if value is None:
                value = trade.get("profit")
            if value is None:
                continue
            try:
                pnls.append(float(value))
            except (TypeError, ValueError):
                continue

        total = len(pnls)
        net_pnl = sum(pnls) if pnls else 0.0
        wins = [p for p in pnls if p > 0.0]
        losses = [p for p in pnls if p < 0.0]
        win_rate = (len(wins) / total) if total else 0.0
        gross_profit = sum(wins)
        gross_loss = abs(sum(losses))
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0.0 else 0.0
        return {
            "net_pnl": net_pnl,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
        }

    # --- open positions --------------------------------------------------
    def get_open_positions(self) -> list[dict[str, Any]]:
        """Return the live bot's currently open positions (empty if none)."""
        conn = self._connect()
        if conn is None:
            return []
        try:
            if not self._table_exists(conn, _POSITIONS_TABLE):
                return []
            cursor = conn.execute(f"SELECT * FROM {_POSITIONS_TABLE}")
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error:
            return []
        finally:
            conn.close()

    # --- closed trades ---------------------------------------------------
    def get_closed_trades(self, limit: int = _DEFAULT_TRADE_LIMIT) -> list[dict[str, Any]]:
        """Return up to ``limit`` most recent closed trades (newest first)."""
        conn = self._connect()
        if conn is None:
            return []
        try:
            return self._read_closed_trades(conn, limit=limit)
        finally:
            conn.close()

    # --- news ------------------------------------------------------------
    def get_recent_news(self, limit: int = _DEFAULT_NEWS_LIMIT) -> list[dict[str, Any]]:
        """Return up to ``limit`` most recent deduplicated news alerts."""
        conn = self._connect()
        if conn is None:
            return []
        try:
            if not self._table_exists(conn, _SEEN_NEWS_TABLE):
                return []
            cursor = conn.execute(
                f"SELECT alert_id, created_at FROM {_SEEN_NEWS_TABLE} "
                "ORDER BY created_at DESC, rowid DESC LIMIT ?",
                (int(limit),),
            )
            return [dict(row) for row in cursor.fetchall()]
        except sqlite3.Error:
            return []
        finally:
            conn.close()


# --- WebUserStore --------------------------------------------------------
_USERS_TABLE: Final[str] = "users"
_CREATE_USERS_SQL: Final[str] = f"""
CREATE TABLE IF NOT EXISTS {_USERS_TABLE} (
    telegram_id INTEGER PRIMARY KEY,
    username TEXT,
    first_name TEXT,
    photo_url TEXT,
    sub_expires_at TEXT,
    deposit_usd REAL DEFAULT 1000.0,
    risk_pct REAL DEFAULT 2.0,
    created_at TEXT
)
"""

# Columns returned by :meth:`WebUserStore.list_users` and :meth:`get_user`.
_USER_COLUMNS: Final[tuple[str, ...]] = (
    "telegram_id",
    "username",
    "first_name",
    "photo_url",
    "sub_expires_at",
    "deposit_usd",
    "risk_pct",
    "created_at",
)


class WebUserStore:
    """Portal-owned read/write store for Telegram users.

    The store owns a single SQLite connection and creates the ``users`` table
    on first use. ``telegram_id`` is the primary key; ``sub_expires_at`` is an
    ISO-8601 UTC string (``None`` means no active subscription).
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        path = Path(db_path)
        if path.parent and str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_CREATE_USERS_SQL)
        self._conn.commit()

    # --- lifecycle -------------------------------------------------------
    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    # --- helpers ---------------------------------------------------------
    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        """Return ``row`` as a plain dict, or ``None`` when there is no row."""
        return dict(row) if row is not None else None

    # --- users -----------------------------------------------------------
    def upsert_user(
        self,
        telegram_id: int,
        username: str | None = None,
        first_name: str | None = None,
        photo_url: str | None = None,
    ) -> dict[str, Any]:
        """Insert or update a user from a Telegram Login Widget payload.

        Existing subscription, deposit and risk settings are preserved; only the
        Telegram profile fields are refreshed. ``created_at`` is set once, on the
        first insert. Returns the stored user row.
        """
        now_iso = datetime.now(UTC).isoformat()
        self._conn.execute(
            f"""
            INSERT INTO {_USERS_TABLE}
                (telegram_id, username, first_name, photo_url, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(telegram_id) DO UPDATE SET
                username = excluded.username,
                first_name = excluded.first_name,
                photo_url = excluded.photo_url
            """,
            (int(telegram_id), username, first_name, photo_url, now_iso),
        )
        self._conn.commit()
        user = self.get_user(int(telegram_id))
        assert user is not None  # guaranteed by the upsert above
        return user

    def get_user(self, telegram_id: int) -> dict[str, Any] | None:
        """Return the stored user row, or ``None`` when unknown."""
        cursor = self._conn.execute(
            f"SELECT {', '.join(_USER_COLUMNS)} FROM {_USERS_TABLE} "
            "WHERE telegram_id = ?",
            (int(telegram_id),),
        )
        return self._row_to_dict(cursor.fetchone())

    def update_settings(
        self,
        telegram_id: int,
        deposit_usd: float | None = None,
        risk_pct: float | None = None,
    ) -> dict[str, Any] | None:
        """Update a user's deposit and/or risk percentage.

        Only the provided fields are changed. Returns the updated row, or
        ``None`` when the user is unknown or no field was supplied.
        """
        assignments: list[str] = []
        params: list[Any] = []
        if deposit_usd is not None:
            assignments.append("deposit_usd = ?")
            params.append(float(deposit_usd))
        if risk_pct is not None:
            assignments.append("risk_pct = ?")
            params.append(float(risk_pct))
        if not assignments:
            return self.get_user(int(telegram_id))
        params.append(int(telegram_id))
        self._conn.execute(
            f"UPDATE {_USERS_TABLE} SET {', '.join(assignments)} "
            "WHERE telegram_id = ?",
            params,
        )
        self._conn.commit()
        return self.get_user(int(telegram_id))

    def grant_days(self, telegram_id: int, days: int) -> dict[str, Any] | None:
        """Extend a user's subscription by ``days`` from now (or from expiry).

        The new expiry is computed from the later of the current expiry and the
        current UTC time, so extending an active subscription never shortens it.
        Returns the updated row, or ``None`` when the user is unknown.
        """
        user = self.get_user(int(telegram_id))
        if user is None:
            return None
        now = datetime.now(UTC)
        base = now
        current = user.get("sub_expires_at")
        if current:
            try:
                parsed = datetime.fromisoformat(str(current))
            except ValueError:
                parsed = None
            if parsed is not None:
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=UTC)
                base = max(now, parsed)
        new_expiry = (base + timedelta(days=int(days))).isoformat()
        self._conn.execute(
            f"UPDATE {_USERS_TABLE} SET sub_expires_at = ? WHERE telegram_id = ?",
            (new_expiry, int(telegram_id)),
        )
        self._conn.commit()
        return self.get_user(int(telegram_id))

    def list_users(self) -> list[dict[str, Any]]:
        """Return every stored user row ordered by creation time (oldest first)."""
        cursor = self._conn.execute(
            f"SELECT {', '.join(_USER_COLUMNS)} FROM {_USERS_TABLE} "
            "ORDER BY created_at ASC, telegram_id ASC"
        )
        return [dict(row) for row in cursor.fetchall()]
