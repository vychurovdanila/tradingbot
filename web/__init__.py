"""Web portal backend for ``botbybit.ru``.

Read-only data access layer (SQLite) plus Telegram Login Widget authentication
for the public Makefab trading-bot portal. Code, comments and docstrings are
English (``AGENTS.md``); user-facing UI text lives in the templates layer.

Modules
-------
* :mod:`web.config` — :class:`~web.config.WebConfig` validated settings.
* :mod:`web.db` — :class:`~web.db.BotStatsReader` and
  :class:`~web.db.WebUserStore`.
* :mod:`web.auth` — Telegram Login Widget verification and signed session
  cookies.
"""

from __future__ import annotations

__all__ = ["__version__"]

# Semantic version of the web portal backend package.
__version__ = "0.1.0"
