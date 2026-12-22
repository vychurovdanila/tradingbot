"""Telegram Login Widget verification and signed session cookies.

Two independent helpers live here, both built on the Python standard library
(``hmac`` + ``hashlib`` + ``base64`` + ``json``) so the portal adds no new
runtime dependency (``AGENTS.md``):

* :func:`verify_telegram_login` — validates the HMAC-SHA256 signature of a
  Telegram Login Widget payload against the bot token, per the official
  algorithm (https://core.telegram.org/widgets/login#checking-authorization).
* :func:`encode_session` / :func:`decode_session` — sign and verify a compact
  JSON session payload for the ``session`` cookie, with an embedded expiry so
  stale cookies are rejected.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any, Final

__all__ = [
    "SESSION_MAX_AGE_SECONDS",
    "decode_session",
    "encode_session",
    "verify_telegram_login",
]

# Default session lifetime (seconds): 7 days.
SESSION_MAX_AGE_SECONDS: Final[int] = 7 * 24 * 60 * 60

# Telegram Login Widget payload fields that are *not* part of the data-check
# string used to build the HMAC signature.
_TELEGRAM_NON_DATA_FIELDS: Final[frozenset[str]] = frozenset({"hash"})

# Fields excluded from the session signature (``sig`` carries the HMAC).
_SESSION_SIG_FIELD: Final[str] = "sig"


def _telegram_data_check_string(data: dict[str, str]) -> str:
    """Return the ``key=value`` data-check string for the Telegram payload.

    Keys are sorted alphabetically and joined with ``\\n``; the ``hash`` field
    is excluded, as required by the Login Widget specification.
    """
    items = sorted(
        (key, value)
        for key, value in data.items()
        if key not in _TELEGRAM_NON_DATA_FIELDS
    )
    return "\n".join(f"{key}={value}" for key, value in items)


def verify_telegram_login(data: dict[str, str], bot_token: str) -> bool:
    """Validate a Telegram Login Widget payload against ``bot_token``.

    Returns ``True`` only when the payload carries a ``hash`` whose HMAC-SHA256
    matches the recomputed signature. The comparison is constant-time. An empty
    ``bot_token`` or a missing ``hash`` always returns ``False``.
    """
    if not bot_token:
        return False
    received_hash = data.get("hash")
    if not received_hash:
        return False

    data_check_string = _telegram_data_check_string(data)
    secret_key = hashlib.sha256(bot_token.encode("utf-8")).digest()
    computed_hash = hmac.new(
        secret_key, data_check_string.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return hmac.compare_digest(computed_hash, received_hash)


# --- session cookies -----------------------------------------------------
def _b64_encode(raw: bytes) -> str:
    """Return URL-safe base64 (no padding) for ``raw``."""
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64_decode(text: str) -> bytes:
    """Decode URL-safe base64 ``text``, restoring stripped padding."""
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def _sign(payload_b64: str, secret: str) -> str:
    """Return the hex HMAC-SHA256 of ``payload_b64`` keyed by ``secret``."""
    return hmac.new(
        secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256
    ).hexdigest()


def encode_session(
    payload: dict[str, Any],
    secret: str,
    max_age: int = SESSION_MAX_AGE_SECONDS,
) -> str:
    """Sign ``payload`` into a compact ``<b64>.<sig>`` session cookie value.

    ``exp`` (Unix expiry) is injected into the payload before signing so
    :func:`decode_session` can reject stale cookies without server state.
    """
    body = dict(payload)
    body["exp"] = int(time.time()) + int(max_age)
    raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64_encode(raw)
    signature = _sign(payload_b64, secret)
    return f"{payload_b64}.{signature}"


def decode_session(cookie: str, secret: str) -> dict[str, Any] | None:
    """Verify and decode a session cookie produced by :func:`encode_session`.

    Returns the payload dict on success, or ``None`` when the cookie is
    malformed, the signature does not match, or the embedded ``exp`` has passed.
    """
    if not cookie or "." not in cookie:
        return None
    payload_b64, _, signature = cookie.partition(".")
    if not payload_b64 or not signature:
        return None
    expected = _sign(payload_b64, secret)
    if not hmac.compare_digest(expected, signature):
        return None
    try:
        raw = _b64_decode(payload_b64)
        payload = json.loads(raw.decode("utf-8"))
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    exp = payload.get("exp")
    if not isinstance(exp, int) or exp < int(time.time()):
        return None
    return payload
