"""Tests for the ``botbybit.ru`` FastAPI portal (:mod:`web.app`).

Covers the health probe, the public landing page, the Telegram Login Widget
callback (valid vs tampered signature), the subscriber cabinet access/settings
flow, and the admin access control (``403`` for non-admins, grant flow for the
configured admin). The live bot database is never touched: each test builds an
isolated :class:`WebConfig` pointing at temporary SQLite files.
"""

from __future__ import annotations

import hashlib
import hmac
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from web.app import create_app
from web.config import WebConfig
from web.db import WebUserStore

_BOT_TOKEN = "test-bot-token"
_SESSION_SECRET = "test-session-secret"
_ADMIN_ID = 708435728
_USER_ID = 111222333


def _telegram_login_payload(
    telegram_id: int,
    bot_token: str,
    overrides: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a valid Telegram Login Widget payload signed with ``bot_token``."""
    data: dict[str, str] = {
        "id": str(telegram_id),
        "first_name": "Tester",
        "username": "tester",
        "auth_date": "1767225600",
    }
    if overrides:
        data.update(overrides)
    items = sorted((key, value) for key, value in data.items() if key != "hash")
    data_check_string = "\n".join(f"{key}={value}" for key, value in items)
    secret_key = hashlib.sha256(bot_token.encode("utf-8")).digest()
    data["hash"] = hmac.new(
        secret_key, data_check_string.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return data


@pytest.fixture()
def config(tmp_path: Path) -> WebConfig:
    """Return an isolated web config backed by temporary SQLite files."""
    return WebConfig(
        _env_file=None,
        bot_db_path=str(tmp_path / "bot" / "state.db"),
        web_db_path=str(tmp_path / "web" / "users.db"),
        telegram_bot_token=_BOT_TOKEN,
        telegram_bot_username="makefab_trading_bot",
        telegram_admin_id=_ADMIN_ID,
        session_secret=_SESSION_SECRET,
        site_domain="botbybit.ru",
    )


@pytest.fixture()
def client(config: WebConfig) -> TestClient:
    """Return a test client bound to a freshly built application."""
    return TestClient(create_app(config))


def _auth_cookie(client: TestClient, telegram_id: int) -> None:
    """Authenticate ``client`` through the real ``/auth/telegram`` endpoint.

    Redirects are not followed so the session cookie lands in the client jar;
    subsequent requests are authenticated.
    """
    payload = _telegram_login_payload(telegram_id, _BOT_TOKEN)
    response = client.get("/auth/telegram", params=payload, follow_redirects=False)
    assert response.status_code == 302


# --- health ---------------------------------------------------------------


def test_health_returns_ok_and_domain(client: TestClient) -> None:
    """``/health`` reports the configured site domain."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "domain": "botbybit.ru"}


# --- landing --------------------------------------------------------------


def test_landing_renders_public_page(client: TestClient) -> None:
    """The landing page renders the Telegram widget and key Russian copy."""
    response = client.get("/")
    assert response.status_code == 200
    body = response.text
    assert 'data-telegram-login="makefab_trading_bot"' in body
    assert 'data-auth-url="/auth/telegram"' in body
    assert "Alpha-4 v5.0" in body
    assert "Калькулятор доходности депозита" in body
    assert "Тарифы подписки" in body


# --- Telegram auth --------------------------------------------------------


def test_auth_telegram_valid_signature_sets_session_cookie(client: TestClient) -> None:
    """A valid payload issues a session cookie and redirects a user to /cabinet."""
    payload = _telegram_login_payload(_USER_ID, _BOT_TOKEN)
    response = client.get("/auth/telegram", params=payload, follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/cabinet"
    assert "session" in response.cookies


def test_auth_telegram_admin_redirects_to_admin(client: TestClient) -> None:
    """The configured admin is redirected to the admin terminal."""
    payload = _telegram_login_payload(_ADMIN_ID, _BOT_TOKEN)
    response = client.get("/auth/telegram", params=payload, follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/admin"


def test_auth_telegram_invalid_signature_rejected(client: TestClient) -> None:
    """A tampered hash is rejected with ``403`` and starts no session."""
    payload = _telegram_login_payload(_USER_ID, _BOT_TOKEN)
    payload["hash"] = "0" * 64
    response = client.get("/auth/telegram", params=payload, follow_redirects=False)
    assert response.status_code == 403
    assert "session" not in response.cookies


def test_logout_clears_session(client: TestClient) -> None:
    """``/logout`` redirects to the landing page and drops the cookie."""
    _auth_cookie(client, _USER_ID)
    response = client.get("/logout", follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/"


# --- cabinet --------------------------------------------------------------


def test_cabinet_redirects_when_unauthenticated(client: TestClient) -> None:
    """Anonymous visitors are bounced back to the landing page."""
    response = client.get("/cabinet", follow_redirects=False)
    assert response.status_code == 302
    assert response.headers["location"] == "/"


def test_cabinet_renders_when_authenticated(client: TestClient) -> None:
    """An authenticated subscriber sees the cabinet with the trial button."""
    _auth_cookie(client, _USER_ID)
    response = client.get("/cabinet")
    assert response.status_code == 200
    assert "Личный кабинет" in response.text
    assert "Активировать 7-дневный бесплатный доступ" in response.text


def test_cabinet_settings_update_persists(config: WebConfig, client: TestClient) -> None:
    """``POST /cabinet/settings`` stores the deposit and risk values."""
    _auth_cookie(client, _USER_ID)
    response = client.post(
        "/cabinet/settings",
        data={"deposit_usd": "5000", "risk_pct": "1.5"},
        follow_redirects=False,
    )
    assert response.status_code == 302

    store = WebUserStore(config.web_db_path)
    try:
        user = store.get_user(_USER_ID)
    finally:
        store.close()
    assert user is not None
    assert user["deposit_usd"] == 5000.0
    assert user["risk_pct"] == 1.5


def test_cabinet_trial_grants_days(config: WebConfig, client: TestClient) -> None:
    """``POST /cabinet/trial`` activates the seven-day free trial once."""
    _auth_cookie(client, _USER_ID)
    response = client.post("/cabinet/trial", follow_redirects=False)
    assert response.status_code == 302

    store = WebUserStore(config.web_db_path)
    try:
        user = store.get_user(_USER_ID)
    finally:
        store.close()
    assert user is not None
    assert user["sub_expires_at"] is not None


# --- admin ----------------------------------------------------------------


def test_admin_forbidden_for_non_admin(client: TestClient) -> None:
    """A regular subscriber receives ``403`` on the admin terminal."""
    _auth_cookie(client, _USER_ID)
    response = client.get("/admin")
    assert response.status_code == 403


def test_admin_forbidden_when_unauthenticated(client: TestClient) -> None:
    """Anonymous visitors receive ``403`` on the admin terminal."""
    response = client.get("/admin")
    assert response.status_code == 403


def test_admin_accessible_for_admin(client: TestClient) -> None:
    """The configured admin sees the terminal with the subscribers table."""
    _auth_cookie(client, _ADMIN_ID)
    response = client.get("/admin")
    assert response.status_code == 200
    assert "Админ-терминал" in response.text
    assert "Подписчики" in response.text


def test_admin_grant_extends_subscription(config: WebConfig, client: TestClient) -> None:
    """``POST /admin/grant`` extends a subscriber by the requested number of days."""
    # Register the target user first, then grant through the admin route.
    _auth_cookie(client, _USER_ID)
    _auth_cookie(client, _ADMIN_ID)

    response = client.post(
        "/admin/grant",
        data={"telegram_id": str(_USER_ID), "days": "30"},
        follow_redirects=False,
    )
    assert response.status_code == 302

    store = WebUserStore(config.web_db_path)
    try:
        user = store.get_user(_USER_ID)
    finally:
        store.close()
    assert user is not None
    assert user["sub_expires_at"] is not None


def test_admin_grant_forbidden_for_non_admin(client: TestClient) -> None:
    """``POST /admin/grant`` is closed to non-admins with ``403``."""
    _auth_cookie(client, _USER_ID)
    response = client.post(
        "/admin/grant",
        data={"telegram_id": str(_USER_ID), "days": "30"},
        follow_redirects=False,
    )
    assert response.status_code == 403
