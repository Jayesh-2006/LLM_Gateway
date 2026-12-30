import asyncio
from datetime import date, timedelta
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from llm_gateway.admin_web import SESSION_COOKIE_NAME
from llm_gateway.config import Deployment, Pricing, Settings
from llm_gateway.contracts import ChatRequest
from llm_gateway.main import create_app
from llm_gateway.security.auth import generate_api_key, hash_api_key
from llm_gateway.storage import accounting as usage_accounting
from llm_gateway.storage.database import create_database_engine, create_session_factory
from llm_gateway.storage.models import ApiKey, UsageAttempt
from test_auth import admin_command, authenticate, bearer

ADMIN_TOKEN = "synthetic-admin-token-for-tests-12345"
GRAFANA_URL = "http://127.0.0.1:3000/d/llm-gateway/llm-gateway"
GROQ = "groq/llama-3.1-8b-instant"
OUTPUT_ONLY_PRICE = {"input_microusd_per_million": 0, "output_microusd_per_million": 1_000_000}


def _client(app, *, base_url="http://127.0.0.1:8000", peer="127.0.0.1"):
    return TestClient(app, base_url=base_url, client=(peer, 50000))


def _login(http, token=ADMIN_TOKEN, headers=None):
    response = http.post("/admin/api/login", json={"token": token}, headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert data["authenticated"] is True
    assert data["csrf_token"]
    return response, data["csrf_token"]


def _assert_security_headers(response):
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    csp = response.headers["content-security-policy"]
    assert "script-src 'self'" in csp
    assert "frame-ancestors 'none'" in csp


@pytest.mark.parametrize("token", ["short", "has whitespace here 1234", "non-ascii-\u00e9-token-123456"])
def test_admin_token_validation_rejects_weak_or_invalid_values(token):
    with pytest.raises(ValidationError) as error:
        Settings(admin_token=token, _env_file=None)
    assert token not in str(error.value)


@pytest.mark.parametrize("url", [
    "javascript:alert(1)",
    "ftp://127.0.0.1:3000/d/llm-gateway",
    "http://admin:secret-pass@127.0.0.1:3000/d/llm-gateway",
    "http://127.0.0.1:notaport/d/llm-gateway",
    "http://127.0.0.1:3000/d/llm-gateway\nHeader: evil",
])
def test_grafana_url_validation_rejects_unsafe_urls(url):
    with pytest.raises(ValidationError) as error:
        Settings(grafana_url=url, _env_file=None)
    assert "secret-pass" not in str(error.value)


def test_admin_disabled_fails_closed(monkeypatch):
    monkeypatch.delenv("LLM_GATEWAY_ADMIN_TOKEN", raising=False)
    monkeypatch.delenv("LLM_GATEWAY_ADMIN_ALLOW_REMOTE", raising=False)
    with _client(create_app()) as http:
        html = http.get("/admin")
        assert html.status_code == 200
        _assert_security_headers(html)
        session = http.get("/admin/api/session")
        assert session.status_code == 200
        assert session.json() == {"configured": False, "authenticated": False, "csrf_token": None}
        login = http.post("/admin/api/login", json={"token": ADMIN_TOKEN})
        assert login.status_code == 503
        assert login.json()["error"]["code"] == "admin_disabled"
        overview = http.get("/admin/api/overview")
        assert overview.status_code == 503
        assert overview.json()["error"]["code"] == "admin_disabled"


def test_admin_static_assets_have_no_inline_code_or_inner_html(monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_ADMIN_TOKEN", ADMIN_TOKEN)
    with _client(create_app()) as http:
        for path, content_type in (
            ("/admin", "text/html"),
            ("/admin/", "text/html"),
            ("/admin/assets/app.css", "text/css"),
            ("/admin/assets/app.js", "application/javascript"),
        ):
            response = http.get(path)
            assert response.status_code == 200
            assert content_type in response.headers["content-type"]
            _assert_security_headers(response)
        js = http.get("/admin/assets/app.js").text
        assert "innerHTML" not in js
        assert "outerHTML" not in js
        assert "insertAdjacentHTML" not in js
        assert "localStorage" not in js
        assert "sessionStorage" not in js
        html = http.get("/admin").text
        assert "onclick=" not in html
        assert "<style" not in html


def test_admin_local_only_by_default_and_explicit_remote_opt_in(monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("LLM_GATEWAY_ADMIN_ALLOW_REMOTE", "false")
    app = create_app()
    with _client(app, peer="203.0.113.10") as remote:
        response = remote.get("/admin", headers={"X-Forwarded-For": "127.0.0.1"})
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "admin_forbidden"
        assert remote.get("/admin/api/session").status_code == 403
    with _client(app, base_url="http://evil.example:8000", peer="127.0.0.1") as rebound:
        response = rebound.get("/admin/api/session")
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "admin_forbidden"

    monkeypatch.setenv("LLM_GATEWAY_ADMIN_ALLOW_REMOTE", "true")
    monkeypatch.setenv("LLM_GATEWAY_ADMIN_COOKIE_SECURE", "true")
    with _client(create_app(), base_url="http://admin.example:8000", peer="203.0.113.10") as remote:
        session = remote.get("/admin/api/session")
        assert session.status_code == 200
        assert session.json()["configured"] is True
        login = remote.post("/admin/api/login", json={"token": ADMIN_TOKEN})
        assert login.status_code == 200
        cookie = login.headers["set-cookie"]
        assert "HttpOnly" in cookie
        assert "SameSite=strict" in cookie
        assert "Path=/admin" in cookie
        assert "Secure" in cookie


def test_admin_auth_separation_csrf_origin_and_throttle(monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("LLM_GATEWAY_ADMIN_ALLOW_REMOTE", "false")
    with _client(create_app()) as http:
        client_key = generate_api_key()
        assert http.get("/admin/api/overview", headers=bearer(client_key)).status_code == 401

        bad_origin = http.post(
            "/admin/api/login",
            json={"token": ADMIN_TOKEN},
            headers={"Origin": "https://evil.example"},
        )
        assert bad_origin.status_code == 403
        assert bad_origin.json()["error"]["code"] == "cross_site_blocked"

        bad_type = http.post(
            "/admin/api/login",
            content="token=" + ADMIN_TOKEN,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        assert bad_type.status_code == 400

        bad_shape = http.post("/admin/api/login", json={"token": 12345, "extra": "secret-val"})
        assert bad_shape.status_code == 400
        assert "secret-val" not in bad_shape.text

        login, csrf = _login(http)
        cookie = login.headers["set-cookie"]
        assert "HttpOnly" in cookie
        assert "SameSite=strict" in cookie
        assert "Path=/admin" in cookie

        assert http.post("/admin/api/clients", json={"name": "No CSRF"}).status_code == 403
        assert http.post(
            "/admin/api/clients",
            json={"name": "Wrong CSRF"},
            headers={"X-CSRF-Token": "wrong"},
        ).status_code == 403
        assert http.post(
            "/admin/api/clients",
            json={"name": "Cross Origin"},
            headers={"X-CSRF-Token": csrf, "Origin": "http://127.0.0.1:9999"},
        ).status_code == 403
        assert http.post(
            "/admin/api/logout",
            headers={"X-CSRF-Token": csrf, "Sec-Fetch-Site": "cross-site"},
        ).status_code == 403

        logout = http.post("/admin/api/logout", headers={"X-CSRF-Token": csrf})
        assert logout.status_code == 200
        assert http.get("/admin/api/overview").status_code == 401

        for _ in range(10):
            wrong = http.post("/admin/api/login", json={"token": "wrong-attempt-secret"})
            assert wrong.status_code == 401
            assert "wrong-attempt-secret" not in wrong.text
            assert ADMIN_TOKEN not in wrong.text
        throttled = http.post("/admin/api/login", json={"token": ADMIN_TOKEN})
        assert throttled.status_code == 429
        assert throttled.json()["error"]["code"] == "admin_rate_limited"
        assert int(throttled.headers["retry-after"]) >= 1


def test_admin_token_cannot_authenticate_gateway_chat_route(postgres_settings, monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_ADMIN_TOKEN", ADMIN_TOKEN)
    with _client(create_app()) as http:
        response = http.post(
            "/v1/chat/completions",
            headers=bearer(ADMIN_TOKEN),
            json={"model": "gateway-default", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "invalid_api_key"


def test_admin_dashboard_end_to_end_operations_and_accounting(postgres_settings, monkeypatch, capsys):
    monkeypatch.setenv("LLM_GATEWAY_ADMIN_TOKEN", ADMIN_TOKEN)
    monkeypatch.setenv("LLM_GATEWAY_GRAFANA_URL", GRAFANA_URL)
    app = create_app()
    with _client(app) as http:
        _, csrf = _login(http)
        headers = {"X-CSRF-Token": csrf}

        initial = http.get("/admin/api/overview")
        assert initial.status_code == 200
        assert initial.json()["grafana_url"] == GRAFANA_URL

        name = f"<script>alert(1)</script> {uuid4().hex[:8]}"
        created = http.post(
            "/admin/api/clients",
            json={"name": name, "rpm": 120, "burst": 20, "monthly_usd": "100000.000001234567"},
            headers=headers,
        )
        assert created.status_code == 201
        client_id = created.json()["client_id"]
        assert created.json()["monthly_budget_usd"] == "100000.000001234567"
        assert created.json()["monthly_budget_picousd"] == "100000000001234567"

        bad_client = http.post(
            "/admin/api/clients",
            json={"name": "Bad", "rpm": 0, "burst": 10},
            headers=headers,
        )
        assert bad_client.status_code == 400

        issued = http.post(f"/admin/api/clients/{client_id}/keys", headers=headers)
        assert issued.status_code == 201
        key_id = issued.json()["key_id"]
        plaintext = issued.json()["api_key"]
        assert plaintext.startswith("gw_")
        assert issued.headers["cache-control"] == "no-store"

        overview = http.get("/admin/api/overview")
        assert overview.status_code == 200
        assert plaintext not in overview.text
        assert hash_api_key(plaintext) not in overview.text

        key_row = next(item for item in overview.json()["keys"] if item["key_id"] == key_id)
        assert set(key_row.keys()) == {"key_id", "client_id", "client_name", "created_at", "revoked_at", "revoked"}
        assert key_row["revoked"] is False

        async def verify_stored_hash():
            engine = create_database_engine(Settings())
            try:
                async with create_session_factory(engine)() as session:
                    stored = await session.get(ApiKey, key_id)
                    assert stored is not None and stored.key_hash == hash_api_key(plaintext)
            finally:
                await engine.dispose()

        asyncio.run(verify_stored_hash())

        assert authenticate(bearer(plaintext)).id == client_id
        with _client(app) as unauth:
            assert unauth.get("/admin/api/overview", headers=bearer(plaintext)).status_code == 401

        bad_budget = http.put(
            f"/admin/api/clients/{client_id}/budget",
            json={"monthly_usd": "-5"},
            headers=headers,
        )
        assert bad_budget.status_code == 400

        updated_budget = http.put(
            f"/admin/api/clients/{client_id}/budget",
            json={"monthly_usd": "0.000005"},
            headers=headers,
        )
        assert updated_budget.status_code == 200
        assert updated_budget.json()["monthly_budget_picousd"] == "5000000"
        assert updated_budget.json()["monthly_budget_usd"] == "0.000005"

        jan_period = date(2026, 1, 1)
        deployment = Deployment(name="primary", model=GROQ, base_url="http://127.0.0.1:9000/v1")
        price = Pricing(**OUTPUT_ONLY_PRICE)
        body = ChatRequest.model_validate({
            "model": "gateway-default",
            "messages": [{"role": "user", "content": "synthetic"}],
            "max_tokens": 2,
        })

        async def seed_usage():
            engine = create_database_engine(Settings())
            sessions = create_session_factory(engine)
            try:
                monkeypatch.setattr(usage_accounting, "current_budget_period", lambda: jan_period)
                r1 = uuid4().hex
                a1 = usage_accounting.Accounting(sessions, client_id, r1)
                first = await a1.reserve(deployment, price, body, attempt_id=f"{r1}-1")
                await a1.settle(
                    first,
                    dispatched=True,
                    usage={"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
                    outcome="success",
                    error_code=None,
                    confirmed_unbilled=False,
                )
                r2 = uuid4().hex
                a2 = usage_accounting.Accounting(sessions, client_id, r2)
                await a2.reserve(deployment, price, body, attempt_id=f"{r2}-1")
            finally:
                await engine.dispose()

        asyncio.run(seed_usage())

        assert (
            http.put(f"/admin/api/clients/{client_id}/budget", json={"monthly_usd": "unlimited"}, headers=headers)
            .status_code == 200
        )

        async def seed_unbounded_attempt():
            engine = create_database_engine(Settings())
            sessions = create_session_factory(engine)
            try:
                monkeypatch.setattr(usage_accounting, "current_budget_period", lambda: jan_period)
                r3 = uuid4().hex
                a3 = usage_accounting.Accounting(sessions, client_id, r3)
                third = await a3.reserve(deployment, None, body, attempt_id=f"{r3}-1")
                async with sessions.begin() as session:
                    row = await session.get(UsageAttempt, third)
                    row.created_at -= timedelta(minutes=1)
            finally:
                await engine.dispose()

        asyncio.run(seed_unbounded_attempt())

        re_budgeted = http.put(
            f"/admin/api/clients/{client_id}/budget",
            json={"monthly_usd": "0.000005"},
            headers=headers,
        )
        assert re_budgeted.status_code == 200
        assert re_budgeted.json()["monthly_budget_picousd"] == "5000000"
        assert re_budgeted.json()["monthly_budget_usd"] == "0.000005"

        jan = http.get("/admin/api/overview?month=2026-01")
        assert jan.status_code == 200
        client_entry = next(item for item in jan.json()["clients"] if item["client_id"] == client_id)
        assert client_entry["usage"]["attempts"] == 3
        assert client_entry["usage"]["total_tokens"] == 7
        assert client_entry["usage"]["recorded_cost_usd"] == "0.000002"
        assert client_entry["usage"]["reserved_usd"] == "0.000002"
        assert client_entry["usage"]["pending_attempts"] == 2
        assert client_entry["usage"]["unbounded_attempts"] == 1
        assert client_entry["remaining_usd"] is None

        second_client = http.post(
            "/admin/api/clients",
            json={"name": f"Bounded {uuid4().hex[:8]}", "monthly_usd": "0.000003"},
            headers=headers,
        )
        assert second_client.status_code == 201
        second_id = second_client.json()["client_id"]

        async def seed_bounded_overrun():
            engine = create_database_engine(Settings())
            sessions = create_session_factory(engine)
            try:
                monkeypatch.setattr(usage_accounting, "current_budget_period", lambda: jan_period)
                r4 = uuid4().hex
                a4 = usage_accounting.Accounting(sessions, second_id, r4)
                attempt = await a4.reserve(deployment, price, body, attempt_id=f"{r4}-1")
                await a4.settle(
                    attempt,
                    dispatched=True,
                    usage={"prompt_tokens": 5, "completion_tokens": 4, "total_tokens": 9},
                    outcome="success",
                    error_code=None,
                    confirmed_unbilled=False,
                )
            finally:
                await engine.dispose()

        asyncio.run(seed_bounded_overrun())
        jan_with_overrun = http.get("/admin/api/overview?month=2026-01").json()
        bounded_entry = next(item for item in jan_with_overrun["clients"] if item["client_id"] == second_id)
        assert bounded_entry["remaining_usd"] == "-0.000001"
        assert bounded_entry["over_budget"] is True
        assert jan_with_overrun["summary"]["total_tokens"] >= 16

        bad_month = http.get("/admin/api/overview?month=2026-13")
        assert bad_month.status_code == 400

        unlimited = http.put(
            f"/admin/api/clients/{client_id}/budget",
            json={"monthly_usd": "unlimited"},
            headers=headers,
        )
        assert unlimited.status_code == 200
        assert unlimited.json()["monthly_budget_usd"] is None

        revoked = http.post(f"/admin/api/keys/{key_id}/revoke", headers=headers)
        assert revoked.status_code == 200
        assert revoked.json() == {"key_id": key_id, "revoked": True}

        after_revoke = http.get("/admin/api/overview").json()
        revoked_row = next(item for item in after_revoke["keys"] if item["key_id"] == key_id)
        assert revoked_row["revoked"] is True
        assert authenticate(bearer(plaintext)).status_code == 401

        admin_command(capsys, "disable-client", client_id)
        refused = http.post(f"/admin/api/clients/{client_id}/keys", headers=headers)
        assert refused.status_code == 409

        metrics_text = http.get("/metrics").text
        assert ADMIN_TOKEN not in metrics_text
        assert plaintext not in metrics_text
        assert 'handler="/admin' not in metrics_text
        assert SESSION_COOKIE_NAME not in metrics_text

    monkeypatch.delenv("LLM_GATEWAY_GRAFANA_URL", raising=False)
    with _client(create_app()) as http:
        _, csrf = _login(http)
        overview = http.get("/admin/api/overview")
        assert overview.status_code == 200
        assert overview.json()["grafana_url"] is None
