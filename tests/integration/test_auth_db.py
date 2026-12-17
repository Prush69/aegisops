import os
import pytest
from httpx import ASGITransport, AsyncClient

from services.gateway.app import create_app
from services.gateway.config import Settings


@pytest.mark.asyncio
async def test_register_login_mint_key_and_tenant_isolation(tmp_path):
    db_url = os.environ.get(
        "TEST_DATABASE_URL",
        f"sqlite+aiosqlite:///{tmp_path / 'test_auth_db.sqlite'}",
    )
    settings = Settings(
        database_url=db_url,
        redis_url=os.environ.get("TEST_REDIS_URL", "memory://"),
        jwt_secret="integration-secret-key-at-least-32-bytes",
    )
    app = create_app(settings=settings)
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1. Register admin in tenant alpha
            r1 = await client.post(
                "/auth/register",
                json={
                    "email": "admin@alpha.io",
                    "password": "Password123!",
                    "tenant_name": "Alpha Corp",
                    "role": "admin",
                },
            )
            assert r1.status_code == 201, r1.text
            alpha_token = r1.json()["access_token"]
            alpha_tenant = r1.json()["tenant_id"]

            # 2. Register viewer in tenant beta
            r2 = await client.post(
                "/auth/register",
                json={
                    "email": "viewer@beta.io",
                    "password": "Password123!",
                    "tenant_name": "Beta Corp",
                    "role": "viewer",
                },
            )
            assert r2.status_code == 201, r2.text
            beta_token = r2.json()["access_token"]

            # 3. Viewer cannot mint virtual keys
            r_forbid = await client.post(
                "/v1/keys",
                headers={"Authorization": f"Bearer {beta_token}"},
                json={"name": "unauthorized-key"},
            )
            assert r_forbid.status_code == 403

            # 4. Admin can mint virtual key
            r_key = await client.post(
                "/v1/keys",
                headers={"Authorization": f"Bearer {alpha_token}"},
                json={"name": "alpha-prod-key", "rpm_limit": 30, "tpm_limit": 50000},
            )
            assert r_key.status_code == 201, r_key.text
            key_data = r_key.json()
            assert key_data["api_key"].startswith("ags_")
            assert key_data["tenant_id"] == alpha_tenant

            # 5. Listing keys for Beta returns empty (cannot see Alpha's keys)
            r_list_beta = await client.get(
                "/v1/keys",
                headers={"Authorization": f"Bearer {beta_token}"},
            )
            assert r_list_beta.status_code == 200
            assert r_list_beta.json() == []
