"""Tests for payer policy CRUD API."""
import uuid

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health(client: AsyncClient):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert "status" in resp.json()


@pytest.mark.asyncio
async def test_list_policies_empty(client: AsyncClient):
    resp = await client.get("/api/v1/policies")
    assert resp.status_code == 200
    body = resp.json()
    assert "items" in body
    assert "total" in body
    assert isinstance(body["items"], list)


@pytest.mark.asyncio
async def test_get_policy_not_found(client: AsyncClient):
    resp = await client.get(f"/api/v1/policies/{uuid.uuid4()}")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_list_policies_with_data(client: AsyncClient, saved_policy):
    resp = await client.get("/api/v1/policies")
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] >= 1
    titles = [p["title"] for p in body["items"]]
    assert saved_policy.title in titles


@pytest.mark.asyncio
async def test_get_policy_detail(client: AsyncClient, saved_policy):
    resp = await client.get(f"/api/v1/policies/{saved_policy.id}")
    assert resp.status_code == 200
    body = resp.json()
    assert body["id"] == str(saved_policy.id)
    assert body["payer_name"] == "Aetna"
    assert body["policy_number"] == "CPB-0148"
    assert "72148" in body["cpt_codes"]
    assert "sections" in body


@pytest.mark.asyncio
async def test_update_policy(client: AsyncClient, saved_policy):
    resp = await client.patch(
        f"/api/v1/policies/{saved_policy.id}",
        json={"version": "2024.2", "policy_number": "CPB-0148-R"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["version"] == "2024.2"
    assert body["policy_number"] == "CPB-0148-R"


@pytest.mark.asyncio
async def test_filter_by_payer(client: AsyncClient, saved_policy):
    resp = await client.get("/api/v1/policies?payer_name=Aetna")
    assert resp.status_code == 200
    for p in resp.json()["items"]:
        assert "aetna" in p["payer_name"].lower()


@pytest.mark.asyncio
async def test_delete_policy(client: AsyncClient, saved_policy):
    resp = await client.delete(f"/api/v1/policies/{saved_policy.id}")
    assert resp.status_code == 204

    resp2 = await client.get(f"/api/v1/policies/{saved_policy.id}")
    assert resp2.status_code == 404
