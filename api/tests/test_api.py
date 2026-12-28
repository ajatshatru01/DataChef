"""Integration smoke tests for the thin FastAPI adapter."""

from __future__ import annotations

from fastapi.testclient import TestClient

from api.main import app


def test_health_and_sample_lifecycle() -> None:
    client = TestClient(app)

    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    # Reset ensures clean start
    assert client.post("/api/session/reset").status_code == 200
    assert client.get("/api/dataset/profile").status_code == 404

    # Load ecommerce sample
    sample = client.post("/api/dataset/sample/ecommerce")
    assert sample.status_code == 200
    profile = sample.json()["profile"]
    assert profile["row_count"] == 600
    assert profile["column_count"] == 9
    assert profile["source_path"] == "sample_ecommerce_orders.csv"

    # Preview pagination
    preview = client.get("/api/dataset/preview?offset=0&limit=25")
    assert preview.status_code == 200
    pdata = preview.json()
    assert len(pdata["rows"]) == 25
    assert pdata["total_rows"] == 600

    # Sparklines
    sp = client.get("/api/dataset/sparklines")
    assert sp.status_code == 200
    assert "sales" in sp.json()
    assert sp.json()["sales"]["kind"] == "histogram"

    # Discovery candidates (deterministic, zero LLM)
    disc = client.get("/api/discovery/candidates")
    assert disc.status_code == 200
    assert len(disc.json()["candidates"]) > 0

    # Path traversal blocked on session endpoint
    bad = client.get("/api/sessions/..%2Fsecret")
    assert bad.status_code in (400, 404)

    # Export works even for empty active session
    exp_md = client.get(f"/api/sessions/{sample.json()['session_id']}/export?format=md")
    assert exp_md.status_code == 200
    assert "DataChef Investigation Monograph" in exp_md.text
