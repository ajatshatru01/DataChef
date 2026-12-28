"""Exercise the FastAPI adapter and real agent with deterministic model replies."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from api.main import _normalize_disk_record, app
from api.session import AppSession
from datachef import config
from datachef.context.models import Finding
from datachef.persistence.investigation_record import InvestigationRecord
from datachef.providers.base import ParsedToolCall, ProviderError, ProviderResponse


def response(content="### CONCLUSION\nComplete."):
    return ProviderResponse(content=content, tool_calls=[], finish_reason="stop")


def events(res):
    assert res.status_code == 200, res.text
    return [
        (name.removeprefix("event: "), json.loads(data))
        for name, data in (chunk.split("\ndata: ") for chunk in res.text.strip().split("\n\n"))
    ]


@pytest.fixture
def client():
    with TestClient(app) as client:
        yield client


@pytest.fixture
def provider(monkeypatch):
    model = Mock()
    model.model_id.return_value = "test-model"
    model.provider_name.return_value = "test-provider"
    model.chat_completion.return_value = response()
    monkeypatch.setattr("api.session.get_provider", lambda **kwargs: model)
    return model


@pytest.fixture
def sid(client):
    return client.post("/api/dataset/sample/ecommerce").json()["session_id"]


def test_uploaded_csv_preserves_date_role(client):
    data = b"day,amount\n2025-01-01,1\n2025-01-02,2\n"
    res = client.post("/api/dataset/upload", files={"file": ("orders.csv", data)})
    column = res.json()["profile"]["columns"][0]
    assert (column["dtype"], column["inferred_role"]) == ("Date", "datetime")
    assert client.get("/api/dataset/preview").json()["rows"][0]["day"] == "2025-01-01"


def test_clients_and_tabs_keep_independent_profiles_and_providers(client, monkeypatch):
    monkeypatch.setattr(AppSession, "list_ollama_models", lambda self: (True, ["local"], None))
    browser = str(uuid4())
    a, b = [{"X-DataChef-Browser": browser, "X-DataChef-Tab": str(uuid4())} for _ in range(2)]
    first = client.post("/api/dataset/sample/titanic", headers=a).json()
    assert client.get("/api/dataset/profile", headers=b).status_code == 404
    client.put(
        "/api/provider/settings",
        headers=a,
        json={"provider": "ollama", "ollama_model": "local", "ollama_host": "http://local/"},
    )
    client.put(
        "/api/provider/settings",
        headers=b,
        json={"provider": "huggingface", "hf_model_id": "other", "hf_api_key": "fixture"},
    )
    assert client.get("/api/provider/status", headers=a).json()["model"] == "local"
    client.post("/api/session/reset", headers=b)
    assert client.get("/api/provider/status", headers=b).json()["model"] == "other"
    assert client.get("/api/dataset/profile", headers=a).json() == first


def test_provider_switch_and_invalid_update_preserve_settings(client, monkeypatch):
    monkeypatch.setattr(AppSession, "list_ollama_models", lambda self: (True, ["local"], None))
    url = "/api/provider/settings"
    client.put(url, json={"provider": "ollama", "ollama_model": "local"})
    client.put(
        url, json={"provider": "huggingface", "hf_model_id": "hosted", "hf_api_key": "fixture"}
    )
    assert client.put(url, json={"provider": "unknown"}).status_code == 400
    assert client.get("/api/provider/status").json()["model"] == "hosted"
    status = client.put(url, json={"provider": "ollama"}).json()
    assert status["connected"] and status["model"] == "local"
    assert status["has_hf_api_key"] and "hf_api_key" not in status
    assert status["hf_model_id"] == "hosted"


def test_real_agent_tool_history_export_and_archive_isolation(client, sid, provider):
    provider.chat_completion.side_effect = [
        ProviderResponse(
            content="",
            tool_calls=[
                ParsedToolCall(
                    call_id="stats", tool_name="get_column_stats", arguments={"columns": ["sales"]}
                )
            ],
            finish_reason="tool_calls",
        ),
        response(),
        response(),
    ]
    result = events(client.post("/api/investigate", json={"question": "Summarize sales"}))
    assert result[-1] == ("done", {"ok": True}), result
    assert result[-2][1]["evidence"][0]["call_id"] == "stats"
    assert result[-2][1]["session_id"] == sid
    client.post("/api/investigate", json={"question": "Continue"})
    messages = provider.chat_completion.call_args.kwargs["messages"]
    assert {"role": "user", "content": "Summarize sales"} in messages
    url = f"/api/sessions/{sid}"
    live = client.get(url).json()["findings"]
    assert len(live) == 2
    assert client.get(url + "/export").json() == live
    client.post("/api/session/reset")
    assert client.get(url).json()["findings"][0]["evidence"][0]["call_id"] == "stats"
    with TestClient(app) as other:
        assert other.get("/api/sessions").json()["sessions"] == []
        assert other.get(url + "/export").json() == []


def test_autonomous_discovery_uses_model_order_and_configured_limit(
    client, sid, provider, monkeypatch
):
    monkeypatch.setattr(config, "MAX_DISCOVERY_CANDIDATES", 1)
    pool = client.get("/api/discovery/candidates").json()
    assert pool["max_candidates"] == 1
    provider.chat_completion.side_effect = [response("[1, 0]"), response()]
    result = events(client.post("/api/discovery/run", json={"max_candidates": 100}))
    assert result[-1] == ("done", {"ok": True}), result
    assert provider.chat_completion.call_count == 2
    assert [item["description"] for event, item in result if event == "candidate_start"] == [
        pool["candidates"][1]["description"]
    ]


def test_manual_discovery_obeys_limit_without_reranking(client, sid, provider, monkeypatch):
    monkeypatch.setattr(config, "MAX_DISCOVERY_CANDIDATES", 1)
    url = "/api/discovery/run"
    for invalid in [[0, 1], [-1], [99999]]:
        result = events(client.post(url, json={"indices": invalid}))
        assert result[-1] == ("done", {"ok": False})
    provider.chat_completion.assert_not_called()
    result = events(client.post(url, json={"indices": [1, 1]}))
    assert result[-1] == ("done", {"ok": True})
    provider.chat_completion.assert_called_once()


def test_partial_discovery_failure_is_terminal(client, sid, provider):
    provider.chat_completion.side_effect = [response(), ProviderError("provider offline")]
    result = events(client.post("/api/discovery/run", json={"indices": [0, 1]}))
    assert result[-1] == ("done", {"ok": False})
    assert result[-2][0] == "error" and "provider offline" in result[-2][1]["message"]
    assert result[-3][1]["error"]
    assert client.get(f"/api/sessions/{sid}").json()["findings"][0]["error"] is None


@pytest.mark.parametrize("action", ["cancel", "reset", "replace"])
def test_late_completion_is_discarded(client, sid, provider, action):
    started, release = threading.Event(), threading.Event()
    run_id = str(uuid4())

    def slow_reply(**kwargs):
        started.set()
        assert release.wait(timeout=5)
        return response()

    provider.chat_completion.side_effect = slow_reply
    with ThreadPoolExecutor() as pool:
        future = pool.submit(
            client.post, "/api/investigate", json={"question": "Wait", "run_id": run_id}
        )
        try:
            assert started.wait(timeout=5)
            assert client.post("/api/investigate", json={"question": "Overlap"}).status_code == 409
            path = {
                "cancel": f"/api/runs/{run_id}/cancel",
                "reset": "/api/session/reset",
                "replace": "/api/dataset/sample/titanic",
            }[action]
            assert client.post(path).status_code == 200
        finally:
            release.set()
        result = events(future.result(timeout=5))
    assert result[-1] == ("done", {"ok": False})
    assert not any(event == "finding" for event, _ in result)
    assert client.get("/api/sessions").json()["sessions"] == []
    assert client.get(f"/api/sessions/{sid}").json()["findings"] == []
    if action == "reset":
        assert client.get("/api/dataset/profile").status_code == 404
        client.post("/api/dataset/sample/ecommerce")
    provider.chat_completion.side_effect = None
    assert events(client.post("/api/investigate", json={"question": "Next"}))[-1][1]["ok"]
    assert {"role": "user", "content": "Wait"} not in provider.chat_completion.call_args.kwargs[
        "messages"
    ]


def test_legacy_archive_stays_readable(client):
    InvestigationRecord().save(Finding(session_id="old", trigger="discovery", question="Legacy"))
    assert client.get("/api/sessions/old").json()["findings"][0]["question"] == "Legacy"


def test_archived_evidence_preserves_rejections_and_filters_legacy_calls():
    calls = [
        {"call_id": "rejected", "validation_passed": False, "execution_succeeded": True},
        {"call_id": "failed", "validation_passed": True, "execution_succeeded": False},
        {"call_id": "valid", "validation_passed": True, "execution_succeeded": True},
    ]
    rec = {"tool_calls": calls, "finding": {"evidence": []}}
    assert _normalize_disk_record(rec, 0)["evidence"] == []
    legacy = _normalize_disk_record({"tool_calls": calls}, 0)
    assert [item["call_id"] for item in legacy["evidence"]] == ["valid"]
    assert legacy["evidence"][0]["is_primary"]
    assert legacy["tool_call_log"] == calls
