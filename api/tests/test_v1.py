"""Exercise the public contracts without a live model or user archives."""

import io
import json
import threading
from uuid import uuid4

import polars as pl
import pytest

from api import uploads
from api.session import AppSession
from datachef.providers.base import ProviderError

V = "/api/v1"
CSV = b"date,value\n2025-01-01,17\n2025-01-02,25\n"


def load(client, name="orders.csv", content=CSV):
    r = client.post(V + "/datasets", files={"file": (name, content)})
    assert r.status_code == 201, r.text
    return r.json()


def start(client, sid, kind="investigations", body=None):
    r = client.post(f"{V}/sessions/{sid}/{kind}", json=body or {"question": "Summarize sales"})
    assert r.status_code == 202, r.text
    return V + "/jobs/" + r.json()["job_id"]


def test_schema(client):
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    paths = schema["paths"]
    assert sum(map(len, paths.values())) == 14
    for path, operations in paths.items():
        assert path.startswith(V + "/")
        for op in operations.values():
            assert op["responses"]["422"]["content"]["application/json"]["schema"]["$ref"].endswith(
                "/Error"
            )
            response = next(v for k, v in op["responses"].items() if k.startswith("2"))
            if path.endswith("/events"):
                assert set(response["content"]) == {"text/event-stream"}
            elif path.endswith("/export"):
                assert set(response["content"]) == {
                    "application/json",
                    "text/markdown",
                    "application/x-ndjson",
                }
            else:
                assert "$ref" in response["content"]["application/json"]["schema"]


def test_system(client, monkeypatch):
    monkeypatch.setattr(AppSession, "list_ollama_models", lambda self: (True, ["local"], None))
    assert not client.get(V + "/health").json()["dataset_loaded"]
    models = client.get(V + "/models").json()
    assert models["local_models"] == ["local"]
    assert "huggingface" in models["providers"] and "hf_api_key" not in models


def test_dataset_and_sessions(client):
    data = load(client, r"C:\private\orders.csv")
    url = V + "/datasets/" + data["dataset_id"]
    assert data["profile"]["source_path"] == "orders.csv"
    assert client.get(url + "/profile").json() == data
    assert client.get(url + "/preview?offset=1&limit=1").json()["rows"] == [
        {"date": "2025-01-02", "value": 25}
    ]
    r = client.post(V + "/sessions", json={"dataset_id": data["dataset_id"]})
    assert r.status_code == 201
    info = r.json()
    assert info["session_id"] != data["session_id"] and info["n_findings"] == 0
    assert client.get(V + "/sessions/" + info["session_id"]).json() == info
    assert client.get(url + "/profile").json()["session_id"] == info["session_id"]
    load(client)
    assert client.get(url + "/preview").status_code == 404
    assert client.post(V + "/sessions", json={"dataset_id": data["dataset_id"]}).status_code == 404


def test_parquet(client):
    buf = io.BytesIO()
    pl.DataFrame({"col": [1, 2, 3]}).write_parquet(buf)
    assert load(client, "data.parquet", buf.getvalue())["profile"]["row_count"] == 3


@pytest.mark.parametrize("path", [V + "/datasets", "/api/dataset/upload"])
@pytest.mark.parametrize(
    ("valid", "invalid"),
    [(b"ok", b"\xff"), ([b"ok"], [b"\xff"]), ({"key": b"ok"}, {"key": b"\xff"})],
)
def test_invalid_binary_parquet_preserves_workspace(client, path, valid, invalid):
    data = load(client)
    buf = io.BytesIO()
    # A bad value outside the profile's first five samples can break later previews.
    pl.DataFrame({"payload": [valid] * 6 + [invalid]}).write_parquet(buf)
    r = client.post(path, files={"file": ("binary.parquet", buf.getvalue())})
    assert r.status_code == 400 and set(r.json()) == {"detail", "code"}
    url = V + "/datasets/" + data["dataset_id"]
    assert client.get(url + "/profile").json() == data
    assert client.get(url + "/preview").json()["rows"][0]["value"] == 17


def test_parquet_utf8_binary_preview(client):
    buf = io.BytesIO()
    pl.DataFrame({"payload": [b"ok"]}).write_parquet(buf)
    data = load(client, "data.parquet", buf.getvalue())
    preview = client.get(V + "/datasets/" + data["dataset_id"] + "/preview")
    assert preview.json()["rows"] == [{"payload": "ok"}]


def test_categorical_count_column(client):
    data = load(client, content=b"count,value\na,1\na,2\nb,3\n")
    column = data["profile"]["columns"][0]
    assert column["name"] == "count"
    assert column["stats"]["top_values"][0] == {"value": "a", "count": 2, "pct": 66.67}
    assert client.get("/api/dataset/sparklines").json()["count"] == {
        "kind": "bars",
        "values": [2, 1],
        "labels": ["a", "b"],
    }


def test_preview_offset_bounds(client):
    data = load(client)
    for path in [V + "/datasets/" + data["dataset_id"] + "/preview", "/api/dataset/preview"]:
        for offset in (-1, 2**63, 10**50):
            r = client.get(path, params={"offset": offset})
            assert r.status_code == 422 and r.json()["code"] == "invalid_request"
        assert client.get(path, params={"offset": 2**63 - 1}).json()["rows"] == []


@pytest.mark.parametrize(
    ("name", "content"),
    [("bad.txt", CSV), ("bad.csv", b""), ("bad.csv", b"h1,h2\n"), ("bad.parquet", b"invalid")],
)
def test_invalid_upload(client, name, content):
    r = client.post(V + "/datasets", files={"file": (name, content)})
    assert r.status_code == 400 and set(r.json()) == {"detail", "code"}


def test_large_spooled_file_and_cleanup(client, monkeypatch):
    seen = []
    original = pl.read_csv

    def read(stream, **kwargs):
        seen.append(stream)
        assert stream._rolled
        return original(stream, **kwargs)

    monkeypatch.setattr(pl, "read_csv", read)
    data = b"n,value\n" + b"12,abcdefghijk\n" * 85000
    monkeypatch.setattr(uploads, "MAX_UPLOAD_BYTES", len(data))
    assert load(client, content=data)["profile"]["row_count"] == 85000
    assert seen[0].closed
    assert client.post(V + "/datasets", files={"file": ("too.csv", data + b"x")}).status_code == 413
    assert len(seen) == 1


@pytest.mark.parametrize(
    "path,status",
    [
        ("/datasets/bad/profile", 422),
        ("/sessions/unknown", 404),
        ("/sessions/unknown/findings", 404),
        ("/sessions/unknown/export", 404),
        ("/jobs/bad", 422),
        ("/jobs/" + str(uuid4()), 404),
    ],
)
def test_errors(client, path, status):
    r = client.get(V + path)
    assert r.status_code == status and set(r.json()) == {"detail", "code"}


def test_job_replay_findings_and_exports(client, provider):
    data = load(client)
    sid = data["session_id"]
    session = V + "/sessions/" + sid
    url = start(client, sid)
    stream = client.get(url + "/events")
    assert stream.headers["content-type"].startswith("text/event-stream")
    blocks = stream.text.strip().split("\n\n")
    job = client.get(url).json()
    assert job["status"] == "completed" and job["event_count"] == len(blocks)
    for i, block in enumerate(blocks, 1):
        assert block.startswith(f"id: {i}\nevent: ")
    assert "event: done" in blocks[-1]
    replay = client.get(url + "/events", headers={"Last-Event-ID": "1"})
    assert (
        replay.text == client.get(url + "/events?after=1").text == stream.text.split("\n\n", 1)[1]
    )
    assert client.get(url + "/events?after=999999").status_code == 400
    assert client.delete(url).json() == job
    provider.chat_completion.assert_called_once()
    results = client.get(session + "/findings").json()["findings"]
    assert len(results) == 1
    assert client.get(session + "/export").json() == results
    assert json.loads(client.get(session + "/export?format=ndjson").text) == results[0]
    assert "Monograph" in client.get(session + "/export?format=md").text
    client.post(V + "/sessions", json={"dataset_id": data["dataset_id"]})
    assert not client.get(session).json()["is_active"]
    archived = client.get(session + "/findings").json()["findings"][0]
    assert archived["question"] == "Summarize sales"
    assert archived["finding_id"] == results[0]["finding_id"]
    assert client.get(session + "/export").json()[0]["finding_id"] == results[0]["finding_id"]
    assert client.post(session + "/investigations", json={"question": "Again"}).status_code == 404


def test_discovery(client, provider):
    sid = client.post("/api/dataset/sample/ecommerce").json()["session_id"]
    url = start(client, sid, "discoveries", {"indices": [0]})
    events = client.get(url + "/events").text
    assert "event: candidate_start" in events and "event: finding" in events
    assert client.get(url).json()["status"] == "completed"


def test_failed_job_private_errors(client, provider, tmp_path):
    provider.chat_completion.side_effect = ProviderError(
        "status 401: However, check /private/config\n### INTERPRETATION\n/private/secret"
        "\n### LIMITATIONS\n- /private/log"
    )
    data = load(client)
    url = start(client, data["session_id"])
    events = client.get(url + "/events").text
    assert "event: error" in events
    assert client.get(url).json()["status"] == "failed"
    session = V + "/sessions/" + data["session_id"]
    assert "status 401" in events
    assert "/private/" not in events + client.get(session + "/export").text
    assert "/private/" not in next(tmp_path.rglob("*.ndjson")).read_text()
    provider.chat_completion.side_effect = None
    follow_up = start(client, data["session_id"])
    assert "event: done" in client.get(follow_up + "/events").text
    assert "/private/" not in str(provider.chat_completion.call_args.kwargs["messages"])
    assert client.post(session + "/investigations", json={"question": "  "}).status_code == 422


def test_running_cancel_and_isolation(client, provider):
    started, release = threading.Event(), threading.Event()

    def wait(**kwargs):
        started.set()
        assert release.wait(10)
        return provider.chat_completion.return_value

    provider.chat_completion.side_effect = wait
    sid = load(client)["session_id"]
    session = V + "/sessions/" + sid
    url = start(client, sid)
    try:
        assert started.wait(5)
        assert client.get(url).json()["status"] == "running"
        assert client.get(session).json()["active_job_id"] == url.split("/")[-1]
        assert (
            client.post(session + "/investigations", json={"question": "Again"}).status_code == 409
        )
        for method in [client.get, client.delete]:
            assert method(url, headers={"X-DataChef-Tab": str(uuid4())}).status_code == 404
        dataset_id = client.get(session).json()["dataset_id"]
        assert client.post(V + "/sessions", json={"dataset_id": dataset_id}).status_code == 409
        assert client.post(V + "/datasets", files={"file": ("replace.csv", CSV)}).status_code == 409
        assert client.post("/api/session/reset").status_code == 409
        assert client.get(url).json()["status"] == "running"
        assert client.delete(url).json()["status"] == "cancelled"
        assert "event: done" in client.get(url + "/events").text
        assert client.get(session + "/findings").json()["findings"] == []
    finally:
        release.set()


def test_archived_error_does_not_disclose_provider_body(client):
    from datachef.context.models import Finding
    from datachef.persistence.investigation_record import InvestigationRecord

    raw = "provider status 403: /private/config"
    InvestigationRecord().save(
        Finding(
            session_id="past",
            trigger="discovery",
            question="Check",
            error=raw,
            conclusion=raw,
            interpretation=raw,
            limitations=[raw],
            unverified_numerical_claims=[raw],
        )
    )
    for path in ["findings", "export", "export?format=md", "export?format=ndjson"]:
        r = client.get(V + "/sessions/past/" + path)
        assert r.status_code == 200 and "/private" not in r.text


@pytest.mark.parametrize("versioned", [True, False])
def test_disconnect_only_stops_legacy_stream(versioned):
    import asyncio

    from api.jobs import stream_events

    workspace = AppSession(uuid4())
    workspace.set_dataframe(pl.DataFrame({"a": [1, 2]}), "sample.csv")
    run = workspace.begin(uuid4(), workspace.state.session_id if versioned else None)
    run.emit("step", {"step": "planning"})

    async def close_early():
        iterator = stream_events(run, owner=None if versioned else workspace).body_iterator
        assert "event: step" in await anext(iterator)
        await iterator.aclose()

    asyncio.run(close_early())
    assert run.snapshot().status == ("running" if versioned else "cancelled")
    workspace.cancel()
