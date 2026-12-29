"""API tests for privacy configuration and outbound payload transparency."""

from __future__ import annotations

import json
from uuid import uuid4

import polars as pl
import pytest
from fastapi import HTTPException

from api.session import AppSession


def test_privacy_settings_and_preview_without_dataset(client) -> None:
    r = client.get("/api/privacy/settings")
    assert r.status_code == 200
    assert r.json() == {
        "redact_categorical_values": False,
        "max_column_name_length": 128,
        "max_categorical_value_length": 200,
    }

    bad = client.put("/api/privacy/settings", json={"max_column_name_length": 2})
    assert bad.status_code == 422

    updated = client.put(
        "/api/privacy/settings",
        json={
            "redact_categorical_values": True,
            "max_column_name_length": 64,
            "max_categorical_value_length": 80,
        },
    )
    assert updated.status_code == 200
    assert updated.json()["redact_categorical_values"] is True
    assert updated.json()["max_column_name_length"] == 64
    assert updated.json()["max_categorical_value_length"] == 80

    preview = client.post("/api/privacy/preview", json={})
    assert preview.status_code == 200
    body = preview.json()
    assert body["dataset_loaded"] is False
    assert len(body["messages"]) == 1
    assert body["messages"][0]["role"] == "system"
    assert body["guarantees"]["includes_source_path"] is False
    assert body["guarantees"]["categorical_values_redacted"] is True


def test_privacy_preview_matches_actual_outbound_messages(client, provider) -> None:
    csv_bytes = (
        b"revenue,region\n"
        b"100,secret_region_x\n"
        b"200,secret_region_y\n"
        b"300,secret_region_x\n"
    )
    upload = client.post(
        "/api/dataset/upload",
        files={"file": (r"C:\Users\alice\secret\payroll.csv", csv_bytes)},
    )
    assert upload.status_code == 201 or upload.status_code == 200

    assert (
        client.put(
            "/api/privacy/settings",
            json={"redact_categorical_values": True, "max_column_name_length": 64},
        ).status_code
        == 200
    )

    preview_res = client.post(
        "/api/privacy/preview",
        json={"question": "Summarize revenue"},
    )
    assert preview_res.status_code == 200
    preview = preview_res.json()
    assert preview["dataset_loaded"] is True
    preview_text = json.dumps(preview["messages"])
    assert "secret_region_x" not in preview_text
    assert "secret_region_y" not in preview_text
    assert "payroll.csv" not in preview_text
    assert "alice" not in preview_text
    assert "[REDACTED]" in preview_text

    # Run a real investigation and confirm the preview matched verbatim
    stream = client.post("/api/investigate", json={"question": "Summarize revenue"})
    assert stream.status_code == 200
    sent_messages = provider.chat_completion.call_args.kwargs["messages"]
    assert preview["messages"] == sent_messages
    assert preview["tools"] == provider.chat_completion.call_args.kwargs["tools"]


def test_preview_includes_history_until_privacy_policy_changes(client, provider):
    assert client.post(
        "/api/dataset/upload", files={"file": ("a.csv", b"amount\n1\n2\n3\n")}
    ).is_success
    provider.chat_completion.return_value.content = "### CONCLUSION\nOLD_PRIVATE_REPLY"
    assert client.post("/api/investigate", json={"question": "OLD_QUESTION"}).is_success
    provider.chat_completion.return_value.content = "### CONCLUSION\nDone."
    for reset in (False, True):
        if reset:
            assert client.put("/api/privacy/settings", json={"redact_categorical_values": True}).is_success
        payload = {"question": "Follow up"}
        preview = client.post("/api/privacy/preview", json=payload).json()
        assert client.post("/api/investigate", json=payload).is_success
        messages = provider.chat_completion.call_args.kwargs["messages"]
        assert preview["messages"] == messages
        for marker in ("OLD_QUESTION", "OLD_PRIVATE_REPLY"):
            assert (marker in json.dumps(messages)) == (not reset)


@pytest.mark.parametrize(("host", "remote"), [
    ("http://localhost:11434", False),
    ("http://127.0.0.1:11434", False),
    ("http://[::1]:11434", False),
    ("https://ollama.example.com", True),
    ("http://192.168.1.5:11434", True),
    ("http://localhost.example.com", True),
    ("http://localhost@remote.example.com", True),
    ("invalid", True),
])
def test_preview_classifies_ollama_destination_without_network(host, remote):
    session = AppSession(uuid4())
    session.provider = "ollama"
    session.ollama_host = host
    assert session.outbound_payload_preview()["is_remote_provider"] is remote


def test_privacy_update_cannot_race_with_active_run():
    session = AppSession(uuid4())
    session.set_dataframe(pl.DataFrame({"x": [1, 2]}), "example.csv")
    session.begin(uuid4())
    with pytest.raises(HTTPException) as exc:
        session.update_privacy_settings(redact_categorical_values=True)
    assert exc.value.status_code == 409
    assert not session.privacy_config.redact_categorical_values


def test_preview_matches_single_turn_limit(client, provider, monkeypatch):
    monkeypatch.setattr("datachef.config.MAX_TURNS", 1)
    assert client.post(
        "/api/dataset/upload", files={"file": ("a.csv", b"amount\n1\n2\n3\n")}
    ).is_success
    payload = {"question": "Summarize"}
    preview = client.post("/api/privacy/preview", json=payload).json()
    assert client.post("/api/investigate", json=payload).is_success
    sent = provider.chat_completion.call_args.kwargs
    assert preview["messages"] == sent["messages"]
    assert preview["tools"] == sent["tools"] == []
