"""Keep integration tests out of the user archive."""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from api import session
from api.main import app
from datachef import config
from datachef.providers.base import ProviderResponse


@pytest.fixture(autouse=True)
def isolated_workspaces(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INVESTIGATION_DIR", tmp_path)
    monkeypatch.setattr(session, "_sessions", {})


@pytest.fixture
def client():
    with TestClient(app) as client:
        yield client


@pytest.fixture
def provider(monkeypatch):
    model = Mock()
    model.model_id.return_value = "test-model"
    model.provider_name.return_value = "test-provider"
    model.chat_completion.return_value = ProviderResponse(
        content="### CONCLUSION\nComplete.", tool_calls=[], finish_reason="stop"
    )
    monkeypatch.setattr("api.session.get_provider", lambda **kwargs: model)
    return model
