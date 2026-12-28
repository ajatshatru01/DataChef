"""Keep integration tests out of the user's local archive."""

import pytest

from api import session
from datachef import config


@pytest.fixture(autouse=True)
def isolated_workspaces(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INVESTIGATION_DIR", tmp_path)
    monkeypatch.setattr(session, "_sessions", {})
