"""Guard the browser's generated client against compatibility route drift."""

from pydantic import TypeAdapter

from api import frontend_schema as ui
from api import legacy


def test_browser_contract_is_private(client):
    paths = ui.frontend_schema()["paths"]
    public = client.get("/openapi.json").json()["paths"]
    assert public.keys() <= paths.keys()
    assert "/api/privacy/settings" in paths
    assert "/api/privacy/settings" not in public


def test_browser_validation_errors_match_the_api(client):
    path = "/api/privacy/settings"
    response = client.put(path, json={"max_column_name_length": 0})
    assert response.status_code == 422
    error = ui.schemas.Error.model_validate_json(response.content)
    assert error.code == "invalid_request"
    assert "max_column_name_length" in error.detail
    for methods in ui.frontend_schema()["paths"].values():
        for operation in methods.values():
            validation = operation["responses"]["422"]["content"]["application/json"]
            assert validation["schema"]["$ref"] == "#/components/schemas/Error"


def test_browser_response_models(client):
    def validate(endpoint, response):
        assert response.status_code == 200
        return TypeAdapter(ui.RESPONSES[endpoint]).validate_json(response.content)

    dataset = validate(
        legacy.upload_dataset,
        client.post("/api/dataset/upload", files={"file": ("a.csv", b"a,b\n1,x\n2,x\n3,y\n")}),
    )
    for endpoint, path in [
        (legacy.get_dataset_profile, "/dataset/profile"),
        (legacy.get_dataset_preview, "/dataset/preview"),
        (legacy.get_dataset_sparklines, "/dataset/sparklines"),
        (legacy.get_discovery_candidates, "/discovery/candidates"),
        (legacy.get_privacy_settings, "/privacy/settings"),
        (legacy.list_sessions, "/sessions"),
        (legacy.get_session_findings, f"/sessions/{dataset.session_id}"),
    ]:
        validate(endpoint, client.get("/api" + path))
    validate(legacy.preview_outbound_payload, client.post("/api/privacy/preview", json={}))
    validate(legacy.reset_session, client.post("/api/session/reset"))
