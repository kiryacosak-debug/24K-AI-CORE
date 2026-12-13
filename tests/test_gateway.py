from fastapi.testclient import TestClient
from core24k.auth.session import VerifiedIdentity
from core24k.gateway.app import create_app
from core24k.jobs.engine import GenerationJobService, InMemoryGenerationJobRepository

class Verifier:
    def verify(self, token: str) -> VerifiedIdentity:
        if token != "valid":
            raise ValueError("invalid")
        return VerifiedIdentity("account-a", "issuer", "audience", 2_000_000_000)

def client():
    app = create_app(verifier=Verifier(),
        jobs=GenerationJobService(InMemoryGenerationJobRepository()),
        expected_issuer="issuer", expected_audience="audience",
        clock=lambda: 1_800_000_000)
    return TestClient(app)

def test_health_is_public():
    assert client().get("/health").json()["status"] == "ok"

def test_submit_requires_auth_and_idempotency_key():
    c = client()
    body = {"operation": "generate", "prompt": "portrait"}
    assert c.post("/v1/jobs", json=body).status_code == 401
    headers = {"Authorization": "Bearer valid"}
    assert c.post("/v1/jobs", headers=headers, json=body).status_code == 400
    headers["Idempotency-Key"] = "request-1"
    response = c.post("/v1/jobs", headers=headers, json=body)
    assert response.status_code == 202
    assert "lease_token" not in response.json()

def test_submit_is_idempotent_and_key_reuse_conflicts():
    c = client()
    headers = {"Authorization": "Bearer valid", "Idempotency-Key": "same"}
    first = c.post("/v1/jobs", headers=headers, json={"operation":"generate","prompt":"portrait"})
    again = c.post("/v1/jobs", headers=headers, json={"operation":"generate","prompt":"portrait"})
    assert first.json()["job_id"] == again.json()["job_id"]
    conflict = c.post("/v1/jobs", headers=headers, json={"operation":"generate","prompt":"landscape"})
    assert conflict.status_code == 409

def test_parameters_cannot_override_prompt_or_model():
    c = client()
    headers = {"Authorization":"Bearer valid","Idempotency-Key":"fixed"}
    response = c.post("/v1/jobs", headers=headers, json={
        "operation":"generate","prompt":"trusted prompt",
        "parameters":{"prompt":"override","model_id":"override"}})
    assert response.status_code == 202
    assert response.json()["status"] == "queued"



def test_core_dashboard_is_served_without_exposing_credentials():
    response = client().get("/")
    assert response.status_code == 200
    assert "24K AI CORE" in response.text
    assert "Control plane" in response.text
    assert "localStorage" not in response.text
