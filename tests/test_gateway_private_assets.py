from io import BytesIO
from uuid import uuid4
from threading import Event

from fastapi.testclient import TestClient
from PIL import Image

from core24k.auth.session import VerifiedIdentity
from core24k.gateway.app import create_app
from core24k.profiles.store import InMemoryProfileRepository
from core24k.storage.private_assets import (
    InMemoryAssetMetadataRepository,
    InMemoryPrivateObjectStore,
    PrivateAssetService,
)


class MultiAccountVerifier:
    def verify(self, token: str) -> VerifiedIdentity:
        if token not in {"valid", "other"}:
            raise ValueError("invalid")
        return VerifiedIdentity(token, "issuer", "audience", 2_000_000_000)


def configured_client():
    profiles = InMemoryProfileRepository()
    objects = InMemoryPrivateObjectStore()
    metadata = InMemoryAssetMetadataRepository()
    assets = PrivateAssetService(profiles=profiles, objects=objects, metadata=metadata)
    app = create_app(
        verifier=MultiAccountVerifier(),
        expected_issuer="issuer",
        expected_audience="audience",
        profiles=profiles,
        assets=assets,
        database_path=f"data/test-private-assets-{uuid4().hex}.sqlite3",
        clock=lambda: 1_800_000_000,
    )
    return TestClient(app)


def test_authenticated_user_can_create_profile_upload_and_read_private_reference():
    client = configured_client()
    headers = {"Authorization": "Bearer valid"}
    created = client.post(
        "/v1/profiles",
        headers=headers,
        data={"display_name": "Kara Gold Signature"},
    )
    assert created.status_code == 201
    profile_id = created.json()["profile_id"]

    image = Image.new("RGB", (24, 24), (180, 140, 80))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    uploaded = client.post(
        f"/v1/profiles/{profile_id}/assets",
        headers=headers,
        data={"asset_kind": "face_reference"},
        files={"file": ("face.png", buffer.getvalue(), "image/png")},
    )
    assert uploaded.status_code == 201
    asset_id = uploaded.json()["asset_id"]

    fetched = client.get(f"/v1/assets/{asset_id}", headers=headers)
    assert fetched.status_code == 200
    assert fetched.headers["content-type"] == "image/png"
    assert fetched.content[:4] == bytes((137, 80, 78, 71))


def test_private_reference_is_not_visible_to_another_account():
    client = configured_client()
    headers = {"Authorization": "Bearer valid"}
    profile = client.post(
        "/v1/profiles", headers=headers, data={"display_name": "Private"}
    ).json()
    image = Image.new("RGB", (8, 8), (1, 2, 3))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    uploaded = client.post(
        f"/v1/profiles/{profile['profile_id']}/assets",
        headers=headers,
        data={"asset_kind": "pose_reference"},
        files={"file": ("pose.png", buffer.getvalue(), "image/png")},
    )
    assert uploaded.status_code == 201
    other = client.get(
        f"/v1/assets/{uploaded.json()['asset_id']}",
        headers={"Authorization": "Bearer other"},
    )
    assert other.status_code == 404


def test_private_profile_storage_is_enabled_by_default():
    from core24k.gateway.app import create_app
    app = create_app(
        verifier=MultiAccountVerifier(),
        expected_issuer="issuer",
        expected_audience="audience",
        clock=lambda: 1_800_000_000,
    )
    response = TestClient(app).get(
        "/v1/profiles", headers={"Authorization": "Bearer valid"}
    )
    assert response.status_code == 200
    assert response.json() == {"items": []}


def test_sqlite_profiles_and_reference_assets_survive_app_recreation(tmp_path):
    database = tmp_path / "persistent-core.sqlite3"
    first = TestClient(create_app(
        verifier=MultiAccountVerifier(),
        expected_issuer="issuer",
        expected_audience="audience",
        database_path=database,
        clock=lambda: 1_800_000_000,
    ))
    headers = {"Authorization": "Bearer valid"}
    created = first.post(
        "/v1/profiles", headers=headers, data={"display_name": "Persistent Kara"}
    )
    assert created.status_code == 201
    profile_id = created.json()["profile_id"]

    image = Image.new("RGB", (16, 16), (90, 110, 130))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    uploaded = first.post(
        f"/v1/profiles/{profile_id}/assets",
        headers=headers,
        data={"asset_kind": "face_reference"},
        files={"file": ("face.png", buffer.getvalue(), "image/png")},
    )
    assert uploaded.status_code == 201
    asset_id = uploaded.json()["asset_id"]

    second = TestClient(create_app(
        verifier=MultiAccountVerifier(),
        expected_issuer="issuer",
        expected_audience="audience",
        database_path=database,
        clock=lambda: 1_800_000_000,
    ))
    profiles = second.get("/v1/profiles", headers=headers)
    assert profiles.status_code == 200
    assert any(item["profile_id"] == profile_id for item in profiles.json()["items"])
    restored = second.get(f"/v1/assets/{asset_id}", headers=headers)
    assert restored.status_code == 200
    assert restored.content[:4] == bytes((137, 80, 78, 71))


def test_edit_job_requires_source_asset_from_selected_private_profile():
    client = configured_client()
    headers = {"Authorization": "Bearer valid", "Idempotency-Key": "edit-source-1"}
    profile = client.post(
        "/v1/profiles", headers=headers, data={"display_name": "Edit source"}
    ).json()
    image = Image.new("RGB", (16, 16), (90, 110, 130))
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    uploaded = client.post(
        f"/v1/profiles/{profile['profile_id']}/assets",
        headers=headers,
        data={"asset_kind": "other"},
        files={"file": ("source.png", buffer.getvalue(), "image/png")},
    )
    assert uploaded.status_code == 201
    accepted = client.post(
        "/v1/jobs",
        headers=headers,
        json={
            "operation": "edit",
            "prompt": "Change the background",
            "profile_id": profile["profile_id"],
            "parameters": {"source_asset_id": uploaded.json()["asset_id"]},
        },
    )
    assert accepted.status_code == 202

    other_profile = client.post(
        "/v1/profiles",
        headers={"Authorization": "Bearer valid"},
        data={"display_name": "Different profile"},
    ).json()
    rejected = client.post(
        "/v1/jobs",
        headers={"Authorization": "Bearer valid", "Idempotency-Key": "edit-source-2"},
        json={
            "operation": "edit",
            "prompt": "Try to cross profile",
            "profile_id": other_profile["profile_id"],
            "parameters": {"source_asset_id": uploaded.json()["asset_id"]},
        },
    )
    assert rejected.status_code == 404


def test_job_submission_rejects_unknown_private_profile():
    client = configured_client()
    response = client.post(
        "/v1/jobs",
        headers={"Authorization": "Bearer valid", "Idempotency-Key": "missing-profile"},
        json={
            "operation": "generate",
            "prompt": "Portrait",
            "profile_id": "not-a-profile",
        },
    )
    assert response.status_code == 404


def test_gateway_lifecycle_starts_and_stops_injected_native_worker():
    class FakeWorkerApplication:
        def __init__(self):
            self.started = Event()
            self.stopped = Event()

        def run_forever(self):
            self.started.set()
            self.stopped.wait(timeout=5)

        def stop(self):
            self.stopped.set()

    worker = FakeWorkerApplication()
    app = create_app(
        verifier=MultiAccountVerifier(),
        expected_issuer="issuer",
        expected_audience="audience",
        native_worker=worker,
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert worker.started.wait(timeout=2)
    assert worker.stopped.is_set()


def test_gateway_health_reports_worker_that_exits_unexpectedly():
    class ExitedWorker:
        def run_forever(self):
            return None

        def stop(self):
            return None

    app = create_app(
        verifier=MultiAccountVerifier(),
        expected_issuer="issuer",
        expected_audience="audience",
        native_worker=ExitedWorker(),
    )
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 503
        assert response.json()["detail"]["native_worker"] == "not_running"
