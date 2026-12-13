from io import BytesIO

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


def test_private_asset_routes_fail_closed_when_storage_is_not_configured():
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
    assert response.status_code == 503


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
