"""Tenant-authenticated loader bridging canonical references to private assets."""
from __future__ import annotations

from typing import Any

from core24k.auth.session import PrincipalContext
from core24k.identity.reference_bank import IdentityReferenceBank
from core24k.storage.private_assets import AssetKind, PrivateAssetService


class PrivateAssetIdentityReferenceLoader:
    """Load canonical reference bytes only through the private asset service."""

    def __init__(
        self, *, assets: PrivateAssetService, reference_bank: IdentityReferenceBank
    ) -> None:
        self.assets = assets
        self.reference_bank = reference_bank

    def load(
        self, reference_id: str, *, tenant_id: str,
        principal_context: PrincipalContext | None = None,
    ) -> Any:
        from core24k.conditioning.image_references import ReferenceAsset

        if principal_context is None:
            raise PermissionError("verified principal context is required for identity asset loading")
        if principal_context.tenant.tenant_id != tenant_id:
            raise PermissionError("identity asset tenant does not match verified principal")
        bank = self.reference_bank
        if callable(getattr(bank, "for_context", None)):
            bank = bank.for_context(principal_context)
        reference = bank.get(reference_id)
        prefix = "private-asset://"
        if not reference.asset_uri.startswith(prefix):
            raise PermissionError("canonical identity reference does not resolve to a private asset")
        asset_id = reference.asset_uri[len(prefix):]
        if not asset_id:
            raise PermissionError("canonical identity reference has an invalid asset URI")
        if not reference.rights_verified or not reference.rights_provenance.strip():
            raise PermissionError("canonical identity reference has no explicit rights attestation")
        record, content = self.assets.read_private_asset(asset_id, principal_context)
        if record.asset_kind not in (AssetKind.FACE_REFERENCE, AssetKind.POSE_REFERENCE):
            raise PermissionError("asset is not approved for identity or pose conditioning")
        return ReferenceAsset(
            reference_id=reference_id,
            content=content,
            rights_verified=reference.rights_verified,
            provenance=f"{reference.rights_provenance};private_asset:{record.content_sha256}",
        )
