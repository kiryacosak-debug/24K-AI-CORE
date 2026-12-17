"""Tenant-authenticated source and binary-mask loader for precision editing."""
from __future__ import annotations

from io import BytesIO
from typing import Any

from core24k.auth.session import PrincipalContext
from core24k.storage.private_assets import AssetKind, PrivateAssetService


class PrivateAssetEditLoader:
    """Decode edit source/mask assets from the authenticated private asset store.

    Edit source and mask uploads use the existing OTHER asset kind; the
    request role is established by the edit request, not by trusting a URI.
    Masks must be exact black/white images (0 protected, 255 editable).
    """

    def __init__(self, assets: PrivateAssetService, *, input_range: str = "zero_to_one") -> None:
        if input_range not in ("zero_to_one", "minus_one_to_one"):
            raise ValueError("input_range must be zero_to_one or minus_one_to_one")
        self.assets = assets
        self.input_range = input_range

    def _read(
        self, reference_id: str, *, tenant_id: str,
        principal_context: PrincipalContext | None,
    ) -> tuple[Any, bytes]:
        if principal_context is None:
            raise PermissionError("verified principal context is required for edit assets")
        if principal_context.tenant.tenant_id != tenant_id:
            raise PermissionError("edit asset tenant does not match verified principal")
        return self.assets.read_private_asset(
            reference_id, principal_context, expected_kind=AssetKind.OTHER,
        )

    def load_source(
        self, reference_id: str, *, tenant_id: str,
        principal_context: PrincipalContext | None = None,
    ) -> Any:
        import numpy as np
        import torch
        from PIL import Image
        from core24k.editing.conditioning import EditSource

        record, content = self._read(
            reference_id, tenant_id=tenant_id, principal_context=principal_context,
        )
        with Image.open(BytesIO(content)) as image:
            rgb = image.convert("RGB")
            values = np.asarray(rgb, dtype=np.float32) / 255.0
        height, width, channels = values.shape
        pixels = torch.from_numpy(values.copy()).permute(2, 0, 1).unsqueeze(0).contiguous()
        if self.input_range == "minus_one_to_one":
            pixels = pixels * 2.0 - 1.0
        return EditSource(
            reference_id=reference_id, pixels=pixels, width=width, height=height,
            channels=channels, rights_verified=False,
            provenance=f"private_asset:{record.content_sha256}",
            profile_id=record.profile_id,
        )

    def load_mask(
        self, reference_id: str, *, tenant_id: str,
        principal_context: PrincipalContext | None = None,
    ) -> Any:
        import numpy as np
        import torch
        from PIL import Image
        from core24k.editing.conditioning import EditMask

        _record, content = self._read(
            reference_id, tenant_id=tenant_id, principal_context=principal_context,
        )
        with Image.open(BytesIO(content)) as image:
            gray = np.asarray(image.convert("L"), dtype=np.uint8)
        if not np.isin(gray, (0, 255)).all():
            raise ValueError("edit mask must contain only pure black and white pixels")
        height, width = gray.shape
        values = torch.from_numpy((gray == 255).astype(np.float32)).unsqueeze(0).unsqueeze(0)
        return EditMask(
            reference_id=reference_id, values=values, width=width, height=height,
            profile_id=_record.profile_id,
        )
