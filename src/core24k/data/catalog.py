"""Dataset provenance and deterministic duplicate indexing; no network collection."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

@dataclass(frozen=True)
class AssetRecord:
    asset_id: str
    sha256: str
    source: str
    license_id: str
    consent_or_rights_verified: bool
    caption: str = ""

    def eligible(self) -> bool:
        return bool(self.asset_id and self.source and self.license_id and
                    self.consent_or_rights_verified and len(self.sha256) == 64)

class DatasetCatalog:
    def __init__(self) -> None:
        self._by_hash: dict[str, AssetRecord] = {}

    def add_file(self, path: str | Path, *, source: str, license_id: str,
                 rights_verified: bool, caption: str = "") -> AssetRecord:
        file_path = Path(path)
        digest = sha256(file_path.read_bytes()).hexdigest()
        record = AssetRecord(digest[:16], digest, source, license_id, rights_verified, caption)
        if not record.eligible():
            raise PermissionError("asset lacks verified provenance or usage rights")
        if digest in self._by_hash:
            raise ValueError("exact duplicate asset")
        self._by_hash[digest] = record
        return record

    def records(self) -> tuple[AssetRecord, ...]:
        return tuple(self._by_hash.values())
