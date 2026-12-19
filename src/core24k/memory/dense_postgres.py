"""PostgreSQL pgvector adapter for tenant-scoped dense memory retrieval.

The encoder is supplied by the deployment and must be a trained/validated
model. This adapter does not generate synthetic embeddings or download weights.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Callable, ContextManager, Protocol, Sequence

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.memory.cognitive import DenseMemoryCandidate
from core24k.memory.retrieval import MemoryRecord

ConnectionFactory = Callable[[], ContextManager[Any]]


class TextEmbeddingEncoder(Protocol):
    def encode_query(self, text: str) -> Sequence[float]: ...
    def encode_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...


class PostgresDenseMemoryRetriever:
    """Tenant/context-filtered pgvector retrieval plus idempotent source indexing."""

    def __init__(
        self, connection_factory: ConnectionFactory, encoder: TextEmbeddingEncoder, *,
        dimension: int, encoder_id: str, encoder_fingerprint: str,
    ) -> None:
        if not callable(connection_factory):
            raise TypeError("connection_factory must be callable")
        if not callable(getattr(encoder, "encode_query", None)) or not callable(
            getattr(encoder, "encode_documents", None)
        ):
            raise TypeError("encoder must implement encode_query() and encode_documents()")
        if type(dimension) is not int or not 1 <= dimension <= 2000:
            raise ValueError("embedding dimension must be between 1 and 2000")
        if not isinstance(encoder_id, str) or not encoder_id.strip() or len(encoder_id) > 128:
            raise ValueError("encoder_id must be bounded and non-empty")
        if not isinstance(encoder_fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", encoder_fingerprint):
            raise ValueError("encoder_fingerprint must be a lowercase SHA-256 digest")
        self._connection_factory = connection_factory
        self.encoder = encoder
        self.dimension = dimension
        self.encoder_id = encoder_id.strip()
        self.encoder_fingerprint = encoder_fingerprint

    @staticmethod
    def _scope(context: PrincipalContext, context_ref: str, tenant_id: str | None = None) -> tuple[str, str]:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        authenticated_tenant = context.tenant.tenant_id
        require_same_tenant(authenticated_tenant, context)
        if tenant_id is not None and tenant_id != authenticated_tenant:
            raise PermissionError("dense memory tenant does not match authenticated context")
        if not isinstance(context_ref, str) or not context_ref.startswith(authenticated_tenant + ":"):
            raise PermissionError("dense memory context must be bound to the authenticated tenant")
        if len(context_ref) > 256 or not context_ref[len(authenticated_tenant) + 1:]:
            raise ValueError("dense memory context reference is invalid")
        return authenticated_tenant, context_ref

    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (context.tenant.tenant_id,),
        )

    def _vector(self, raw: Any) -> tuple[float, ...]:
        if callable(getattr(raw, "tolist", None)):
            raw = raw.tolist()
        if not isinstance(raw, (list, tuple)) or len(raw) != self.dimension:
            raise ValueError("embedding output has an unexpected dimension")
        vector = tuple(float(value) for value in raw)
        if any(not math.isfinite(value) for value in vector):
            raise ValueError("embedding contains non-finite values")
        norm = math.sqrt(sum(value * value for value in vector))
        if norm <= 1e-12:
            raise ValueError("embedding has zero norm")
        return tuple(value / norm for value in vector)

    @staticmethod
    def _literal(vector: tuple[float, ...]) -> str:
        return "[" + ",".join(format(value, ".9g") for value in vector) + "]"

    def index_records(
        self, records: tuple[MemoryRecord, ...], *,
        context: PrincipalContext, context_ref: str,
    ) -> int:
        """Index rights-verified source records after their provenance rows persist."""
        tenant, scope = self._scope(context, context_ref)
        if not isinstance(records, tuple) or not records or len(records) > 512:
            raise ValueError("dense indexing requires 1 to 512 source records")
        for record in records:
            if not isinstance(record, MemoryRecord) or record.tenant_id != tenant:
                raise PermissionError("dense indexing accepts only authenticated tenant records")
            if record.rights_verified is not True or not record.provenance.strip():
                raise PermissionError("dense indexing requires rights-attested provenance")
        raw_vectors = self.encoder.encode_documents(tuple(item.content for item in records))
        if callable(getattr(raw_vectors, "tolist", None)):
            raw_vectors = raw_vectors.tolist()
        if not isinstance(raw_vectors, (list, tuple)) or len(raw_vectors) != len(records):
            raise ValueError("encoder must return one document embedding per source record")
        vectors = tuple(self._vector(item) for item in raw_vectors)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    for record, vector in zip(records, vectors):
                        digest = record.content_sha256
                        cursor.execute(
                            """INSERT INTO core_dense_memory_vectors
                               (tenant_id, context_ref, memory_id, encoder_id,
                                encoder_fingerprint, embedding, content, content_sha256,
                                memory_type, source, license_id, rights_provenance,
                                rights_verified, confidence, tags, created_at)
                               VALUES (%s, %s, %s, %s, %s, %s::vector, %s, %s,
                                       %s, %s, %s, %s, TRUE, %s, %s, %s)
                               ON CONFLICT (tenant_id, context_ref, encoder_fingerprint, memory_id)
                               DO NOTHING""",
                            (tenant, scope, record.memory_id, self.encoder_id,
                             self.encoder_fingerprint, self._literal(vector), record.content,
                             digest, record.memory_type, record.source, record.license_id,
                             record.provenance, record.confidence, list(record.tags),
                             record.created_at),
                        )
                        if cursor.rowcount == 0:
                            cursor.execute(
                                """SELECT content_sha256, encoder_id, source, license_id,
                                          rights_provenance, memory_type, confidence, tags
                                   FROM core_dense_memory_vectors
                                   WHERE tenant_id=%s AND context_ref=%s
                                     AND encoder_fingerprint=%s AND memory_id=%s""",
                                (tenant, scope, self.encoder_fingerprint, record.memory_id),
                            )
                            existing = cursor.fetchone()
                            if existing is None or (
                                str(existing[0]).strip() != digest
                                or existing[1] != self.encoder_id
                                or existing[2] != record.source
                                or existing[3] != record.license_id
                                or existing[4] != record.provenance
                                or existing[5] != record.memory_type
                                or float(existing[6]) != record.confidence
                                or tuple(existing[7] or ()) != record.tags
                            ):
                                raise ValueError("dense memory ID already exists with different immutable source metadata")
        return len(records)

    def retrieve(
        self, query: str, *, context_ref: str, tenant_id: str,
        limit: int, context: object,
    ) -> tuple[DenseMemoryCandidate, ...]:
        if not isinstance(query, str) or not query.strip() or len(query) > 4000:
            raise ValueError("dense memory query must be bounded and non-empty")
        if type(limit) is not int or not 1 <= limit <= 256:
            raise ValueError("dense memory limit must be between 1 and 256")
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        tenant, scope = self._scope(context, context_ref, tenant_id)
        vector = self._vector(self.encoder.encode_query(query))
        literal = self._literal(vector)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """SELECT memory_id, content, source,
                                  1.0 - (embedding <=> %s::vector) AS cosine_similarity
                           FROM core_dense_memory_vectors
                           WHERE tenant_id=%s AND context_ref=%s
                             AND encoder_fingerprint=%s AND rights_verified=TRUE
                           ORDER BY embedding <=> %s::vector ASC, memory_id ASC
                           LIMIT %s""",
                        (literal, tenant, scope, self.encoder_fingerprint, literal, limit),
                    )
                    rows = cursor.fetchall()
        return tuple(
            DenseMemoryCandidate(
                memory_id=str(row[0]), tenant_id=tenant, context_ref=scope,
                content=str(row[1]), source=str(row[2]),
                similarity=max(0.0, min(1.0, (1.0 + float(row[3])) / 2.0)),
                rights_verified=True, links=(str(row[0]),),
            )
            for row in rows
        )
