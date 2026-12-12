"""Tenant-scoped durable PostgreSQL adapter for native neural memory vectors."""
from __future__ import annotations

from contextlib import AbstractContextManager
from typing import Any, Callable

import torch
from torch import Tensor

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.memory.neural import NeuralMemoryBatch, NeuralMemoryEntry

ConnectionFactory = Callable[[], AbstractContextManager[Any]]


class PostgresNeuralMemoryRepository:
    """Durable tenant-isolated store. Vectors are float32 bytes, never pickle."""

    def __init__(self, connection_factory: ConnectionFactory, *, width: int) -> None:
        if type(width) is not int or not 1 <= width <= 8192:
            raise ValueError("width must be an integer in [1, 8192]")
        self._connection_factory = connection_factory
        self.width = width

    @staticmethod
    def _install_tenant(cursor: Any, context: PrincipalContext) -> None:
        cursor.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (context.tenant.tenant_id,),
        )

    @staticmethod
    def _encode(vector: Tensor, width: int) -> bytes:
        if not isinstance(vector, Tensor) or vector.ndim != 1 or vector.numel() != width:
            raise ValueError("memory vector must be one-dimensional and match repository width")
        if not bool(torch.isfinite(vector).all()):
            raise ValueError("memory vector must contain only finite values")
        return vector.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes()

    @staticmethod
    def _decode(payload: bytes | bytearray | memoryview, width: int) -> Tensor:
        raw = bytes(payload)
        if len(raw) != width * 4:
            raise ValueError("stored memory vector has an invalid byte length")
        return torch.frombuffer(bytearray(raw), dtype=torch.float32).clone()

    def add(self, entry: NeuralMemoryEntry, context: PrincipalContext) -> None:
        if not isinstance(entry, NeuralMemoryEntry):
            raise TypeError("entry must be a NeuralMemoryEntry")
        require_same_tenant(entry.tenant_id, context)
        if entry.key.numel() != self.width:
            raise ValueError("entry width does not match repository width")
        key = self._encode(entry.key, self.width)
        value = self._encode(entry.value, self.width)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """
                        INSERT INTO core_neural_memories (
                            tenant_id, entry_id, vector_width, key_vector, value_vector,
                            source, license_id, rights_verified
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, TRUE)
                        """,
                        (entry.tenant_id, entry.entry_id, self.width, key, value,
                         entry.source, entry.license_id),
                    )

    def entries_for_tenant(
        self, tenant_id: str, context: PrincipalContext,
    ) -> tuple[NeuralMemoryEntry, ...]:
        require_same_tenant(tenant_id, context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """
                        SELECT entry_id, tenant_id, vector_width, key_vector, value_vector,
                               source, license_id, rights_verified
                        FROM core_neural_memories
                        WHERE tenant_id = %s
                        ORDER BY entry_id ASC
                        """,
                        (tenant_id,),
                    )
                    rows = cursor.fetchall()
        entries = []
        for row in rows:
            row_width = int(row[2])
            if row_width != self.width:
                raise ValueError("stored memory width differs from repository configuration")
            entries.append(NeuralMemoryEntry(
                entry_id=str(row[0]), tenant_id=str(row[1]),
                key=self._decode(row[3], row_width),
                value=self._decode(row[4], row_width),
                source=str(row[5]), license_id=str(row[6]),
                rights_verified=bool(row[7]),
            ))
        return tuple(entries)

    def retrieve(
        self, query: Tensor, *, tenant_id: str, context: PrincipalContext, limit: int = 8,
    ) -> NeuralMemoryBatch:
        require_same_tenant(tenant_id, context)
        if not isinstance(query, Tensor) or query.ndim != 1 or query.numel() != self.width:
            raise ValueError("query must be a vector matching repository width")
        if not bool(torch.isfinite(query).all()):
            raise ValueError("query must contain only finite values")
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        entries = self.entries_for_tenant(tenant_id, context)
        if not entries:
            return NeuralMemoryBatch(
                (), torch.empty((1, 0, self.width), dtype=torch.float32),
                torch.empty((1, 0, self.width), dtype=torch.float32),
                torch.empty((1, 0), dtype=torch.bool),
            )
        keys = torch.stack([item.key for item in entries])
        scores = torch.nn.functional.cosine_similarity(
            keys, query.detach().to(device="cpu", dtype=torch.float32).unsqueeze(0), dim=-1,
        )
        ranked = sorted(
            range(len(entries)),
            key=lambda index: (-float(scores[index]), entries[index].entry_id),
        )[:limit]
        selected = [entries[index] for index in ranked]
        return NeuralMemoryBatch(
            tuple(item.entry_id for item in selected),
            torch.stack([item.key for item in selected]).unsqueeze(0),
            torch.stack([item.value for item in selected]).unsqueeze(0),
            torch.ones((1, len(selected)), dtype=torch.bool),
        )

    def reinforce(
        self, entry_id: str, *, amount: int, context: PrincipalContext,
        operation_id: str | None = None,
    ) -> int:
        """Increment support; operation_id makes retries exactly-once per tenant."""
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise ValueError("entry_id must be non-empty")
        if type(amount) is not int or amount < 1:
            raise ValueError("amount must be a positive integer")
        if operation_id is not None and (
            not isinstance(operation_id, str) or not operation_id.strip()
            or len(operation_id) > 256
        ):
            raise ValueError("operation_id must be a non-empty string of at most 256 characters")
        tenant_id = context.tenant.tenant_id
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    if operation_id is not None:
                        cursor.execute(
                            """
                            INSERT INTO core_neural_memory_reinforcement_events
                                (tenant_id, operation_id, entry_id, amount)
                            SELECT tenant_id, %s, entry_id, %s
                            FROM core_neural_memories
                            WHERE tenant_id = %s AND entry_id = %s
                            ON CONFLICT (tenant_id, operation_id) DO NOTHING
                            RETURNING operation_id
                            """,
                            (operation_id.strip(), amount, tenant_id, entry_id.strip()),
                        )
                        inserted = cursor.fetchone()
                        if inserted is None:
                            cursor.execute(
                                """
                                SELECT entry_id, amount
                                FROM core_neural_memory_reinforcement_events
                                WHERE tenant_id = %s AND operation_id = %s
                                """,
                                (tenant_id, operation_id.strip()),
                            )
                            prior = cursor.fetchone()
                            if prior is None:
                                raise KeyError("memory entry does not exist in the authenticated tenant")
                            if str(prior[0]) != entry_id.strip() or int(prior[1]) != amount:
                                raise ValueError("operation_id was already used for a different reinforcement")
                            cursor.execute(
                                """
                                SELECT support_count
                                FROM core_neural_memory_reinforcements
                                WHERE tenant_id = %s AND entry_id = %s
                                """,
                                (tenant_id, entry_id.strip()),
                            )
                            current = cursor.fetchone()
                            return int(current[0]) if current is not None else 0

                    cursor.execute(
                        """
                        INSERT INTO core_neural_memory_reinforcements
                            (tenant_id, entry_id, support_count)
                        SELECT tenant_id, entry_id, %s
                        FROM core_neural_memories
                        WHERE tenant_id = %s AND entry_id = %s
                        ON CONFLICT (tenant_id, entry_id)
                        DO UPDATE SET support_count =
                            core_neural_memory_reinforcements.support_count + EXCLUDED.support_count,
                            updated_at = now()
                        RETURNING support_count
                        """,
                        (amount, tenant_id, entry_id.strip()),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        raise KeyError("memory entry does not exist in the authenticated tenant")
                    return int(row[0])

    def reinforcement_count(self, entry_id: str, context: PrincipalContext) -> int:
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise ValueError("entry_id must be non-empty")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor, context)
                    cursor.execute(
                        """
                        SELECT support_count
                        FROM core_neural_memory_reinforcements
                        WHERE tenant_id = %s AND entry_id = %s
                        """,
                        (context.tenant.tenant_id, entry_id.strip()),
                    )
                    row = cursor.fetchone()
                    return int(row[0]) if row is not None else 0
