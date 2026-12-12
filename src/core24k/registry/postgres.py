"""Tenant-scoped PostgreSQL active-version pointer store."""
from __future__ import annotations

from typing import Any, Callable, ContextManager

ConnectionFactory = Callable[[], ContextManager[Any]]


class PostgresActiveVersionStore:
    """Durable CAS store for model active-version pointers.

    The tenant is fixed at construction so callers cannot choose another
    tenant per operation. Database RLS remains the final isolation boundary.
    """

    def __init__(self, connection_factory: ConnectionFactory, *, tenant_id: str) -> None:
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id is required")
        self._connection_factory = connection_factory
        self._tenant_id = tenant_id

    def _install_tenant(self, cursor: Any) -> None:
        cursor.execute(
            "SELECT set_config('app.tenant_id', %s, true)",
            (self._tenant_id,),
        )

    def register_initial(self, model_id: str, version: str) -> None:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id is required")
        if not isinstance(version, str) or not version.strip():
            raise ValueError("version is required")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor)
                    cursor.execute(
                        """
                        INSERT INTO core_model_active_versions
                            (tenant_id, model_id, active_version)
                        VALUES (%s, %s, %s)
                        ON CONFLICT (tenant_id, model_id) DO NOTHING
                        RETURNING active_version
                        """,
                        (self._tenant_id, model_id, version),
                    )
                    if cursor.fetchone() is None:
                        raise ValueError("an active version is already registered")

    def get_active(self, model_id: str) -> str:
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id is required")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor)
                    cursor.execute(
                        """
                        SELECT active_version
                        FROM core_model_active_versions
                        WHERE tenant_id = %s AND model_id = %s
                        """,
                        (self._tenant_id, model_id),
                    )
                    row = cursor.fetchone()
                    if row is None:
                        raise LookupError("model has no active version")
                    return str(row[0])

    def compare_and_swap(
        self, model_id: str, *, expected_version: str, new_version: str
    ) -> bool:
        if not all(isinstance(value, str) and value.strip() for value in (
            model_id, expected_version, new_version
        )):
            raise ValueError("model_id and versions are required")
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor)
                    cursor.execute(
                        """
                        UPDATE core_model_active_versions
                        SET active_version = %s, updated_at = now()
                        WHERE tenant_id = %s AND model_id = %s
                          AND active_version = %s
                        RETURNING active_version
                        """,
                        (new_version, self._tenant_id, model_id, expected_version),
                    )
                    return cursor.fetchone() is not None
