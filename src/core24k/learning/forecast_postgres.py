"""PostgreSQL tenant-scoped persistence for action forecast calibration."""
from __future__ import annotations
import json
from typing import Any, Callable, ContextManager, Mapping
from core24k.auth.session import PrincipalContext, require_same_tenant
class PostgresActionForecastStore:
    """Durable tenant snapshot adapter; use one active calibrator writer per tenant."""
    EMPTY={"pending":{},"records":[],"completed":[],"comparisons":[],"switches":[],"active_actions":{}}
    def __init__(self, connection_factory: Callable[[], ContextManager[Any]]) -> None:
        if not callable(connection_factory): raise TypeError("connection_factory must be callable")
        self._connection_factory=connection_factory
        self._revisions: dict[str, int] = {}
    @staticmethod
    def _tenant(context: PrincipalContext) -> str:
        if not isinstance(context,PrincipalContext): raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(context.tenant.tenant_id,context); return context.tenant.tenant_id
    @staticmethod
    def _install_tenant(cursor: Any,context: PrincipalContext) -> None:
        cursor.execute("SELECT set_config('app.tenant_id', %s, true)",(context.tenant.tenant_id,))
    def load_state(self,*,context: PrincipalContext)->dict[str,Any]:
        tenant=self._tenant(context)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor,context)
                    cursor.execute("SELECT state_json,revision FROM core_action_forecast_state WHERE tenant_id = %s",(tenant,))
                    row=cursor.fetchone()
        if row is None:
            self._revisions[tenant]=0
            return dict(self.EMPTY)
        state=row[0] if isinstance(row[0],dict) else json.loads(row[0])
        if not isinstance(state,dict):raise ValueError("stored forecast state must be a JSON object")
        self._revisions[tenant]=int(row[1])
        return state
    def save_state(self,state:Mapping[str,Any],*,context:PrincipalContext)->None:
        tenant=self._tenant(context)
        if not isinstance(state,Mapping):raise TypeError("state must be a mapping")
        payload=json.dumps(state,sort_keys=True,separators=(",",":"),allow_nan=False)
        with self._connection_factory() as connection:
            with connection.transaction():
                with connection.cursor() as cursor:
                    self._install_tenant(cursor,context)
                    revision=self._revisions.get(tenant,0)
                    if revision==0:
                        cursor.execute("""INSERT INTO core_action_forecast_state(tenant_id,state_json,revision,updated_at)
                        VALUES(%s,%s::jsonb,1,now()) ON CONFLICT(tenant_id) DO NOTHING RETURNING revision""",(tenant,payload))
                    else:
                        cursor.execute("""UPDATE core_action_forecast_state SET state_json=%s::jsonb,
                        revision=revision+1,updated_at=now() WHERE tenant_id=%s AND revision=%s RETURNING revision""",
                        (payload,tenant,revision))
                    row=cursor.fetchone()
                    if row is None:raise RuntimeError("forecast calibration revision conflict; reload before writing")
                    self._revisions[tenant]=int(row[0])
