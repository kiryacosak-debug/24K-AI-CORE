"""Lease-based outbox relay with at-least-once delivery semantics."""
from __future__ import annotations
import json, math, re
from dataclasses import dataclass, replace
from threading import RLock
from typing import Any, Mapping, Protocol
from uuid import uuid4
from core24k.auth.session import PrincipalContext
from core24k.dispatch.signing import DispatchMessageSigner
@dataclass(frozen=True)
class OutboxEvent:
    outbox_id:str; tenant_id:str; aggregate_type:str; aggregate_id:str; event_type:str
    payload:Mapping[str,Any]; created_at:float; available_at:float; attempt_count:int=0
    published_at:float|None=None; lease_owner:str|None=None; lease_token:str|None=None
    lease_expires_at:float|None=None; last_error_code:str|None=None
@dataclass(frozen=True)
class PublishedMessage:
    message_id:str; tenant_id:str; event_type:str; aggregate_id:str
    payload:Mapping[str,Any]; signature:str
class OutboxRepository(Protocol):
    def claim_next(self,context:PrincipalContext,worker_id:str,now:float,lease_seconds:int)->OutboxEvent|None: ...
    def mark_published(self,event_id:str,lease_token:str,context:PrincipalContext,now:float)->OutboxEvent: ...
    def retry(self,event_id:str,lease_token:str,context:PrincipalContext,now:float,delay:float,error_code:str)->OutboxEvent: ...
class MessagePublisher(Protocol):
    def publish(self,message:PublishedMessage)->None: ...
def retry_delay_seconds(attempt_count:int,*,base_seconds:float=1.0,max_seconds:float=300.0)->float:
    if attempt_count<1 or not math.isfinite(base_seconds) or not math.isfinite(max_seconds) or base_seconds<=0 or max_seconds<base_seconds or max_seconds>86400: raise ValueError("invalid retry bounds")
    return min(base_seconds*(2**min(attempt_count-1,16)),max_seconds)
def _safe_payload(payload:Mapping[str,Any])->dict[str,Any]:
    value=json.loads(json.dumps(dict(payload),allow_nan=False))
    forbidden=re.compile(r"(?:prompt|token|password|secret|api[_-]?key|authorization|signed[_-]?url|embedding|image[_-]?bytes|photo|image)",re.I)
    def visit(node:Any)->None:
        if isinstance(node,dict):
            for key,child in node.items():
                if not isinstance(key,str) or forbidden.search(key): raise ValueError("sensitive outbox field")
                visit(child)
        elif isinstance(node,list):
            for child in node: visit(child)
    visit(value); return value
class InMemoryOutboxRepository:
    """Test adapter only; not durable."""
    def __init__(self)->None: self._events={}; self._lock=RLock()
    def add(self,event:OutboxEvent)->None:
        _safe_payload(event.payload)
        with self._lock: self._events[event.outbox_id]=event
    def claim_next(self,context:PrincipalContext,worker_id:str,now:float,lease_seconds:int)->OutboxEvent|None:
        if not worker_id.strip() or not 1<=lease_seconds<=3600: raise ValueError("invalid lease")
        with self._lock:
            rows=[e for e in self._events.values() if e.tenant_id==context.tenant.tenant_id and e.published_at is None and e.available_at<=now and (e.lease_expires_at is None or e.lease_expires_at<=now)]
            if not rows:return None
            e=min(rows,key=lambda x:(x.available_at,x.created_at,x.outbox_id))
            v=replace(e,attempt_count=e.attempt_count+1,lease_owner=worker_id,lease_token=str(uuid4()),lease_expires_at=now+lease_seconds); self._events[e.outbox_id]=v; return v
    def _leased(self,event_id:str,token:str,context:PrincipalContext,now:float)->OutboxEvent:
        e=self._events.get(event_id)
        if e is None or e.tenant_id!=context.tenant.tenant_id: raise LookupError("event unavailable")
        if e.lease_token!=token or e.lease_expires_at is None or e.lease_expires_at<=now or e.published_at is not None: raise RuntimeError("lease lost")
        return e
    def mark_published(self,event_id:str,lease_token:str,context:PrincipalContext,now:float)->OutboxEvent:
        with self._lock:
            e=self._leased(event_id,lease_token,context,now); v=replace(e,published_at=now,lease_owner=None,lease_token=None,lease_expires_at=None); self._events[event_id]=v; return v
    def retry(self,event_id:str,lease_token:str,context:PrincipalContext,now:float,delay:float,error_code:str)->OutboxEvent:
        if not math.isfinite(delay) or not 0<=delay<=86400 or not re.fullmatch(r"[a-z0-9_.-]{1,96}",error_code): raise ValueError("invalid retry")
        with self._lock:
            e=self._leased(event_id,lease_token,context,now); v=replace(e,available_at=now+delay,lease_owner=None,lease_token=None,lease_expires_at=None,last_error_code=error_code); self._events[event_id]=v; return v
class OutboxRelay:
    def __init__(
        self, repository:OutboxRepository, publisher:MessagePublisher,
        message_signer:DispatchMessageSigner, *, lease_seconds:int=30,
    )->None:
        if not 1<=lease_seconds<=3600: raise ValueError("invalid lease")
        if not callable(getattr(message_signer,"sign",None)):
            raise TypeError("outbox relay requires a dispatch message signer")
        self.repository,self.publisher,self.message_signer,self.lease_seconds=repository,publisher,message_signer,lease_seconds
    def run_once(self,context:PrincipalContext,worker_id:str,*,now:float)->str|None:
        e=self.repository.claim_next(context,worker_id,now,self.lease_seconds)
        if e is None:return None
        signature=self.message_signer.sign(
            message_id=e.outbox_id, tenant_id=e.tenant_id,
            event_type=e.event_type, aggregate_id=e.aggregate_id,
        )
        msg=PublishedMessage(
            e.outbox_id,e.tenant_id,e.event_type,e.aggregate_id,
            _safe_payload(e.payload),signature,
        )
        try:self.publisher.publish(msg)
        except Exception:
            self.repository.retry(e.outbox_id,e.lease_token or "",context,now,retry_delay_seconds(e.attempt_count),"publisher_error"); return "retry_scheduled"
        self.repository.mark_published(e.outbox_id,e.lease_token or "",context,now); return "published"
