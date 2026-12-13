"""FastAPI gateway. Authentication is delegated to an injected verified identity provider."""
from __future__ import annotations

import time
from typing import Callable

from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from core24k.auth.session import (
    AuthenticationError, IdentityVerifier, PrincipalContext, authenticate_bearer_token,
)
from core24k.jobs.sqlite import SQLiteGenerationJobRepository
from core24k.jobs.engine import (
    GenerationJobService, IdempotencyConflict, JobConflict, JobNotFound,
    JobOperation, JobRequest, JobStatus,
)


class SubmitBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operation: JobOperation
    prompt: str = Field(min_length=1, max_length=12000)
    model_id: str = Field(default="default", min_length=1, max_length=128)
    profile_id: str | None = Field(default=None, max_length=128)
    parameters: dict[str, object] = Field(default_factory=dict)
    max_attempts: int = Field(default=3, ge=1, le=10)


def _public_job(job: object) -> dict[str, object]:
    # Explicit allow-list: never serialize lease tokens, worker IDs or raw internals.
    return {
        "job_id": job.job_id,
        "operation": job.operation.value,
        "status": job.status.value,
        "profile_id": job.profile_id,
        "attempt_count": job.attempt_count,
        "max_attempts": job.max_attempts,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "error_code": job.error_code,
        "result_ref": job.result_ref,
        "finished_at": job.finished_at,
    }


def create_app(
    *,
    verifier: IdentityVerifier,
    jobs: GenerationJobService | None = None,
    expected_issuer: str,
    expected_audience: str,
    database_path: str | Path = "data/24k-core.sqlite3",
    clock: Callable[[], float] = time.time,
) -> FastAPI:
    """Create an app with dependencies supplied by the deployment, never from clients."""
    if not expected_issuer.strip() or not expected_audience.strip():
        raise ValueError("issuer and audience configuration are required")
    if jobs is None:
        jobs = GenerationJobService(SQLiteGenerationJobRepository(database_path))
    app = FastAPI(title="24K AI CORE", version="0.2.0")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def studio() -> HTMLResponse:
        """Serve the first-party CORE control surface; generation stays worker-backed."""
        page = Path(__file__).with_name("ui.html")
        if not page.is_file():
            raise HTTPException(status_code=503, detail="CORE interface asset is unavailable")
        return HTMLResponse(page.read_text(encoding="utf-8"))

    def principal(authorization: str | None = Header(default=None)) -> PrincipalContext:
        try:
            context = authenticate_bearer_token(
                authorization, verifier, expected_issuer=expected_issuer,
                expected_audience=expected_audience,
            )
            if context.expires_at <= int(clock()):
                raise AuthenticationError("credential expired")
            return context
        except AuthenticationError as exc:
            raise HTTPException(status_code=401, detail="authentication required") from exc

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "component": "gateway"}

    @app.post("/v1/jobs", status_code=202)
    def submit(body: SubmitBody, request: Request, context: PrincipalContext = Depends(principal)) -> dict[str, object]:
        key = request.headers.get("Idempotency-Key", "")
        if not key:
            raise HTTPException(status_code=400, detail="Idempotency-Key header is required")
        payload = {**body.parameters, "prompt": body.prompt, "model_id": body.model_id}
        try:
            job = jobs.submit(
                JobRequest(body.operation, payload, key, body.profile_id, body.max_attempts),
                context, now=clock(),
            )
            return _public_job(job)
        except IdempotencyConflict as exc:
            raise HTTPException(status_code=409, detail="idempotency key conflict") from exc
        except JobConflict as exc:
            raise HTTPException(status_code=409, detail="job request conflicts with current state") from exc
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail="invalid job request") from exc

    @app.get("/v1/jobs")
    def list_jobs(limit: int = 50, context: PrincipalContext = __import__("fastapi").Depends(principal)) -> dict[str, object]:
        try:
            return {"items": [_public_job(item) for item in jobs.repository.list_for(context, limit)]}
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="invalid limit") from exc

    @app.get("/v1/jobs/{job_id}")
    def get_job(job_id: str, context: PrincipalContext = __import__("fastapi").Depends(principal)) -> dict[str, object]:
        try:
            return _public_job(jobs.repository.get(job_id, context))
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc

    @app.delete("/v1/jobs/{job_id}")
    def cancel_job(job_id: str, context: PrincipalContext = __import__("fastapi").Depends(principal)) -> dict[str, object]:
        try:
            return _public_job(jobs.repository.cancel(job_id, context, now=clock()))
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc
        except JobConflict as exc:
            raise HTTPException(status_code=409, detail="job cannot be cancelled") from exc

    return app
