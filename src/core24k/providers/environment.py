"""Concrete environment-driven control-plane deployment provider.

Wires verified OIDC authentication, PostgreSQL jobs/profiles/audit, and private
S3-compatible media storage. Native inference remains disabled until real,
signed checkpoints and the matching cognitive runtime are supplied.
"""
from __future__ import annotations

import os
from typing import Any, Mapping

from core24k.auth.session import VerifiedIdentity
from core24k.deployment import CoreDeploymentDependencies
from core24k.jobs.postgres import PostgresGenerationJobRepository
from core24k.profiles.postgres import PostgresProfileRepository
from core24k.storage.factory import build_private_asset_service


class OIDCJWTVerifier:
    """Verify JWTs against a pinned issuer/audience and provider JWKS endpoint."""

    def __init__(
        self, *, jwks_url: str, issuer: str, audience: str,
        algorithms: tuple[str, ...] = ("RS256", "ES256"),
        timeout_seconds: float = 5.0,
        admin_claim: str = "core_admin",
    ) -> None:
        if not jwks_url.startswith("https://"):
            raise ValueError("OIDC JWKS URL must use HTTPS")
        if not issuer.startswith("https://") or not audience.strip():
            raise ValueError("OIDC issuer must use HTTPS and audience must be configured")
        allowed = {"RS256", "ES256"}
        if not algorithms or any(item not in allowed for item in algorithms):
            raise ValueError("only explicitly approved asymmetric JWT algorithms are allowed")
        if not 1 <= timeout_seconds <= 30:
            raise ValueError("JWKS timeout must be between 1 and 30 seconds")
        try:
            import jwt
            from jwt import PyJWKClient
        except ImportError as exc:
            raise RuntimeError("install the deployment extra to enable OIDC verification") from exc
        self._jwt = jwt
        self._jwks = PyJWKClient(
            jwks_url, cache_jwk_set=True, lifespan=300,
            timeout=timeout_seconds,
        )
        self._issuer = issuer
        self._audience = audience
        self._algorithms = list(algorithms)
        self._admin_claim = admin_claim

    def verify(self, bearer_token: str) -> VerifiedIdentity:
        if not isinstance(bearer_token, str) or not bearer_token.strip():
            raise PermissionError("bearer token is required")
        try:
            signing_key = self._jwks.get_signing_key_from_jwt(bearer_token)
            claims = self._jwt.decode(
                bearer_token, signing_key.key,
                algorithms=self._algorithms,
                issuer=self._issuer,
                audience=self._audience,
                options={"require": ["exp", "iss", "aud", "sub"]},
                leeway=0,
            )
            subject = claims.get("sub")
            expires_at = claims.get("exp")
            admin = claims.get(self._admin_claim, False)
            if not isinstance(subject, str) or not subject.strip():
                raise ValueError("verified token subject is missing")
            if isinstance(expires_at, bool) or not isinstance(expires_at, (int, float)):
                raise ValueError("verified token expiry is invalid")
            if type(admin) is not bool:
                raise ValueError("admin claim must be a boolean")
            return VerifiedIdentity(
                subject=subject, issuer=str(claims["iss"]),
                audience=self._audience, expires_at=int(expires_at),
                is_admin=admin,
            )
        except Exception as exc:
            raise PermissionError("OIDC token verification failed") from exc


def _required(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise RuntimeError(f"required deployment setting {name} is missing")
    return value


def _boolean(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean environment value")


def _connection_factory(dsn: str, application_name: str):
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError("install the deployment extra for PostgreSQL support") from exc

    def connect():
        return psycopg.connect(
            dsn, connect_timeout=5,
            application_name=application_name, autocommit=False,
        )
    return connect


def build_environment_dependencies(
    environ: Mapping[str, str] | None = None,
) -> CoreDeploymentDependencies:
    """Build the durable control plane from deployment-owned environment values."""
    env = os.environ if environ is None else environ
    database_url = _required(env, "CORE_DATABASE_URL")
    issuer = _required(env, "CORE_OIDC_ISSUER")
    audience = _required(env, "CORE_OIDC_AUDIENCE")
    jwks_url = _required(env, "CORE_OIDC_JWKS_URL")
    bucket = _required(env, "CORE_PRIVATE_ASSET_BUCKET")

    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:
        raise RuntimeError("install the deployment extra for private S3 storage") from exc

    connection_factory = _connection_factory(database_url, "24k-core-control-plane")
    verifier = OIDCJWTVerifier(
        jwks_url=jwks_url, issuer=issuer, audience=audience,
        algorithms=tuple(
            item.strip() for item in env.get("CORE_OIDC_ALGORITHMS", "RS256,ES256").split(",")
            if item.strip()
        ),
        timeout_seconds=float(env.get("CORE_OIDC_JWKS_TIMEOUT", "5")),
        admin_claim=env.get("CORE_OIDC_ADMIN_CLAIM", "core_admin").strip(),
    )
    s3_options: dict[str, Any] = {
        "service_name": "s3",
        "region_name": env.get("AWS_REGION") or env.get("AWS_DEFAULT_REGION") or "us-east-1",
        "config": Config(
            signature_version="s3v4",
            retries={"max_attempts": 4, "mode": "standard"},
        ),
    }
    endpoint_url = env.get("CORE_S3_ENDPOINT_URL", "").strip()
    if endpoint_url:
        if not endpoint_url.startswith("https://") and not _boolean(
            env, "CORE_S3_ALLOW_INSECURE_LOCAL_ENDPOINT",
        ):
            raise ValueError("CORE_S3_ENDPOINT_URL must use HTTPS outside explicit local development")
        s3_options["endpoint_url"] = endpoint_url
    s3_client = boto3.client(**s3_options)

    profiles = PostgresProfileRepository(connection_factory)
    assets = build_private_asset_service(
        profiles=profiles, s3_client=s3_client,
        private_bucket=bucket, connection_factory=connection_factory,
    )
    outbox_dsn = env.get("CORE_OUTBOX_DATABASE_URL", "").strip()
    outbox_factory = (
        _connection_factory(outbox_dsn, "24k-core-outbox")
        if outbox_dsn else None
    )
    repository = PostgresGenerationJobRepository(
        connection_factory, outbox_connection_factory=outbox_factory,
    )
    return CoreDeploymentDependencies(
        verifier=verifier, expected_issuer=issuer, expected_audience=audience,
        repository=repository, profiles=profiles, assets=assets,
        identity_connection_factory=connection_factory,
        require_signed_checkpoint_manifests=_boolean(
            env, "CORE_REQUIRE_SIGNED_CHECKPOINTS", False,
        ),
        gateway_options={},
    )


def create_environment_app() -> Any:
    """ASGI factory suitable for uvicorn module:app loading."""
    from core24k.deployment import create_deployment_app
    return create_deployment_app({
        **os.environ,
        "CORE_DEPLOYMENT_PROVIDER": "core24k.providers.environment:build_environment_dependencies",
    })
