"""Concrete environment-driven control-plane deployment provider.

Wires verified OIDC authentication, PostgreSQL jobs/profiles/audit, and private
S3-compatible media storage. Native inference remains disabled until real,
signed checkpoints and the matching cognitive runtime are supplied.
"""
from __future__ import annotations

import base64
import importlib
import json
import os
import re
import time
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


class EnvironmentWorkerSecretResolver:
    """Resolve per-worker HMAC keys from a deployment secret map."""

    def __init__(self, encoded_secrets: str) -> None:
        try:
            values = json.loads(encoded_secrets)
        except (TypeError, ValueError) as exc:
            raise ValueError("CORE_WORKER_SECRETS_JSON must be a JSON object") from exc
        if not isinstance(values, dict) or not values:
            raise ValueError("CORE_WORKER_SECRETS_JSON must contain at least one worker secret")
        secrets: dict[str, bytes] = {}
        for worker_id, encoded in values.items():
            if not isinstance(worker_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._:-]{0,127}', worker_id):
                raise ValueError("worker secret map contains an invalid worker ID")
            if not isinstance(encoded, str):
                raise ValueError("worker secrets must be base64 strings")
            try:
                secret = base64.b64decode(encoded, validate=True)
            except ValueError as exc:
                raise ValueError("worker secret is not valid base64") from exc
            if len(secret) < 32:
                raise ValueError("each worker HMAC secret must contain at least 256 bits")
            secrets[worker_id] = secret
        self._secrets = secrets

    def __call__(self, worker_id: str) -> bytes:
        try:
            return self._secrets[worker_id]
        except KeyError as exc:
            raise PermissionError("worker credential is not configured") from exc

def _load_tenant_cognitive_builder(specification: str):
    module_name, separator, attribute = specification.partition(":")
    if not separator or not module_name.strip() or not attribute.strip():
        raise ValueError("CORE_TENANT_COGNITIVE_BUILDER must use module:callable syntax")
    module = importlib.import_module(module_name)
    builder = getattr(module, attribute, None)
    if not callable(builder):
        raise TypeError("configured tenant cognitive builder is not callable")
    return builder


def _load_native_worker_context(specification: str):
    module_name, separator, attribute = specification.partition(":")
    if not separator or not module_name.strip() or not attribute.strip():
        raise ValueError("CORE_NATIVE_WORKER_CONTEXT_PROVIDER must use module:callable syntax")
    module = importlib.import_module(module_name)
    provider = getattr(module, attribute, None)
    if not callable(provider):
        raise TypeError("native worker context provider is not callable")
    from core24k.auth.session import PrincipalContext
    context = provider()
    if not isinstance(context, PrincipalContext):
        raise TypeError("native worker context provider must return PrincipalContext")
    return context


def _load_native_reference_conditioner(
    specification: str,
    *,
    model_bundle: Any,
    worker_context: Any,
    assets: Any,
    identity_feature_extractor: Any,
    pose_feature_extractor: Any,
    pose_sequence_loader: Any,
):
    module_name, separator, attribute = specification.partition(":")
    if not separator or not module_name.strip() or not attribute.strip():
        raise ValueError("CORE_NATIVE_REFERENCE_CONDITIONER_PROVIDER must use module:callable syntax")
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute, None)
    if not callable(factory):
        raise TypeError("native reference conditioner provider is not callable")
    return factory(
        model_bundle=model_bundle,
        worker_context=worker_context,
        assets=assets,
        identity_feature_extractor=identity_feature_extractor,
        pose_feature_extractor=pose_feature_extractor,
        pose_sequence_loader=pose_sequence_loader,
    )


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

    # Refuse to advertise a production provider when schema or bucket security
    # prerequisites are absent. These are control-plane checks, not test runs.
    required_tables = (
        "core_generation_jobs",
        "core_generation_job_events",
        "core_outbox",
        "generation_resource_outbox",
        "core_character_profiles",
        "core_character_identity_profiles",
        "core_identity_references",
        "core_profile_assets",
        "core_audit_events",
        "core_audit_heads",
        "core_resource_versions",
    )
    with connection_factory() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT " + ", ".join(
                    "to_regclass(%s)" for _ in required_tables
                ),
                tuple("public." + name for name in required_tables),
            )
            missing_tables = [
                name for name, value in zip(required_tables, cursor.fetchone())
                if value is None
            ]
    if missing_tables:
        raise RuntimeError(
            "PostgreSQL schema is incomplete; apply migrations in order. Missing: "
            + ", ".join(missing_tables)
        )
    with connection_factory() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT rolsuper OR rolbypassrls FROM pg_roles WHERE rolname=current_user"
            )
            application_role = cursor.fetchone()
    if application_role is None or bool(application_role[0]):
        raise RuntimeError(
            "CORE_DATABASE_URL must use a non-superuser application role without BYPASSRLS"
        )
    s3_client.head_bucket(Bucket=bucket)
    public_access = s3_client.get_public_access_block(Bucket=bucket).get(
        "PublicAccessBlockConfiguration", {},
    )
    required_block_flags = (
        "BlockPublicAcls", "IgnorePublicAcls",
        "BlockPublicPolicy", "RestrictPublicBuckets",
    )
    if any(public_access.get(flag) is not True for flag in required_block_flags):
        raise RuntimeError(
            "private asset bucket must enable all four S3 Block Public Access settings"
        )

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
    if outbox_factory is not None:
        with outbox_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """SELECT
                         (role.rolsuper OR role.rolbypassrls),
                         CASE WHEN to_regclass('public.generation_resource_outbox') IS NOT NULL
                              THEN has_table_privilege(current_user, 'public.generation_resource_outbox', 'SELECT')
                              ELSE FALSE END,
                         CASE WHEN to_regclass('public.generation_resource_outbox') IS NOT NULL
                              THEN has_table_privilege(current_user, 'public.generation_resource_outbox', 'UPDATE')
                              ELSE FALSE END
                       FROM pg_roles AS role WHERE role.rolname = current_user"""
                )
                relay = cursor.fetchone()
        if relay is None or not all(bool(value) for value in relay):
            raise RuntimeError(
                "CORE_OUTBOX_DATABASE_URL must use a dedicated BYPASSRLS relay role "
                "with SELECT and UPDATE on generation_resource_outbox"
            )
        with connection_factory() as application_connection:
            with application_connection.cursor() as cursor:
                cursor.execute("SELECT current_user")
                application_role_name = str(cursor.fetchone()[0])
        with outbox_factory() as relay_connection:
            with relay_connection.cursor() as cursor:
                cursor.execute("SELECT current_user")
                relay_role_name = str(cursor.fetchone()[0])
        if application_role_name == relay_role_name:
            raise RuntimeError(
                "CORE_OUTBOX_DATABASE_URL must use a separate relay role, not the web application role"
            )
    repository = PostgresGenerationJobRepository(
        connection_factory, outbox_connection_factory=outbox_factory,
    )
    gateway_options: dict[str, object] = {}
    face_model_paths = (
        env.get("CORE_YUNET_MODEL_PATH", "").strip(),
        env.get("CORE_AURAFACE_MODEL_PATH", "").strip(),
    )
    pose_model_path = env.get("CORE_POSE_MODEL_PATH", "").strip()
    identity_feature_extractor = None
    pose_feature_extractor = None
    body_landmark_extractor = None
    pose_sequence_loader = None
    if any(face_model_paths) or pose_model_path:
        if not all(face_model_paths) or not pose_model_path:
            raise RuntimeError(
                "canonical identity requires both YuNet/AuraFace files and a standardized pose model"
            )
        if not _boolean(env, "CORE_FACE_MODELS_RIGHTS_VERIFIED"):
            raise PermissionError("face model rights must be explicitly verified")
        if not _boolean(env, "CORE_FACE_MODELS_COMMERCIAL_USE_ALLOWED"):
            raise PermissionError("face models are not approved for commercial use")
        if not env.get("CORE_FACE_MODELS_LICENSES", "").strip():
            raise ValueError("CORE_FACE_MODELS_LICENSES must document both model licenses")
        face_provenance = _required(env, "CORE_FACE_MODELS_PROVENANCE_URL")
        if not face_provenance.startswith("https://"):
            raise ValueError("face model provenance URL must use HTTPS")
        pose_rights_verified = _boolean(env, "CORE_POSE_RIGHTS_VERIFIED")
        pose_commercial = _boolean(env, "CORE_POSE_COMMERCIAL_USE_ALLOWED")
        if not pose_rights_verified or not pose_commercial:
            raise PermissionError("pose model rights and commercial-use permission must be verified")
        pose_provenance = _required(env, "CORE_POSE_PROVENANCE_URL")
        if not pose_provenance.startswith("https://"):
            raise ValueError("pose model provenance URL must use HTTPS")
        from core24k.identity.runtime import YuNetAuraFacePipeline
        from core24k.pose.runtime import OnnxWholeBodyPoseRuntime, PoseModelManifest
        from core24k.inference.vision_adapters import (
            AuraFaceIdentityFeatureExtractor,
            WholeBodyPoseFeatureExtractor,
            WholeBodyPoseLandmarkExtractor,
            PrivateVideoPoseSequenceLoader,
        )
        face_pipeline = YuNetAuraFacePipeline(
            face_model_paths[0], face_model_paths[1],
            quality_model_path=env.get("CORE_EDIFFIQA_MODEL_PATH") or None,
        )
        pose_manifest = PoseModelManifest(
            model_id=_required(env, "CORE_POSE_MODEL_ID"),
            sha256=_required(env, "CORE_POSE_MODEL_SHA256"),
            input_width=int(_required(env, "CORE_POSE_INPUT_WIDTH")),
            input_height=int(_required(env, "CORE_POSE_INPUT_HEIGHT")),
            keypoint_count=int(_required(env, "CORE_POSE_KEYPOINT_COUNT")),
            code_license=_required(env, "CORE_POSE_CODE_LICENSE"),
            weights_license=_required(env, "CORE_POSE_WEIGHTS_LICENSE"),
            training_data_rights=_required(env, "CORE_POSE_TRAINING_DATA_RIGHTS"),
            commercial_use_allowed=pose_commercial,
            rights_verified=pose_rights_verified,
            provenance_url=pose_provenance,
            normalization=env.get("CORE_POSE_NORMALIZATION", "zero_one"),
            output_name=env.get("CORE_POSE_OUTPUT_NAME") or None,
        )
        with connection_factory() as connection:
            with connection.cursor() as cursor:
                cursor.execute(
                    """SELECT EXISTS (
                         SELECT 1 FROM pg_constraint
                         WHERE conrelid = 'public.core_profile_assets'::regclass
                           AND conname = 'core_profile_assets_asset_kind_check'
                           AND pg_get_constraintdef(oid) LIKE '%pose_sequence%'
                    )"""
                )
                pose_sequence_schema_ready = bool(cursor.fetchone()[0])
        if not pose_sequence_schema_ready:
            raise RuntimeError(
                "pose-sequence extraction requires PostgreSQL migration 0040"
            )
        pose_runtime = OnnxWholeBodyPoseRuntime(
            pose_model_path, pose_manifest,
        )
        identity_feature_extractor = AuraFaceIdentityFeatureExtractor(
            face_pipeline,
            min_confidence=float(env.get("CORE_FACE_DETECTION_THRESHOLD", "0.8")),
        )
        pose_feature_extractor = WholeBodyPoseFeatureExtractor(pose_runtime)
        body_landmark_extractor = WholeBodyPoseLandmarkExtractor(pose_runtime)
        pose_sequence_loader = PrivateVideoPoseSequenceLoader(
            assets=assets,
            pose_runtime=pose_runtime,
            ffmpeg_path=env.get("CORE_POSE_SEQUENCE_FFMPEG") or None,
            bubblewrap_path=env.get("CORE_POSE_SEQUENCE_BWRAP") or None,
            person_index=(
                int(env["CORE_POSE_SEQUENCE_PERSON_INDEX"])
                if env.get("CORE_POSE_SEQUENCE_PERSON_INDEX", "").strip()
                else None
            ),
        )
        gateway_options.update({
            "identity_feature_extractor": identity_feature_extractor,
            "pose_feature_extractor": pose_feature_extractor,
            "body_landmark_extractor": body_landmark_extractor,
            "pose_sequence_loader": pose_sequence_loader,
        })
    scheduler_dsn = env.get("CORE_SCHEDULER_DATABASE_URL", "").strip()
    if scheduler_dsn:
        if outbox_factory is None:
            raise RuntimeError(
                "CORE_OUTBOX_DATABASE_URL is required with remote workers; "
                "use a dedicated cross-tenant outbox relay database role"
            )
        secret_map = _required(env, "CORE_WORKER_SECRETS_JSON")
        from core24k.scheduling.postgres import PostgresResourceScheduler
        scheduler = PostgresResourceScheduler(
            scheduler_dsn,
            lease_seconds=int(env.get("CORE_WORKER_LEASE_SECONDS", "120")),
            max_active_per_tenant=int(env.get("CORE_MAX_ACTIVE_JOBS_PER_TENANT", "2")),
            worker_ttl_seconds=int(env.get("CORE_WORKER_TTL_SECONDS", "90")),
            schema=env.get("CORE_SCHEDULER_SCHEMA", "core_scheduler"),
        )
        gateway_options.update({
            "resource_scheduler": scheduler,
            "worker_secret_resolver": EnvironmentWorkerSecretResolver(secret_map),
            "worker_nonce_store": scheduler,
        })
    cognitive_system_factory = None
    learning_run_store = None
    learning_worker_id = None
    cognitive_builder_spec = env.get("CORE_TENANT_COGNITIVE_BUILDER", "").strip()
    if cognitive_builder_spec:
        from core24k.cognition.tenant_factory import TenantCognitiveSystemFactory
        cognitive_system_factory = TenantCognitiveSystemFactory(
            _load_tenant_cognitive_builder(cognitive_builder_spec),
            max_cached_tenants=int(env.get("CORE_COGNITIVE_MAX_CACHED_TENANTS", "4")),
        )
        if env.get("CORE_LEARNING_WORKER_ID", "").strip():
            learning_run_store, learning_worker_id = build_environment_learning_run_store(env)
    elif env.get("CORE_LEARNING_WORKER_ID", "").strip():
        raise RuntimeError(
            "CORE_LEARNING_WORKER_ID requires CORE_TENANT_COGNITIVE_BUILDER"
        )
    require_signed_checkpoints = _boolean(
        env, "CORE_REQUIRE_SIGNED_CHECKPOINTS", False,
    )
    native_config_keys = (
        "CORE_NATIVE_BUNDLE_CONFIG_JSON",
        "CORE_NATIVE_IMAGE_CHECKPOINT", "CORE_NATIVE_IMAGE_MANIFEST",
        "CORE_NATIVE_VIDEO_CHECKPOINT", "CORE_NATIVE_VIDEO_MANIFEST",
        "CORE_NATIVE_AUTOENCODER_CHECKPOINT", "CORE_NATIVE_AUTOENCODER_MANIFEST",
        "CORE_NATIVE_WORKER_CONTEXT_PROVIDER", "CORE_NATIVE_WORKER_ID",
    )
    native_requested = any(env.get(name, "").strip() for name in native_config_keys)
    model_bundle = None
    worker_context = None
    worker_id = None
    cognitive_system = None
    reference_conditioner = None
    if native_requested:
        native_values = {name: _required(env, name) for name in native_config_keys}
        if cognitive_system_factory is None:
            raise RuntimeError(
                "native worker checkpoints require CORE_TENANT_COGNITIVE_BUILDER"
            )
        try:
            native_config = json.loads(native_values["CORE_NATIVE_BUNDLE_CONFIG_JSON"])
        except (TypeError, ValueError) as exc:
            raise ValueError("CORE_NATIVE_BUNDLE_CONFIG_JSON must be valid JSON") from exc
        if not isinstance(native_config, dict):
            raise ValueError("CORE_NATIVE_BUNDLE_CONFIG_JSON must contain an object")
        public_key = None
        encoded_public_key = env.get("CORE_CHECKPOINT_MANIFEST_PUBLIC_KEY_B64", "").strip()
        if encoded_public_key:
            try:
                public_key = base64.b64decode(encoded_public_key, validate=True)
            except ValueError as exc:
                raise ValueError("checkpoint manifest public key must be base64") from exc
            if len(public_key) != 32:
                raise ValueError("Ed25519 checkpoint public key must be exactly 32 bytes")
        if require_signed_checkpoints and public_key is None:
            raise ValueError("signed checkpoint enforcement requires CORE_CHECKPOINT_MANIFEST_PUBLIC_KEY_B64")
        from core24k.jobs.native_bundle import load_native_model_bundle
        model_bundle = load_native_model_bundle(
            config=native_config,
            image_checkpoint=native_values["CORE_NATIVE_IMAGE_CHECKPOINT"],
            image_manifest=native_values["CORE_NATIVE_IMAGE_MANIFEST"],
            video_checkpoint=native_values["CORE_NATIVE_VIDEO_CHECKPOINT"],
            video_manifest=native_values["CORE_NATIVE_VIDEO_MANIFEST"],
            autoencoder_checkpoint=native_values["CORE_NATIVE_AUTOENCODER_CHECKPOINT"],
            autoencoder_manifest=native_values["CORE_NATIVE_AUTOENCODER_MANIFEST"],
            device=env.get("CORE_NATIVE_DEVICE", "cpu"),
            manifest_public_key=public_key,
        )
        worker_context = _load_native_worker_context(
            native_values["CORE_NATIVE_WORKER_CONTEXT_PROVIDER"],
        )
        if (
            worker_context.issuer != issuer
            or worker_context.audience != audience
            or worker_context.expires_at <= int(time.time())
        ):
            raise PermissionError("native worker context must be currently valid for the configured OIDC issuer/audience")
        worker_id = native_values["CORE_NATIVE_WORKER_ID"]
        cognitive_system = cognitive_system_factory(worker_context)
        conditioner_spec = env.get("CORE_NATIVE_REFERENCE_CONDITIONER_PROVIDER", "").strip()
        if conditioner_spec:
            reference_conditioner = _load_native_reference_conditioner(
                conditioner_spec,
                model_bundle=model_bundle,
                worker_context=worker_context,
                assets=assets,
                identity_feature_extractor=identity_feature_extractor,
                pose_feature_extractor=pose_feature_extractor,
                pose_sequence_loader=pose_sequence_loader,
            )
        elif env.get("CORE_NATIVE_REFERENCE_DEPENDENCIES_FACTORY", "").strip():
            reference_conditioner = build_environment_native_reference_conditioner(env)
    elif require_signed_checkpoints:
        raise RuntimeError("CORE_REQUIRE_SIGNED_CHECKPOINTS cannot be enabled without a native model bundle")
    elif (
        env.get("CORE_NATIVE_REFERENCE_CONDITIONER_PROVIDER", "").strip()
        or env.get("CORE_NATIVE_REFERENCE_DEPENDENCIES_FACTORY", "").strip()
    ):
        raise RuntimeError("native reference conditioner requires a complete native model bundle")
    return CoreDeploymentDependencies(
        verifier=verifier, expected_issuer=issuer, expected_audience=audience,
        cognitive_system=cognitive_system,
        cognitive_system_factory=cognitive_system_factory,
        model_bundle=model_bundle,
        worker_context=worker_context,
        worker_id=worker_id,
        reference_conditioner=reference_conditioner,
        require_signed_checkpoint_manifests=require_signed_checkpoints,
        learning_run_store=learning_run_store,
        learning_worker_id=learning_worker_id,
        repository=repository, profiles=profiles, assets=assets,
        identity_connection_factory=connection_factory,
        gateway_options=gateway_options,
    )


def create_environment_app() -> Any:
    """ASGI factory suitable for uvicorn module:app loading."""
    from core24k.deployment import create_deployment_app
    return create_deployment_app({
        **os.environ,
        "CORE_DEPLOYMENT_PROVIDER": "core24k.providers.environment:build_environment_dependencies",
    })



def build_environment_tenant_cognitive_builder(
    context: Any,
    environ: Mapping[str, str] | None = None,
):
    """Compose the trusted tenant builder from operator-owned model factories.

    CORE owns PostgreSQL memory, tenant isolation, dense-index binding and
    optional audited tool injection. The operator factory supplies only the
    verified model runtime, matching tokenizer/ontology and trained encoders.
    """
    from core24k.auth.session import PrincipalContext
    if not isinstance(context, PrincipalContext):
        raise TypeError("authenticated PrincipalContext is required")
    env = os.environ if environ is None else environ
    target = _required(env, "CORE_COGNITIVE_DEPENDENCIES_FACTORY")
    if target.count(":") != 1:
        raise ValueError("CORE_COGNITIVE_DEPENDENCIES_FACTORY must use module:callable")
    module_name, attribute = target.split(":", 1)
    if (
        not module_name or not attribute
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", module_name)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", attribute)
    ):
        raise ValueError("CORE_COGNITIVE_DEPENDENCIES_FACTORY is not a valid import target")
    factory = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(factory):
        raise TypeError("cognitive dependencies factory must be callable")
    supplied = factory()
    if not isinstance(supplied, Mapping):
        raise TypeError("cognitive dependencies factory must return a mapping")
    required = {"runtime_factory", "tokenizer_factory", "ontology_factory"}
    if not required.issubset(supplied):
        raise ValueError("cognitive dependencies factory omitted runtime/tokenizer/ontology factories")
    for name in required:
        if not callable(supplied[name]):
            raise TypeError(f"{name} must be callable")
    allowed_optional = {
        "dense_encoder_factory", "reranker_factory",
        "forecast_connection_factory", "feedback_connection_factory",
        "semantic_connection_factory", "conversation_connection_factory",
        "experience_connection_factory", "provenance_connection_factory",
        "episodic_connection_factory",
    }
    unknown = set(supplied) - required - allowed_optional
    if unknown:
        raise ValueError("unknown cognitive dependency factories: " + ", ".join(sorted(unknown)))
    dense_dimension = (
        int(_required(env, "CORE_DENSE_EMBEDDING_DIMENSION"))
        if env.get("CORE_DENSE_EMBEDDING_DIMENSION", "").strip() else None
    )
    dense_encoder_id = env.get("CORE_DENSE_ENCODER_ID", "").strip() or None
    dense_fingerprint = env.get("CORE_DENSE_ENCODER_SHA256", "").strip() or None
    connection_factory = _connection_factory(
        _required(env, "CORE_DATABASE_URL"), "24k-core-cognitive",
    )
    from core24k.cognition.tenant_builder import (
        TenantCognitiveBuilderConfig, TrustedTenantCognitiveBuilder,
    )
    options = {
        name: supplied[name] for name in allowed_optional if name in supplied
    }
    if _boolean(env, "CORE_ENABLE_SAFE_TOOLS", False):
        options["tool_executor_factory"] = (
            lambda _context: build_environment_tool_executor(environ=env)
        )
    config = TenantCognitiveBuilderConfig(
        model_id=_required(env, "CORE_COGNITIVE_MODEL_ID"),
        dense_dimension=dense_dimension,
        dense_encoder_id=dense_encoder_id,
        dense_encoder_fingerprint=dense_fingerprint,
        max_cached_tenants=int(env.get("CORE_COGNITIVE_MAX_CACHED_TENANTS", "4")),
    )
    builder = TrustedTenantCognitiveBuilder(
        config=config,
        connection_factory=lambda _context: connection_factory(),
        runtime_factory=supplied["runtime_factory"],
        tokenizer_factory=supplied["tokenizer_factory"],
        ontology_factory=supplied["ontology_factory"],
        **options,
    )
    return builder.build(context)


def build_environment_tool_authorizer(
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Build the tenant-RLS scope provider and one-use approval verifier."""
    env = os.environ if environ is None else environ
    connection_factory = _connection_factory(
        _required(env, "CORE_DATABASE_URL"),
        "24k-core-tool-authorization",
    )
    with connection_factory() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """SELECT
                     to_regclass('public.core_tool_scope_grants') IS NOT NULL,
                     to_regclass('public.core_tool_approval_tokens') IS NOT NULL,
                     EXISTS (
                         SELECT 1 FROM information_schema.columns
                          WHERE table_schema='public'
                            AND table_name='core_tool_approval_tokens'
                            AND column_name='arguments_sha256'
                     ),
                     CASE WHEN to_regclass('public.core_tool_scope_grants') IS NOT NULL
                          THEN (
                              has_table_privilege(current_user, 'public.core_tool_scope_grants', 'SELECT')
                              AND has_table_privilege(current_user, 'public.core_tool_scope_grants', 'INSERT')
                              AND has_table_privilege(current_user, 'public.core_tool_scope_grants', 'UPDATE')
                          ) ELSE FALSE END,
                     CASE WHEN to_regclass('public.core_tool_approval_tokens') IS NOT NULL
                          THEN (
                              has_table_privilege(current_user, 'public.core_tool_approval_tokens', 'SELECT')
                              AND has_table_privilege(current_user, 'public.core_tool_approval_tokens', 'INSERT')
                              AND has_table_privilege(current_user, 'public.core_tool_approval_tokens', 'UPDATE')
                          ) ELSE FALSE END"""
            )
            ready = cursor.fetchone()
    if ready is None or not all(bool(value) for value in ready):
        raise RuntimeError(
            "tool authorization requires migrations 0041 and 0042 plus SELECT/INSERT/UPDATE grants"
        )
    from core24k.tools.authorization_postgres import build_postgres_tool_authorizer
    return build_postgres_tool_authorizer(connection_factory)


def build_environment_tool_registry(
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Load an operator-owned, closed tool registry from a trusted deployment factory.

    The factory path is deployment configuration, never request/model input.
    Tool handlers remain server-owned Python callables and no generic tool is
    created by this loader.
    """
    env = os.environ if environ is None else environ
    target = _required(env, "CORE_TOOL_REGISTRY_FACTORY")
    if target.count(":") != 1:
        raise ValueError("CORE_TOOL_REGISTRY_FACTORY must be module:callable")
    module_name, attribute = target.split(":", 1)
    if (
        not module_name or not attribute
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", module_name)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", attribute)
    ):
        raise ValueError("CORE_TOOL_REGISTRY_FACTORY contains an invalid import target")
    module = importlib.import_module(module_name)
    factory = getattr(module, attribute, None)
    if not callable(factory):
        raise TypeError("configured tool registry factory is not callable")
    from core24k.tools.runtime import ToolRegistry, ToolSpec
    registry = factory()
    if not isinstance(registry, ToolRegistry):
        raise TypeError("tool registry factory must return ToolRegistry")
    names = registry.names()
    if not names:
        raise RuntimeError("configured tool registry contains no reviewed tools")
    for name in names:
        spec = registry.get(name)
        if not isinstance(spec, ToolSpec) or spec.name != name:
            raise TypeError("tool registry contains an invalid or mismatched ToolSpec")
        if spec.risk.value != "read_only":
            handler = spec.handler
            if (
                not callable(handler)
                or getattr(handler, "__module__", None) in (None, "__main__")
                or "<locals>" in getattr(handler, "__qualname__", "")
            ):
                raise ValueError(
                    f"risky tool {name} must use an importable module-level server handler"
                )
    return registry


def build_environment_tool_executor(
    registry: Any | None = None,
    authorizer: Any | None = None,
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Build the audited Bubblewrap executor from the same app database identity."""
    env = os.environ if environ is None else environ
    if registry is None:
        registry = build_environment_tool_registry(env)
    if authorizer is None:
        authorizer = build_environment_tool_authorizer(env)
    connection_factory = _connection_factory(
        _required(env, "CORE_DATABASE_URL"),
        "24k-core-tool-audit",
    )
    with connection_factory() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """SELECT
                     to_regclass('public.core_tool_audit_events') IS NOT NULL,
                     CASE WHEN to_regclass('public.core_tool_audit_events') IS NOT NULL
                          THEN has_table_privilege(current_user, 'public.core_tool_audit_events', 'INSERT')
                          ELSE FALSE END
                """
            )
            audit_ready = cursor.fetchone()
    if audit_ready is None or not all(bool(value) for value in audit_ready):
        raise RuntimeError(
            "tool execution requires migration 0034 and INSERT permission on core_tool_audit_events"
        )
    from core24k.tools.audit_postgres import build_bubblewrap_postgres_tool_executor

    return build_bubblewrap_postgres_tool_executor(
        registry,
        authorizer,
        connection_factory=connection_factory,
        bubblewrap_path=env.get("CORE_BUBBLEWRAP_PATH") or None,
        python_executable=env.get("CORE_SANDBOX_PYTHON") or None,
        source_root=env.get("CORE_SANDBOX_SOURCE_ROOT") or None,
    )



def build_environment_learning_run_store(
    environ: Mapping[str, str] | None = None,
) -> tuple[Any, str]:
    """Build the durable cognitive learning ledger and its stable worker identity."""
    env = os.environ if environ is None else environ
    connection_factory = _connection_factory(
        _required(env, "CORE_DATABASE_URL"),
        "24k-core-learning-runs",
    )
    with connection_factory() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """SELECT
                     to_regclass('public.core_learning_runs') IS NOT NULL,
                     CASE WHEN to_regclass('public.core_learning_runs') IS NOT NULL
                          THEN (
                              has_table_privilege(current_user, 'public.core_learning_runs', 'SELECT')
                              AND has_table_privilege(current_user, 'public.core_learning_runs', 'INSERT')
                              AND has_table_privilege(current_user, 'public.core_learning_runs', 'UPDATE')
                          )
                          ELSE FALSE END"""
            )
            ready = cursor.fetchone()
    if ready is None or not all(bool(value) for value in ready):
        raise RuntimeError(
            "learning operations require migration 0036 and SELECT/INSERT/UPDATE on core_learning_runs"
        )
    from core24k.learning.run_scheduler_postgres import PostgresLearningRunStore
    worker_id = _required(env, "CORE_LEARNING_WORKER_ID")
    return PostgresLearningRunStore(connection_factory), worker_id


def build_environment_dense_retriever(
    encoder: Any,
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Bind a supplied trained encoder to the migrated tenant-scoped pgvector index."""
    env = os.environ if environ is None else environ
    connection_factory = _connection_factory(
        _required(env, "CORE_DATABASE_URL"),
        "24k-core-dense-memory",
    )
    with connection_factory() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """SELECT
                     to_regclass('public.core_dense_memory_vectors') IS NOT NULL,
                     EXISTS (SELECT 1 FROM pg_extension WHERE extname='vector'),
                     CASE WHEN to_regclass('public.core_dense_memory_vectors') IS NOT NULL
                          THEN (
                              has_table_privilege(current_user, 'public.core_dense_memory_vectors', 'SELECT')
                              AND has_table_privilege(current_user, 'public.core_dense_memory_vectors', 'INSERT')
                          )
                          ELSE FALSE END"""
            )
            ready = cursor.fetchone()
    if ready is None or not all(bool(value) for value in ready):
        raise RuntimeError(
            "dense retrieval requires pgvector and migration 0039"
        )
    from core24k.memory.dense_postgres import PostgresDenseMemoryRetriever
    dimension = int(_required(env, "CORE_DENSE_EMBEDDING_DIMENSION"))
    encoder_id = _required(env, "CORE_DENSE_ENCODER_ID")
    fingerprint = _required(env, "CORE_DENSE_ENCODER_SHA256")
    if (
        getattr(encoder, "dimension", None) != dimension
        or getattr(encoder, "encoder_id", None) != encoder_id
        or getattr(encoder, "fingerprint", None) != fingerprint
    ):
        raise ValueError(
            "trained dense encoder dimension, ID and fingerprint must exactly match deployment configuration"
        )
    return PostgresDenseMemoryRetriever(
        connection_factory, encoder, dimension=dimension,
        encoder_id=encoder_id, encoder_fingerprint=fingerprint,
    )


def build_environment_native_reference_conditioner(
    environ: Mapping[str, str] | None = None,
) -> Any:
    """Load the signed native reference adapter from trusted deployment components.

    Extractors, tenant-bound identity loading, and the canonical profile registry
    are supplied by an operator-owned module factory. No request or model output
    can select Python imports, checkpoint paths, keys, or extractor implementations.
    """
    env = os.environ if environ is None else environ
    target = _required(env, "CORE_NATIVE_REFERENCE_DEPENDENCIES_FACTORY")
    if target.count(":") != 1:
        raise ValueError("CORE_NATIVE_REFERENCE_DEPENDENCIES_FACTORY must be module:callable")
    module_name, attribute = target.split(":", 1)
    if (
        not module_name or not attribute
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", module_name)
        or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", attribute)
    ):
        raise ValueError("native reference dependency factory has an invalid import target")
    factory = getattr(importlib.import_module(module_name), attribute, None)
    if not callable(factory):
        raise TypeError("native reference dependency factory is not callable")
    dependencies = factory()
    if not isinstance(dependencies, Mapping):
        raise TypeError("native reference dependency factory must return a mapping")
    required = {
        "face_extractor", "pose_extractor",
        "identity_reference_loader", "identity_profile_registry",
    }
    if not required.issubset(dependencies):
        raise ValueError("native reference dependency factory omitted required components")
    encoded_key = _required(env, "CORE_NATIVE_REFERENCE_MANIFEST_PUBLIC_KEY")
    try:
        public_key = base64.b64decode(encoded_key, validate=True)
    except Exception as exc:
        raise ValueError("native reference manifest public key must be base64") from exc
    if len(public_key) != 32:
        raise ValueError("native reference Ed25519 public key must decode to 32 bytes")
    from core24k.conditioning.native_reference import (
        NativeReferenceConfig, load_native_reference_conditioner,
    )
    config_value = dependencies.get("config")
    if config_value is None:
        config = NativeReferenceConfig()
    elif isinstance(config_value, NativeReferenceConfig):
        config = config_value
    else:
        raise TypeError("native reference config must be NativeReferenceConfig")
    return load_native_reference_conditioner(
        checkpoint_path=_required(env, "CORE_NATIVE_REFERENCE_CHECKPOINT"),
        manifest_path=_required(env, "CORE_NATIVE_REFERENCE_MANIFEST"),
        config=config,
        face_extractor=dependencies["face_extractor"],
        pose_extractor=dependencies["pose_extractor"],
        identity_reference_loader=dependencies["identity_reference_loader"],
        identity_profile_registry=dependencies["identity_profile_registry"],
        pose_sequence_loader=dependencies.get("pose_sequence_loader"),
        device=env.get("CORE_NATIVE_REFERENCE_DEVICE", "cpu"),
        manifest_public_key=public_key,
    )
