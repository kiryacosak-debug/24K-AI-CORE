"""Trusted per-tenant cognitive deployment builder for 24K CORE.

Deployment-owned factories supply verified model/runtime artifacts and optional
trained retrieval and audited tool adapters. This module composes them without
creating random weights, mock services, or cross-tenant stores.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.cognition.system import NativeCognitiveSystem
from core24k.data.cognitive_experiences import ActionOntology
from core24k.memory.dense_postgres import PostgresDenseMemoryRetriever
from core24k.registry.lifecycle import CognitiveModelRuntime
from core24k.tokenization import NativeBPETokenizer


@dataclass(frozen=True)
class TenantCognitiveBuilderConfig:
    model_id: str
    dense_dimension: int | None = None
    dense_encoder_id: str | None = None
    dense_encoder_fingerprint: str | None = None
    forecast_database_path: str | None = None
    max_cached_tenants: int = 4

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be non-empty")
        dense = (self.dense_dimension, self.dense_encoder_id, self.dense_encoder_fingerprint)
        if any(value is not None for value in dense) and not all(value is not None for value in dense):
            raise ValueError("dense retrieval requires dimension, encoder ID and fingerprint together")
        if self.dense_dimension is not None and (
            type(self.dense_dimension) is not int or not 1 <= self.dense_dimension <= 2000
        ):
            raise ValueError("dense_dimension must be between 1 and 2000")
        if self.dense_encoder_id is not None and (
            not isinstance(self.dense_encoder_id, str) or not self.dense_encoder_id.strip()
        ):
            raise ValueError("dense_encoder_id must be non-empty")
        if self.dense_encoder_fingerprint is not None and not re.fullmatch(
            r"[0-9a-f]{64}", self.dense_encoder_fingerprint
        ):
            raise ValueError("dense_encoder_fingerprint must be a lowercase SHA-256 digest")
        if type(self.max_cached_tenants) is not int or not 1 <= self.max_cached_tenants <= 1024:
            raise ValueError("max_cached_tenants must be between 1 and 1024")


class TrustedTenantCognitiveBuilder:
    """Compose a verified native cognitive system for each authenticated tenant.

    runtime_factory must construct a tenant-bound CognitiveModelRuntime backed
    by the approved private checkpoint registry. Tokenizer and ontology
    factories must load the exact artifacts paired with that checkpoint.
    Optional factories may provide trained dense retrieval, a validated
    reranker, and a durable-audited tool executor. No optional capability is
    simulated when its factory is absent.
    """

    def __init__(
        self, *, config: TenantCognitiveBuilderConfig,
        connection_factory: Callable[[PrincipalContext], Any],
        runtime_factory: Callable[[PrincipalContext], CognitiveModelRuntime],
        tokenizer_factory: Callable[[PrincipalContext], NativeBPETokenizer],
        ontology_factory: Callable[[PrincipalContext], ActionOntology],
        dense_encoder_factory: Callable[[PrincipalContext], Any] | None = None,
        reranker_factory: Callable[[PrincipalContext], Any] | None = None,
        tool_executor_factory: Callable[[PrincipalContext], Any] | None = None,
        forecast_connection_factory: Callable[[PrincipalContext], Any] | None = None,
        feedback_connection_factory: Callable[[PrincipalContext], Any] | None = None,
        semantic_connection_factory: Callable[[PrincipalContext], Any] | None = None,
        conversation_connection_factory: Callable[[PrincipalContext], Any] | None = None,
        experience_connection_factory: Callable[[PrincipalContext], Any] | None = None,
        provenance_connection_factory: Callable[[PrincipalContext], Any] | None = None,
        episodic_connection_factory: Callable[[PrincipalContext], Any] | None = None,
    ) -> None:
        if not isinstance(config, TenantCognitiveBuilderConfig):
            raise TypeError("config must be TenantCognitiveBuilderConfig")
        if any(not callable(item) for item in (
            connection_factory, runtime_factory, tokenizer_factory, ontology_factory
        )):
            raise TypeError("connection, runtime, tokenizer and ontology factories are required")
        optional = (
            dense_encoder_factory, reranker_factory, tool_executor_factory,
            forecast_connection_factory, feedback_connection_factory,
            semantic_connection_factory, conversation_connection_factory,
            experience_connection_factory, provenance_connection_factory,
            episodic_connection_factory,
        )
        if any(item is not None and not callable(item) for item in optional):
            raise TypeError("optional tenant factories must be callable")
        if config.dense_dimension is not None and dense_encoder_factory is None:
            raise ValueError("dense retrieval is configured but no trained encoder factory was supplied")
        if config.dense_dimension is None and dense_encoder_factory is not None:
            raise ValueError("dense encoder factory requires explicit encoder identity and dimension")
        self.config = config
        self._connection_factory = connection_factory
        self._runtime_factory = runtime_factory
        self._tokenizer_factory = tokenizer_factory
        self._ontology_factory = ontology_factory
        self._dense_encoder_factory = dense_encoder_factory
        self._reranker_factory = reranker_factory
        self._tool_executor_factory = tool_executor_factory
        self._store_factories = {
            "forecast_connection_factory": forecast_connection_factory,
            "feedback_connection_factory": feedback_connection_factory,
            "semantic_connection_factory": semantic_connection_factory,
            "conversation_connection_factory": conversation_connection_factory,
            "experience_connection_factory": experience_connection_factory,
            "provenance_connection_factory": provenance_connection_factory,
            "episodic_connection_factory": episodic_connection_factory,
        }

    @staticmethod
    def _resource(value: Any, context: PrincipalContext, name: str) -> Any:
        if value is None:
            raise RuntimeError(f"trusted deployment factory returned no {name}")
        resource_context = getattr(value, "context", None)
        if resource_context is not None:
            require_same_tenant(context.tenant.tenant_id, resource_context)
        return value

    def build(self, context: PrincipalContext) -> NativeCognitiveSystem:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        runtime = self._resource(self._runtime_factory(context), context, "cognitive runtime")
        if not isinstance(runtime, CognitiveModelRuntime):
            raise TypeError("runtime_factory must return CognitiveModelRuntime")
        require_same_tenant(context.tenant.tenant_id, runtime.context)
        tokenizer = self._resource(self._tokenizer_factory(context), context, "native tokenizer")
        if not isinstance(tokenizer, NativeBPETokenizer):
            raise TypeError("tokenizer_factory must return NativeBPETokenizer")
        ontology = self._resource(self._ontology_factory(context), context, "action ontology")
        if not isinstance(ontology, ActionOntology):
            raise TypeError("ontology_factory must return ActionOntology")

        # Resolve at construction so missing, unapproved, corrupt, or
        # tokenizer-incompatible checkpoints fail before a user turn arrives.
        runtime.bind_tokenizer_fingerprint(tokenizer.fingerprint)
        runtime.resolve_active(self.config.model_id)

        db = lambda: self._connection_factory(context)
        store_factories = {
            name: (None if factory is None else (lambda factory=factory: factory(context)))
            for name, factory in self._store_factories.items()
        }
        dense_retriever = None
        if self._dense_encoder_factory is not None:
            encoder = self._resource(
                self._dense_encoder_factory(context), context, "trained dense text encoder"
            )
            if getattr(encoder, "dimension", None) != self.config.dense_dimension:
                raise ValueError("trained dense encoder output width does not match configured pgvector dimension")
            if getattr(encoder, "checkpoint_fingerprint", None) != self.config.dense_encoder_fingerprint:
                raise ValueError("dense encoder checkpoint fingerprint does not match configured index identity")
            dense_retriever = PostgresDenseMemoryRetriever(
                db, encoder, dimension=self.config.dense_dimension,
                encoder_id=self.config.dense_encoder_id,
                encoder_fingerprint=self.config.dense_encoder_fingerprint,
            )
        reranker = None
        if self._reranker_factory is not None:
            reranker = self._resource(self._reranker_factory(context), context, "memory reranker")
            if not callable(getattr(reranker, "rerank", None)):
                raise TypeError("reranker factory must return a rerank() adapter")
            for field in ("checkpoint_fingerprint", "promotion_report_sha256"):
                digest = getattr(reranker, field, None)
                if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                    raise PermissionError(f"reranker must expose a promoted {field} SHA-256 identity")
        tool_executor = None
        if self._tool_executor_factory is not None:
            tool_executor = self._resource(
                self._tool_executor_factory(context), context, "audited safe tool executor"
            )
            if not callable(getattr(tool_executor, "execute", None)):
                raise TypeError("tool executor factory must return an execute() adapter")
            if getattr(tool_executor, "audit_sink", None) is None:
                raise PermissionError("tool executor must include a durable audit sink")

        system = NativeCognitiveSystem.with_postgres_memory(
            runtime=runtime, model_id=self.config.model_id, tokenizer=tokenizer,
            ontology=ontology, context=context, connection_factory=db,
            forecast_database_path=self.config.forecast_database_path,
            tool_executor=tool_executor, dense_retriever=dense_retriever,
            memory_reranker=reranker, **store_factories,
        )
        system._authorize(context)
        return system

    def as_tenant_factory(self):
        """Wrap this builder in CORE's bounded tenant-isolated system cache."""
        from core24k.cognition.tenant_factory import TenantCognitiveSystemFactory
        return TenantCognitiveSystemFactory(
            self.build, max_cached_tenants=self.config.max_cached_tenants,
        )
