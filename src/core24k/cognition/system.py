"""One integrated entry point for the native 24K cognitive system.

This composition root binds verified model lifecycle, native inference, episodic
memory, evidence-grounded planning, and execution feedback into one usable brain
runtime. It produces plans and decisions; it does not execute external actions.
"""
from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

import torch

from torch import Tensor

from core24k.auth.session import PrincipalContext, require_same_tenant
from core24k.cognition.agent import CognitiveAgentResult, NativeCognitiveAgent
from core24k.cognition.cycle import CognitiveCycle, ReplannedExecution
from core24k.cognition.plan_feedback import PlanObservation
from core24k.cognition.planning import GroundedPlan
from core24k.cognition.serving import CognitiveModelSnapshot
from core24k.cognition.symbolic import ActionOperator
from core24k.data.cognitive_experiences import ActionOntology
from core24k.registry.lifecycle import CognitiveModelRuntime
from core24k.tokenization import NativeBPETokenizer
from core24k.training.controlled_learning import ControlledLearningConfig, ControlledLearningResult
from core24k.training.promotion import PromotionPolicy
from core24k.cognition.beliefs import Proposition
from core24k.cognition.decision import ExperienceDecisionCandidate, ExperienceDecisionEngine
from core24k.memory.episodic import Episode


@dataclass(frozen=True)
class CognitiveLearningRelease:
    """Outcome of one complete train -> evaluate -> checkpoint -> activate cycle."""
    training: ControlledLearningResult
    checkpoint: Any | None
    activation: Any | None

    @property
    def promoted(self) -> bool:
        return bool(self.training.promotion.promoted)


@dataclass(frozen=True)
class CognitiveLearningCycleResult:
    """One explicit, durable feedback → consolidation → optional training run."""

    reconciliation: Mapping[str, int]
    consolidation: Any | None
    release: CognitiveLearningRelease | None


@dataclass(frozen=True)
class VerifiedExperienceCycle:
    """One reconciled execution result carried through memory and replanning."""
    observation: PlanObservation
    memory_result: Any | None
    replanned: ReplannedExecution | None
    semantic_proposals: tuple[Any, ...] = ()

    @property
    def learned(self) -> bool:
        return self.memory_result is not None


@dataclass(frozen=True)
class CognitiveConversationTurn:
    """One turn held in the bounded, tenant-scoped working context."""
    role: str
    content: str
    created_at: datetime


@dataclass(frozen=True)
class CognitiveConversationResult:
    """Native response plus the conversation context used to produce it."""
    conversation_id: str
    response: Any
    history_turns: int


@dataclass(frozen=True)
class CognitiveThoughtResult:
    """One native thought with an epistemically separated memory audit."""
    conversation: CognitiveConversationResult
    memory_hits: tuple[Any, ...]

    @property
    def supported_memory_hits(self) -> tuple[Any, ...]:
        return tuple(
            hit for hit in self.memory_hits
            if hit.status in {"supported", "verified_outcome"}
        )

    @property
    def caution_memory_hits(self) -> tuple[Any, ...]:
        return tuple(
            hit for hit in self.memory_hits
            if hit.status not in {"supported", "verified_outcome"}
        )


@dataclass(frozen=True)
class CognitiveSystemStatus:
    model_id: str
    active_version: str
    architecture_id: str
    architecture_revision: str
    tenant_id: str
    durable_associative_memory: bool
    forecast_calibration: bool
    symbolic_planning: bool
    evidence_ledger: bool
    execution_feedback: bool
    native_audio_perception: bool
    central_orchestration: bool
    metacognitive_control: bool
    unified_memory_retrieval: bool
    controlled_learning: bool
    native_image_perception: bool
    native_video_perception: bool


class _LifecycleServingAdapter:
    """Adapt the verified lifecycle runtime to the agent's snapshot contract."""

    def __init__(self, runtime: CognitiveModelRuntime, model_id: str) -> None:
        self.runtime, self.model_id = runtime, model_id

    def snapshot(self) -> CognitiveModelSnapshot:
        active = self.runtime.resolve_active(self.model_id)
        return CognitiveModelSnapshot(
            model=active.model,
            version=active.record,
            loaded_at=datetime.now(timezone.utc).isoformat(),
        )


class NativeCognitiveSystem:
    """Integrated 24K brain runtime: perception input, reasoning, memory, and learning.

    Construct this with a tenant-authenticated CognitiveModelRuntime, the native
    tokenizer and action ontology matching the promoted model, and optionally a
    configured CognitiveCycle with durable memory and feedback adapters.
    """

    def __init__(
        self,
        *,
        runtime: CognitiveModelRuntime,
        model_id: str,
        tokenizer: NativeBPETokenizer,
        ontology: ActionOntology,
        cycle: CognitiveCycle | None = None,
        semantic_store: Any | None = None,
        conversation_store: Any | None = None,
        feedback_store: Any | None = None,
        experience_store: Any | None = None,
        tool_executor: Any | None = None,
        provenance_store: Any | None = None,
        dense_retriever: Any | None = None,
        episodic_store: Any | None = None,
        memory_reranker: Any | None = None,
    ) -> None:
        if not isinstance(runtime, CognitiveModelRuntime):
            raise TypeError("runtime must be a CognitiveModelRuntime")
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be non-empty")
        if not isinstance(tokenizer, NativeBPETokenizer):
            raise TypeError("tokenizer must be a NativeBPETokenizer")
        if not isinstance(ontology, ActionOntology):
            raise TypeError("ontology must be an ActionOntology")
        self.runtime = runtime
        self.model_id = model_id
        self.cycle = cycle if cycle is not None else CognitiveCycle()
        if not isinstance(self.cycle, CognitiveCycle):
            raise TypeError("cycle must be a CognitiveCycle")
        if semantic_store is not None and not callable(getattr(semantic_store, "save", None)):
            raise TypeError("semantic_store must provide save(memory, context=..., context_ref=...)")
        self.semantic_store = semantic_store
        if feedback_store is not None and not all(
            callable(getattr(feedback_store, name, None))
            for name in ("append_prediction", "append_outcome", "append_feedback", "load")
        ):
            raise TypeError("feedback_store must provide durable prediction/outcome operations")
        self.feedback_store = feedback_store
        if experience_store is not None and not all(
            callable(getattr(experience_store, name, None))
            for name in ("save", "load", "history")
        ):
            raise TypeError("experience_store must provide save, load, and history")
        self.experience_store = experience_store
        if tool_executor is not None and not callable(getattr(tool_executor, "execute", None)):
            raise TypeError("tool_executor must provide execute()")
        self.tool_executor = tool_executor
        if conversation_store is not None and not all(
            callable(getattr(conversation_store, name, None))
            for name in ("load", "append", "clear")
        ):
            raise TypeError("conversation_store must provide load, append, and clear")
        self.conversation_store = conversation_store
        if dense_retriever is not None and not callable(getattr(dense_retriever, "retrieve", None)):
            raise TypeError("dense_retriever must implement retrieve()")
        if self.cycle.memory is None:
            from core24k.memory.cognitive import CognitiveMemory
            self.cycle.memory = CognitiveMemory(
                beliefs=self.cycle.beliefs, provenance=provenance_store,
                dense_retriever=dense_retriever, episodic_store=episodic_store,
                reranker=memory_reranker,
            )
        else:
            if provenance_store is not None:
                self.cycle.memory.provenance = provenance_store
            if dense_retriever is not None:
                self.cycle.memory.dense_retriever = dense_retriever
            if episodic_store is not None:
                self.cycle.memory.episodic_store = episodic_store
            if memory_reranker is not None:
                self.cycle.memory.reranker = memory_reranker
        self.provenance_store = self.cycle.memory.provenance
        if self.cycle.memory.beliefs is not self.cycle.beliefs:
            raise ValueError("cycle memory and cycle must share the same belief ledger")
        runtime.bind_tokenizer_fingerprint(tokenizer.fingerprint)
        self.serving = _LifecycleServingAdapter(runtime, model_id)
        self.agent = NativeCognitiveAgent(
            serving=self.serving, cycle=self.cycle,
            tokenizer=tokenizer, ontology=ontology,
        )
        self.tokenizer = tokenizer
        self.ontology = ontology
        # Temporary working memory is separate from durable verified memory.
        # It is tenant-scoped and never silently promoted into training data.
        self._conversations: dict[tuple[str, str], list[CognitiveConversationTurn]] = {}
        # One central router coordinates the specialist cognitive pathways.
        from core24k.cognition.orchestration import CognitiveOrchestrator
        self.orchestrator = CognitiveOrchestrator(self)

    @classmethod
    def with_postgres_memory(
        cls,
        *,
        runtime: CognitiveModelRuntime,
        model_id: str,
        tokenizer: NativeBPETokenizer,
        ontology: ActionOntology,
        context: PrincipalContext,
        connection_factory: Any,
        forecast_database_path: str | None = None,
        forecast_connection_factory: Any | None = None,
        feedback_connection_factory: Any | None = None,
        semantic_database_path: str | None = None,
        semantic_connection_factory: Any | None = None,
        conversation_database_path: str | None = None,
        conversation_connection_factory: Any | None = None,
        experience_connection_factory: Any | None = None,
        cycle_options: Mapping[str, Any] | None = None,
        tool_executor: Any | None = None,
        provenance_connection_factory: Any | None = None,
        dense_retriever: Any | None = None,
        episodic_connection_factory: Any | None = None,
        memory_reranker: Any | None = None,
    ) -> "NativeCognitiveSystem":
        """Build the integrated system with durable tenant-scoped memory + calibration.

        PostgreSQL stores neural episodic vectors and can persist forecast
        calibration, verified feedback, semantic memory, and conversation context.
        SQLite remains an optional local-development fallback for forecast and feedback.
        """
        if not isinstance(runtime, CognitiveModelRuntime):
            raise TypeError("runtime must be a CognitiveModelRuntime")
        require_same_tenant(runtime.context.tenant.tenant_id, context)
        active = runtime.resolve_active(model_id)
        from core24k.memory.persistent import PersistentAssociativeMemory
        from core24k.memory.postgres import PostgresNeuralMemoryRepository
        from core24k.learning.forecast_calibration import SQLiteActionForecastStore
        from core24k.learning.persistent_feedback import SQLiteLearningLedgerStore

        repository = PostgresNeuralMemoryRepository(
            connection_factory, width=active.model.width,
        )
        associative_memory = PersistentAssociativeMemory(
            repository, width=active.model.width,
        )
        if forecast_connection_factory is not None or forecast_database_path is None:
            from core24k.learning.forecast_postgres import PostgresActionForecastStore
            forecast_store = PostgresActionForecastStore(
                forecast_connection_factory or connection_factory,
            )
        else:
            forecast_store = SQLiteActionForecastStore(forecast_database_path)
        if feedback_connection_factory is not None or forecast_database_path is None:
            from core24k.learning.persistent_feedback_postgres import PostgresLearningLedgerStore
            feedback_store = PostgresLearningLedgerStore(
                feedback_connection_factory or connection_factory,
            )
        else:
            feedback_store = SQLiteLearningLedgerStore(forecast_database_path)
        options = dict(cycle_options or {})
        forbidden = {"associative_memory", "forecast_store", "forecast_context"} & set(options)
        if forbidden:
            raise ValueError(
                "cycle_options cannot override tenant-bound persistence: "
                + ", ".join(sorted(forbidden))
            )
        cycle = CognitiveCycle.from_persistent_feedback(
            feedback_store, context,
            associative_memory=associative_memory,
            forecast_store=forecast_store,
            forecast_context=context,
            **options,
        )
        # Semantic graph snapshots may share PostgreSQL with neural episodic vectors.
        # SQLite remains a local-development fallback; the caller owns DB migrations.
        if semantic_connection_factory is not None or (
            semantic_database_path is None and forecast_database_path is None
        ):
            from core24k.memory.semantic_postgres import PostgresSemanticMemoryStore
            semantic_store = PostgresSemanticMemoryStore(
                semantic_connection_factory or connection_factory,
            )
        else:
            from core24k.memory.semantic_persistence import SQLiteSemanticMemoryStore
            semantic_store = SQLiteSemanticMemoryStore(
                semantic_database_path or forecast_database_path,
            )
        if conversation_connection_factory is not None or (
            conversation_database_path is None and forecast_database_path is None
        ):
            from core24k.memory.conversation_postgres import PostgresConversationStore
            conversation_store = PostgresConversationStore(
                conversation_connection_factory or connection_factory,
            )
        else:
            # An explicit local database path opts into the SQLite development fallback.
            from core24k.memory.conversation_persistence import SQLiteConversationStore
            conversation_store = SQLiteConversationStore(
                conversation_database_path or forecast_database_path,
            )
        experience_store = None
        if experience_connection_factory is not None or forecast_database_path is None:
            from core24k.memory.experience_postgres import PostgresExperienceConsolidationStore
            experience_store = PostgresExperienceConsolidationStore(
                experience_connection_factory or connection_factory,
            )
        from core24k.memory.episodic_postgres import PostgresEpisodicMemoryStore
        episodic_store = PostgresEpisodicMemoryStore(episodic_connection_factory or connection_factory)
        from core24k.memory.provenance_postgres import PostgresProvenanceMemory
        provenance_store = PostgresProvenanceMemory(
            provenance_connection_factory or connection_factory,
        )
        system = cls(
            runtime=runtime, model_id=model_id, tokenizer=tokenizer,
            ontology=ontology, cycle=cycle, semantic_store=semantic_store,
            conversation_store=conversation_store, feedback_store=feedback_store,
            experience_store=experience_store, tool_executor=tool_executor,
            provenance_store=provenance_store, dense_retriever=dense_retriever,
            episodic_store=episodic_store, memory_reranker=memory_reranker,
        )
        if semantic_store is not None:
            system.restore_semantic_memory(context=context)
        system.cycle.memory.restore_verified_episodes(
            context=context, context_ref=system._semantic_context_ref(context),
        )
        return system

    def consolidate_and_persist_verified_experience(
        self, *, context: PrincipalContext, context_ref: str,
        min_support: int = 3, min_sources: int = 2,
        expected_revision: int | None = None,
    ) -> Any:
        """Consolidate exact-scope verified episodes and append a durable snapshot."""
        self._authorize(context)
        if self.experience_store is None:
            raise RuntimeError("durable experience consolidation store is not configured")
        if not isinstance(context_ref, str) or not context_ref.strip():
            raise ValueError("context_ref must be non-empty")
        self.cycle.memory.restore_verified_episodes(
            context=context, context_ref=context_ref,
        )
        consolidation = self.cycle.memory.consolidate_verified_experiences(
            context_ref=context_ref, min_support=min_support, min_sources=min_sources,
        )
        revision = self.experience_store.save(
            consolidation, context=context, expected_revision=expected_revision,
        )
        return {"revision": revision, "consolidation": consolidation}

    def load_persisted_experience_consolidation(
        self, *, context: PrincipalContext, context_ref: str,
    ) -> Any:
        """Load the latest immutable consolidation snapshot for this tenant/scope."""
        self._authorize(context)
        if self.experience_store is None:
            raise RuntimeError("durable experience consolidation store is not configured")
        return self.experience_store.load(context=context, context_ref=context_ref)

    def _authorize(self, context: PrincipalContext) -> None:
        if not isinstance(context, PrincipalContext):
            raise TypeError("authenticated PrincipalContext is required")
        require_same_tenant(self.runtime.context.tenant.tenant_id, context)

    def execute_tool(
        self,
        invocation: Any,
        *,
        context: PrincipalContext,
        approval_token: str | None = None,
    ) -> Any:
        """Execute one server-allowlisted tool through the injected safety boundary."""
        self._authorize(context)
        if self.tool_executor is None:
            raise RuntimeError("safe tool execution is not configured")
        return self.tool_executor.execute(
            invocation, context=context, approval_token=approval_token,
        )

    def ingest_experience(
        self,
        *,
        context: PrincipalContext,
        entry_id: str,
        content: str,
        source: str,
        license_id: str,
        rights_verified: bool,
        salience: float = 0.8,
        confidence: float = 1.0,
        support_count: int = 1,
        occurred_at: datetime | None = None,
        attention_mask: Tensor | None = None,
        visual_inputs: Mapping[str, Tensor] | None = None,
        images: Tensor | None = None,
        video_clips: Tensor | None = None,
        audio_waveforms: Tensor | None = None,
        protected: bool = False,
    ) -> Any:
        """Tokenize and encode one rights-verified text/multimodal experience into durable memory.

        Provenance and rights remain explicit caller-supplied facts; the CORE
        never infers a license or silently stores an unverified conversation.
        """
        self._authorize(context)
        if self.cycle.associative_memory is None:
            raise RuntimeError("durable associative memory is not configured")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("experience content must be non-empty")
        if rights_verified is not True:
            raise PermissionError("experience ingestion requires verified usage rights")
        for name, value in (("entry_id", entry_id), ("source", source), ("license_id", license_id)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        timestamp = occurred_at if occurred_at is not None else datetime.now(timezone.utc)
        if not isinstance(timestamp, datetime) or timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("occurred_at must be timezone-aware")
        # Validate all consolidation metadata before running the encoder or writing memory.
        import math
        for name, value in (("salience", salience), ("confidence", confidence)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite number in [0, 1]")
        if type(support_count) is not int or support_count < 1:
            raise ValueError("support_count must be a positive integer")
        if type(protected) is not bool:
            raise ValueError("protected must be a boolean")
        active = self.runtime.resolve_active(self.model_id)
        model = active.model
        vocab_size = getattr(model, "vocab_size", None)
        if type(vocab_size) is not int or vocab_size < 1:
            raise RuntimeError("active model must expose a positive integer vocabulary size")
        max_length = getattr(model, "max_sequence_length", None)
        if max_length is not None and (type(max_length) is not int or max_length < 1):
            raise RuntimeError("active model maximum sequence length must be a positive integer")
        try:
            device = next(model.parameters()).device
        except (AttributeError, StopIteration, TypeError) as exc:
            raise RuntimeError("active model must expose initialized parameters") from exc
        token_ids = self.tokenizer.encode(content.strip(), add_bos=True, add_eos=True)
        if not token_ids or any(type(token_id) is not int or token_id < 0 or token_id >= vocab_size for token_id in token_ids):
            raise ValueError("experience tokenizer IDs must be integers within the active model vocabulary")
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        if max_length is not None and input_ids.shape[1] > max_length:
            raise ValueError("experience exceeds the active model's maximum sequence length")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        elif not isinstance(attention_mask, Tensor) or attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must be a tensor matching the automatically tokenized experience")
        else:
            attention_mask = attention_mask.to(device=device, dtype=torch.bool)
        return self.cycle.accept_experience(
            model=model,
            context=context,
            entry_id=entry_id.strip(),
            input_ids=input_ids,
            source=source.strip(),
            license_id=license_id.strip(),
            rights_verified=True,
            salience=salience,
            confidence=confidence,
            support_count=support_count,
            occurred_at=timestamp,
            attention_mask=attention_mask,
            visual_inputs=visual_inputs,
            images=images,
            video_clips=video_clips,
            audio_waveforms=audio_waveforms,
            protected=protected,
        )

    def ingest_document_experience(
        self,
        *,
        context: PrincipalContext,
        entry_id: str,
        document_bytes: bytes,
        mime_type: str,
        source: str,
        license_id: str,
        rights_verified: bool,
        salience: float = 0.8,
        confidence: float = 1.0,
        occurred_at: datetime | None = None,
    ) -> Any:
        """Extract a bounded local document and route its text through governed memory ingestion.

        Rights/provenance are explicit caller assertions. The parser never resolves
        paths or URLs, executes document content, or performs OCR on scanned pages.
        """
        self._authorize(context)
        if rights_verified is not True:
            raise PermissionError("document ingestion requires verified usage rights")
        from core24k.data.document_preprocessing import extract_document
        extracted = extract_document(document_bytes, mime_type)
        return self.ingest_experience(
            context=context,
            entry_id=entry_id,
            content=extracted.text,
            source=source,
            license_id=license_id,
            rights_verified=True,
            salience=salience,
            confidence=confidence,
            occurred_at=occurred_at,
        )

    def ingest_document_experiences(
        self,
        *,
        context: PrincipalContext,
        entry_id: str,
        document_bytes: bytes,
        mime_type: str,
        source: str,
        license_id: str,
        rights_verified: bool,
        salience: float = 0.8,
        confidence: float = 1.0,
        occurred_at: datetime | None = None,
        max_chunks: int = 4096,
    ) -> tuple[Any, ...]:
        """Extract and ingest a long document as ordered, context-safe experiences.

        Each chunk has a deterministic ID derived from the parent entry, source
        document digest and chunk index. The existing singular ingestion method
        remains unchanged for callers that require one result.
        """
        self._authorize(context)
        if rights_verified is not True:
            raise PermissionError("document ingestion requires verified usage rights")
        import math
        timestamp = occurred_at if occurred_at is not None else datetime.now(timezone.utc)
        if not isinstance(timestamp, datetime) or timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("occurred_at must be timezone-aware")
        for name, value in (("salience", salience), ("confidence", confidence)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite number in [0, 1]")
        if type(max_chunks) is not int or not 1 <= max_chunks <= 4096:
            raise ValueError("max_chunks must be an integer between 1 and 4096")
        for name, value in (("entry_id", entry_id), ("source", source), ("license_id", license_id)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

        from core24k.data.document_preprocessing import extract_document
        extracted = extract_document(document_bytes, mime_type)
        if self.cycle.associative_memory is None:
            raise RuntimeError("durable associative memory is not configured")
        active = self.runtime.resolve_active(self.model_id)
        model = active.model
        max_length = getattr(model, "max_sequence_length", None)
        vocab_size = getattr(model, "vocab_size", None)
        if type(max_length) is not int or max_length < 3:
            raise RuntimeError("active model must expose max_sequence_length of at least 3")
        if type(vocab_size) is not int or vocab_size < 1:
            raise RuntimeError("active model must expose a positive vocabulary size")
        try:
            next(model.parameters())
        except (AttributeError, StopIteration, TypeError) as exc:
            raise RuntimeError("active model must expose initialized parameters") from exc
        token_budget = max_length - 2  # Reserve BOS and EOS.
        text = extracted.text
        chunks: list[tuple[int, int, str]] = []
        start = 0
        while start < len(text):
            low, high = start + 1, min(len(text), start + token_budget)
            best = start
            # Byte count is a monotonic upper bound for byte-BPE token count;
            # unlike BPE token count, it cannot shrink when a prefix is extended.
            while low <= high:
                middle = (low + high) // 2
                byte_count = len(text[start:middle].encode("utf-8"))
                if byte_count <= token_budget:
                    best = middle
                    low = middle + 1
                else:
                    high = middle - 1
            if best == start:
                raise ValueError("one document character exceeds the active model token budget")
            end = best
            # Prefer a nearby natural boundary without discarding any source text.
            if end < len(text):
                floor = start + max(1, (end - start) * 4 // 5)
                boundary = max(text.rfind("\n", floor, end), text.rfind(" ", floor, end), text.rfind("\t", floor, end))
                if boundary >= floor:
                    end = boundary + 1
            piece = text[start:end]
            if not piece.strip():
                start = end
                continue
            encoded = self.tokenizer.encode(piece.strip(), add_bos=True, add_eos=True)
            if len(encoded) > max_length:
                raise RuntimeError("document chunking produced an over-length chunk")
            if any(type(token_id) is not int or token_id < 0 or token_id >= vocab_size for token_id in encoded):
                raise ValueError("document tokenizer IDs exceed the active model vocabulary")
            chunks.append((start, end, piece))
            if len(chunks) > max_chunks:
                raise ValueError("document exceeds the configured maximum chunk count")
            start = end

        if not chunks:
            raise ValueError("document contains no ingestible text chunks")

        # Complete all deterministic model/tokenizer checks before the first
        # durable write, reducing avoidable partial ingestion on bad input.
        results: list[Any] = []
        for index, (char_start, char_end, piece) in enumerate(chunks):
            identity = hashlib.sha256(
                f"{entry_id.strip()}:{extracted.sha256}:{index}:{char_start}:{char_end}".encode("utf-8")
            ).hexdigest()
            results.append(self.ingest_experience(
                context=context,
                entry_id=f"{entry_id.strip()}:{identity[:24]}",
                content=piece,
                source=source,
                license_id=license_id,
                rights_verified=True,
                salience=salience,
                confidence=confidence,
                occurred_at=occurred_at,
            ))
        return tuple(results)

    def ingest_image_experience(
        self,
        *,
        context: PrincipalContext,
        entry_id: str,
        image_bytes: bytes,
        description: str,
        source: str,
        license_id: str,
        rights_verified: bool,
        salience: float = 0.8,
        confidence: float = 1.0,
        protected: bool = False,
    ) -> Any:
        """Sanitize, tensorize and ingest an authorized image into CORE memory.

        The caller remains responsible for confirming usage rights and supplying
        provenance. Decoding is bounded; pixels are normalized to the active
        native vision encoder's RGB [0,1] contract before memory encoding.
        """
        self._authorize(context)
        if rights_verified is not True:
            raise PermissionError("image ingestion requires verified usage rights")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("image description must be non-empty")
        if not isinstance(image_bytes, bytes) or not image_bytes:
            raise ValueError("image_bytes must be non-empty bytes")

        from io import BytesIO
        from PIL import Image, ImageOps
        from core24k.storage.image_validation import ImageSanitizer

        sanitized = ImageSanitizer().sanitize(image_bytes)
        active = self.runtime.resolve_active(self.model_id)
        model = active.model
        vision_encoder = getattr(model, "vision_encoder", None)
        if vision_encoder is None:
            raise RuntimeError("active CORE model has no native vision encoder")
        patch_size = int(getattr(vision_encoder, "patch_size", 16))
        if patch_size <= 0:
            raise RuntimeError("native vision encoder exposes an invalid patch size")
        # A compact, aspect-preserving canvas bounds memory and patch-token cost.
        side = max(patch_size, min(512, patch_size * 32))
        side = (side // patch_size) * patch_size
        with Image.open(BytesIO(sanitized.content)) as decoded:
            rgb = decoded.convert("RGB")
            canvas = ImageOps.pad(
                rgb, (side, side), method=Image.Resampling.LANCZOS,
                color=(0, 0, 0), centering=(0.5, 0.5),
            )
            import numpy as np
            pixels = np.asarray(canvas, dtype=np.float32) / 255.0
        device = next(model.parameters()).device
        image_tensor = torch.from_numpy(pixels.copy()).permute(2, 0, 1).unsqueeze(0)
        image_tensor = image_tensor.to(device=device, dtype=torch.float32)
        return self.ingest_experience(
            context=context,
            entry_id=entry_id,
            content=description.strip(),
            source=source,
            license_id=license_id,
            rights_verified=True,
            salience=salience,
            confidence=confidence,
            images=image_tensor,
            protected=protected,
        )

    def ingest_audio_experience(
        self,
        *,
        context: PrincipalContext,
        entry_id: str,
        audio_bytes: bytes,
        description: str,
        source: str,
        license_id: str,
        rights_verified: bool,
        salience: float = 0.8,
        confidence: float = 1.0,
        protected: bool = False,
    ) -> Any:
        """Decode bounded PCM audio and route it into native CORE memory.

        Audio is normalized to mono float32 at 16 kHz. This creates an acoustic
        representation only; it does not transcribe speech or identify speakers.
        """
        self._authorize(context)
        if rights_verified is not True:
            raise PermissionError("audio ingestion requires verified usage rights")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("audio description must be non-empty")

        from core24k.data.audio_preprocessing import AudioPreprocessor

        normalized = AudioPreprocessor().normalize(audio_bytes)
        active = self.runtime.resolve_active(self.model_id)
        model = active.model
        if not hasattr(model, "audio_encoder"):
            raise RuntimeError("active CORE model has no native audio encoder")
        device = next(model.parameters()).device
        waveform = torch.from_numpy(normalized.waveform.copy()).unsqueeze(0)
        waveform = waveform.to(device=device, dtype=torch.float32)
        return self.ingest_experience(
            context=context,
            entry_id=entry_id,
            content=description.strip(),
            source=source,
            license_id=license_id,
            rights_verified=True,
            salience=salience,
            confidence=confidence,
            audio_waveforms=waveform,
            protected=protected,
        )

    def ingest_video_experience(
        self,
        *,
        context: PrincipalContext,
        entry_id: str,
        video_bytes: bytes,
        description: str,
        source: str,
        license_id: str,
        rights_verified: bool,
        salience: float = 0.8,
        confidence: float = 1.0,
        protected: bool = False,
    ) -> Any:
        """Sample a bounded video clip and route it into native CORE memory.

        The clip is represented as RGB frames at a fixed sampling rate/count.
        This is visual-temporal perception, not speech transcription or audio
        extraction; accompanying audio must use ingest_audio_experience.
        """
        self._authorize(context)
        if rights_verified is not True:
            raise PermissionError("video ingestion requires verified usage rights")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("video description must be non-empty")

        from core24k.data.video_preprocessing import VideoPreprocessor

        active = self.runtime.resolve_active(self.model_id)
        model = active.model
        if not hasattr(model, "video_encoder"):
            raise RuntimeError("active CORE model has no native video encoder")
        encoder = model.video_encoder
        temporal_patch = int(getattr(encoder, "temporal_patch_size", 2))
        frame_size = int(getattr(encoder, "patch_size", 16)) * 16
        frame_count = max(temporal_patch, 16)
        frame_count = ((frame_count + temporal_patch - 1) // temporal_patch) * temporal_patch
        normalized = VideoPreprocessor(
            frame_count=frame_count,
            frame_size=frame_size,
        ).normalize(video_bytes)
        device = next(model.parameters()).device
        clips = torch.from_numpy(normalized.frames.copy()).unsqueeze(0)
        clips = clips.to(device=device, dtype=torch.float32)
        return self.ingest_experience(
            context=context,
            entry_id=entry_id,
            content=description.strip(),
            source=source,
            license_id=license_id,
            rights_verified=True,
            salience=salience,
            confidence=confidence,
            video_clips=clips,
            protected=protected,
        )

    def _semantic_context_ref(self, context: PrincipalContext) -> str:
        return f"{context.tenant.tenant_id}:{self.model_id}"

    def restore_semantic_memory(self, *, context: PrincipalContext) -> int:
        self._authorize(context)
        if self.semantic_store is None:
            return 0
        return self.semantic_store.restore(
            self.cycle.memory, context=context,
            context_ref=self._semantic_context_ref(context),
        )

    def persist_semantic_memory(self, *, context: PrincipalContext) -> int:
        self._authorize(context)
        if self.semantic_store is None:
            return 0
        return self.semantic_store.save(
            self.cycle.memory, context=context,
            context_ref=self._semantic_context_ref(context),
        )


    def decide_from_verified_experience(
        self,
        candidates: Sequence[ExperienceDecisionCandidate],
        *,
        context: PrincipalContext,
        minimum_support: int = 3,
        minimum_margin: float = 0.05,
        forecast_id: str | None = None,
    ) -> Any:
        """Choose among actions using verified outcomes and optionally retain its forecast."""
        self._authorize(context)
        engine = ExperienceDecisionEngine(
            minimum_support=minimum_support, minimum_margin=minimum_margin,
        )
        result = engine.decide(
            candidates,
            memory=self.cycle.memory,
            context_ref=self._semantic_context_ref(context),
        )
        if forecast_id is not None and result.selected_candidate_id is not None:
            if not isinstance(forecast_id, str) or not forecast_id.strip():
                raise ValueError("forecast_id must be a non-empty string")
            selected = next(
                item for item in result.candidates
                if item.candidate_id == result.selected_candidate_id
            )
            self.cycle.memory.record_decision_forecast(
                forecast_id=forecast_id,
                context_ref=self._semantic_context_ref(context),
                candidate_id=result.selected_candidate_id,
                probabilities=selected.outcome_probabilities,
            )
            self.persist_semantic_memory(context=context)
        return result

    def decision_forecast_calibration(
        self, *, context: PrincipalContext,
    ) -> Any:
        """Read verified forecast calibration for this tenant/model only."""
        self._authorize(context)
        return self.cycle.memory.forecast_calibration(
            context_ref=self._semantic_context_ref(context),
        )

    def record_verified_decision_outcome(
        self,
        *,
        context: PrincipalContext,
        event_id: str,
        subject: str,
        event_type: str,
        outcome: str,
        occurred_at: datetime,
        source: str,
        provenance: str,
        actors: tuple[str, ...] = (),
        forecast_id: str | None = None,
    ) -> None:
        """Correct future decisions with an independently verified real outcome."""
        self._authorize(context)
        for name, value in (
            ("event_id", event_id), ("subject", subject),
            ("event_type", event_type), ("outcome", outcome),
            ("source", source), ("provenance", provenance),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(occurred_at, datetime):
            raise TypeError("occurred_at must be a datetime")
        if not isinstance(actors, tuple) or not all(
            isinstance(actor, str) and actor.strip() for actor in actors
        ):
            raise ValueError("actors must be a tuple of non-empty strings")
        episode = Episode(
            event_id=event_id.strip(),
            occurred_at=occurred_at,
            event_type=event_type.strip(),
            subject=subject.strip(),
            actors=tuple(actor.strip() for actor in actors),
            outcome=outcome.strip(),
            source=source.strip(),
            provenance=provenance.strip(),
        )
        scope = self._semantic_context_ref(context)
        # Resolve first: a mismatched or cross-scope forecast must not leave
        # half-applied feedback in episodic memory.
        if forecast_id is not None:
            self.cycle.memory.resolve_decision_forecast(
                forecast_id=forecast_id,
                context_ref=scope,
                observed_outcome=outcome.strip(),
            )
        self.cycle.memory.record_verified_episode(
            episode, context_ref=scope, context=context,
        )
        self.persist_semantic_memory(context=context)

    def predict_from_verified_experience(
        self, *, context: PrincipalContext, subject: str, event_type: str,
        min_support: int = 3,
    ) -> Any:
        """Expose memory-grounded outcome prediction under tenant authorization."""
        self._authorize(context)
        self.cycle.memory.restore_verified_episodes(
            context=context, context_ref=self._semantic_context_ref(context),
        )
        return self.cycle.memory.predict_episode_outcome(
            context_ref=self._semantic_context_ref(context),
            subject=subject,
            event_type=event_type,
            min_support=min_support,
        )

    def remember_source_record_chunks(
        self, *, content: str, memory_type: str, source: str,
        license_id: str, rights_verified: bool, provenance: str,
        tags: tuple[str, ...], confidence: float,
        context: PrincipalContext, max_chunk_chars: int = 1800,
        overlap_chars: int = 180,
    ) -> tuple[str, ...]:
        """Split and atomically persist one rights-attested source as bounded chunks."""
        self._authorize(context)
        if rights_verified is not True:
            raise PermissionError("source ingestion requires verified usage rights")
        from core24k.memory.chunking import chunk_source_text
        from core24k.memory.retrieval import MemoryRecord
        chunks = chunk_source_text(
            content, max_chars=max_chunk_chars, overlap_chars=overlap_chars,
        )
        source_digest = hashlib.sha256(content.strip().encode("utf-8")).hexdigest()
        created_at = datetime.now(timezone.utc)
        records = []
        for chunk in chunks:
            identity = hashlib.sha256(
                (
                    context.tenant.tenant_id + "\0" + source + "\0" + license_id
                    + "\0" + provenance + "\0" + source_digest
                    + "\0" + str(chunk.index) + "\0" + chunk.content_sha256
                ).encode("utf-8")
            ).hexdigest()
            records.append(MemoryRecord(
                memory_id="src_" + identity,
                tenant_id=context.tenant.tenant_id,
                content=chunk.content,
                memory_type=memory_type,
                source=source,
                license_id=license_id,
                rights_verified=True,
                provenance=(
                    provenance + " | chunk=" + str(chunk.index)
                    + "/" + str(len(chunks))
                    + "; chars=" + str(chunk.start_char) + ":" + str(chunk.end_char)
                    + "; source_sha256=" + source_digest
                ),
                created_at=created_at,
                tags=tuple(tags) + (
                    "source_chunk",
                    "chunk_index:" + str(chunk.index),
                    "chunk_count:" + str(len(chunks)),
                    "source_sha256:" + source_digest,
                ),
                confidence=confidence,
            ))
        self.cycle.memory.remember_many(
            tuple(records), context=context,
            context_ref=self._semantic_context_ref(context),
        )
        return tuple(record.memory_id for record in records)

    def remember_source_record(
        self, *, content: str, memory_type: str, source: str,
        license_id: str, rights_verified: bool, provenance: str,
        tags: tuple[str, ...], confidence: float,
        context: PrincipalContext,
    ) -> str:
        """Compatibility wrapper returning the first ID of a chunked source."""
        identifiers = self.remember_source_record_chunks(
            content=content, memory_type=memory_type, source=source,
            license_id=license_id, rights_verified=rights_verified,
            provenance=provenance, tags=tags, confidence=confidence,
            context=context,
        )
        return identifiers[0]

    def retrieve_unified_memory(
        self, query: str, *, context: PrincipalContext, limit: int = 8,
    ) -> tuple[Any, ...]:
        """Retrieve linked memories with explicit evidence status under tenant auth."""
        self._authorize(context)
        if self.semantic_store is not None:
            self.restore_semantic_memory(context=context)
        return self.cycle.memory.retrieve_unified(
            query,
            context_ref=self._semantic_context_ref(context),
            tenant_id=context.tenant.tenant_id,
            limit=limit,
            context=context,
        )

    def converse(
        self,
        message: str,
        *,
        context: PrincipalContext,
        conversation_id: str,
        max_new_tokens: int = 128,
        max_history_turns: int = 12,
        max_turn_characters: int = 4000,
        **generation_options: Any,
    ) -> CognitiveConversationResult:
        """Run bounded dialogue through native generation and tenant memory.

        Recent turns form temporary working context; durable semantic and
        associative memory is still retrieved by generate under this tenant.
        Conversation text is not treated as verified fact or training data.
        """
        self._authorize(context)
        if not isinstance(message, str) or not message.strip():
            raise ValueError("message must be non-empty")
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id must be non-empty")
        if type(max_history_turns) is not int or max_history_turns < 0:
            raise ValueError("max_history_turns must be a non-negative integer")
        if type(max_turn_characters) is not int or max_turn_characters < 1:
            raise ValueError("max_turn_characters must be a positive integer")
        key = (context.tenant.tenant_id, conversation_id.strip())
        if self.conversation_store is not None:
            history = list(self.conversation_store.load(
                context=context, conversation_id=conversation_id,
                limit=max_history_turns,
            ))
            self._conversations[key] = history
        else:
            history = self._conversations.setdefault(key, [])
        bounded_message = message.strip()[-max_turn_characters:]
        recent_history = history[-max_history_turns:] if max_history_turns else []
        transcript = [
            f"{turn.role}: {turn.content}"
            for turn in recent_history
        ]
        transcript.append(f"user: {bounded_message}")
        prompt = (
            "Continue this conversation. Use prior turns as context, but do not "
            "treat unverified statements as established facts.\n\n"
            + "\n".join(transcript)
            + "\nassistant:"
        )
        response = self.generate(
            prompt,
            context=context,
            max_new_tokens=max_new_tokens,
            **generation_options,
        )
        now = datetime.now(timezone.utc)
        history.extend((
            CognitiveConversationTurn("user", bounded_message, now),
            CognitiveConversationTurn(
                "assistant", response.text[-max_turn_characters:], now,
            ),
        ))
        if self.conversation_store is not None:
            self.conversation_store.append(
                (
                    CognitiveConversationTurn("user", bounded_message, now),
                    CognitiveConversationTurn(
                        "assistant", response.text[-max_turn_characters:], now,
                    ),
                ),
                context=context, conversation_id=conversation_id,
                max_turns=max_history_turns * 2,
            )
        keep = max_history_turns * 2
        if keep == 0:
            history.clear()
        elif len(history) > keep:
            del history[:-keep]
        return CognitiveConversationResult(
            conversation_id=conversation_id.strip(),
            response=response,
            history_turns=len(history) // 2,
        )

    def conversation_history(
        self, *, context: PrincipalContext, conversation_id: str,
        limit: int = 24,
    ) -> tuple[CognitiveConversationTurn, ...]:
        """Return bounded dialogue history for the authenticated tenant only.

        Conversation turns remain working context, not verified knowledge.
        Durable stores are always queried with the authenticated context.
        """
        self._authorize(context)
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id must be non-empty")
        if type(limit) is not int or limit < 0 or limit > 100:
            raise ValueError("limit must be between 0 and 100")
        if self.conversation_store is not None:
            turns = self.conversation_store.load(
                context=context, conversation_id=conversation_id, limit=limit,
            )
        else:
            turns = tuple(self._conversations.get(
                (context.tenant.tenant_id, conversation_id.strip()), (),
            )[-limit:]) if limit else ()
        return tuple(turns)

    def list_conversations(
        self, *, context: PrincipalContext, limit: int = 30,
    ) -> tuple[dict[str, Any], ...]:
        """List recent conversations without exposing another tenant's metadata."""
        self._authorize(context)
        if type(limit) is not int or limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100")
        if self.conversation_store is not None:
            listing = getattr(self.conversation_store, "list_conversations", None)
            if not callable(listing):
                raise RuntimeError("conversation store does not support listing")
            return tuple(listing(context=context, limit=limit))
        tenant_id = context.tenant.tenant_id
        summaries = []
        for (owner, conversation_id), turns in self._conversations.items():
            if owner != tenant_id or not turns:
                continue
            latest = turns[-1]
            summaries.append({
                "conversation_id": conversation_id,
                "updated_at": latest.created_at.isoformat(),
                "turn_count": len(turns),
                "last_message": latest.content[:240],
            })
        summaries.sort(key=lambda item: item["updated_at"], reverse=True)
        return tuple(summaries[:limit])

    def clear_conversation(
        self, *, context: PrincipalContext, conversation_id: str,
    ) -> bool:
        """Clear only this tenant's temporary dialogue context."""
        self._authorize(context)
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id must be non-empty")
        local_removed = self._conversations.pop(
            (context.tenant.tenant_id, conversation_id.strip()), None,
        ) is not None
        durable_removed = (
            self.conversation_store.clear(
                context=context, conversation_id=conversation_id,
            )
            if self.conversation_store is not None else False
        )
        return local_removed or durable_removed

    def _native_semantic_graph_inputs(
        self, *, query: str, context: PrincipalContext, limit: int,
    ) -> dict[str, Tensor]:
        """Encode scoped, evidence-supported memory relations for native graph reasoning.

        Concept features come from the active model's own token embeddings.
        Only relations whose linked evidence is assessed as supported enter the
        graph; lexical recall, contested claims, and unverified episodes do not
        become graph facts.
        """
        active = self.runtime.resolve_active(self.model_id)
        model = active.model
        device = next(model.parameters()).device
        concepts = {item.concept_id: item for item in self.cycle.memory.semantic.concepts()}
        relations = self.cycle.memory.semantic.relations(
            context_ref=self._semantic_context_ref(context),
        )
        terms = {part.casefold() for part in query.split() if len(part) > 2}
        selected = []
        for relation in relations:
            if not relation.polarity or relation.evidence_id is None:
                continue
            subject = concepts.get(relation.subject_id)
            object_ = concepts.get(relation.object_id)
            if subject is None or object_ is None:
                continue
            rendered = f"{subject.label} {relation.predicate} {object_.label}"
            if terms and not any(term in rendered.casefold() for term in terms):
                continue
            assessment = self.cycle.memory.assess_relation_evidence(relation)
            if assessment is None or assessment.status.value != "supported":
                continue
            proposition = assessment.proposition
            if (
                proposition.subject != subject.label
                or proposition.attribute != relation.predicate
                or proposition.value != object_.label
            ):
                continue
            selected.append((relation, subject, object_))
            if len(selected) >= limit:
                break
        if not selected:
            return {}

        node_ids: dict[str, int] = {}
        node_labels: list[str] = []
        edges: list[tuple[int, int]] = []
        relation_ids: list[int] = []
        relation_count = model.semantic_graph_encoder.num_relations

        for relation, subject, object_ in selected:
            for concept in (subject, object_):
                if concept.concept_id not in node_ids:
                    node_ids[concept.concept_id] = len(node_labels)
                    node_labels.append(concept.label)
            edges.append((
                node_ids[subject.concept_id], node_ids[object_.concept_id],
            ))
            digest = hashlib.sha256(
                relation.predicate.casefold().encode("utf-8"),
            ).digest()
            relation_ids.append(int.from_bytes(digest[:4], "big") % relation_count)

        vectors = []
        with torch.no_grad():
            for label in node_labels:
                token_ids = self.tokenizer.encode(
                    label, add_bos=False, add_eos=False,
                )
                token_ids = [
                    token for token in token_ids
                    if 0 <= token < model.vocab_size
                ]
                if not token_ids:
                    token_ids = [self.tokenizer.BOS_ID]
                ids = torch.tensor(token_ids, dtype=torch.long, device=device)
                vectors.append(model.token_embedding(ids).mean(dim=0))
        return {
            "semantic_node_features": torch.stack(vectors).unsqueeze(0),
            "semantic_edge_index": torch.tensor(
                [edges], dtype=torch.long, device=device,
            ),
            "semantic_relation_ids": torch.tensor(
                [relation_ids], dtype=torch.long, device=device,
            ),
            "semantic_node_mask": torch.ones(
                (1, len(node_labels)), dtype=torch.bool, device=device,
            ),
            "semantic_edge_mask": torch.ones(
                (1, len(edges)), dtype=torch.bool, device=device,
            ),
        }

    def clear_conversation(
        self, *, context: PrincipalContext, conversation_id: str,
    ) -> bool:
        """Delete only one tenant's temporary dialogue, never verified knowledge."""
        self._authorize(context)
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("conversation_id must be non-empty")
        key = (context.tenant.tenant_id, conversation_id.strip())
        existed = bool(self._conversations.pop(key, None))
        if self.conversation_store is not None:
            persisted = self.conversation_store.clear(
                context=context, conversation_id=conversation_id,
            )
            return existed or persisted
        return existed

    def think(
        self,
        message: str,
        *,
        context: PrincipalContext,
        conversation_id: str,
        memory_limit: int = 8,
        **conversation_options: Any,
    ) -> CognitiveThoughtResult:
        """Run one complete user-facing thought and return its memory audit trail.

        The exact tenant/model-scoped memory hits are surfaced alongside the
        native response so an application can show what informed the turn.
        The normal generation path still performs its own guarded memory and
        semantic-graph conditioning; surfaced hits are an audit view, not claims
        that every returned record was attended to by the model.
        """
        self._authorize(context)
        if type(memory_limit) is not int or memory_limit < 1:
            raise ValueError("memory_limit must be a positive integer")
        memory_hits = self.retrieve_unified_memory(
            message, context=context, limit=memory_limit,
        )
        conversation = self.converse(
            message,
            context=context,
            conversation_id=conversation_id,
            memory_limit=memory_limit,
            **conversation_options,
        )
        return CognitiveThoughtResult(
            conversation=conversation,
            memory_hits=memory_hits,
        )

    def reason(
        self,
        text: str,
        *,
        context: PrincipalContext,
        known_propositions: Sequence[Proposition],
        goals: Sequence[Proposition],
        actions: Sequence[ActionOperator],
        plan_id: str,
        strategy_id: str,
        created_at: datetime | None = None,
        visual_inputs: Mapping[str, Tensor] | None = None,
        images: Tensor | None = None,
        video_clips: Tensor | None = None,
        audio_waveforms: Tensor | None = None,
        semantic_node_features: Tensor | None = None,
        semantic_edge_index: Tensor | None = None,
        semantic_relation_ids: Tensor | None = None,
        semantic_node_mask: Tensor | None = None,
        semantic_edge_mask: Tensor | None = None,
        memory_limit: int = 8,
        feedback_store: Any | None = None,
    ) -> CognitiveAgentResult:
        """Run native neural reasoning, memory retrieval, and grounded planning."""
        self._authorize(context)
        if self.semantic_store is not None:
            self.restore_semantic_memory(context=context)
        if semantic_node_features is None and semantic_edge_index is None and semantic_relation_ids is None:
            graph_inputs = self._native_semantic_graph_inputs(
                query=text, context=context, limit=memory_limit,
            )
            semantic_node_features = graph_inputs.get("semantic_node_features")
            semantic_edge_index = graph_inputs.get("semantic_edge_index")
            semantic_relation_ids = graph_inputs.get("semantic_relation_ids")
            semantic_node_mask = graph_inputs.get("semantic_node_mask")
            semantic_edge_mask = graph_inputs.get("semantic_edge_mask")
        semantic_context = self.cycle.memory.semantic_context_text(
            text, context_ref=self._semantic_context_ref(context),
            tenant_id=context.tenant.tenant_id,
        )
        if semantic_context:
            text = f"{semantic_context}\n\nCurrent request: {text}"
        return self.agent.reason(
            text,
            known_propositions=known_propositions,
            goals=goals,
            actions=actions,
            plan_id=plan_id,
            strategy_id=strategy_id,
            created_at=created_at or datetime.now(timezone.utc),
            context=context,
            visual_inputs=visual_inputs,
            images=images,
            video_clips=video_clips,
            audio_waveforms=audio_waveforms,
            semantic_node_features=semantic_node_features,
            semantic_edge_index=semantic_edge_index,
            semantic_relation_ids=semantic_relation_ids,
            semantic_node_mask=semantic_node_mask,
            semantic_edge_mask=semantic_edge_mask,
            memory_limit=memory_limit,
            feedback_store=feedback_store or self.feedback_store,
            learning_context_ref=self._semantic_context_ref(context),
        )

    def generate(
        self,
        prompt: str,
        *,
        context: PrincipalContext,
        max_new_tokens: int = 128,
        visual_inputs: Mapping[str, Tensor] | None = None,
        images: Tensor | None = None,
        video_clips: Tensor | None = None,
        audio_waveforms: Tensor | None = None,
        semantic_node_features: Tensor | None = None,
        semantic_edge_index: Tensor | None = None,
        semantic_relation_ids: Tensor | None = None,
        semantic_node_mask: Tensor | None = None,
        semantic_edge_mask: Tensor | None = None,
        memory_limit: int = 8,
        temperature: float = 1.0,
        top_k: int = 0,
        do_sample: bool = False,
    ) -> Any:
        """Generate native text conditioned on current text, image/video, and memory."""
        self._authorize(context)
        if self.semantic_store is not None:
            self.restore_semantic_memory(context=context)
        if semantic_node_features is None and semantic_edge_index is None and semantic_relation_ids is None:
            graph_inputs = self._native_semantic_graph_inputs(
                query=prompt, context=context, limit=memory_limit,
            )
            semantic_node_features = graph_inputs.get("semantic_node_features")
            semantic_edge_index = graph_inputs.get("semantic_edge_index")
            semantic_relation_ids = graph_inputs.get("semantic_relation_ids")
            semantic_node_mask = graph_inputs.get("semantic_node_mask")
            semantic_edge_mask = graph_inputs.get("semantic_edge_mask")
        semantic_context = self.cycle.memory.semantic_context_text(
            prompt, context_ref=self._semantic_context_ref(context),
            tenant_id=context.tenant.tenant_id,
        )
        if semantic_context:
            prompt = f"{semantic_context}\n\nCurrent request: {prompt}"
        return self.agent.generate(
            prompt,
            max_new_tokens=max_new_tokens,
            context=context,
            visual_inputs=visual_inputs,
            images=images,
            video_clips=video_clips,
            audio_waveforms=audio_waveforms,
            semantic_node_features=semantic_node_features,
            semantic_edge_index=semantic_edge_index,
            semantic_relation_ids=semantic_relation_ids,
            semantic_node_mask=semantic_node_mask,
            semantic_edge_mask=semantic_edge_mask,
            memory_limit=memory_limit,
            temperature=temperature,
            top_k=top_k,
            do_sample=do_sample,
        )

    def observe(
        self,
        plan_id: str,
        *,
        context: PrincipalContext,
        outcome_id: str,
        observed_actions: tuple[str, ...],
        final_state: Any,
        observed_at: datetime,
        source: str,
        verified: bool,
        provenance: str | None,
        observed_value: float | None = None,
        error_reason: str = "unspecified",
        feedback_store: Any | None = None,
    ) -> PlanObservation:
        """Feed an execution result into audited memory and forecast calibration."""
        self._authorize(context)
        return self.cycle.observe_plan_execution(
            plan_id,
            outcome_id=outcome_id,
            observed_actions=observed_actions,
            final_state=final_state,
            observed_at=observed_at,
            source=source,
            verified=verified,
            provenance=provenance,
            observed_value=observed_value,
            error_reason=error_reason,
            feedback_store=feedback_store or self.feedback_store,
            context=context if (feedback_store or self.feedback_store) is not None else None,
        )

    def replan(
        self,
        observation: PlanObservation,
        *,
        context: PrincipalContext,
        known_goals: Sequence[Proposition],
        actions: Sequence[ActionOperator],
    ) -> ReplannedExecution:
        """Replan from a verified observed state, never from a stale prediction."""
        self._authorize(context)
        return self.cycle.replan_after_observation(
            observation, known_goals=known_goals, actions=actions,
        )

    def ingest_verified_feedback(
        self,
        observation: PlanObservation,
        corpus: Any,
        example: Any,
        *,
        context: PrincipalContext,
    ) -> Any:
        """Admit a verified execution outcome as a rights-checked training example."""
        self._authorize(context)
        return self.cycle.ingest_verified_plan_feedback(
            observation, corpus, example,
        )

    def consolidate_verified_experience(
        self,
        observation: PlanObservation,
        corpus: Any,
        example: Any,
        *,
        context: PrincipalContext,
        input_ids: Tensor,
        occurred_at: datetime,
        experience_store: Any | None = None,
        attention_mask: Tensor | None = None,
        visual_inputs: Any = None,
        images: Tensor | None = None,
        video_clips: Tensor | None = None,
        visual_asset_refs: dict[str, str] | None = None,
        video_asset_refs: dict[str, str] | None = None,
        salience: float = 0.8,
        confidence: float = 1.0,
        support_count: int = 1,
    ) -> Any:
        """Close the verified execution -> episodic memory -> training-data loop."""
        self._authorize(context)
        if self.cycle.associative_memory is None:
            raise RuntimeError("durable associative memory is not configured")
        from core24k.training.verified_experience import ingest_verified_plan_experience
        active = self.runtime.resolve_active(self.model_id)
        return ingest_verified_plan_experience(
            self.cycle,
            corpus,
            observation=observation,
            model=active.model,
            durable_memory=self.cycle.associative_memory,
            context=context,
            input_ids=input_ids,
            example=example,
            occurred_at=occurred_at,
            experience_store=experience_store,
            attention_mask=attention_mask,
            visual_inputs=visual_inputs,
            images=images,
            video_clips=video_clips,
            visual_asset_refs=visual_asset_refs,
            video_asset_refs=video_asset_refs,
            salience=salience,
            confidence=confidence,
            support_count=support_count,
        )

    def learn_from_observed_execution(
        self,
        plan_id: str,
        *,
        context: PrincipalContext,
        outcome_id: str,
        observed_actions: tuple[str, ...],
        final_state: Any,
        observed_at: datetime,
        source: str,
        verified: bool,
        provenance: str | None,
        observed_value: float | None,
        error_reason: str,
        corpus: Any,
        example: Any,
        input_ids: Tensor,
        occurred_at: datetime,
        known_goals: Sequence[Proposition],
        actions: Sequence[ActionOperator],
        experience_store: Any | None = None,
        feedback_store: Any | None = None,
        attention_mask: Tensor | None = None,
        visual_inputs: Any = None,
        images: Tensor | None = None,
        video_clips: Tensor | None = None,
        visual_asset_refs: dict[str, str] | None = None,
        video_asset_refs: dict[str, str] | None = None,
        salience: float = 0.8,
        confidence: float = 1.0,
        support_count: int = 1,
    ) -> VerifiedExperienceCycle:
        """Close observe -> verify -> consolidate -> train-data -> replan in one call.

        Unverified observations are recorded for audit but cannot enter durable
        memory, the training corpus, or alter the next plan. Verified successes
        and failures are both retained with their correct supervised outcome.
        """
        self._authorize(context)
        if self.semantic_store is not None:
            self.restore_semantic_memory(context=context)
        observation = self.observe(
            plan_id,
            context=context,
            outcome_id=outcome_id,
            observed_actions=observed_actions,
            final_state=final_state,
            observed_at=observed_at,
            source=source,
            verified=verified,
            provenance=provenance,
            observed_value=observed_value,
            error_reason=error_reason,
            feedback_store=feedback_store,
        )
        assessment = self.cycle.observer.validate_observation(observation)
        outcome = assessment.outcome
        if (
            outcome is None
            or not outcome.verified
            or not outcome.provenance
            or assessment.status.value not in {"match", "mismatch"}
        ):
            return VerifiedExperienceCycle(observation, None, None)
        memory_result = self.consolidate_verified_experience(
            observation,
            corpus,
            example,
            context=context,
            input_ids=input_ids,
            occurred_at=occurred_at,
            experience_store=experience_store,
            attention_mask=attention_mask,
            visual_inputs=visual_inputs,
            images=images,
            video_clips=video_clips,
            visual_asset_refs=visual_asset_refs,
            video_asset_refs=video_asset_refs,
            salience=salience,
            confidence=confidence,
            support_count=support_count,
        )
        semantic_proposals = ()
        if (self.cycle.memory is not None and observed_actions
                and getattr(outcome, "source", None)
                and getattr(outcome, "provenance", None)):
            from core24k.memory.episodic import Episode
            tenant_id = context.tenant.tenant_id
            semantic_scope = f"{tenant_id}:{self.model_id}"
            episode = Episode(
                event_id=outcome_id,
                occurred_at=observed_at,
                event_type="verified_plan_outcome",
                subject=observed_actions[0],
                actors=tuple(observed_actions),
                outcome=assessment.status.value,
                source=outcome.source,
                provenance=outcome.provenance,
                asset_refs=tuple(
                    [("image", value) for value in (visual_asset_refs or {}).values()]
                    + [("video", value) for value in (video_asset_refs or {}).values()]
                ),
            )
            semantic_proposals = self.cycle.learn_from_verified_episode(
                episode, context_ref=semantic_scope, context=context,
            )
            if self.semantic_store is not None:
                self.persist_semantic_memory(context=context)
        replanned = self.replan(
            observation,
            context=context,
            known_goals=known_goals,
            actions=actions,
        )
        return VerifiedExperienceCycle(observation, memory_result, replanned, semantic_proposals)

    def run_learning_cycle(
        self, *, context: PrincipalContext, context_ref: str,
        worker_id: str | None = None, observation_limit: int = 16,
        lease_seconds: int = 60, min_support: int = 3, min_sources: int = 2,
        expected_experience_revision: int | None = None,
        corpus: Any | None = None,
        training_example_ids: frozenset[str] | None = None,
        version: str | None = None,
        activate: bool = False,
        activation_reason: str = "verified cognitive learning cycle",
        expected_active_version: str | None | object = ...,
        config: ControlledLearningConfig | None = None,
        promotion_policy: PromotionPolicy | None = None,
    ) -> CognitiveLearningCycleResult:
        """Run durable feedback reconciliation and consolidation; train only on explicit request.

        This is the single trigger entry point for a deployment scheduler or
        authorized operator. It never trains from dialogue or inferred feedback.
        Candidate training requires an explicit corpus, a non-empty set of
        train-split example IDs, and a version; activation remains opt-in.
        """
        self._authorize(context)
        if not isinstance(context_ref, str) or not context_ref.strip():
            raise ValueError("context_ref must be non-empty")
        reconciliation = {"claimed": 0, "processed": 0, "retried": 0, "dead": 0}
        if worker_id is not None:
            if not isinstance(worker_id, str) or not worker_id.strip():
                raise ValueError("worker_id must be non-empty when reconciliation is requested")
            from core24k.cognition.observation_reconciliation import CognitiveObservationReconciler
            reconciler = CognitiveObservationReconciler(self.feedback_store)
            reconciliation = reconciler.run_once(
                context=context, worker_id=worker_id, limit=observation_limit,
                lease_seconds=lease_seconds,
                forecast_calibrator=self.cycle.forecast_calibrator,
            )
        consolidation = None
        if self.experience_store is not None:
            consolidation = self.consolidate_and_persist_verified_experience(
                context=context, context_ref=context_ref,
                min_support=min_support, min_sources=min_sources,
                expected_revision=expected_experience_revision,
            )
        training_requested = any(
            item is not None for item in (corpus, training_example_ids, version)
        )
        release = None
        if training_requested:
            if corpus is None or not isinstance(training_example_ids, frozenset) or not training_example_ids:
                raise ValueError(
                    "training requires a corpus and non-empty train-split training_example_ids"
                )
            if not isinstance(version, str) or not version.strip():
                raise ValueError("training requires a non-empty candidate version")
            release = self.train_and_release(
                corpus, context=context, version=version,
                training_example_ids=training_example_ids,
                activate=activate, activation_reason=activation_reason,
                expected_active_version=expected_active_version,
                config=config, promotion_policy=promotion_policy,
            )
        elif activate:
            raise ValueError("activate cannot be true when no candidate training was requested")
        return CognitiveLearningCycleResult(
            reconciliation=reconciliation,
            consolidation=consolidation,
            release=release,
        )

    def train_and_release(
        self,
        corpus: Any,
        *,
        context: PrincipalContext,
        version: str,
        device: torch.device | str | None = None,
        config: ControlledLearningConfig | None = None,
        promotion_policy: PromotionPolicy | None = None,
        training_example_ids: frozenset[str] | None = None,
        replay_action_priority: Mapping[str, float] | None = None,
        replay_example_priority: Mapping[str, float] | None = None,
        visual_records: Any = None,
        visual_input_dims: Mapping[str, int] | None = None,
        video_records: Any = None,
        activate: bool = False,
        activation_reason: str = "verified native cognitive candidate",
        expected_active_version: str | None | object = ...,
    ) -> CognitiveLearningRelease:
        """Train with this system's tokenizer, gate on held-out data, and release.

        A rejected candidate is never checkpointed. An approved candidate is
        stored privately and verified before optional activation. Activation is
        opt-in; callers can inspect the staged version before switching runtime.
        """
        self._authorize(context)
        if not isinstance(version, str) or not version.strip():
            raise ValueError("version must be a non-empty version identifier")
        if type(activate) is not bool:
            raise TypeError("activate must be boolean")
        active = self.runtime.resolve_active(self.model_id)
        model_device = next(active.model.parameters()).device
        selected_device = torch.device(device) if device is not None else model_device
        # Train an isolated candidate copy. Mutating the active serving model
        # before evaluation/promotion would bypass the registry's version gate.
        candidate_model = copy.deepcopy(active.model)
        candidate_model.to(selected_device)
        if candidate_model.vocab_size < self.tokenizer.vocab_size:
            raise ValueError(
                "active model vocabulary is smaller than the system tokenizer; "
                "activate a model with a compatible tokenizer vocabulary"
            )
        training = self.cycle.learn_from_corpus(
            candidate_model,
            corpus,
            ontology=self.ontology,
            device=selected_device,
            config=config or ControlledLearningConfig(),
            promotion_policy=promotion_policy or PromotionPolicy(),
            training_example_ids=training_example_ids,
            replay_action_priority=replay_action_priority,
            replay_example_priority=replay_example_priority,
            visual_records=visual_records,
            visual_input_dims=visual_input_dims,
            video_records=video_records,
            tokenizer=self.tokenizer,
            semantic_memory=self.cycle.memory,
            semantic_context_ref=self._semantic_context_ref(context),
        )
        if not isinstance(training, ControlledLearningResult):
            raise TypeError("native learning pipeline returned an invalid result")
        if not training.promotion.promoted:
            return CognitiveLearningRelease(training, None, None)
        checkpoint = self.runtime.stage_candidate(
            model_id=self.model_id,
            version=version,
            promotion=training.promotion,
            tokenizer_fingerprint=self.tokenizer.fingerprint,
        )
        activation = None
        if activate:
            activation = self.runtime.activate(
                self.model_id,
                version,
                reason=activation_reason,
                expected_active_version=expected_active_version,
            )
        return CognitiveLearningRelease(training, checkpoint, activation)

    def activate(self, version: str, *, reason: str, expected_active_version: str | None | object = ...) -> Any:
        return self.runtime.activate(
            self.model_id, version, reason=reason,
            expected_active_version=expected_active_version,
        )

    def rollback(self, version: str, *, reason: str, expected_active_version: str | None | object = ...) -> Any:
        return self.runtime.rollback(
            self.model_id, version, reason=reason,
            expected_active_version=expected_active_version,
        )

    def status(self) -> CognitiveSystemStatus:
        """Describe the live model and the connected native reasoning subsystems."""
        active = self.runtime.resolve_active(self.model_id)
        return CognitiveSystemStatus(
            model_id=self.model_id,
            active_version=active.record.version,
            architecture_id=active.record.architecture_id,
            architecture_revision=active.record.architecture_revision,
            tenant_id=active.record.tenant_id,
            durable_associative_memory=self.cycle.associative_memory is not None,
            forecast_calibration=self.cycle.forecast_calibrator is not None,
            symbolic_planning=self.cycle.planner is not None,
            evidence_ledger=self.cycle.beliefs is not None,
            execution_feedback=self.cycle.observer is not None,
            native_audio_perception=hasattr(active.model, "audio_encoder"),
            central_orchestration=self.orchestrator is not None,
            metacognitive_control=callable(getattr(self.cycle, "assess_metacognitive_state", None)),
            unified_memory_retrieval=callable(getattr(self.cycle.memory, "retrieve_unified", None)),
            controlled_learning=callable(getattr(self.cycle, "learn_from_corpus", None)),
            native_image_perception=hasattr(active.model, "vision_encoder"),
            native_video_perception=hasattr(active.model, "video_encoder"),
        )

    def orchestrate(
        self, task: str, *, context: PrincipalContext, **options: Any,
    ) -> Any:
        """Route one operation through the central cognitive coordinator.

        Supported tasks are thought, conversation, reasoning, and generation.
        All paths retain the system's tenant authorization and specialist gates.
        """
        self._authorize(context)
        return self.orchestrator.execute(task, context=context, **options)
