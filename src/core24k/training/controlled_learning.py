"""End-to-end rights-aware dataset -> candidate training -> gated promotion."""
from __future__ import annotations

import hashlib
import tempfile
from hashlib import sha256
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from core24k.data.cognitive_experiences import (
    ActionOntology, CognitiveExperienceCorpus, build_cognitive_dataloader,
)
from core24k.data.multimodal_experiences import (
    VisualFeatureRecord, VideoFeatureRecord, build_cognitive_multimodal_dataloader,
)
from core24k.tokenization import NativeBPETokenizer
from core24k.models.cognitive_core import NativeCognitiveCore
from .cognitive_loop import CognitiveTrainingConfig, evaluate_example_difficulty, fit_cognitive_core
from .promotion import PromotionPolicy, PromotionResult, promote_cognitive_candidate


@dataclass(frozen=True)
class ControlledLearningConfig:
    vocab_size: int = 1024
    max_length: int = 512
    batch_size: int = 8
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    split_seed: str = "24k-controlled-learning-v1"
    loader_seed: int = 24
    replay_examples: int = 256
    training: CognitiveTrainingConfig = CognitiveTrainingConfig(
        value_weight=1.0, action_weight=1.0,
    )

    def __post_init__(self) -> None:
        if type(self.vocab_size) is not int or self.vocab_size < 259:
            raise ValueError("vocab_size must be an integer >= 259")
        if type(self.max_length) is not int or self.max_length < 2:
            raise ValueError("max_length must be an integer >= 2")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(self.replay_examples) is not int or self.replay_examples < 0:
            raise ValueError("replay_examples must be a non-negative integer")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer configuration")
        if not isinstance(self.split_seed, str) or not self.split_seed:
            raise ValueError("split_seed must be non-empty")


@dataclass(frozen=True)
class ControlledLearningResult:
    splits: dict[str, int]
    tokenizer_vocab_size: int
    training_history: tuple[dict[str, float], ...]
    promotion: PromotionResult
    training_examples_used: int = 0
    replay_examples_used: int = 0
    per_example_difficulty: Mapping[str, float] | None = None
    per_example_error_components: Mapping[str, Mapping[str, float]] | None = None


def _replay_rank(seed: str, example_id: str) -> bytes:
    """Stable ranking makes replay selection reproducible across processes."""
    return hashlib.sha256(
        f"24k-replay-v1:{seed}:{example_id}".encode("utf-8")
    ).digest()


def _select_incremental_training_examples(
    train_examples: tuple,
    new_example_ids: frozenset[str],
    *,
    replay_limit: int,
    seed: str,
    action_priority: Mapping[str, float] | None = None,
    example_priority: Mapping[str, float] | None = None,
) -> tuple[tuple, int]:
    """Mix new examples with deterministic replay biased toward weak actions."""
    if not isinstance(new_example_ids, frozenset) or not new_example_ids:
        raise ValueError("training_example_ids must be a non-empty frozenset")
    if type(replay_limit) is not int or replay_limit < 0:
        raise ValueError("replay_limit must be a non-negative integer")

    available = {item.example_id for item in train_examples}
    if not new_example_ids <= available:
        raise ValueError("incremental training IDs must belong to the train split")

    new_examples = tuple(
        item for item in train_examples if item.example_id in new_example_ids
    )
    if not new_examples:
        raise ValueError("incremental training selection is empty")

    # Partition old train-only examples by action, then group. Historical
    # per-action benchmark accuracy determines a bounded replay priority.
    partitions: dict[str, dict[str, list]] = {}
    for item in train_examples:
        if item.example_id in new_example_ids:
            continue
        action = str(item.action_id)
        group = str(item.group_id)
        partitions.setdefault(action, {}).setdefault(group, []).append(item)
    if action_priority is not None and not isinstance(action_priority, Mapping):
        raise TypeError("action_priority must be a mapping of action IDs to weights")
    weights = {}
    for action in partitions:
        value = 1.0 if action_priority is None else float(action_priority.get(action, 1.0))
        if not torch.isfinite(torch.tensor(value)) or value <= 0:
            raise ValueError("action replay priorities must be finite and positive")
        weights[action] = min(4.0, max(0.25, value))
    if example_priority is not None and not isinstance(example_priority, Mapping):
        raise TypeError("example_priority must map stable example IDs to difficulty scores")
    priorities = {}
    for item in train_examples:
        raw = 1.0 if example_priority is None else float(example_priority.get(item.example_id, 1.0))
        if not torch.isfinite(torch.tensor(raw)) or raw <= 0:
            raise ValueError("example difficulty priorities must be finite and positive")
        priorities[item.example_id] = min(4.0, max(0.25, raw))
    group_queues = {
        action: {group: iter(sorted(rows, key=lambda item: (
            -priorities[item.example_id], _replay_rank(seed, item.example_id), item.example_id,
        ))) for group, rows in sorted(groups.items())}
        for action, groups in sorted(partitions.items())
    }
    group_order = {action: list(groups) for action, groups in group_queues.items()}
    group_cursor = {action: 0 for action in group_queues}
    action_deficit = {action: 0.0 for action in group_queues}
    replay_rows = []
    while len(replay_rows) < replay_limit:
        available = [action for action in group_queues if group_order[action]]
        if not available:
            break
        total_weight = sum(weights[action] for action in available)
        for action in available:
            action_deficit[action] += weights[action]
        chosen = max(available, key=lambda action: (action_deficit[action], action))
        action_deficit[chosen] -= total_weight
        groups = group_order[chosen]
        emitted = None
        for _ in range(len(groups)):
            index = group_cursor[chosen] % len(groups)
            group = groups[index]
            group_cursor[chosen] += 1
            emitted = next(group_queues[chosen][group], None)
            if emitted is not None:
                break
            groups.pop(index)
        if emitted is not None:
            replay_rows.append(emitted)

    replay = tuple(replay_rows)
    # New examples are always retained; replay is bounded and cannot draw
    # from validation or test partitions.
    return new_examples + replay, len(replay)



class _SemanticGraphBatches:
    """Attach an evidence-grounded graph and its native associative memory bank."""
    def __init__(self, loader, graph, pad_token_id, memory_keys, memory_values):
        if memory_keys.ndim != 3 or memory_values.shape != memory_keys.shape:
            raise ValueError("semantic memory bank keys and values must match [1, slots, width]")
        if memory_keys.shape[0] != 1 or memory_keys.shape[1] == 0:
            raise ValueError("semantic memory bank must contain at least one slot")
        self.loader = loader
        self.graph = graph
        self.pad_token_id = pad_token_id
        self.memory_keys = memory_keys.detach()
        self.memory_values = memory_values.detach()

    def __iter__(self):
        for batch in self.loader:
            size = batch["input_ids"].shape[0]
            enriched = dict(batch)
            for name, value in self.graph.items():
                if name in {"semantic_memory_token_ids", "semantic_memory_target_indices"}:
                    continue
                enriched[name] = value.unsqueeze(0).expand(size, *value.shape).contiguous()
            enriched["memory_keys"] = self.memory_keys.expand(size, -1, -1).contiguous()
            enriched["memory_values"] = self.memory_values.expand(size, -1, -1).contiguous()
            enriched["memory_mask"] = torch.ones(
                (size, self.memory_keys.shape[1]), dtype=torch.bool,
                device=batch["input_ids"].device,
            )
            enriched["semantic_memory_target_indices"] = (
                self.graph["semantic_memory_target_indices"]
                .unsqueeze(0).expand(size, -1).contiguous()
            )
            # Weakly supervise concept grounding only when the native tokenizer
            # finds the complete concept label in that example's text.
            token_ids = batch["input_ids"]
            attention = batch.get("attention_mask")
            targets = torch.zeros(
                (size, self.graph["semantic_node_token_ids"].shape[0]),
                dtype=torch.float32, device=token_ids.device,
            )
            for row_index in range(size):
                valid_length = (
                    int(attention[row_index].sum().item())
                    if attention is not None else token_ids.shape[1]
                )
                sequence = token_ids[row_index, :valid_length].tolist()
                for node_index, label_tokens in enumerate(self.graph["semantic_node_token_ids"]):
                    pattern = label_tokens[label_tokens.ne(self.pad_token_id)].tolist()
                    if not pattern:
                        continue
                    width = len(pattern)
                    if any(sequence[start:start + width] == pattern
                           for start in range(max(0, len(sequence) - width + 1))):
                        targets[row_index, node_index] = 1.0
            enriched["semantic_alignment_targets"] = targets
            yield enriched

    def __len__(self):
        return len(self.loader)


def _build_verified_semantic_graph(memory, context_ref, tokenizer, relation_capacity):
    if memory is None:
        return None
    if not isinstance(context_ref, str) or not context_ref.strip():
        raise ValueError("semantic graph training requires an explicit context_ref")
    relations = memory.semantic.relations(context_ref=context_ref)
    accepted = []
    for relation in relations:
        if not relation.polarity or relation.evidence_id is None:
            continue
        assessment = memory.assess_relation_evidence(relation)
        if assessment is None or getattr(assessment.status, "value", None) != "supported":
            continue
        subject = memory.semantic.concept(relation.subject_id)
        object_ = memory.semantic.concept(relation.object_id)
        proposition = assessment.proposition
        if (subject is None or object_ is None
                or proposition.subject != subject.label
                or proposition.attribute != relation.predicate
                or proposition.value != object_.label):
            continue
        accepted.append((relation, subject, object_))
    if not accepted:
        return None
    # Keep only endpoints of accepted, same-context relations: unused concepts
    # from another tenant/context must never enter this training graph.
    used_ids = sorted({
        concept_id
        for relation, _, _ in accepted
        for concept_id in (relation.subject_id, relation.object_id)
    })
    concepts = tuple(
        concept for concept_id in used_ids
        if (concept := memory.semantic.concept(concept_id)) is not None
    )
    concept_index = {item.concept_id: index for index, item in enumerate(concepts)}
    predicates = sorted({item.predicate for item, _, _ in accepted})
    predicate_ids = {
        name: int.from_bytes(sha256(name.encode("utf-8")).digest()[:4], "big") % relation_capacity
        for name in predicates
    }
    if len(set(predicate_ids.values())) != len(predicate_ids):
        raise ValueError("semantic predicate hash collision in native relation vocabulary")
    node_tokens = [tokenizer.encode(item.label)[:64] for item in concepts]
    max_tokens = max(1, max(map(len, node_tokens)))
    padded = torch.full((len(concepts), max_tokens), tokenizer.PAD_ID, dtype=torch.long)
    for index, tokens in enumerate(node_tokens):
        if tokens:
            padded[index, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
    edges = torch.tensor([
        [concept_index[item.subject_id], concept_index[item.object_id]]
        for item, _, _ in accepted
    ], dtype=torch.long)
    relation_ids = torch.tensor([predicate_ids[item.predicate] for item, _, _ in accepted], dtype=torch.long)

    # Every memory slot is one proposition whose evidence assessment is
    # SUPPORTED and uncontested. Graph nodes supervise attention toward a
    # supporting proposition; unverified dialogue and contested claims never
    # become retrieval targets.
    relation_texts = [
        f"{subject.label} {relation.predicate} {object_.label}"
        for relation, subject, object_ in accepted
    ]
    encoded_relations = [tokenizer.encode(item)[:64] for item in relation_texts]
    relation_width = max(1, max(map(len, encoded_relations)))
    memory_tokens = torch.full(
        (len(encoded_relations), relation_width), tokenizer.PAD_ID, dtype=torch.long,
    )
    for index, tokens in enumerate(encoded_relations):
        if tokens:
            memory_tokens[index, :len(tokens)] = torch.tensor(tokens, dtype=torch.long)
    memory_targets = torch.full((len(concepts),), -100, dtype=torch.long)
    for relation_index, (relation, _, _) in enumerate(accepted):
        for concept_id in (relation.subject_id, relation.object_id):
            node_index = concept_index[concept_id]
            if memory_targets[node_index] == -100:
                memory_targets[node_index] = relation_index

    return {
        "semantic_node_token_ids": padded,
        "semantic_edge_index": edges,
        "semantic_relation_ids": relation_ids,
        "semantic_node_mask": torch.ones(len(concepts), dtype=torch.bool),
        "semantic_edge_mask": torch.ones(len(accepted), dtype=torch.bool),
        "semantic_memory_token_ids": memory_tokens,
        "semantic_memory_target_indices": memory_targets,
    }

def learn_and_promote(
    active_model: NativeCognitiveCore,
    corpus: CognitiveExperienceCorpus,
    *,
    ontology: ActionOntology,
    device: torch.device,
    config: ControlledLearningConfig = ControlledLearningConfig(),
    promotion_policy: PromotionPolicy = PromotionPolicy(),
    training_example_ids: frozenset[str] | None = None,
    replay_action_priority: Mapping[str, float] | None = None,
    replay_example_priority: Mapping[str, float] | None = None,
    visual_records: Sequence[VisualFeatureRecord] | None = None,
    visual_input_dims: Mapping[str, int] | None = None,
    video_records: Sequence[VideoFeatureRecord] | None = None,
    tokenizer: NativeBPETokenizer | None = None,
    semantic_memory: Any | None = None,
    semantic_context_ref: str | None = None,
    visual_asset_refs: Mapping[str, Mapping[str, str]] | None = None,
    video_asset_refs: Mapping[str, Mapping[str, str]] | None = None,
    resolve_visual_features: Callable[[Mapping[str, str]], Mapping[str, torch.Tensor]] | None = None,
    resolve_video_clip: Callable[[Mapping[str, str]], torch.Tensor] | None = None,
) -> ControlledLearningResult:
    """Train a private candidate with optional incremental replay, then gate it."""
    if not isinstance(corpus, CognitiveExperienceCorpus):
        raise TypeError("corpus must be a CognitiveExperienceCorpus")
    splits = corpus.split(seed=config.split_seed)
    counts = {name: len(rows) for name, rows in splits.items()}
    if any(counts[name] == 0 for name in ("train", "validation", "test")):
        raise ValueError("train, validation, and test splits must all be non-empty")
    if tokenizer is None:
        tokenizer = corpus.train_tokenizer(splits, vocab_size=config.vocab_size)
    elif not isinstance(tokenizer, NativeBPETokenizer):
        raise TypeError("tokenizer must be a NativeBPETokenizer")

    train_examples = splits["train"]
    replay_used = 0
    if training_example_ids is not None:
        train_examples, replay_used = _select_incremental_training_examples(
            train_examples, training_example_ids,
            replay_limit=config.replay_examples, seed=config.split_seed,
            action_priority=replay_action_priority,
            example_priority=replay_example_priority,
        )

    if active_model.vocab_size < tokenizer.vocab_size:
        raise ValueError(
            "active model vocabulary is smaller than the train-only tokenizer; "
            "initialize a compatible native architecture before training"
        )
    if visual_records is not None and visual_input_dims is None:
        raise ValueError("prebuilt visual_records require visual_input_dims")
    if visual_records is None and visual_input_dims is not None and visual_asset_refs is None:
        raise ValueError("visual_input_dims without records require visual_asset_refs")
    corpus_ids = {item.example_id for item in corpus.examples()}
    if visual_asset_refs is not None:
        if visual_records is not None or not visual_input_dims:
            raise ValueError("memory visual references require visual_input_dims and no prebuilt visual_records")
        if set(visual_asset_refs) != corpus_ids or not callable(resolve_visual_features):
            raise ValueError("memory visual references must cover the corpus and have a resolver")
        resolved_visual = []
        examples_by_id = {item.example_id: item for item in corpus.examples()}
        for example_id in sorted(corpus_ids):
            refs = visual_asset_refs[example_id]
            if not isinstance(refs, Mapping) or not refs or any(
                not isinstance(key, str) or not isinstance(value, str) or not value.strip()
                for key, value in refs.items()
            ):
                raise ValueError("memory visual references must be non-empty string mappings")
            example = examples_by_id[example_id]
            resolved_visual.append(VisualFeatureRecord(
                example_id=example_id, features=resolve_visual_features(refs),
                source=example.source, license_id=example.license_id,
                rights_verified=example.rights_verified,
            ))
        visual_records = tuple(resolved_visual)
    elif resolve_visual_features is not None:
        raise ValueError("resolve_visual_features requires visual_asset_refs")
    if video_asset_refs is not None:
        if video_records is not None or set(video_asset_refs) != corpus_ids or not callable(resolve_video_clip):
            raise ValueError("memory video references must cover the corpus and have a resolver")
        resolved_video = []
        examples_by_id = {item.example_id: item for item in corpus.examples()}
        for example_id in sorted(corpus_ids):
            refs = video_asset_refs[example_id]
            if not isinstance(refs, Mapping) or set(refs) != {"clip_reference_id"}:
                raise ValueError("memory video references must contain exactly clip_reference_id")
            reference_id = refs["clip_reference_id"]
            if not isinstance(reference_id, str) or not reference_id.strip():
                raise ValueError("memory clip reference ID must be non-empty")
            example = examples_by_id[example_id]
            resolved_video.append(VideoFeatureRecord(
                example_id=example_id, clip=resolve_video_clip(refs),
                source=example.source, license_id=example.license_id,
                rights_verified=example.rights_verified,
            ))
        video_records = tuple(resolved_video)
    elif resolve_video_clip is not None:
        raise ValueError("resolve_video_clip requires video_asset_refs")
    if visual_records is None and video_records is None:
        train_loader = build_cognitive_dataloader(
            train_examples, tokenizer, ontology, max_length=config.max_length,
            batch_size=config.batch_size, seed=config.loader_seed, shuffle=True,
        )
        validation_loader = build_cognitive_dataloader(
            splits["validation"], tokenizer, ontology, max_length=config.max_length,
            batch_size=config.batch_size, seed=config.loader_seed, shuffle=False,
        )
        test_loader = build_cognitive_dataloader(
            splits["test"], tokenizer, ontology, max_length=config.max_length,
            batch_size=config.batch_size, seed=config.loader_seed, shuffle=False,
        )
    else:
        records = tuple(visual_records or ())
        videos = tuple(video_records or ())
        if any(not isinstance(item, VisualFeatureRecord) for item in records):
            raise TypeError("visual_records must contain VisualFeatureRecord items")
        if any(not isinstance(item, VideoFeatureRecord) for item in videos):
            raise TypeError("video_records must contain VideoFeatureRecord items")
        corpus_ids = {item.example_id for item in corpus.examples()}
        if records:
            record_ids = [item.example_id for item in records]
            if len(record_ids) != len(set(record_ids)) or set(record_ids) != corpus_ids:
                raise ValueError("visual records must match every corpus example exactly")
        if videos:
            video_ids = [item.example_id for item in videos]
            if len(video_ids) != len(set(video_ids)) or set(video_ids) != corpus_ids:
                raise ValueError("video records must match every corpus example exactly")
        dimensions = dict(visual_input_dims or {})
        if records and not dimensions:
            raise ValueError("visual_input_dims must configure at least one visual branch")
        by_id = {item.example_id: item for item in records}
        video_by_id = {item.example_id: item for item in videos}

        def multimodal_loader(rows, *, seed: int, shuffle: bool):
            selected_records = tuple(by_id[item.example_id] for item in rows) if records else None
            selected_videos = tuple(video_by_id[item.example_id] for item in rows) if videos else None
            return build_cognitive_multimodal_dataloader(
                rows, selected_records, tokenizer, ontology,
                visual_input_dims=dimensions if records else None,
                video_records=selected_videos, max_length=config.max_length,
                batch_size=config.batch_size, seed=seed, shuffle=shuffle,
            )

        train_loader = multimodal_loader(
            train_examples, seed=config.loader_seed, shuffle=True,
        )
        validation_loader = multimodal_loader(
            splits["validation"], seed=config.loader_seed, shuffle=False,
        )
        test_loader = multimodal_loader(
            splits["test"], seed=config.loader_seed, shuffle=False,
        )
    semantic_graph = None
    if semantic_memory is not None:
        if tokenizer is None:
            raise ValueError("semantic memory training requires the native tokenizer")
        semantic_graph = _build_verified_semantic_graph(
            semantic_memory, semantic_context_ref, tokenizer,
            active_model.semantic_graph_encoder.num_relations,
        )

    history: list[dict[str, float]] = []
    per_example_difficulty: dict[str, float] = {}
    per_example_error_components: dict[str, dict[str, float]] = {}

    def train_candidate(candidate: NativeCognitiveCore) -> None:
        nonlocal train_loader, validation_loader, test_loader
        if semantic_graph is not None:
            # Encode the verified proposition bank once with the candidate's
            # initial native encoder. The memory vectors are fixed for this
            # candidate run; attention/query projections learn to select them.
            bank_tokens = semantic_graph["semantic_memory_token_ids"].to(device)
            bank_mask = bank_tokens.ne(tokenizer.PAD_ID)
            candidate.eval()
            memory_keys, memory_values = candidate.encode_memory_experience(
                bank_tokens, attention_mask=bank_mask,
            )
            memory_keys = memory_keys.unsqueeze(0)
            memory_values = memory_values.unsqueeze(0)
            train_loader = _SemanticGraphBatches(
                train_loader, semantic_graph, tokenizer.PAD_ID,
                memory_keys, memory_values,
            )
            validation_loader = _SemanticGraphBatches(
                validation_loader, semantic_graph, tokenizer.PAD_ID,
                memory_keys, memory_values,
            )
            test_loader = _SemanticGraphBatches(
                test_loader, semantic_graph, tokenizer.PAD_ID,
                memory_keys, memory_values,
            )
        optimizer = torch.optim.AdamW(
            candidate.parameters(), lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        with tempfile.TemporaryDirectory(prefix="24k-candidate-") as directory:
            history.extend(fit_cognitive_core(
                candidate, train_loader, validation_loader, optimizer,
                device=device, config=config.training,
                checkpoint_path=Path(directory) / "best-candidate.pt",
            ))
        difficulty, breakdown = evaluate_example_difficulty(
            candidate, train_loader, tuple(item.example_id for item in train_examples),
            device=device,
        )
        per_example_difficulty.update(difficulty)
        per_example_error_components.update(breakdown)

    promotion = promote_cognitive_candidate(
        active_model, train_candidate=train_candidate,
        test_batches_factory=lambda: iter(test_loader),
        ontology=ontology, device=device, policy=promotion_policy,
    )
    return ControlledLearningResult(
        splits=counts, tokenizer_vocab_size=tokenizer.vocab_size,
        training_history=tuple(history), promotion=promotion,
        training_examples_used=len(train_examples),
        replay_examples_used=replay_used,
        per_example_difficulty=per_example_difficulty,
        per_example_error_components=per_example_error_components,
    )
