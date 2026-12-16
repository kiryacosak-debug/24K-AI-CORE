"""Supervised language, value, action, visual alignment and memory objectives."""
from __future__ import annotations
from collections.abc import Mapping
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.optim import Optimizer
from ..models.cognitive_core import NativeCognitiveCore


def adaptive_video_transition_loss(
    predicted: Tensor, observed: Tensor, *,
    minimum_weight: float = 0.25, maximum_weight: float = 2.0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Prioritize difficult clip transitions without allowing unbounded weights.

    Weights are computed from detached per-example prediction errors, normalized
    to mean one, and clipped. This is a self-supervised training heuristic, not
    evidence that a predicted event occurred in the external world.
    """
    if not isinstance(predicted, Tensor) or not isinstance(observed, Tensor):
        raise TypeError("predicted and observed states must be tensors")
    if predicted.shape != observed.shape or predicted.ndim != 3:
        raise ValueError("video states must have matching [batch, transitions, width] shapes")
    if predicted.shape[0] == 0 or predicted.shape[1] == 0 or predicted.shape[2] == 0:
        raise ValueError("video state dimensions must be non-empty")
    if predicted.device != observed.device:
        raise ValueError("predicted and observed states must share a device")
    if not bool(torch.isfinite(predicted).all()) or not bool(torch.isfinite(observed).all()):
        raise ValueError("video states must be finite")
    if not (0 < minimum_weight <= 1 <= maximum_weight):
        raise ValueError("weight bounds must satisfy 0 < minimum <= 1 <= maximum")
    per_example = F.smooth_l1_loss(predicted, observed.detach(), reduction="none").mean(dim=(1, 2))
    relative = per_example.detach() / per_example.detach().mean().clamp_min(1e-8)
    weights = relative.clamp(min=minimum_weight, max=maximum_weight)
    loss = (per_example * weights).mean()
    return loss, weights.detach(), per_example.detach()


def _visual_inputs(batch: Mapping[str, Tensor]) -> dict[str, Tensor] | None:
    branches = {
        "visual_image": "image", "visual_identity": "identity", "visual_pose": "pose",
        "visual_depth": "depth", "visual_edit": "edit",
    }
    selected = {target: batch[key] for key, target in branches.items() if key in batch}
    return selected or None



def semantic_relation_prediction_loss(
    encoder: nn.Module, node_embeddings: Tensor, edge_index: Tensor,
    relation_ids: Tensor, edge_mask: Tensor | None = None,
) -> Tensor:
    """Predict typed directed relations from the learned endpoint representations."""
    if node_embeddings.ndim != 3:
        raise ValueError("node_embeddings must have shape [batch, nodes, width]")
    batch, nodes, _ = node_embeddings.shape
    if edge_index.ndim != 3 or edge_index.shape[0] != batch or edge_index.shape[-1] != 2:
        raise ValueError("edge_index must have shape [batch, edges, 2]")
    if relation_ids.shape != edge_index.shape[:2]:
        raise ValueError("relation_ids must match [batch, edges]")
    valid = (
        torch.ones(edge_index.shape[:2], dtype=torch.bool, device=node_embeddings.device)
        if edge_mask is None else edge_mask.to(device=node_embeddings.device, dtype=torch.bool)
    )
    if valid.shape != edge_index.shape[:2]:
        raise ValueError("edge_mask must match [batch, edges]")
    selected_edges = edge_index[valid].long()
    selected_relations = relation_ids[valid].long()
    if selected_edges.numel() == 0:
        raise ValueError("semantic relation training requires at least one valid edge")
    if bool(((selected_edges < 0) | (selected_edges >= nodes)).any()):
        raise ValueError("edge_index references a node outside the graph")
    predictor = getattr(encoder, "relation_predictor", None)
    if predictor is None:
        raise TypeError("encoder must expose a relation_predictor")
    relation_count = predictor[-1].out_features
    if bool(((selected_relations < 0) | (selected_relations >= relation_count)).any()):
        raise ValueError("relation_ids contains an unknown relation type")
    batch_indices = torch.arange(batch, device=node_embeddings.device).unsqueeze(1).expand_as(valid)[valid]
    endpoints = torch.cat((
        node_embeddings[batch_indices, selected_edges[:, 0]],
        node_embeddings[batch_indices, selected_edges[:, 1]],
    ), dim=-1)
    logits = predictor(endpoints)
    return F.cross_entropy(logits, selected_relations)



def semantic_event_transition_loss(
    encoder: nn.Module, node_embeddings: Tensor, edge_index: Tensor,
    relation_ids: Tensor, transition_mask: Tensor,
) -> Tensor:
    """Predict the target event state from its predecessor and typed transition."""
    if node_embeddings.ndim != 3:
        raise ValueError("node_embeddings must have shape [batch, nodes, width]")
    batch, nodes, width = node_embeddings.shape
    if edge_index.ndim != 3 or edge_index.shape[0] != batch or edge_index.shape[-1] != 2:
        raise ValueError("edge_index must have shape [batch, edges, 2]")
    if relation_ids.shape != edge_index.shape[:2] or transition_mask.shape != edge_index.shape[:2]:
        raise ValueError("relation_ids and transition_mask must match [batch, edges]")
    valid = transition_mask.to(device=node_embeddings.device, dtype=torch.bool)
    selected_edges = edge_index.to(device=node_embeddings.device)[valid].long()
    selected_relations = relation_ids.to(device=node_embeddings.device)[valid].long()
    if selected_edges.numel() == 0:
        raise ValueError("event transition learning requires at least one marked transition")
    if bool(((selected_edges < 0) | (selected_edges >= nodes)).any()):
        raise ValueError("transition edge references a node outside the graph")
    if bool(((selected_relations < 0) | (selected_relations >= encoder.num_relations)).any()):
        raise ValueError("transition relation contains an unknown relation type")
    predictor = getattr(encoder, "event_transition_predictor", None)
    if predictor is None:
        raise TypeError("encoder must expose an event_transition_predictor")
    batch_indices = torch.arange(batch, device=node_embeddings.device).unsqueeze(1).expand_as(valid)[valid]
    source = node_embeddings[batch_indices, selected_edges[:, 0]]
    target = node_embeddings[batch_indices, selected_edges[:, 1]]
    relation = encoder.relation_embedding(selected_relations)
    predicted = predictor(torch.cat((source, relation), dim=-1))
    return F.smooth_l1_loss(predicted, target)


def cognitive_training_loss(model: NativeCognitiveCore, batch: Mapping[str, Tensor], *,
                            language_weight: float = 1.0, value_weight: float = 1.0,
                            action_weight: float = 1.0, alignment_weight: float = 0.0,
                            temporal_order_weight: float = 0.25,
                            next_state_prediction_weight: float = 0.25,
                            cross_modal_alignment_weight: float = 0.1,
                            memory_retrieval_weight: float = 0.1,
                            semantic_relation_weight: float = 0.2,
                            semantic_event_transition_weight: float = 0.2,
                            semantic_memory_retrieval_weight: float = 0.1,
                            action_outcome_prediction_weight: float = 0.1,
                            action_outcome_value_weight: float = 0.1,
                            action_outcome_policy_weight: float = 0.1,
                            action_outcome_baseline_weight: float = 0.1,
                            action_outcome_uncertainty_weight: float = 0.1,
                            action_utility_alignment_weight: float = 0.05,
                            action_confidence_calibration_weight: float = 0.1) -> dict[str, Tensor]:
    if min(language_weight, value_weight, action_weight, alignment_weight, temporal_order_weight, next_state_prediction_weight, cross_modal_alignment_weight, memory_retrieval_weight, semantic_relation_weight, semantic_event_transition_weight, semantic_memory_retrieval_weight,
            action_outcome_prediction_weight, action_outcome_value_weight,
            action_outcome_policy_weight, action_outcome_baseline_weight,
            action_outcome_uncertainty_weight, action_utility_alignment_weight,
            action_confidence_calibration_weight) < 0:
        raise ValueError("loss weights must be non-negative")
    input_ids = batch["input_ids"]
    attention_mask = batch.get("attention_mask")
    semantic_node_features = batch.get("semantic_node_features")
    semantic_node_token_ids = batch.get("semantic_node_token_ids")
    if semantic_node_token_ids is not None:
        token_ids = semantic_node_token_ids.to(device=input_ids.device, dtype=torch.long)
        if token_ids.ndim != 3 or token_ids.shape[0] != input_ids.shape[0]:
            raise ValueError("semantic_node_token_ids must have shape [batch, nodes, tokens]")
        if bool(((token_ids < 0) | (token_ids >= model.vocab_size)).any()):
            raise ValueError("semantic node token IDs must be inside the native vocabulary")
        token_mask = token_ids.ne(model.pad_token_id)
        embedded = model.token_embedding(token_ids)
        semantic_node_features = (
            embedded * token_mask.unsqueeze(-1).to(embedded.dtype)
        ).sum(dim=2) / token_mask.sum(dim=2, keepdim=True).clamp_min(1).to(embedded.dtype)
        semantic_node_features = semantic_node_features * token_mask.any(dim=2).unsqueeze(-1).to(embedded.dtype)
    output = model(
        input_ids, attention_mask=attention_mask, visual_inputs=_visual_inputs(batch),
        images=batch.get("visual_image"),
        video_clips=batch.get("video_clip"),
        memory_keys=batch.get("memory_keys"), memory_values=batch.get("memory_values"),
        memory_mask=batch.get("memory_mask"),
        semantic_node_features=semantic_node_features,
        semantic_edge_index=batch.get("semantic_edge_index"),
        semantic_relation_ids=batch.get("semantic_relation_ids"),
        semantic_node_mask=batch.get("semantic_node_mask"),
        semantic_edge_mask=batch.get("semantic_edge_mask"),
    )
    if input_ids.shape[1] < 2:
        raise ValueError("next-token training requires at least two tokens")
    targets = input_ids[:, 1:].clone()
    if attention_mask is not None:
        targets.masked_fill_(~attention_mask[:, 1:].to(dtype=torch.bool), -100)
    else:
        targets.masked_fill_(targets == model.pad_token_id, -100)
    if not bool((targets != -100).any()):
        raise ValueError("batch contains no valid next-token targets")
    language_loss = F.cross_entropy(
        output.token_logits[:, :-1, :].reshape(-1, model.vocab_size),
        targets.reshape(-1), ignore_index=-100,
    )
    value_targets = batch.get("value_targets")
    if value_targets is None:
        value_loss = language_loss.new_zeros(())
    else:
        value_targets = value_targets.to(device=output.value.device, dtype=output.value.dtype)
        if value_targets.shape != output.value.shape or not bool(torch.isfinite(value_targets).all()):
            raise ValueError("value_targets must be finite with shape [batch]")
        value_loss = F.mse_loss(output.value, value_targets)
    action_targets = batch.get("action_targets")
    if action_targets is None:
        action_loss = language_loss.new_zeros(())
    else:
        action_targets = action_targets.to(device=output.action_logits.device, dtype=torch.long)
        if action_targets.shape != output.value.shape:
            raise ValueError("action_targets must have shape [batch]")
        if bool(((action_targets < 0) | (action_targets >= model.num_actions)).any()):
            raise ValueError("action_targets contain an unknown action index")
        action_loss = F.cross_entropy(output.action_logits, action_targets)
    action_outcome_loss = language_loss.new_zeros(())
    outcome_targets = batch.get("action_outcome_targets")
    if outcome_targets is not None:
        if action_targets is None:
            raise ValueError("action_outcome_targets require action_targets to select the observed action")
        predicted = output.predicted_action_outcomes
        if predicted is None:
            raise RuntimeError("native action outcome predictor is missing")
        outcome_targets = outcome_targets.to(device=predicted.device, dtype=predicted.dtype)
        if outcome_targets.shape != (input_ids.shape[0], model.width):
            raise ValueError("action_outcome_targets must have shape [batch, model_width]")
        if not bool(torch.isfinite(outcome_targets).all()):
            raise ValueError("action_outcome_targets must be finite")
        selected_outcomes = predicted.gather(
            1, action_targets.view(-1, 1, 1).expand(-1, 1, model.width),
        ).squeeze(1)
        action_outcome_loss = F.smooth_l1_loss(selected_outcomes, outcome_targets.detach())
    action_outcome_value_loss = language_loss.new_zeros(())
    action_outcome_baseline_loss = language_loss.new_zeros(())
    video_outcome_prediction_loss = language_loss.new_zeros(())
    video_action_transition_loss = language_loss.new_zeros(())
    video_action_outcome_alignment_loss = language_loss.new_zeros(())
    counterfactual_action_value_loss = language_loss.new_zeros(())
    action_outcome_uncertainty_loss = language_loss.new_zeros(())
    action_utility_alignment_loss = language_loss.new_zeros(())
    action_confidence_calibration_loss = language_loss.new_zeros(())
    if output.predicted_action_utilities is not None:
        utility_targets = F.softmax(
            output.predicted_action_utilities.detach() / 0.5, dim=-1,
        )
        policy_log_probs = F.log_softmax(output.action_logits, dim=-1)
        action_utility_alignment_loss = -(
            utility_targets * policy_log_probs
        ).sum(dim=-1).mean()
    counterfactual_targets = batch.get("counterfactual_action_value_targets")
    counterfactual_mask = batch.get("counterfactual_action_value_mask")
    if (counterfactual_targets is None) != (counterfactual_mask is None):
        raise ValueError("counterfactual action values and masks must be supplied together")
    if counterfactual_targets is not None:
        if output.predicted_action_values is None:
            raise RuntimeError("native action outcome value head is missing")
        counterfactual_targets = counterfactual_targets.to(
            device=output.predicted_action_values.device,
            dtype=output.predicted_action_values.dtype,
        )
        counterfactual_mask = counterfactual_mask.to(
            device=output.predicted_action_values.device, dtype=torch.bool,
        )
        if counterfactual_targets.shape != output.predicted_action_values.shape or counterfactual_mask.shape != output.predicted_action_values.shape:
            raise ValueError("counterfactual action targets and mask must match [batch, actions]")
        if not bool(torch.isfinite(counterfactual_targets).all()):
            raise ValueError("counterfactual action targets must be finite")
        if bool(((counterfactual_targets < -1) | (counterfactual_targets > 1)).any()):
            raise ValueError("counterfactual action targets must be in [-1, 1]")
        if bool(counterfactual_mask.any()):
            residual = F.smooth_l1_loss(
                output.predicted_action_values[counterfactual_mask],
                counterfactual_targets[counterfactual_mask].detach(),
                reduction="none",
            )
            counterfactual_action_value_loss = residual.mean()
    observed_value_targets = batch.get("action_outcome_value_targets")
    outcome_mask = None
    if observed_value_targets is not None:
        observed_value_targets = observed_value_targets.to(
            device=output.value.device, dtype=output.value.dtype,
        )
        if observed_value_targets.shape != (input_ids.shape[0],):
            raise ValueError("action_outcome_value_targets must have shape [batch]")
        if not bool(torch.isfinite(observed_value_targets).all()):
            raise ValueError("action_outcome_value_targets must be finite")
        outcome_mask = batch.get("action_outcome_value_mask")
        if outcome_mask is None:
            outcome_mask = torch.ones_like(observed_value_targets, dtype=torch.bool)
        else:
            outcome_mask = outcome_mask.to(device=output.value.device, dtype=torch.bool)
            if outcome_mask.shape != (input_ids.shape[0],):
                raise ValueError("action_outcome_value_mask must have shape [batch]")
        if bool(outcome_mask.any()):
            # Every verified episode can teach the state-value baseline. An
            # action-specific target is added only when the executed action is
            # explicitly known; video outcome labels do not invent one.
            state_values = output.value.reshape(-1)
            if state_values.shape != (input_ids.shape[0],):
                raise ValueError("state value output must contain one scalar per example")
            action_outcome_baseline_loss = F.smooth_l1_loss(
                state_values[outcome_mask],
                observed_value_targets[outcome_mask].detach(),
            )
            if action_targets is not None:
                if bool(((action_targets < 0) | (action_targets >= model.num_actions)).any()):
                    raise ValueError("action_targets contain an unknown action index")
                predicted_values = output.predicted_action_values
                predicted_uncertainties = output.predicted_action_uncertainties
                if predicted_values is None or predicted_uncertainties is None:
                    raise RuntimeError("native action outcome distribution heads are missing")
                selected_values = predicted_values.gather(
                    1, action_targets.unsqueeze(1),
                ).squeeze(1)
                action_outcome_value_loss = F.smooth_l1_loss(
                    selected_values[outcome_mask],
                    observed_value_targets[outcome_mask].detach(),
                )
                selected_uncertainty = predicted_uncertainties.gather(
                    1, action_targets.unsqueeze(1),
                ).squeeze(1).clamp(min=1e-3, max=2.0)
                residual = (
                    observed_value_targets[outcome_mask].detach()
                    - selected_values[outcome_mask]
                )
                action_outcome_uncertainty_loss = (
                    0.5 * (residual / selected_uncertainty[outcome_mask]).square()
                    + torch.log(selected_uncertainty[outcome_mask])
                ).mean()
                calibration = output.predicted_action_calibration
                if calibration is None:
                    raise RuntimeError("native action confidence calibration head is missing")
                selected_calibration = calibration.gather(
                    1, action_targets.unsqueeze(1),
                ).squeeze(1)
                calibration_target = torch.exp(-residual.abs()).clamp(0.0, 1.0)
                action_confidence_calibration_loss = F.binary_cross_entropy(
                    selected_calibration[outcome_mask].clamp(1e-6, 1.0 - 1e-6),
                    calibration_target,
                )
    if output.predicted_video_outcomes is not None:
        observed_mask = batch.get("action_outcome_value_mask")
        observed_targets = batch.get("action_outcome_value_targets")
        if observed_mask is not None and observed_targets is not None:
            mask = observed_mask.to(device=output.predicted_video_outcomes.device, dtype=torch.bool)
            targets = observed_targets.to(
                device=output.predicted_video_outcomes.device,
                dtype=output.predicted_video_outcomes.dtype,
            )
            if mask.shape != output.predicted_video_outcomes.shape or targets.shape != output.predicted_video_outcomes.shape:
                raise ValueError("video outcome targets and mask must have shape [batch]")
            if not bool(torch.isfinite(targets).all()) or bool(((targets < -1) | (targets > 1)).any()):
                raise ValueError("video outcome targets must be finite values in [-1,1]")
            if bool(mask.any()):
                video_outcome_prediction_loss = F.smooth_l1_loss(
                    output.predicted_video_outcomes[mask], targets[mask],
                )
                action_outcome_baseline_loss = action_outcome_baseline_loss + video_outcome_prediction_loss
    action_outcome_policy_loss = language_loss.new_zeros(())
    action_outcome_advantage_mean = language_loss.new_zeros(())
    if observed_value_targets is not None and action_targets is not None and outcome_mask is not None and bool(outcome_mask.any()):
        if action_targets.shape != (input_ids.shape[0],):
            raise ValueError("action_targets must have shape [batch]")
        if bool(((action_targets < 0) | (action_targets >= output.action_logits.shape[1])).any()):
            raise ValueError("action_targets contain an unknown action")
        selected_log_probs = F.log_softmax(output.action_logits, dim=-1).gather(
            1, action_targets.unsqueeze(1),
        ).squeeze(1)
        # Actor-critic correction: compare the real outcome with the model's
        # pre-action state-value estimate. Only explicitly observed rows count.
        observed_advantage = (
            observed_value_targets.detach() - output.value.detach()
        )
        action_outcome_advantage_mean = observed_advantage[outcome_mask].mean()
        action_outcome_policy_loss = -(
            observed_advantage[outcome_mask] * selected_log_probs[outcome_mask]
        ).mean()
    if output.alignment_logits is None:
        if alignment_weight > 0:
            raise ValueError("alignment loss requires paired visual inputs")
        alignment_loss = language_loss.new_zeros(())
    else:
        if output.alignment_logits.shape[0] < 2 and alignment_weight > 0:
            raise ValueError("contrastive alignment training requires batch size >= 2")
        labels = torch.arange(output.alignment_logits.shape[0], device=output.alignment_logits.device)
        alignment_loss = 0.5 * (
            F.cross_entropy(output.alignment_logits, labels)
            + F.cross_entropy(output.alignment_logits.transpose(0, 1), labels)
        )
    cross_modal_terms = []
    for logits, label in (
        (output.image_video_alignment_logits, "image/video"),
        (output.text_video_alignment_logits, "text/video"),
    ):
        if logits is None:
            continue
        if logits.shape[0] != logits.shape[1] or logits.shape[0] != input_ids.shape[0]:
            raise ValueError(f"{label} alignment logits must be square and match the batch")
        if logits.shape[0] >= 2:
            labels = torch.arange(logits.shape[0], device=logits.device)
            cross_modal_terms.append(0.5 * (
                F.cross_entropy(logits, labels)
                + F.cross_entropy(logits.transpose(0, 1), labels)
            ))
    cross_modal_alignment_loss = (
        torch.stack(cross_modal_terms).mean()
        if cross_modal_terms else language_loss.new_zeros(())
    )
    semantic_grounding_loss = language_loss.new_zeros(())
    semantic_targets = batch.get("semantic_alignment_targets")
    if semantic_targets is not None:
        targets = semantic_targets.to(device=input_ids.device, dtype=torch.float32)
        logits_by_modality = (
            output.semantic_text_logits,
            output.semantic_image_logits,
            output.semantic_video_logits,
        )
        available = [item for item in logits_by_modality if item is not None]
        if not available:
            raise ValueError("semantic alignment targets require semantic graph inputs")
        if any(item.shape != targets.shape for item in available):
            raise ValueError("semantic alignment targets must match [batch, semantic_nodes]")
        if not bool(torch.isfinite(targets).all()) or bool(((targets < 0) | (targets > 1)).any()):
            raise ValueError("semantic alignment targets must be finite values in [0,1]")
        valid_rows = targets.sum(dim=1) > 0
        if bool(valid_rows.any()):
            terms = []
            for logits in available:
                terms.append(F.binary_cross_entropy_with_logits(
                    logits[valid_rows], targets[valid_rows],
                ))
            semantic_grounding_loss = torch.stack(terms).mean()
    elif any(item is not None for item in (
        output.semantic_text_logits, output.semantic_image_logits, output.semantic_video_logits,
    )):
        semantic_grounding_loss = language_loss.new_zeros(())
    memory_retrieval_loss = language_loss.new_zeros(())
    memory_targets = batch.get("memory_target_indices")
    if memory_targets is not None:
        if output.memory_attention is None:
            raise ValueError("memory_target_indices require retrieved memory slots")
        memory_targets = memory_targets.to(device=output.memory_attention.device, dtype=torch.long)
        if memory_targets.shape != (input_ids.shape[0],):
            raise ValueError("memory_target_indices must have shape [batch]")
        if bool(((memory_targets < 0) | (memory_targets >= output.memory_attention.shape[1])).any()):
            raise ValueError("memory_target_indices contain an unknown memory slot")
        memory_mask = batch.get("memory_mask")
        if memory_mask is not None:
            valid_targets = memory_mask.to(device=memory_targets.device, dtype=torch.bool).gather(
                1, memory_targets.unsqueeze(1),
            ).squeeze(1)
            if not bool(valid_targets.all()):
                raise ValueError("memory targets must point to valid, unmasked slots")
        memory_retrieval_loss = F.nll_loss(
            output.memory_attention.clamp_min(1e-8).log(), memory_targets,
        )
    elif memory_retrieval_weight > 0 and output.memory_attention is not None:
        # Retrieval is exposed to the model but is not assigned fabricated labels.
        memory_retrieval_loss = language_loss.new_zeros(())
    semantic_relation_loss = language_loss.new_zeros(())
    semantic_edges = batch.get("semantic_edge_index")
    semantic_relations = batch.get("semantic_relation_ids")
    if semantic_edges is not None or semantic_relations is not None:
        if semantic_edges is None or semantic_relations is None or output.semantic_node_embeddings is None:
            raise ValueError("semantic relation loss requires complete graph inputs and encoded nodes")
        semantic_relation_loss = semantic_relation_prediction_loss(
            model.semantic_graph_encoder, output.semantic_node_embeddings,
            semantic_edges, semantic_relations, batch.get("semantic_edge_mask"),
        )
    elif semantic_relation_weight > 0 and batch.get("semantic_node_features") is not None:
        # Message passing without edge labels is valid inference, not supervised relation learning.
        semantic_relation_loss = language_loss.new_zeros(())
    semantic_memory_retrieval_loss = language_loss.new_zeros(())
    semantic_memory_targets = batch.get("semantic_memory_target_indices")
    if semantic_memory_targets is not None:
        attention = output.semantic_memory_attention
        if attention is None:
            raise ValueError("semantic_memory_target_indices require semantic graph inputs and retrieved memory")
        semantic_memory_targets = semantic_memory_targets.to(device=attention.device, dtype=torch.long)
        expected = attention.shape[:2]
        if semantic_memory_targets.shape != expected:
            raise ValueError("semantic_memory_target_indices must have shape [batch, graph nodes]")
        supervised = semantic_memory_targets.ne(-100)
        node_mask = batch.get("semantic_node_mask")
        if node_mask is not None:
            if node_mask.shape != expected:
                raise ValueError("semantic_node_mask must match semantic graph nodes")
            supervised &= node_mask.to(device=attention.device, dtype=torch.bool)
        invalid = supervised & ((semantic_memory_targets < 0) | (semantic_memory_targets >= attention.shape[-1]))
        if bool(invalid.any()):
            raise ValueError("semantic memory targets contain an unknown memory slot")
        if bool(supervised.any()):
            safe_targets = semantic_memory_targets.masked_fill(~supervised, 0)
            memory_valid = batch.get("memory_mask")
            if memory_valid is not None:
                if memory_valid.shape != (attention.shape[0], attention.shape[-1]):
                    raise ValueError("memory_mask must match retrieved memory slots")
                target_valid = memory_valid.to(device=attention.device, dtype=torch.bool).gather(1, safe_targets)
                if not bool(target_valid[supervised].all()):
                    raise ValueError("semantic memory targets must point to valid, unmasked slots")
            semantic_memory_retrieval_loss = F.nll_loss(
                attention[supervised].clamp_min(1e-8).log(), safe_targets[supervised],
            )
    semantic_event_transition_loss_value = language_loss.new_zeros(())
    transition_mask = batch.get("semantic_transition_mask")
    if transition_mask is not None:
        if semantic_edges is None or semantic_relations is None or output.semantic_node_embeddings is None:
            raise ValueError("semantic transition learning requires encoded semantic graph inputs")
        semantic_event_transition_loss_value = semantic_event_transition_loss(
            model.semantic_graph_encoder, output.semantic_node_embeddings,
            semantic_edges, semantic_relations, transition_mask,
        )
    temporal_order_loss = language_loss.new_zeros(())
    next_state_loss = language_loss.new_zeros(())
    video_difficulty_weight_mean = language_loss.new_ones(())
    video_difficulty_weight_max = language_loss.new_ones(())
    if output.video_frame_embeddings is not None:
        frames = output.video_frame_embeddings
        if frames.shape[1] < 2:
            raise ValueError("video temporal learning requires at least two frame embeddings")
        left, right = frames[:, :-1], frames[:, 1:]
        forward_pairs = torch.cat((left, right), dim=-1)
        reverse_pairs = torch.cat((right, left), dim=-1)
        pair_features = torch.cat((forward_pairs, reverse_pairs), dim=0)
        pair_labels = torch.cat((
            torch.ones(forward_pairs.shape[:2], dtype=torch.long, device=frames.device),
            torch.zeros(reverse_pairs.shape[:2], dtype=torch.long, device=frames.device),
        ), dim=0)
        temporal_logits = model.video_encoder.temporal_order_head(pair_features)
        predicted_next = output.predicted_video_next_states
        if predicted_next is None:
            raise RuntimeError("video transition predictor is missing from cognitive output")
        next_state_loss, difficulty_weights, _ = adaptive_video_transition_loss(
            predicted_next, frames[:, 1:],
        )
        if "action_targets" in batch:
            action_targets = batch["action_targets"].to(device=frames.device, dtype=torch.long)
            if action_targets.shape != (frames.shape[0],):
                raise ValueError("action_targets must have shape [batch] for video transition learning")
            if bool(((action_targets < 0) | (action_targets >= model.action_embeddings.num_embeddings)).any()):
                raise ValueError("action_targets contain an unknown action index")
            action_context = model.action_embeddings(action_targets)[:, None, :].expand(
                -1, frames.shape[1] - 1, -1,
            )
            action_conditioned = model.video_action_transition_head(
                torch.cat((left, action_context), dim=-1),
            )
            video_action_transition_loss = F.smooth_l1_loss(action_conditioned, right.detach())
            # Bind the general action-outcome predictor to the observed visual
            # consequence for the action that was actually taken.
            predicted_action_outcomes = output.predicted_action_outcomes
            if predicted_action_outcomes is None:
                raise RuntimeError("native action outcome predictor is missing")
            selected_action_outcome = predicted_action_outcomes.gather(
                1, action_targets[:, None, None].expand(-1, 1, model.width),
            ).squeeze(1)
            observed_visual_consequence = right.detach().mean(dim=1)
            video_action_outcome_alignment_loss = F.smooth_l1_loss(
                selected_action_outcome, observed_visual_consequence,
            )
        video_difficulty_weight_mean = difficulty_weights.mean()
        video_difficulty_weight_max = difficulty_weights.max()
        temporal_order_loss = F.cross_entropy(
            temporal_logits.reshape(-1, 2), pair_labels.reshape(-1),
        )
    elif temporal_order_weight > 0 and batch.get("video_clip") is not None:
        raise RuntimeError("video clips were provided but the cognitive model returned no temporal features")
    total = (
        language_weight * language_loss + value_weight * value_loss
        + action_weight * action_loss + alignment_weight * alignment_loss
        + temporal_order_weight * temporal_order_loss
        + next_state_prediction_weight * next_state_loss
        + cross_modal_alignment_weight * cross_modal_alignment_loss
        + memory_retrieval_weight * memory_retrieval_loss
        + semantic_relation_weight * semantic_relation_loss
        + semantic_event_transition_weight * semantic_event_transition_loss_value
        + semantic_memory_retrieval_weight * semantic_memory_retrieval_loss
        + action_outcome_prediction_weight * action_outcome_loss
        + action_outcome_value_weight * action_outcome_value_loss
        + action_outcome_policy_weight * action_outcome_policy_loss
        + action_outcome_baseline_weight * action_outcome_baseline_loss
        + action_outcome_uncertainty_weight * action_outcome_uncertainty_loss
        + action_utility_alignment_weight * action_utility_alignment_loss
        + action_confidence_calibration_weight * action_confidence_calibration_loss
        + 0.2 * semantic_grounding_loss
        + 0.2 * video_action_transition_loss
        + 0.2 * video_action_outcome_alignment_loss
        + 0.15 * counterfactual_action_value_loss
    )
    return {
        "loss": total, "language_loss": language_loss, "value_loss": value_loss,
        "action_loss": action_loss, "alignment_loss": alignment_loss,
        "cross_modal_alignment_loss": cross_modal_alignment_loss,
        "memory_retrieval_loss": memory_retrieval_loss,
        "semantic_relation_loss": semantic_relation_loss,
        "semantic_event_transition_loss": semantic_event_transition_loss_value,
        "semantic_memory_retrieval_loss": semantic_memory_retrieval_loss,
        "semantic_grounding_loss": semantic_grounding_loss,
        "action_outcome_prediction_loss": action_outcome_loss,
        "action_outcome_value_loss": action_outcome_value_loss,
        "action_outcome_policy_loss": action_outcome_policy_loss,
        "action_outcome_baseline_loss": action_outcome_baseline_loss,
        "video_outcome_prediction_loss": video_outcome_prediction_loss,
        "video_action_transition_loss": video_action_transition_loss,
        "video_action_outcome_alignment_loss": video_action_outcome_alignment_loss,
        "counterfactual_action_value_loss": counterfactual_action_value_loss,
        "action_outcome_uncertainty_loss": action_outcome_uncertainty_loss,
        "action_utility_alignment_loss": action_utility_alignment_loss,
        "action_confidence_calibration_loss": action_confidence_calibration_loss,
        "action_outcome_advantage_mean": action_outcome_advantage_mean,
        "action_risk_aversion_mean": (
            output.action_risk_aversion.mean() if output.action_risk_aversion is not None
            else language_loss.new_zeros(())
        ),
        "action_outcome_risk_adjustment_mean": (
            (output.predicted_action_uncertainties * output.action_risk_aversion.unsqueeze(-1)).mean()
            if output.predicted_action_uncertainties is not None and output.action_risk_aversion is not None
            else language_loss.new_zeros(())
        ),
        "decision_confidence_mean": (
            output.decision_confidence.mean() if output.decision_confidence is not None
            else language_loss.new_zeros(())
        ),
        "decision_defer_rate": (
            output.decision_defer.float().mean() if output.decision_defer is not None
            else language_loss.new_zeros(())
        ),
        "temporal_order_loss": temporal_order_loss,
        "next_state_prediction_loss": next_state_loss,
        "video_difficulty_weight_mean": video_difficulty_weight_mean,
        "video_difficulty_weight_max": video_difficulty_weight_max,
    }


def train_cognitive_step(model: NativeCognitiveCore, batch: Mapping[str, Tensor], optimizer: Optimizer, *,
                         max_grad_norm: float = 1.0, language_weight: float = 1.0,
                         value_weight: float = 1.0,
                         action_weight: float = 1.0, alignment_weight: float = 0.0,
                         temporal_order_weight: float = 0.25,
                         next_state_prediction_weight: float = 0.25,
                         cross_modal_alignment_weight: float = 0.1,
                         memory_retrieval_weight: float = 0.1,
                         semantic_relation_weight: float = 0.2,
                         semantic_event_transition_weight: float = 0.2,
                         semantic_memory_retrieval_weight: float = 0.1,
                         action_outcome_prediction_weight: float = 0.1,
                         action_outcome_value_weight: float = 0.1,
                            action_outcome_policy_weight: float = 0.1,
                            action_outcome_baseline_weight: float = 0.1,
                            action_outcome_uncertainty_weight: float = 0.1,
                            action_utility_alignment_weight: float = 0.05,
                            action_confidence_calibration_weight: float = 0.1) -> dict[str, float]:
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")
    model.train()
    optimizer.zero_grad(set_to_none=True)
    metrics = cognitive_training_loss(
        model, batch, language_weight=language_weight,
        value_weight=value_weight, action_weight=action_weight,
        alignment_weight=alignment_weight,
        temporal_order_weight=temporal_order_weight,
        next_state_prediction_weight=next_state_prediction_weight,
        cross_modal_alignment_weight=cross_modal_alignment_weight,
        memory_retrieval_weight=memory_retrieval_weight,
        semantic_relation_weight=semantic_relation_weight,
        semantic_event_transition_weight=semantic_event_transition_weight,
        semantic_memory_retrieval_weight=semantic_memory_retrieval_weight,
        action_outcome_prediction_weight=action_outcome_prediction_weight,
        action_outcome_value_weight=action_outcome_value_weight,
        action_outcome_policy_weight=action_outcome_policy_weight,
        action_outcome_baseline_weight=action_outcome_baseline_weight,
        action_outcome_uncertainty_weight=action_outcome_uncertainty_weight,
        action_utility_alignment_weight=action_utility_alignment_weight,
        action_confidence_calibration_weight=action_confidence_calibration_weight,
    )
    metrics["loss"].backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return {name: float(value.detach()) for name, value in metrics.items()}
