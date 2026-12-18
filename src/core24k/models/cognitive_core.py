"""Native cognitive transformer with trainable text/visual/memory fusion."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from core24k.conditioning.tokenizers import VisualConditionTokenizer
from core24k.models.vision_encoder import NativeVisionEncoder
from core24k.models.video_encoder import NativeVideoPerception
from core24k.models.semantic_graph import NativeSemanticGraphEncoder


@dataclass(frozen=True)
class CognitiveOutput:
    token_logits: Tensor
    value: Tensor
    action_logits: Tensor
    alignment_logits: Tensor | None = None
    memory_attention: Tensor | None = None
    video_frame_embeddings: Tensor | None = None
    predicted_video_next_states: Tensor | None = None
    image_video_alignment_logits: Tensor | None = None
    semantic_node_embeddings: Tensor | None = None
    semantic_memory_attention: Tensor | None = None
    decision_context_attention: Tensor | None = None
    predicted_action_outcomes: Tensor | None = None
    predicted_action_values: Tensor | None = None
    predicted_action_uncertainties: Tensor | None = None
    action_risk_aversion: Tensor | None = None
    predicted_action_utilities: Tensor | None = None
    predicted_action_confidences: Tensor | None = None
    predicted_action_calibration: Tensor | None = None
    decision_confidence: Tensor | None = None
    decision_defer: Tensor | None = None
    text_video_alignment_logits: Tensor | None = None
    semantic_text_logits: Tensor | None = None
    semantic_image_logits: Tensor | None = None
    semantic_video_logits: Tensor | None = None
    predicted_video_outcomes: Tensor | None = None
    workspace_state: Tensor | None = None
    speech_ctc_logits: Tensor | None = None


class NeuralAssociativeReader(nn.Module):
    """Differentiable content-addressed read over externally supplied memory slots."""
    def __init__(self, width: int) -> None:
        super().__init__()
        self.experience_key = nn.Linear(width, width, bias=False)
        self.experience_value = nn.Linear(width, width, bias=False)
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width * 2, width)
        self.norm = nn.LayerNorm(width)

    def encode_experience(self, pooled_state: Tensor) -> tuple[Tensor, Tensor]:
        if pooled_state.ndim != 2 or pooled_state.shape[-1] != self.experience_key.in_features:
            raise ValueError("pooled experience state must have shape [batch, model_width]")
        if not bool(torch.isfinite(pooled_state).all()):
            raise ValueError("pooled experience state must be finite")
        return self.experience_key(pooled_state), self.experience_value(pooled_state)

    def forward(self, query_state: Tensor, keys: Tensor, values: Tensor,
                mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if keys.ndim != 3 or values.ndim != 3:
            raise ValueError("memory keys and values must have shape [batch, slots, width]")
        if keys.shape != values.shape or keys.shape[0] != query_state.shape[0]:
            raise ValueError("memory key/value shapes and query batch must match")
        if keys.shape[2] != query_state.shape[1]:
            raise ValueError("memory key/value width must match model width")
        if keys.shape[1] == 0:
            raise ValueError("memory bank must contain at least one slot")
        if not bool(torch.isfinite(keys).all()) or not bool(torch.isfinite(values).all()):
            raise ValueError("memory keys and values must be finite")
        valid = torch.ones(keys.shape[:2], dtype=torch.bool, device=keys.device)
        if mask is not None:
            if mask.shape != keys.shape[:2]:
                raise ValueError("memory_mask must match [batch, slots]")
            valid = mask.to(device=keys.device, dtype=torch.bool)
        if not bool(valid.any(dim=1).all()):
            raise ValueError("each batch item must have at least one valid memory slot")
        q = self.query(query_state).unsqueeze(1)
        k = self.key(keys)
        v = self.value(values)
        scores = torch.matmul(q, k.transpose(1, 2)).squeeze(1) / (keys.shape[-1] ** 0.5)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        read = torch.sum(weights.unsqueeze(-1) * v, dim=1)
        gate = torch.sigmoid(self.gate(torch.cat((query_state, read), dim=-1)))
        fused = self.norm(query_state + gate * read)
        return fused, weights


class NativeAudioPerception(nn.Module):
    """Learned mono-waveform encoder for joint text/audio reasoning.

    Inputs are finite float waveforms sampled at 16 kHz, shaped [batch, samples].
    This is an acoustic representation path, not a pretrained speech recognizer.
    """
    def __init__(self, width: int, *, sample_rate: int = 16000,
                 frame_length: int = 400, hop_length: int = 320,
                 max_audio_tokens: int = 2048, depth: int = 2,
                 heads: int = 4) -> None:
        super().__init__()
        if min(width, sample_rate, frame_length, hop_length, max_audio_tokens, depth, heads) <= 0:
            raise ValueError("audio encoder dimensions must be positive")
        if width % heads:
            raise ValueError("audio encoder width must be divisible by heads")
        self.sample_rate, self.frame_length, self.hop_length = sample_rate, frame_length, hop_length
        self.width, self.depth, self.heads = width, depth, heads
        self.max_audio_tokens = max_audio_tokens
        self.frontend = nn.Conv1d(1, width, kernel_size=frame_length, stride=hop_length)
        self.position = nn.Embedding(max_audio_tokens, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 4,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)

    def token_count(self, sample_count: int) -> int:
        if type(sample_count) is not int or sample_count < self.frame_length:
            raise ValueError("audio must contain at least one complete analysis frame")
        return 1 + (sample_count - self.frame_length) // self.hop_length

    def forward(self, waveform: Tensor) -> Tensor:
        if not isinstance(waveform, Tensor) or waveform.ndim != 2:
            raise ValueError("audio_waveforms must have shape [batch, samples]")
        if not waveform.is_floating_point():
            raise TypeError("audio_waveforms must use a floating-point dtype")
        if waveform.shape[0] < 1:
            raise ValueError("audio batch cannot be empty")
        count = self.token_count(int(waveform.shape[1]))
        if count > self.max_audio_tokens:
            raise ValueError("audio waveform exceeds configured token capacity")
        if not bool(torch.isfinite(waveform).all()):
            raise ValueError("audio_waveforms must be finite")
        tokens = self.frontend(waveform.unsqueeze(1)).transpose(1, 2)
        positions = torch.arange(count, device=waveform.device)
        return self.norm(self.temporal(tokens + self.position(positions).unsqueeze(0)))


class NativeCognitiveWorkspace(nn.Module):
    """Recurrent global workspace integrating all available modalities."""
    def __init__(self, width: int, heads: int, steps: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        if width <= 0 or heads <= 0 or width % heads or steps <= 0:
            raise ValueError("workspace dimensions and reasoning steps must be positive")
        self.steps = steps
        self.seed = nn.Parameter(torch.empty(1, 1, width))
        nn.init.normal_(self.seed, mean=0.0, std=0.02)
        self.read = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.reason = nn.GRUCell(width, width)
        self.norm = nn.LayerNorm(width)
        self.refine = nn.Sequential(
            nn.Linear(width, width * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )
        self.output_norm = nn.LayerNorm(width)

    def forward(self, sequence: Tensor, valid_mask: Tensor) -> Tensor:
        if sequence.ndim != 3 or valid_mask.shape != sequence.shape[:2]:
            raise ValueError("workspace expects sequence [batch, tokens, width] and matching mask")
        if not bool(valid_mask.any(dim=1).all()):
            raise ValueError("every workspace sequence must contain a valid token")
        batch_size, sequence_length, width = sequence.shape
        state = sequence + self.seed.expand(batch_size, sequence_length, width)
        # Each position gets its own recurrent thought state. The triangular
        # mask prevents later tokens from leaking into earlier predictions.
        causal_mask = torch.triu(
            torch.ones(sequence_length, sequence_length, device=sequence.device, dtype=torch.bool),
            diagonal=1,
        )
        for _ in range(self.steps):
            read, _ = self.read(
                self.norm(state), sequence, sequence,
                attn_mask=causal_mask, key_padding_mask=~valid_mask,
                need_weights=False,
            )
            state = self.reason(
                read.reshape(-1, width), state.reshape(-1, width),
            ).reshape(batch_size, sequence_length, width)
            state = state + self.refine(self.norm(state))
        return self.output_norm(state)


class NativeCognitiveCore(nn.Module):
    """Causal sequence model with language, value, action, visual and memory paths."""
    architecture_id = "24k-native-cognitive-transformer"
    architecture_revision = "16"

    def __init__(
        self, *, vocab_size: int, width: int = 256, depth: int = 6,
        heads: int = 8, max_sequence_length: int = 2048, num_actions: int = 16,
        pad_token_id: int = 0, dropout: float = 0.0,
        visual_input_dims: Mapping[str, int] | None = None,
        max_pose_keypoints: int = 256, spatial_patch_size: int = 8,
        image_patch_size: int = 16, max_image_patches: int = 1024,
        alignment_temperature: float = 0.07,
        semantic_relation_types: int = 64,
        audio_sample_rate: int = 16000,
        max_audio_tokens: int = 2048,
    ) -> None:
        super().__init__()
        if min(vocab_size, width, depth, heads, max_sequence_length, num_actions) <= 0:
            raise ValueError("model dimensions must be positive")
        if width % heads:
            raise ValueError("width must be divisible by heads")
        if not 0 <= pad_token_id < vocab_size:
            raise ValueError("pad_token_id must be inside the vocabulary")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not isinstance(alignment_temperature, (int, float)) or not 0 < alignment_temperature <= 1:
            raise ValueError("alignment_temperature must be in (0,1]")
        self.vocab_size, self.width = vocab_size, width
        self.max_sequence_length, self.num_actions = max_sequence_length, num_actions
        self.pad_token_id = pad_token_id
        self.visual_input_dims = dict(visual_input_dims or {})
        self.visual_config = {
            "max_pose_keypoints": max_pose_keypoints,
            "spatial_patch_size": spatial_patch_size,
            "image_patch_size": image_patch_size,
            "max_image_patches": max_image_patches,
            "alignment_temperature": float(alignment_temperature),
            "semantic_relation_types": semantic_relation_types,
        }
        self.alignment_temperature = float(alignment_temperature)
        self.vision_encoder = NativeVisionEncoder(
            width=width, depth=4, heads=heads, patch_size=16,
            max_patches=max_sequence_length, projection_dim=width,
        )
        self.video_encoder = NativeVideoPerception(
            width=width, depth=4, heads=heads, patch_size=16,
            temporal_patch_size=2, max_frames=max_sequence_length,
        )
        self.audio_encoder = NativeAudioPerception(
            width=width, sample_rate=audio_sample_rate,
            max_audio_tokens=max_audio_tokens, depth=2, heads=heads,
        )
        # CTC vocabulary uses native byte-BPE IDs plus one blank class.
        self.audio_ctc_head = nn.Linear(width, vocab_size + 1)
        # Set True only when loading a checkpoint with verified speech-CTC training metadata.
        self.speech_recognition_ready = False
        self.visual_tokenizer = (
            VisualConditionTokenizer(
                self.visual_input_dims, {name: width for name in self.visual_input_dims},
                spatial_patch_size=spatial_patch_size, max_pose_keypoints=max_pose_keypoints,
                image_patch_size=image_patch_size, max_image_patches=max_image_patches,
            ) if self.visual_input_dims else None
        )
        self.associative_memory = NeuralAssociativeReader(width)
        # Per-token cross-attention makes retrieved memories directly condition language.
        self.memory_context_attention = nn.MultiheadAttention(
            embed_dim=width, num_heads=heads, dropout=dropout, batch_first=True,
        )
        self.memory_context_norm = nn.LayerNorm(width)
        # Episodic recall also conditions graph events, not only language tokens.
        self.semantic_memory_attention = nn.MultiheadAttention(
            embed_dim=width, num_heads=heads, dropout=dropout, batch_first=True,
        )
        self.semantic_memory_norm = nn.LayerNorm(width)
        # Decision/value prediction explicitly attends to retrieved episodes and graph events.
        self.decision_context_attention = nn.MultiheadAttention(
            embed_dim=width, num_heads=heads, dropout=dropout, batch_first=True,
        )
        self.decision_context_norm = nn.LayerNorm(width)
        self.semantic_graph_encoder = NativeSemanticGraphEncoder(
            width=width, num_relations=semantic_relation_types, depth=2,
        )
        self.token_embedding = nn.Embedding(vocab_size, width, padding_idx=pad_token_id)
        self.position_embedding = nn.Embedding(max_sequence_length, width)
        self.input_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=width * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(width)
        self.token_head = nn.Linear(width, vocab_size, bias=False)
        self.token_head.weight = self.token_embedding.weight
        hidden_dim = width // 2 or 1
        self.value_head = nn.Sequential(nn.Linear(width, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.action_head = nn.Linear(width, num_actions)
        # Predict the verified outcome of an entire observed temporal episode.
        self.video_outcome_head = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width // 2 or 1), nn.GELU(),
            nn.Linear(width // 2 or 1, 1), nn.Tanh(),
        )
        # Predict a distinct next latent state for every candidate action.
        self.action_embeddings = nn.Embedding(num_actions, width)
        # Predict the next video latent conditioned on the action actually taken.
        self.video_action_transition_head = nn.Sequential(
            nn.Linear(width * 2, width * 2), nn.GELU(),
            nn.Linear(width * 2, width), nn.LayerNorm(width),
        )
        self.action_outcome_predictor = nn.Sequential(
            nn.Linear(width * 2, width * 2), nn.GELU(),
            nn.Linear(width * 2, width), nn.LayerNorm(width),
        )
        # Estimate the utility of each imagined next state and feed it back into policy logits.
        self.action_outcome_value_head = nn.Sequential(
            nn.Linear(width, width // 2 or 1), nn.GELU(), nn.Linear(width // 2 or 1, 1),
        )
        self.action_outcome_uncertainty_head = nn.Sequential(
            nn.Linear(width, width // 2 or 1), nn.GELU(), nn.Linear(width // 2 or 1, 1),
        )
        self.action_outcome_confidence_head = nn.Sequential(
            nn.Linear(width, width // 2 or 1), nn.GELU(),
            nn.Linear(width // 2 or 1, 1),
        )
        self.action_outcome_risk_aversion = nn.Parameter(torch.tensor(-2.2))
        self.action_outcome_context_risk = nn.Sequential(
            nn.Linear(width, width // 2 or 1), nn.GELU(), nn.Linear(width // 2 or 1, 1),
        )
        self.action_outcome_policy_gate = nn.Parameter(torch.tensor(-2.0))
        # Verified action history enters the neural policy as an explicit, auditable
        # per-action signal: empirical priority, observed risk, and evidence strength.
        self.strategy_policy_gate = nn.Parameter(torch.tensor(-1.5))
        # One learned projection defines a shared latent space for text, images and video.
        # All modalities use the same weights rather than separate, drifting spaces.
        self.shared_modal_projection = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, width, bias=False),
        )
        # Shared recurrent reasoning state for language, perception and memory.
        self.cognitive_workspace = NativeCognitiveWorkspace(
            width=width, heads=heads, steps=3, dropout=dropout,
        )
        self.workspace_token_gate = nn.Linear(width * 2, width)
        self.workspace_token_norm = nn.LayerNorm(width)


    @torch.no_grad()
    def encode_memory_experience(
        self, input_ids: Tensor, attention_mask: Tensor | None = None,
        visual_inputs: Mapping[str, Tensor] | None = None,
        images: Tensor | None = None,
        video_clips: Tensor | None = None,
        audio_waveforms: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Encode one or more accepted experiences into native memory key/value vectors.

        Uses this model's current token, visual and transformer weights. No external
        embedding service or pretrained encoder is called.
        """
        if not isinstance(input_ids, Tensor) or input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, non-empty sequence]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must use an integer token dtype")
        batch_size, text_length = input_ids.shape
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.to(
            device=input_ids.device, dtype=torch.bool
        )
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape")
        if not bool(valid.any(dim=1).all()):
            raise ValueError("each experience must contain at least one valid token")
        visual_tokens: list[Tensor] = []
        visual_masks: list[Tensor] = []
        semantic_visual_tokens: list[Tensor] = []
        video_frame_embeddings = None
        if images is not None:
            if images.shape[0] != batch_size:
                raise ValueError("image batch size must match input_ids")
            image_output = self.vision_encoder(images)
            image_tokens_for_alignment = image_output.tokens
            semantic_visual_tokens.append(image_output.tokens)
            visual_tokens.append(image_output.tokens)
            visual_masks.append(torch.ones(
                image_output.tokens.shape[:2], device=input_ids.device, dtype=torch.bool,
            ))
        if video_clips is not None:
            if video_clips.shape[0] != batch_size:
                raise ValueError("video clip batch size must match input_ids")
            video_output = self.video_encoder(video_clips)
            video_frame_embeddings = video_output.frame_embeddings
            visual_tokens.append(video_output.frame_embeddings)
            visual_masks.append(torch.ones(
                video_output.frame_embeddings.shape[:2], device=input_ids.device, dtype=torch.bool,
            ))
        if audio_waveforms is not None:
            if audio_waveforms.shape[0] != batch_size:
                raise ValueError("audio batch size must match input_ids")
            audio_tokens = self.audio_encoder(audio_waveforms)
            if include_speech_logits:
                speech_ctc_logits = self.audio_ctc_head(audio_tokens)
            visual_tokens.append(audio_tokens)
            visual_masks.append(torch.ones(
                audio_tokens.shape[:2], device=input_ids.device, dtype=torch.bool,
            ))
        if visual_inputs:
            if self.visual_tokenizer is None:
                raise ValueError("visual inputs supplied but no visual branches are configured")
            contexts, masks = self.visual_tokenizer(visual_inputs)
            for name, tokens in contexts.items():
                if tokens.shape[0] != batch_size:
                    raise ValueError(f"visual branch {name!r} batch size must match input_ids")
                semantic_visual_tokens.append(tokens)
                visual_tokens.append(tokens)
                mask = masks.get(name)
                visual_masks.append(mask.to(device=input_ids.device, dtype=torch.bool) if mask is not None
                                    else torch.ones(tokens.shape[:2], device=input_ids.device, dtype=torch.bool))
        elif visual_inputs is not None and len(visual_inputs) == 0:
            raise ValueError("visual_inputs cannot be an empty mapping")
        prefix_length = sum(tokens.shape[1] for tokens in visual_tokens)
        total_length = prefix_length + text_length
        if total_length > self.max_sequence_length:
            raise ValueError("combined visual and text sequence exceeds max_sequence_length")
        text = self.token_embedding(input_ids)
        if visual_tokens:
            hidden = torch.cat((torch.cat(visual_tokens, dim=1), text), dim=1)
            combined_valid = torch.cat((torch.cat(visual_masks, dim=1), valid), dim=1)
        else:
            hidden, combined_valid = text, valid
        positions = torch.arange(total_length, device=input_ids.device)
        hidden = self.input_dropout(hidden + self.position_embedding(positions)[None, :, :])
        causal_mask = torch.triu(torch.ones(total_length, total_length, device=input_ids.device,
                                            dtype=torch.bool), diagonal=1)
        hidden = self.final_norm(self.layers(hidden, mask=causal_mask,
                                             src_key_padding_mask=~combined_valid))
        workspace_sequence = self.cognitive_workspace(hidden, combined_valid)
        text_hidden = hidden[:, prefix_length:, :]
        positions = torch.arange(text_length, device=input_ids.device)[None, :]
        last_valid = positions.expand(batch_size, -1).masked_fill(~valid, -1).max(dim=1).values
        pooled = text_hidden[torch.arange(batch_size, device=input_ids.device), last_valid]
        workspace_state = workspace_sequence[
            torch.arange(batch_size, device=input_ids.device), prefix_length + last_valid,
        ]
        pooled = pooled + workspace_state
        return self.associative_memory.encode_experience(pooled)

    def forward(
        self, input_ids: Tensor, attention_mask: Tensor | None = None,
        visual_inputs: Mapping[str, Tensor] | None = None,
        images: Tensor | None = None,
        video_clips: Tensor | None = None,
        audio_waveforms: Tensor | None = None,
        include_speech_logits: bool = False,
        memory_keys: Tensor | None = None, memory_values: Tensor | None = None,
        memory_mask: Tensor | None = None,
        semantic_node_features: Tensor | None = None,
        semantic_edge_index: Tensor | None = None,
        semantic_relation_ids: Tensor | None = None,
        semantic_node_mask: Tensor | None = None,
        semantic_edge_mask: Tensor | None = None,
        strategy_features: Tensor | None = None,
    ) -> CognitiveOutput:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, non-empty sequence]")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must use an integer token dtype")
        batch_size, text_length = input_ids.shape
        if strategy_features is not None:
            if strategy_features.shape != (batch_size, self.num_actions, 3):
                raise ValueError("strategy_features must have shape [batch, num_actions, 3]")
            if strategy_features.device != input_ids.device:
                raise ValueError("strategy_features must be on the same device as input_ids")
            if not bool(torch.isfinite(strategy_features).all()):
                raise ValueError("strategy_features must be finite")
            if bool(((strategy_features < 0.0) | (strategy_features > 1.0)).any()):
                raise ValueError("strategy_features values must be in [0, 1]")
        valid = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.to(
            device=input_ids.device, dtype=torch.bool
        )
        if attention_mask is not None and attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must match input_ids shape")
        if not bool(valid.any(dim=1).all()):
            raise ValueError("each sequence must contain at least one valid token")
        visual_tokens: list[Tensor] = []
        visual_masks: list[Tensor] = []
        semantic_visual_tokens: list[Tensor] = []
        video_frame_embeddings = None
        speech_ctc_logits = None
        predicted_video_next_states = None
        predicted_video_outcomes = None
        image_tokens_for_alignment = None
        if images is not None:
            if images.shape[0] != batch_size:
                raise ValueError("image batch size must match input_ids")
            image_output = self.vision_encoder(images)
            image_tokens_for_alignment = image_output.tokens
            semantic_visual_tokens.append(image_output.tokens)
            visual_tokens.append(image_output.tokens)
            visual_masks.append(torch.ones(
                image_output.tokens.shape[:2], device=input_ids.device, dtype=torch.bool,
            ))
        if video_clips is not None:
            if video_clips.shape[0] != batch_size:
                raise ValueError("video clip batch size must match input_ids")
            video_output = self.video_encoder(video_clips)
            video_frame_embeddings = video_output.frame_embeddings
            predicted_video_next_states = self.video_encoder.next_state_head(video_frame_embeddings[:, :-1])
            predicted_video_outcomes = self.video_outcome_head(video_frame_embeddings.mean(dim=1)).squeeze(-1)
            visual_tokens.append(video_output.frame_embeddings)
            visual_masks.append(torch.ones(
                video_output.frame_embeddings.shape[:2], device=input_ids.device, dtype=torch.bool,
            ))
        if audio_waveforms is not None:
            if audio_waveforms.shape[0] != batch_size:
                raise ValueError("audio batch size must match input_ids")
            audio_tokens = self.audio_encoder(audio_waveforms)
            visual_tokens.append(audio_tokens)
            visual_masks.append(torch.ones(
                audio_tokens.shape[:2], device=input_ids.device, dtype=torch.bool,
            ))
        if visual_inputs:
            if self.visual_tokenizer is None:
                raise ValueError("visual inputs supplied but no visual branches are configured")
            contexts, masks = self.visual_tokenizer(visual_inputs)
            for name, tokens in contexts.items():
                if tokens.shape[0] != batch_size:
                    raise ValueError(f"visual branch {name!r} batch size must match input_ids")
                semantic_visual_tokens.append(tokens)
                visual_tokens.append(tokens)
                mask = masks.get(name)
                visual_masks.append(
                    mask.to(device=input_ids.device, dtype=torch.bool) if mask is not None
                    else torch.ones(tokens.shape[:2], device=input_ids.device, dtype=torch.bool)
                )
        elif visual_inputs is not None and len(visual_inputs) == 0:
            raise ValueError("visual_inputs cannot be an empty mapping")
        # Keep perception tokens separate from graph and memory context for alignment.
        alignment_prefix_length = sum(tokens.shape[1] for tokens in visual_tokens)
        graph_output = None
        graph_visual_index = None
        semantic_memory_attention = None
        graph_inputs = (
            semantic_node_features, semantic_edge_index, semantic_relation_ids,
        )
        if any(item is not None for item in graph_inputs):
            if any(item is None for item in graph_inputs):
                raise ValueError(
                    "semantic_node_features, semantic_edge_index and semantic_relation_ids "
                    "must be supplied together"
                )
            graph_output = self.semantic_graph_encoder(
                semantic_node_features, semantic_edge_index, semantic_relation_ids,
                node_mask=semantic_node_mask, edge_mask=semantic_edge_mask,
            )
            graph_visual_index = len(visual_tokens)
            visual_tokens.append(graph_output.node_embeddings)
            visual_masks.append(graph_output.node_mask)
        elif semantic_node_mask is not None or semantic_edge_mask is not None:
            raise ValueError("semantic masks cannot be supplied without semantic graph inputs")
        # Retrieved durable memories become prefix tokens available to all text positions.
        if (memory_keys is None) != (memory_values is None):
            raise ValueError("memory_keys and memory_values must be supplied together")
        if memory_values is not None:
            if memory_values.ndim != 3 or memory_values.shape[0] != batch_size or memory_values.shape[2] != self.width:
                raise ValueError("memory_values must have shape [batch, slots, model_width]")
            if memory_values.shape[1] == 0:
                raise ValueError("memory bank must contain at least one slot")
            if memory_values.device != input_ids.device or memory_keys.device != input_ids.device:
                raise ValueError("memory tensors must be on the same device as input_ids")
            if not bool(torch.isfinite(memory_values).all()) or not bool(torch.isfinite(memory_keys).all()):
                raise ValueError("memory tensors must be finite")
            if memory_mask is None:
                memory_valid = torch.ones(
                    memory_values.shape[:2], device=input_ids.device, dtype=torch.bool,
                )
            else:
                if memory_mask.shape != memory_values.shape[:2]:
                    raise ValueError("memory_mask must match [batch, memory slots]")
                memory_valid = memory_mask.to(device=input_ids.device, dtype=torch.bool)
                if not bool(memory_valid.any(dim=1).all()):
                    raise ValueError("each batch item must have at least one valid memory slot")
            if graph_output is not None:
                # Retrieve relevant episodes into each graph event before joint reasoning.
                graph_context, semantic_memory_attention = self.semantic_memory_attention(
                    graph_output.node_embeddings, memory_values, memory_values,
                    key_padding_mask=~memory_valid, need_weights=True,
                    average_attn_weights=True,
                )
                conditioned_nodes = self.semantic_memory_norm(
                    graph_output.node_embeddings + graph_context
                )
                conditioned_nodes = conditioned_nodes * graph_output.node_mask.unsqueeze(-1).to(
                    conditioned_nodes.dtype
                )
                graph_output = type(graph_output)(conditioned_nodes, graph_output.node_mask)
                visual_tokens[graph_visual_index] = conditioned_nodes
            visual_tokens.append(memory_values)
            visual_masks.append(memory_valid)
        elif memory_mask is not None:
            raise ValueError("memory_mask cannot be supplied without memory keys and values")
        prefix_length = sum(tokens.shape[1] for tokens in visual_tokens)
        total_length = prefix_length + text_length
        if total_length > self.max_sequence_length:
            raise ValueError("combined visual and text sequence exceeds max_sequence_length")
        text = self.token_embedding(input_ids)
        if visual_tokens:
            hidden = torch.cat((torch.cat(visual_tokens, dim=1), text), dim=1)
            visual_valid = torch.cat(visual_masks, dim=1)
            combined_valid = torch.cat((visual_valid, valid), dim=1)
        else:
            hidden, combined_valid = text, valid
            visual_valid = None
        positions = torch.arange(total_length, device=input_ids.device)
        hidden = self.input_dropout(hidden + self.position_embedding(positions)[None, :, :])
        causal_mask = torch.triu(
            torch.ones(total_length, total_length, device=input_ids.device, dtype=torch.bool),
            diagonal=1,
        )
        hidden = self.final_norm(self.layers(
            hidden, mask=causal_mask, src_key_padding_mask=~combined_valid,
        ))
        # Recurrent workspace integrates each causal multimodal prefix and
        # feeds its position-specific state back into language representations.
        workspace_sequence = self.cognitive_workspace(hidden, combined_valid)
        text_hidden = hidden[:, prefix_length:, :]
        workspace_tokens = workspace_sequence[:, prefix_length:, :]
        workspace_gate = torch.sigmoid(self.workspace_token_gate(
            torch.cat((text_hidden, workspace_tokens), dim=-1),
        ))
        text_hidden = self.workspace_token_norm(
            text_hidden + workspace_gate * workspace_tokens
        )
        if memory_values is not None:
            memory_context, _ = self.memory_context_attention(
                text_hidden, memory_values, memory_values,
                key_padding_mask=~memory_valid, need_weights=False,
            )
            text_hidden = self.memory_context_norm(text_hidden + memory_context)
        token_logits = self.token_head(text_hidden)
        positions = torch.arange(text_length, device=input_ids.device)[None, :]
        last_valid = positions.expand(batch_size, -1).masked_fill(~valid, -1).max(dim=1).values
        pooled = text_hidden[torch.arange(batch_size, device=input_ids.device), last_valid]
        workspace_state = workspace_tokens[
            torch.arange(batch_size, device=input_ids.device), last_valid,
        ]
        pooled = pooled + workspace_state
        text_shared_embedding = F.normalize(
            self.shared_modal_projection(pooled), dim=-1,
        )
        semantic_text_logits = semantic_image_logits = semantic_video_logits = None
        if graph_output is not None:
            semantic_nodes = F.normalize(
                self.shared_modal_projection(graph_output.node_embeddings), dim=-1,
            )
            semantic_text_logits = torch.einsum(
                "bd,bnd->bn", text_shared_embedding, semantic_nodes,
            ) / self.alignment_temperature
            if semantic_visual_tokens:
                visual_for_semantics = torch.cat(semantic_visual_tokens, dim=1)
                visual_shared = F.normalize(
                    self.shared_modal_projection(visual_for_semantics.mean(dim=1)), dim=-1,
                )
                semantic_image_logits = torch.einsum(
                    "bd,bnd->bn", visual_shared, semantic_nodes,
                ) / self.alignment_temperature
            if video_frame_embeddings is not None:
                video_shared = F.normalize(
                    self.shared_modal_projection(video_frame_embeddings.mean(dim=1)), dim=-1,
                )
                semantic_video_logits = torch.einsum(
                    "bd,bnd->bn", video_shared, semantic_nodes,
                ) / self.alignment_temperature
        alignment_logits = None
        if alignment_prefix_length and visual_valid is not None:
            visual_hidden = hidden[:, :alignment_prefix_length, :]
            weights = visual_valid[:, :alignment_prefix_length].to(dtype=visual_hidden.dtype).unsqueeze(-1)
            visual_pooled = (visual_hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
            visual_embedding = F.normalize(
                self.shared_modal_projection(visual_pooled), dim=-1,
            )
            alignment_logits = (
                visual_embedding @ text_shared_embedding.transpose(0, 1)
            ) / self.alignment_temperature

        image_video_alignment_logits = None
        text_video_alignment_logits = None
        if video_frame_embeddings is not None:
            video_pooled = video_frame_embeddings.mean(dim=1)
            video_embedding = F.normalize(
                self.shared_modal_projection(video_pooled), dim=-1,
            )
            text_video_alignment_logits = (
                text_shared_embedding @ video_embedding.transpose(0, 1)
            ) / self.alignment_temperature
            if image_tokens_for_alignment is not None:
                image_pooled = image_tokens_for_alignment.mean(dim=1)
                image_embedding = F.normalize(
                    self.shared_modal_projection(image_pooled), dim=-1,
                )
                image_video_alignment_logits = (
                    image_embedding @ video_embedding.transpose(0, 1)
                ) / self.alignment_temperature

        memory_attention = None
        if (memory_keys is None) != (memory_values is None):
            raise ValueError("memory_keys and memory_values must be supplied together")
        if memory_keys is not None:
            if memory_keys.device != input_ids.device or memory_values.device != input_ids.device:
                raise ValueError("memory tensors must be on the same device as input_ids")
            pooled, memory_attention = self.associative_memory(
                pooled, memory_keys, memory_values, memory_mask,
            )
        elif memory_mask is not None:
            raise ValueError("memory_mask cannot be supplied without memory keys and values")
        # A separate decision read prevents episodic context from influencing only
        # token generation: action selection and value estimation consume it directly.
        decision_context_parts = []
        decision_context_masks = []
        if memory_values is not None:
            decision_context_parts.append(memory_values)
            decision_context_masks.append(memory_valid)
        if graph_output is not None:
            decision_context_parts.append(graph_output.node_embeddings)
            decision_context_masks.append(graph_output.node_mask)
        decision_context_attention = None
        if decision_context_parts:
            decision_tokens = torch.cat(decision_context_parts, dim=1)
            decision_valid = torch.cat(decision_context_masks, dim=1)
            decision_context, decision_context_attention = self.decision_context_attention(
                pooled.unsqueeze(1), decision_tokens, decision_tokens,
                key_padding_mask=~decision_valid, need_weights=True,
                average_attn_weights=True,
            )
            pooled = self.decision_context_norm(pooled + decision_context.squeeze(1))
        action_ids = torch.arange(self.num_actions, device=pooled.device)
        action_tokens = self.action_embeddings(action_ids).unsqueeze(0).expand(batch_size, -1, -1)
        repeated_state = pooled.unsqueeze(1).expand(-1, self.num_actions, -1)
        predicted_action_outcomes = self.action_outcome_predictor(
            torch.cat((repeated_state, action_tokens), dim=-1)
        )
        predicted_action_values = self.action_outcome_value_head(predicted_action_outcomes).squeeze(-1)
        predicted_action_uncertainties = F.softplus(
            self.action_outcome_uncertainty_head(predicted_action_outcomes).squeeze(-1)
        ).clamp(min=1e-3, max=2.0)
        # Risk tolerance is state-dependent: the same uncertainty can be treated
        # differently when the current context and recalled experience differ.
        risk_aversion = 0.5 * torch.sigmoid(
            self.action_outcome_risk_aversion
            + self.action_outcome_context_risk(pooled).squeeze(-1)
        )
        conservative_action_values = predicted_action_values - risk_aversion.unsqueeze(-1) * predicted_action_uncertainties
        predicted_action_calibration = torch.sigmoid(
            self.action_outcome_confidence_head(predicted_action_outcomes).squeeze(-1)
        )
        predicted_action_confidences = (
            predicted_action_calibration * torch.exp(-predicted_action_uncertainties)
        ).clamp(0.0, 1.0)
        # A decision is trusted only when its leading forecast is separated
        # from alternatives and the forecast itself carries adequate confidence.
        top_utilities, top_indices = conservative_action_values.topk(
            k=min(2, conservative_action_values.shape[-1]), dim=-1,
        )
        if top_utilities.shape[-1] > 1:
            selected_uncertainty = predicted_action_uncertainties.gather(
                1, top_indices,
            ).sum(dim=-1).clamp_min(1e-3)
            separation = torch.sigmoid(
                (top_utilities[:, 0] - top_utilities[:, 1]) / selected_uncertainty
            )
        else:
            separation = torch.ones_like(top_utilities[:, 0])
        leading_confidence = predicted_action_confidences.gather(
            1, top_indices[:, :1],
        ).squeeze(1)
        decision_confidence = (separation * leading_confidence).clamp(0.0, 1.0)
        decision_defer = decision_confidence < 0.2
        action_logits = self.action_head(pooled) + torch.sigmoid(self.action_outcome_policy_gate) * conservative_action_values
        if strategy_features is not None:
            strategy_priority = (strategy_features[..., 0] - 0.5) * 2.0
            strategy_risk = strategy_features[..., 1]
            strategy_strength = strategy_features[..., 2]
            strategy_residual = (strategy_priority - strategy_risk) * strategy_strength
            action_logits = action_logits + torch.sigmoid(self.strategy_policy_gate) * strategy_residual
        return CognitiveOutput(
            token_logits, self.value_head(pooled).squeeze(-1),
            action_logits, alignment_logits, memory_attention,
            video_frame_embeddings, predicted_video_next_states,
            image_video_alignment_logits, graph_output.node_embeddings if graph_output is not None else None,
            semantic_memory_attention, decision_context_attention,
            predicted_action_outcomes, predicted_action_values, predicted_action_uncertainties,
            risk_aversion, conservative_action_values, predicted_action_confidences,
            predicted_action_calibration, decision_confidence, decision_defer,
            text_video_alignment_logits,
            semantic_text_logits, semantic_image_logits, semantic_video_logits,
            predicted_video_outcomes, workspace_state, speech_ctc_logits,
        )


    def speech_training_loss(
        self,
        audio_waveforms: Tensor,
        targets: Tensor,
        input_lengths: Tensor,
        target_lengths: Tensor,
    ) -> Tensor:
        """Train the native audio encoder and CTC head on aligned transcript pairs."""
        from core24k.models.speech_recognition import ctc_speech_loss
        audio_tokens = self.audio_encoder(audio_waveforms)
        logits = self.audio_ctc_head(audio_tokens)
        return ctc_speech_loss(
            logits, targets, input_lengths, target_lengths,
            blank_id=self.vocab_size,
        )

    def speech_logits(self, audio_waveforms: Tensor) -> Tensor:
        """Return framewise CTC logits only for a checkpoint marked speech-trained."""
        if not self.speech_recognition_ready:
            raise RuntimeError("speech recognition checkpoint is not trained or verified")
        if not isinstance(audio_waveforms, Tensor) or audio_waveforms.ndim != 2:
            raise ValueError("audio_waveforms must have shape [batch, samples]")
        tokens = self.audio_encoder(audio_waveforms)
        return self.audio_ctc_head(tokens)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: Tensor,
        *,
        max_new_tokens: int = 128,
        attention_mask: Tensor | None = None,
        visual_inputs: Mapping[str, Tensor] | None = None,
        images: Tensor | None = None,
        video_clips: Tensor | None = None,
        audio_waveforms: Tensor | None = None,
        semantic_node_features: Tensor | None = None,
        semantic_edge_index: Tensor | None = None,
        semantic_relation_ids: Tensor | None = None,
        semantic_node_mask: Tensor | None = None,
        semantic_edge_mask: Tensor | None = None,
        memory_keys: Tensor | None = None,
        memory_values: Tensor | None = None,
        memory_mask: Tensor | None = None,
        temperature: float = 1.0,
        top_k: int = 0,
        do_sample: bool = False,
        eos_token_id: int | None = 258,
    ) -> Tensor:
        """Autoregressively decode with the native causal transformer.

        This is an inference primitive, not a claim of language competence:
        useful output quality depends on the model having been trained.
        """
        if input_ids.ndim != 2 or input_ids.shape[1] < 1:
            raise ValueError("input_ids must have shape [batch, non-empty sequence]")
        if type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if input_ids.shape[1] + max_new_tokens > self.max_sequence_length:
            raise ValueError("prompt plus generated tokens exceeds model maximum sequence length")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not math.isfinite(float(temperature)) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        if type(top_k) is not int or top_k < 0 or top_k > self.vocab_size:
            raise ValueError("top_k must be an integer in [0, vocab_size]")
        if type(do_sample) is not bool:
            raise TypeError("do_sample must be boolean")
        if eos_token_id is not None and (
            type(eos_token_id) is not int or not 0 <= eos_token_id < self.vocab_size
        ):
            raise ValueError("eos_token_id must be None or a valid vocabulary ID")
        if input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must use an integer token dtype")
        if input_ids.device != next(self.parameters()).device:
            raise ValueError("input_ids must be on the model device")
        valid = (
            torch.ones_like(input_ids, dtype=torch.bool)
            if attention_mask is None else attention_mask.to(
                device=input_ids.device, dtype=torch.bool,
            )
        )
        if valid.shape != input_ids.shape or not bool(valid.any(dim=1).all()):
            raise ValueError("attention_mask must match input_ids and contain a valid token per row")
        was_training = self.training
        self.eval()
        generated = input_ids
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        try:
            for _ in range(max_new_tokens):
                output = self(
                    generated,
                    attention_mask=valid,
                    visual_inputs=visual_inputs,
                    images=images,
                    video_clips=video_clips,
                    audio_waveforms=audio_waveforms,
                    semantic_node_features=semantic_node_features,
                    semantic_edge_index=semantic_edge_index,
                    semantic_relation_ids=semantic_relation_ids,
                    semantic_node_mask=semantic_node_mask,
                    semantic_edge_mask=semantic_edge_mask,
                    memory_keys=memory_keys,
                    memory_values=memory_values,
                    memory_mask=memory_mask,
                )
                logits = output.token_logits[:, -1, :].float() / float(temperature)
                logits[:, self.pad_token_id] = torch.finfo(logits.dtype).min
                if 257 < self.vocab_size:
                    logits[:, 257] = torch.finfo(logits.dtype).min
                if top_k:
                    threshold = torch.topk(logits, min(top_k, self.vocab_size), dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < threshold, torch.finfo(logits.dtype).min)
                if do_sample:
                    probabilities = torch.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probabilities, num_samples=1).squeeze(1)
                else:
                    next_token = logits.argmax(dim=-1)
                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, self.pad_token_id),
                    next_token,
                )
                generated = torch.cat((generated, next_token[:, None]), dim=1)
                valid = torch.cat((valid, (~finished)[:, None]), dim=1)
                if eos_token_id is not None:
                    finished = finished | (next_token == eos_token_id)
                    if bool(finished.all()):
                        break
            return generated
        finally:
            self.train(was_training)
