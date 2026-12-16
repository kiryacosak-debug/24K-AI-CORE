"""Minimal full-parameter Flow-DiT training loop; no adapter/LoRA path."""
from __future__ import annotations
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Mapping, Any
import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from ..models.flow_dit import FlowDiT, flow_matching_loss

@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 500
    total_steps: int = 100_000
    gradient_accumulation: int = 1
    max_grad_norm: float = 1.0
    ema_decay: float = 0.9999
    precision: str = "bf16"

    def validate(self) -> None:
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("invalid optimizer parameters")
        if self.warmup_steps < 0 or self.total_steps <= 0:
            raise ValueError("invalid schedule length")
        if self.gradient_accumulation < 1 or self.max_grad_norm <= 0:
            raise ValueError("invalid gradient settings")
        if not 0 < self.ema_decay < 1:
            raise ValueError("ema_decay must be in (0, 1)")
        if self.precision not in {"fp32", "bf16", "fp16"}:
            raise ValueError("precision must be fp32, bf16, or fp16")

class ExponentialMovingAverage:
    """EMA of all trainable parameters; updated only after optimizer steps."""
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for name, value in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].lerp_(value.detach(), 1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for name, value in model.named_parameters():
            if name in self.shadow:
                value.copy_(self.shadow[name])

    def state_dict(self) -> dict[str, Tensor]:
        return {key: value.detach().clone() for key, value in self.shadow.items()}

def build_optimizer(model: FlowDiT, config: TrainingConfig) -> Optimizer:
    config.validate()
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim < 2 or name.endswith("bias") or "norm" in name.lower():
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": config.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=config.learning_rate, betas=(0.9, 0.999), eps=1e-8)

def build_scheduler(optimizer: Optimizer, config: TrainingConfig) -> LambdaLR:
    def scale(step: int) -> float:
        if config.warmup_steps and step < config.warmup_steps:
            return max(1e-8, (step + 1) / config.warmup_steps)
        span = max(1, config.total_steps - config.warmup_steps)
        progress = min(1.0, max(0.0, (step - config.warmup_steps) / span))
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, scale)

def train_epoch(model: FlowDiT, batches: Iterable[Mapping[str, Tensor]],
                optimizer: Optimizer, scheduler: LambdaLR,
                ema: ExponentialMovingAverage, config: TrainingConfig,
                *, device: torch.device) -> dict[str, float]:
    """Train one sized dataloader pass; batches contain latents and optional context."""
    config.validate()
    if not hasattr(batches, "__len__"):
        raise ValueError("batches must be a sized iterable so final accumulation is flushed")
    total_batches = len(batches)  # type: ignore[arg-type]
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss, count = 0.0, 0
    for index, batch in enumerate(batches):
        latents = batch["latents"].to(device)
        context = batch.get("context")
        if context is not None:
            context = context.to(device)
        context_mask = batch.get("attention_mask")
        if context_mask is None:
            context_mask = batch.get("context_mask")
        if context_mask is not None:
            context_mask = context_mask.to(device)
        raw_visuals = batch.get("visual_contexts")
        visual_contexts = None
        if raw_visuals is not None:
            if not isinstance(raw_visuals, Mapping):
                raise ValueError("visual_contexts batch field must be a mapping")
            visual_contexts = {name: values.to(device) for name, values in raw_visuals.items()}
        raw_visual_inputs = batch.get("visual_inputs")
        visual_inputs = None
        if raw_visual_inputs is not None:
            if not isinstance(raw_visual_inputs, Mapping):
                raise ValueError("visual_inputs batch field must be a mapping")
            visual_inputs = {name: values.to(device) for name, values in raw_visual_inputs.items()}
        raw_visual_masks = batch.get("visual_masks")
        visual_masks = None
        if raw_visual_masks is not None:
            if not isinstance(raw_visual_masks, Mapping):
                raise ValueError("visual_masks batch field must be a mapping")
            visual_masks = {name: values.to(device=device, dtype=torch.bool)
                            for name, values in raw_visual_masks.items()}
        use_amp = device.type == "cuda" and config.precision in {"bf16", "fp16"}
        amp_dtype = torch.bfloat16 if config.precision == "bf16" else torch.float16
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            loss = flow_matching_loss(
                model, latents, context, context_mask=context_mask,
                visual_contexts=visual_contexts, visual_masks=visual_masks,
                visual_inputs=visual_inputs,
            ) / config.gradient_accumulation
        loss.backward()
        total_loss += float(loss.detach()) * config.gradient_accumulation
        count += 1
        final_batch = index + 1 == total_batches
        if (index + 1) % config.gradient_accumulation == 0 or final_batch:
            nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            optimizer.zero_grad(set_to_none=True)
    return {"loss": total_loss / max(1, count), "batches": float(count),
            "learning_rate": float(optimizer.param_groups[0]["lr"])}

def save_checkpoint(path: str | Path, *, model: FlowDiT, optimizer: Optimizer,
                    scheduler: LambdaLR, ema: ExponentialMovingAverage,
                    step: int, config: TrainingConfig) -> None:
    """Write resumable training state atomically; keep checkpoints user-controlled."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload: dict[str, Any] = {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "ema": ema.state_dict(),
        "step": int(step), "config": asdict(config)}
    torch.save(payload, temporary)
    os.replace(temporary, destination)

def load_checkpoint(path: str | Path, *, model: FlowDiT, optimizer: Optimizer,
                    scheduler: LambdaLR, ema: ExponentialMovingAverage) -> int:
    """Restore a checkpoint produced by save_checkpoint using safe loading."""
    payload = torch.load(Path(path), map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    parameters = dict(model.named_parameters())
    ema.shadow = {
        key: value.to(device=parameters[key].device, dtype=parameters[key].dtype)
        for key, value in payload["ema"].items()
        if key in parameters
    }
    if set(ema.shadow) != {key for key, value in parameters.items() if value.requires_grad}:
        raise ValueError("checkpoint EMA parameter set does not match the model")
    return int(payload["step"])


def export_verified_checkpoint(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    *,
    model: nn.Module,
    ema: ExponentialMovingAverage,
    training_steps: int,
    config: Mapping[str, Any],
) -> dict[str, Any]:
    """Export EMA weights in the exact tensor-only format accepted by CORE serving.

    This is deliberately separate from save_checkpoint(): resumable optimizer
    state is not a serving artifact. The manifest binds architecture, config,
    completed steps and the SHA-256 digest of the exported tensor file.
    """
    import hashlib
    import json

    if type(training_steps) is not int or training_steps < 1:
        raise ValueError("training_steps must be a positive integer")
    architecture_id = getattr(model, "architecture_id", None)
    architecture_revision = getattr(model, "architecture_revision", None)
    if not isinstance(architecture_id, str) or not architecture_id:
        raise ValueError("model must expose architecture_id")
    if not isinstance(architecture_revision, str) or not architecture_revision:
        raise ValueError("model must expose architecture_revision")
    try:
        normalized_config = json.loads(json.dumps(dict(config), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError("config must be JSON-serializable finite data") from exc
    parameters = {name for name, value in model.named_parameters() if value.requires_grad}
    if set(ema.shadow) != parameters:
        raise ValueError("EMA parameter set does not match the trainable model")
    state = {
        name: tensor.detach().to(device="cpu").contiguous().clone()
        for name, tensor in ema.shadow.items()
    }
    destination = Path(checkpoint_path)
    manifest_destination = Path(manifest_path)
    if destination.resolve() == manifest_destination.resolve():
        raise ValueError("checkpoint and manifest paths must be different")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest_destination.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_tmp = destination.with_suffix(destination.suffix + ".tmp")
    manifest_tmp = manifest_destination.with_suffix(manifest_destination.suffix + ".tmp")
    try:
        torch.save(state, checkpoint_tmp)
        digest = hashlib.sha256(checkpoint_tmp.read_bytes()).hexdigest()
        manifest = {
            "architecture_id": architecture_id,
            "architecture_revision": architecture_revision,
            "training_steps": training_steps,
            "sha256": digest,
            "config": normalized_config,
        }
        manifest_tmp.write_text(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(checkpoint_tmp, destination)
        os.replace(manifest_tmp, manifest_destination)
    finally:
        checkpoint_tmp.unlink(missing_ok=True)
        manifest_tmp.unlink(missing_ok=True)
    return manifest
