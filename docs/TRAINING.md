# Native 24K training path

The first training implementation updates **all Flow-DiT parameters**. There is no LoRA or adapter-training mode.

## Input data contract

The dataloader must yield mappings with:
- latents: float tensor [B, latent_channels, H, W] produced by a compatible, licensed VAE.
- context (optional): text-encoder tensor [B, sequence_length, context_dim].

The repository does not yet include a VAE, tokenizer, text encoder, or a cleared training corpus. Do not feed raw RGB images directly to Flow-DiT.

## Training mechanics

- Rectified-flow velocity MSE objective.
- AdamW with separate decay/no-decay parameter groups.
- Linear warmup followed by cosine decay.
- Gradient accumulation and global gradient clipping.
- Optional CUDA BF16/FP16 autocast; FP32 remains the safe default.
- EMA updated only after optimizer steps.
- Atomic resumable checkpoints containing model, optimizer, scheduler, EMA and step.

## Resource reality

The code is a training path, not free compute. Meaningful pretraining requires a large, rights-cleared dataset and sustained compatible GPU capacity. The free GitHub runner is for tests, not model training. Training from scratch on a phone or Vercel is not feasible.

## Example

```python
from core24k.models.flow_dit import FlowDiT
from core24k.training.loop import TrainingConfig, ExponentialMovingAverage
from core24k.training.loop import build_optimizer, build_scheduler, train_epoch, save_checkpoint
import torch

device = torch.device("cuda")
model = FlowDiT(latent_channels=16, width=512, depth=8, heads=8).to(device)
config = TrainingConfig(precision="bf16")
optimizer = build_optimizer(model, config)
scheduler = build_scheduler(optimizer, config)
ema = ExponentialMovingAverage(model, config.ema_decay)
# batches must come from the licensed VAE/text-encoder latent data pipeline.
metrics = train_epoch(model, batches, optimizer, scheduler, ema, config, device=device)
save_checkpoint("checkpoints/24k-flowdit.pt", model=model, optimizer=optimizer,
                scheduler=scheduler, ema=ema, step=1, config=config)
```
