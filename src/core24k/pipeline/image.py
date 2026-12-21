"""End-to-end latent image generation from caller-supplied, already-loaded components.

No model weights are bundled or downloaded. The pipeline only becomes a generator
when a trained FlowDiT, compatible VAE and compatible text encoder are supplied.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ..encoders.contracts import LatentAutoencoder, TextEncoder
from .compatibility import PipelineCompatibilitySpec, validate_image_stack


@dataclass(frozen=True)
class ImageGenerationResult:
    images: Any
    latents: Any
    prompts: tuple[str, ...]
    vae_fingerprint: str
    text_encoder_id: str
    text_encoder_revision: str


class ImageGenerationPipeline:
    def __init__(
        self,
        model: Any,
        autoencoder: LatentAutoencoder,
        text_encoder: TextEncoder,
        compatibility: PipelineCompatibilitySpec,
    ) -> None:
        validate_image_stack(model, autoencoder, text_encoder, compatibility)
        self.compatibility = compatibility
        self.model = model
        self.autoencoder = autoencoder
        self.text_encoder = text_encoder

    def generate(
        self,
        prompts: Sequence[str],
        *,
        height: int,
        width: int,
        steps: int = 30,
        seed: int = 0,
        visual_contexts: Mapping[str, Any] | None = None,
        visual_masks: Mapping[str, Any] | None = None,
        visual_inputs: Mapping[str, Any] | None = None,
        source_images: Any | None = None,
        edit_mask: Any | None = None,
    ) -> ImageGenerationResult:
        import torch
        from ..models.flow_dit import sample_flow

        if not prompts or any(not isinstance(p, str) or not p.strip() for p in prompts):
            raise ValueError("prompts must contain non-empty strings")
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        if type(height) is not int or type(width) is not int:
            raise ValueError("height and width must be integers")
        spec = self.autoencoder.spec
        patch = int(self.model.patch_size)
        divisor = spec.downsample_factor * patch
        if height <= 0 or width <= 0 or height % divisor or width % divisor:
            raise ValueError(
                f"height and width must be positive multiples of VAE factor × patch size ({divisor})"
            )
        parameter = next(self.model.parameters())
        device = parameter.device
        encoding = self.text_encoder.encode(prompts)
        if (
            encoding.encoder_id != self.compatibility.text_encoder_id
            or encoding.revision != self.compatibility.text_encoder_revision
            or encoding.tokenizer_id != self.compatibility.tokenizer_id
            or encoding.tokenizer_revision != self.compatibility.tokenizer_revision
            or encoding.context_dim != self.compatibility.context_dim
        ):
            raise ValueError("runtime text encoding identity differs from approved compatibility contract")
        context = encoding.hidden_states.to(device=device, dtype=parameter.dtype)
        mask = encoding.attention_mask.to(device=device)
        prepared_visuals = None
        prepared_visual_masks = None
        if visual_contexts is not None:
            unknown = set(visual_contexts) - set(self.model.visual_context_dims)
            if unknown:
                raise ValueError(f"unconfigured visual branches: {sorted(unknown)}")
            prepared_visuals = {}
            for name, values in visual_contexts.items():
                if values.ndim != 3 or values.shape[0] != len(prompts):
                    raise ValueError(f"{name} visual context must have shape [batch, tokens, dim]")
                if values.shape[-1] != self.model.visual_context_dims[name]:
                    raise ValueError(f"{name} visual context dimension mismatch")
                if values.is_floating_point() and not torch.isfinite(values).all():
                    raise ValueError(f"{name} visual context must contain only finite values")
                prepared_visuals[name] = values.to(device=device, dtype=parameter.dtype)
            if visual_masks is not None:
                if set(visual_masks) - set(prepared_visuals):
                    raise ValueError("visual mask supplied for a missing visual branch")
                prepared_visual_masks = {}
                for name, values in visual_masks.items():
                    if values.shape != prepared_visuals[name].shape[:2]:
                        raise ValueError(f"{name} visual mask must match [batch, tokens]")
                    if values.is_floating_point() and not torch.isfinite(values).all():
                        raise ValueError(f"{name} visual mask must contain only finite values")
                    prepared_visual_masks[name] = values.to(device=device, dtype=torch.bool)
        elif visual_masks:
            raise ValueError("visual_masks cannot be supplied without visual_contexts")
        prepared_visual_inputs = None
        if visual_inputs is not None:
            if self.model.visual_tokenizer is None:
                raise ValueError("visual_inputs supplied but model has no visual tokenizers")
            unknown_inputs = set(visual_inputs) - set(self.model.visual_tokenizer.encoders)
            if unknown_inputs:
                raise ValueError(f"unconfigured visual input branches: {sorted(unknown_inputs)}")
            prepared_visual_inputs = {}
            for name, values in visual_inputs.items():
                if not isinstance(values, torch.Tensor):
                    raise TypeError(f"{name} visual input must be a tensor")
                if values.is_floating_point() and not torch.isfinite(values).all():
                    raise ValueError(f"{name} visual input must contain only finite values")
                prepared_visual_inputs[name] = values.to(device=device, dtype=parameter.dtype)
        latent_shape = (
            len(prompts), spec.latent_channels,
            height // spec.downsample_factor, width // spec.downsample_factor,
        )
        source_latents = None
        latent_edit_mask = None
        if (source_images is None) != (edit_mask is None):
            raise ValueError("source_images and edit_mask must be supplied together")
        source_pixels = None
        if source_images is not None:
            if source_images.shape != (len(prompts), spec.input_channels, height, width):
                raise ValueError("source_images must match batch, VAE input channels and requested size")
            source_pixels = source_images.to(device=device)
            source_images = source_pixels.to(device=device, dtype=parameter.dtype)
            if not torch.isfinite(source_images).all():
                raise ValueError("source_images must be finite")
            low, high = ((0.0, 1.0) if spec.input_range == "zero_to_one" else (-1.0, 1.0))
            if torch.any((source_images < low) | (source_images > high)):
                raise ValueError(f"source_images must be in the VAE input range [{low},{high}]")
            if edit_mask.shape != (len(prompts), 1, height, width):
                raise ValueError("edit_mask must have shape [batch,1,height,width]")
            edit_mask = edit_mask.to(device=device, dtype=parameter.dtype)
            if not torch.isfinite(edit_mask).all() or torch.any(
                (edit_mask != 0) & (edit_mask != 1)
            ):
                raise ValueError("edit_mask must be a finite binary mask: 1=editable, 0=protected")
            with torch.inference_mode():
                source_latents = self.autoencoder.encode(source_images)
            if source_latents.shape != latent_shape:
                raise ValueError("VAE encoder returned latents with an incompatible shape")
            latent_edit_mask = torch.nn.functional.interpolate(
                edit_mask, size=latent_shape[-2:], mode="nearest"
            )
        generator = torch.Generator(device=device).manual_seed(int(seed))
        self.model.eval()
        if hasattr(self.autoencoder, "eval"):
            self.autoencoder.eval()
        with torch.inference_mode():
            latents = sample_flow(
                self.model, shape=latent_shape, context=context, context_mask=mask,
                steps=steps, device=device, generator=generator,
                visual_contexts=prepared_visuals, visual_masks=prepared_visual_masks,
                visual_inputs=prepared_visual_inputs,
                source_latents=source_latents, latent_edit_mask=latent_edit_mask,
            )
            images = self.autoencoder.decode(latents)
            if source_images is not None and edit_mask is not None:
                images = torch.where(edit_mask.bool(), images, source_pixels)
        if images.ndim != 4 or images.shape[0] != len(prompts):
            raise RuntimeError("VAE decoder returned an invalid image batch")
        return ImageGenerationResult(
            images=images, latents=latents, prompts=tuple(prompts),
            vae_fingerprint=spec.fingerprint,
            text_encoder_id=encoding.encoder_id,
            text_encoder_revision=encoding.revision,
        )
