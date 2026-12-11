"""Inference pipelines composed from independently supplied model components."""
from .image import ImageGenerationPipeline, ImageGenerationResult

__all__ = ["ImageGenerationPipeline", "ImageGenerationResult"]
