"""Full-model training utilities for native 24K architectures."""

from .generation_feedback import GenerationFeedbackLoss, train_generation_feedback_step
from .multimodal_alignment import NativeCrossModalAlignment, MultimodalAlignmentLoss, multimodal_alignment_training_loss, train_multimodal_alignment_step
from .native_image_generation import NativeImageTrainingResult, native_image_training_loss, train_native_image_step
from .native_video_generation import NativeVideoTrainingResult, NativeVideoBatchStep, native_video_training_loss, train_native_video_step, train_native_video_batch
from .video_data import NativeVideoTrainingBatch, NativeVideoTrainingRecord, prepare_native_video_training_batch
from .latent_autoencoder import AutoencoderLoss, latent_autoencoder_loss, train_latent_autoencoder_step
from .text_pretraining import TextPretrainingLoss, causal_text_loss, train_text_step
from .knowledge_integration import KnowledgeIntegrationEngine, KnowledgeIntegrationReport, ValidatedKnowledge
from .tts_data import TTSTrainingBatch, TTSTrainingRecord, prepare_tts_training_batch, tts_training_loss, vocoder_training_loss, waveform_to_log_mel
from .tts_training import TTSTrainingStep, VocoderTrainingStep, train_tts_step, train_vocoder_step
from .tts_evaluation import TTSAcousticEvaluationReport, evaluate_tts_acoustics
from .speech_data import SpeechTrainingBatch, SpeechTrainingRecord, prepare_speech_training_batch
from .speech_training import SpeechRecognitionTrainingStep, train_speech_recognition_step
from .speech_evaluation import SpeechEvaluationReport, evaluate_speech_recognition
from .image_data import NativeImageTrainingBatch, NativeImageTrainingRecord, prepare_native_image_training_batch
from .image_batch_training import NativeImageBatchStep, train_native_image_batch
from .native_reference import (NativeReferenceTrainingRecord, NativeReferenceTrainingBatch, NativeReferenceTrainingLoss, prepare_native_reference_training_batch, native_reference_training_loss, train_native_reference_step)
from .native_reference_evaluation import NativeReferenceEvaluationReport, evaluate_native_reference
from .native_reference_runner import NativeReferenceEpoch, NativeReferenceTrainingRun, train_native_reference
from .native_retrieval_runner import NativeRetrievalEpoch, NativeRetrievalTrainingRun, train_native_retrieval
from .native_retrieval_evaluation import (RetrievalEvaluationCandidate, RetrievalEvaluationQuery, RetrievalMetricSet, NativeRetrievalEvaluationReport, evaluate_native_retrieval)
from core24k.memory.native_retrieval_models import (DenseContrastiveRecord, DenseContrastiveBatch, RerankerTrainingRecord, RerankerTrainingBatch, NativeMemoryReranker, prepare_dense_contrastive_batch, dense_contrastive_loss, train_dense_encoder_step, prepare_reranker_batch, reranker_training_loss, train_reranker_step)

__all__ = [
    "GenerationFeedbackLoss", "train_generation_feedback_step",
    "NativeCrossModalAlignment", "MultimodalAlignmentLoss", "multimodal_alignment_training_loss", "train_multimodal_alignment_step",
    "NativeImageTrainingResult", "native_image_training_loss", "train_native_image_step",
    "NativeVideoTrainingResult", "NativeVideoBatchStep", "native_video_training_loss", "train_native_video_step", "train_native_video_batch",
    "NativeVideoTrainingBatch", "NativeVideoTrainingRecord", "prepare_native_video_training_batch",
    "AutoencoderLoss", "latent_autoencoder_loss", "train_latent_autoencoder_step",
    "TextPretrainingLoss", "causal_text_loss", "train_text_step",
    "KnowledgeIntegrationEngine", "KnowledgeIntegrationReport", "ValidatedKnowledge",
    "TTSTrainingBatch", "TTSTrainingRecord", "prepare_tts_training_batch",
    "tts_training_loss", "vocoder_training_loss", "waveform_to_log_mel",
    "TTSTrainingStep", "VocoderTrainingStep", "train_tts_step", "train_vocoder_step",
    "TTSAcousticEvaluationReport", "evaluate_tts_acoustics",
    "SpeechTrainingBatch", "SpeechTrainingRecord", "prepare_speech_training_batch",
    "SpeechRecognitionTrainingStep", "train_speech_recognition_step",
    "SpeechEvaluationReport", "evaluate_speech_recognition",
    "NativeImageTrainingBatch", "NativeImageTrainingRecord", "prepare_native_image_training_batch",
    "NativeImageBatchStep", "train_native_image_batch",
    "NativeReferenceTrainingRecord", "NativeReferenceTrainingBatch", "NativeReferenceTrainingLoss",
    "prepare_native_reference_training_batch", "native_reference_training_loss", "train_native_reference_step",
    "NativeReferenceEvaluationReport", "evaluate_native_reference",
    "NativeReferenceEpoch", "NativeReferenceTrainingRun", "train_native_reference",
    "NativeRetrievalEpoch", "NativeRetrievalTrainingRun", "train_native_retrieval",
    "RetrievalEvaluationCandidate", "RetrievalEvaluationQuery", "RetrievalMetricSet",
    "NativeRetrievalEvaluationReport", "evaluate_native_retrieval",
    "DenseContrastiveRecord", "DenseContrastiveBatch", "RerankerTrainingRecord", "RerankerTrainingBatch",
    "NativeMemoryReranker", "prepare_dense_contrastive_batch", "dense_contrastive_loss",
    "train_dense_encoder_step", "prepare_reranker_batch", "reranker_training_loss", "train_reranker_step",
]
