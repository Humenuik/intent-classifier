"""
Intent classification model using zero-shot classification.
"""

import logging
from typing import Callable, Dict, List, Optional

import torch
from huggingface_hub import model_info
from huggingface_hub.utils import HfHubHTTPError, RepositoryNotFoundError
from transformers import pipeline

from src.classifier.intents import get_intent_hypotheses, get_intent_labels
from src.config.settings import ModelConfig

logger = logging.getLogger(__name__)


class IntentClassificationResult:
    """Result of intent classification for a single query."""

    def __init__(
        self,
        query: str,
        labels: List[str],
        scores: List[float],
    ):
        """
        Initialize classification result.

        Args:
            query: The original search query.
            labels: List of intent labels (ordered by score).
            scores: List of confidence scores (ordered, matching labels).
        """
        self.query = query
        self.labels = labels
        self.scores = scores

    def get_primary_intent(self) -> str:
        """Get the primary (highest confidence) intent label."""
        return self.labels[0] if self.labels else ""

    def get_primary_score(self) -> float:
        """Get the confidence score of the primary intent."""
        return self.scores[0] if self.scores else 0.0

    def filter_by_threshold(
        self, thresholds: Dict[str, float]
    ) -> "IntentClassificationResult":
        """
        Filter intents by confidence thresholds.

        Args:
            thresholds: Dictionary mapping intent labels to threshold values.

        Returns:
            New IntentClassificationResult with only intents above threshold.
        """
        filtered_labels = []
        filtered_scores = []

        for label, score in zip(self.labels, self.scores):
            threshold = thresholds.get(label, 0.4)
            if score >= threshold:
                filtered_labels.append(label)
                filtered_scores.append(score)

        return IntentClassificationResult(
            query=self.query,
            labels=filtered_labels,
            scores=filtered_scores,
        )

    def to_dict(self) -> Dict:
        """Convert result to dictionary format."""
        return {
            "query": self.query,
            "primary_intent": self.get_primary_intent(),
            "intent_labels": ",".join(self.labels),
            "confidence_scores": ",".join(f"{score:.3f}" for score in self.scores),
        }


class IntentClassifier:
    """Zero-shot intent classifier using transformer models."""

    def __init__(self, config: ModelConfig):
        """
        Initialize the intent classifier.

        Args:
            config: Model configuration settings.
        """
        self.config = config
        self.intent_labels = get_intent_labels()
        self.hypotheses = get_intent_hypotheses()
        self._pipeline: Optional[Callable] = None
        self._load_model()

    @staticmethod
    def validate_model_id(model_id: str) -> None:
        """
        Verify that a HuggingFace model ID exists before attempting download.

        Args:
            model_id: HuggingFace model identifier (e.g. 'facebook/bart-large-mnli').

        Raises:
            ValueError: If the model ID is not found on HuggingFace Hub.
        """
        try:
            model_info(model_id)
            logger.info(f"Model '{model_id}' verified on HuggingFace Hub")
        except RepositoryNotFoundError:
            raise ValueError(
                f"Model '{model_id}' not found on HuggingFace Hub. "
                f"Check the model name at https://huggingface.co/models"
            )
        except (HfHubHTTPError, Exception) as e:
            logger.warning(
                f"Could not verify model '{model_id}' online (network error: {e}). "
                f"Proceeding with local cache."
            )

    def _load_model(self) -> None:
        """Load the zero-shot classification model."""
        logger.info(f"Loading model: {self.config.type}")

        # Validate model ID exists on HuggingFace Hub
        self.validate_model_id(self.config.type)

        # Determine device
        if self.config.device == "cuda":
            if torch.cuda.is_available():
                device = 0
                gpu_name = torch.cuda.get_device_name(0)
                logger.info(f"CUDA available - Using GPU: {gpu_name}")
                logger.info(
                    f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
                )
            else:
                device = -1
                logger.warning("CUDA requested but not available. Falling back to CPU.")
                logger.warning(
                    "Install PyTorch with CUDA 12.9: "
                    "pip install torch torchvision "
                    "--index-url https://download.pytorch.org/whl/cu129"
                )
        else:
            device = -1
            logger.info("Using CPU for inference")

        try:
            self._pipeline = pipeline(
                "zero-shot-classification",
                model=self.config.type,
                device=device,
                model_kwargs={"cache_dir": self.config.cache_dir},
            )

            actual_device = "GPU (CUDA)" if device == 0 else "CPU"
            logger.info(f"Model loaded successfully on {actual_device}")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def classify(self, query: str) -> IntentClassificationResult:
        """
        Classify a single query.

        Args:
            query: Search query string.

        Returns:
            IntentClassificationResult with labels and scores.

        Raises:
            ValueError: If query is empty or None.
            RuntimeError: If model inference fails.
        """
        if not query or not query.strip():
            raise ValueError("Query cannot be empty")

        try:
            # Use hypothesis-based zero-shot classification
            assert self._pipeline is not None, "Model pipeline not loaded"
            result = self._pipeline(
                query,
                candidate_labels=self.intent_labels,
                hypothesis_template="{}",
                multi_label=True,
            )

            # Sort by score descending
            sorted_pairs = sorted(
                zip(result["labels"], result["scores"]),
                key=lambda x: x[1],
                reverse=True,
            )

            labels, scores = zip(*sorted_pairs) if sorted_pairs else ([], [])

            return IntentClassificationResult(
                query=query,
                labels=list(labels),
                scores=list(scores),
            )

        except Exception as e:
            logger.error(f"Classification failed for query '{query[:50]}...': {e}")
            raise RuntimeError(f"Model inference failed: {e}")

    def classify_batch(self, queries: List[str]) -> List[IntentClassificationResult]:
        """
        Classify multiple queries in batch using GPU-optimized parallel processing.

        Args:
            queries: List of search query strings.

        Returns:
            List of IntentClassificationResult objects.
        """
        if not queries:
            return []

        results = []

        try:
            # Use pipeline's native batch processing for GPU efficiency
            # This processes all queries in parallel on GPU
            assert self._pipeline is not None, "Model pipeline not loaded"
            batch_results = self._pipeline(
                queries,
                candidate_labels=self.intent_labels,
                hypothesis_template="{}",
                multi_label=True,
                batch_size=len(queries),  # Process entire batch at once
            )

            # Convert batch results to IntentClassificationResult objects
            for query, result in zip(queries, batch_results):
                # Sort by score descending
                sorted_pairs = sorted(
                    zip(result["labels"], result["scores"]),
                    key=lambda x: x[1],
                    reverse=True,
                )

                labels, scores = zip(*sorted_pairs) if sorted_pairs else ([], [])

                results.append(
                    IntentClassificationResult(
                        query=query,
                        labels=list(labels),
                        scores=list(scores),
                    )
                )

        except Exception as e:
            logger.error(f"Batch classification failed: {e}")
            # Return empty results for all queries if batch fails
            for query in queries:
                results.append(
                    IntentClassificationResult(
                        query=query,
                        labels=[],
                        scores=[],
                    )
                )

        return results

    def is_available(self) -> bool:
        """Check if the model is loaded and available."""
        return self._pipeline is not None
