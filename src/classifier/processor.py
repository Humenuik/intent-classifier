"""
Batch processing and orchestration for intent classification.
"""

import logging
import time
from datetime import datetime, timezone
from typing import Dict, List

import pandas as pd
from tqdm import tqdm

from src.classifier.model import IntentClassificationResult, IntentClassifier
from src.config.settings import Config

logger = logging.getLogger(__name__)


class ClassificationMetrics:
    """Tracks metrics during classification processing."""

    def __init__(self):
        self.total_queries = 0
        self.successful = 0
        self.failed = 0
        self.start_time = None
        self.end_time = None
        self.intent_distribution: Dict[str, int] = {}
        self.confidence_scores: List[float] = []

    def record_success(self, result: IntentClassificationResult) -> None:
        """Record a successful classification."""
        self.successful += 1

        # Track primary intent distribution
        primary_intent = result.get_primary_intent()
        if primary_intent:
            self.intent_distribution[primary_intent] = (
                self.intent_distribution.get(primary_intent, 0) + 1
            )

        # Track confidence scores
        if result.scores:
            self.confidence_scores.append(result.get_primary_score())

    def record_failure(self) -> None:
        """Record a failed classification."""
        self.failed += 1

    def start(self) -> None:
        """Mark the start of processing."""
        self.start_time = time.time()

    def finish(self) -> None:
        """Mark the end of processing."""
        self.end_time = time.time()

    @property
    def duration(self) -> float:
        """Get processing duration in seconds."""
        if self.start_time and self.end_time:
            return self.end_time - self.start_time
        return 0.0

    @property
    def avg_confidence(self) -> float:
        """Get average confidence score."""
        if self.confidence_scores:
            return sum(self.confidence_scores) / len(self.confidence_scores)
        return 0.0

    def log_summary(self) -> None:
        """Log summary of classification metrics."""
        logger.info("=" * 60)
        logger.info("CLASSIFICATION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"Total queries processed: {self.total_queries}")
        logger.info(f"Successful: {self.successful}")
        logger.info(f"Failed: {self.failed}")
        logger.info(f"Duration: {self.duration:.2f} seconds")
        throughput = (
            f"{self.total_queries / self.duration:.2f} queries/sec"
            if self.duration > 0
            else "N/A (<1ms)"
        )
        logger.info(f"Throughput: {throughput}")
        logger.info(f"Average confidence: {self.avg_confidence:.3f}")
        logger.info("")
        logger.info("Intent Distribution:")
        for intent, count in sorted(
            self.intent_distribution.items(), key=lambda x: x[1], reverse=True
        ):
            percentage = (count / self.successful * 100) if self.successful > 0 else 0
            logger.info(f"  {intent:15s}: {count:5d} ({percentage:5.1f}%)")
        logger.info("=" * 60)


class IntentClassificationProcessor:
    """Processes queries in batches with threshold filtering."""

    def __init__(self, classifier: IntentClassifier, config: Config):
        """
        Initialize the processor.

        Args:
            classifier: Intent classifier instance.
            config: Configuration object.
        """
        self.classifier = classifier
        self.config = config
        self.metrics = ClassificationMetrics()

    def process_queries(
        self, queries: List[str], show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Process a list of queries and return results as DataFrame.

        Args:
            queries: List of search query strings.
            show_progress: Whether to show progress bar.

        Returns:
            DataFrame with columns: query, primary_intent, intent_labels,
            confidence_scores, classification_timestamp.
        """
        batch_size = self.config.intent_classifier.batch_processing.batch_size
        num_batches = (len(queries) + batch_size - 1) // batch_size

        logger.info(f"Processing {len(queries)} queries in {num_batches} batches")
        logger.info(f"Batch size: {batch_size} (optimized for GPU parallel processing)")

        self.metrics.total_queries = len(queries)
        self.metrics.start()

        results = []

        # Process in batches with GPU-optimized batch processing
        iterator = range(0, len(queries), batch_size)
        if show_progress:
            iterator = tqdm(
                iterator,
                desc="Classifying queries (GPU batch mode)",
                unit="batch",
                total=num_batches,
            )

        for i in iterator:
            batch = queries[i : i + batch_size]
            batch_results = self._process_batch(batch)
            results.extend(batch_results)

        self.metrics.finish()
        self.metrics.log_summary()

        return self._results_to_dataframe(results)

    def _process_batch(self, batch: List[str]) -> List[Dict]:
        """
        Process a single batch of queries.

        Args:
            batch: List of query strings.

        Returns:
            List of result dictionaries.
        """
        batch_results = []

        # Classify batch
        classifications = self.classifier.classify_batch(batch)

        # Get thresholds
        thresholds = {
            "informational": self.config.intent_classifier.thresholds.informational,
            "navigational": self.config.intent_classifier.thresholds.navigational,
            "commercial": self.config.intent_classifier.thresholds.commercial,
            "transactional": self.config.intent_classifier.thresholds.transactional,
        }

        # Apply thresholds and convert to dict
        for result in classifications:
            if result.labels:
                # Filter by thresholds
                filtered_result = result.filter_by_threshold(thresholds)

                # Add timestamp
                result_dict = filtered_result.to_dict()
                result_dict["classification_timestamp"] = datetime.now(
                    timezone.utc
                ).isoformat()

                batch_results.append(result_dict)
                self.metrics.record_success(filtered_result)
            else:
                # Failed classification
                batch_results.append(
                    {
                        "query": result.query,
                        "primary_intent": "",
                        "intent_labels": "",
                        "confidence_scores": "",
                        "classification_timestamp": datetime.now(
                            timezone.utc
                        ).isoformat(),
                    }
                )
                self.metrics.record_failure()

        return batch_results

    def _results_to_dataframe(self, results: List[Dict]) -> pd.DataFrame:
        """
        Convert list of result dictionaries to DataFrame.

        Args:
            results: List of classification result dictionaries.

        Returns:
            DataFrame with classification results.
        """
        df = pd.DataFrame(results)

        # Ensure consistent column order
        column_order = [
            "query",
            "primary_intent",
            "intent_labels",
            "confidence_scores",
            "classification_timestamp",
        ]

        return df[column_order]
