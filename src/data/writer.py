"""
CSV writer for output with appended intent columns.
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class ClassificationWriter:
    """Handles writing classification results to CSV."""

    def __init__(self, output_path: Path, append_to_source: bool = True):
        """
        Initialize the writer.

        Args:
            output_path: Path where output CSV will be written.
            append_to_source: If True, append intent columns to original data.
        """
        self.output_path = output_path
        self.append_to_source = append_to_source

    def write(
        self,
        original_data: pd.DataFrame,
        classification_results: pd.DataFrame,
    ) -> None:
        """
        Write classification results to CSV.

        Args:
            original_data: Original DataFrame from input CSV.
            classification_results: DataFrame with classification results.

        Raises:
            ValueError: If dataframes have mismatched lengths.
        """
        if len(original_data) != len(classification_results):
            raise ValueError(
                f"Data length mismatch: original={len(original_data)}, "
                f"results={len(classification_results)}"
            )

        if self.append_to_source:
            output_df = self._merge_results(original_data, classification_results)
        else:
            output_df = classification_results

        # Create output directory if it doesn't exist
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        # Write to CSV
        logger.info(f"Writing results to {self.output_path}")
        output_df.to_csv(self.output_path, index=False, encoding="utf-8")
        logger.info(f"Successfully wrote {len(output_df)} rows to {self.output_path}")

    def _merge_results(
        self,
        original_data: pd.DataFrame,
        classification_results: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Merge original data with classification results.

        Args:
            original_data: Original DataFrame.
            classification_results: Classification results DataFrame.

        Returns:
            Merged DataFrame with all columns.
        """
        # Drop 'query' column from classification results to avoid duplication
        # (it's already in original_data)
        results_to_merge = classification_results.drop(columns=["query"])

        # Reset indices before concat so grain-filtered rows align correctly
        merged = pd.concat(
            [original_data.reset_index(drop=True), results_to_merge.reset_index(drop=True)],
            axis=1,
        )

        return merged

    def write_standalone(self, classification_results: pd.DataFrame) -> None:
        """
        Write classification results only (without original data).

        Args:
            classification_results: DataFrame with classification results.
        """
        # Create output directory if it doesn't exist
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Writing standalone results to {self.output_path}")
        classification_results.to_csv(self.output_path, index=False, encoding="utf-8")
        logger.info(
            f"Successfully wrote {len(classification_results)} rows to {self.output_path}"
        )
