"""
CSV data loader for GSC query data.

Expected CSV format:
    date, query, page, country, device, clicks, impressions, average_rank, grain

The loader filters rows where grain='query' to ensure only query-level data is processed.
"""

import logging
from pathlib import Path
from typing import List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


class QueryDataLoader:
    """Handles loading and validation of GSC query data from CSV files."""

    # Required columns for GSC data
    REQUIRED_COLUMNS = [
        "date",
        "query",
        "page",
        "country",
        "device",
        "clicks",
        "impressions",
        "average_rank",
        "grain",
    ]

    def __init__(self, file_path: Path, encoding: str = "utf-8"):
        """
        Initialize the data loader.

        Args:
            file_path: Path to the CSV file containing query data.
            encoding: Character encoding of the CSV file.
        """
        self.file_path = file_path
        self.encoding = encoding
        self._data: Optional[pd.DataFrame] = None
        self._original_row_count: int = 0

    def load(self) -> pd.DataFrame:
        """
        Load query data from CSV file and filter by grain='query'.

        Returns:
            DataFrame containing query data (filtered to grain='query' only).

        Raises:
            FileNotFoundError: If the CSV file doesn't exist.
            pd.errors.EmptyDataError: If the CSV file is empty.
            ValueError: If required columns are missing.
        """
        if not self.file_path.exists():
            raise FileNotFoundError(f"Data file not found: {self.file_path}")

        logger.info(f"Loading GSC data from {self.file_path}")

        try:
            self._data = pd.read_csv(self.file_path, encoding=self.encoding)
            self._original_row_count = len(self._data)
        except pd.errors.EmptyDataError:
            raise pd.errors.EmptyDataError(f"CSV file is empty: {self.file_path}")

        self._validate_data()
        self._filter_by_grain()

        logger.info(
            f"Loaded {len(self._data)} query-level rows from {self._original_row_count} total rows"
        )

        return self._data

    def _validate_data(self) -> None:
        """
        Validate that the loaded data has required GSC structure.

        Raises:
            ValueError: If required columns are missing or data is invalid.
        """
        if self._data is None:
            raise ValueError("No data loaded")

        # Standardize column names to lowercase
        self._data.columns = self._data.columns.str.lower()

        # Check for required columns
        missing_columns = [
            col for col in self.REQUIRED_COLUMNS if col not in self._data.columns
        ]
        if missing_columns:
            raise ValueError(
                f"CSV is missing required GSC columns: {missing_columns}\n"
                f"Expected columns: {self.REQUIRED_COLUMNS}\n"
                f"Found columns: {list(self._data.columns)}"
            )

        logger.info(f"All required GSC columns present: {self.REQUIRED_COLUMNS}")

    def _filter_by_grain(self) -> None:
        """
        Filter data to only include rows where grain='query'.

        This ensures we only process query-level data, not page, country,
        or device-level aggregations.
        """
        if self._data is None:
            raise ValueError("No data loaded")

        # Check if grain column exists and has 'query' values
        if "grain" not in self._data.columns:
            logger.warning("No 'grain' column found - processing all rows as queries")
            return

        # Filter to grain='query' only
        original_count = len(self._data)
        self._data = self._data[self._data["grain"].str.lower() == "query"].copy()
        filtered_count = len(self._data)

        if filtered_count == 0:
            raise ValueError(
                f"No rows with grain='query' found in CSV. "
                f"Original row count: {original_count}"
            )

        if filtered_count < original_count:
            logger.info(
                f"Filtered to grain='query': {filtered_count} rows "
                f"(removed {original_count - filtered_count} non-query rows)"
            )

        # Clean query data after filtering
        self._clean_query_data()

    def _clean_query_data(self) -> None:
        """Clean and validate query column data."""
        assert self._data is not None, "_clean_query_data called before data was loaded"
        # Check for empty or null queries
        null_count = self._data["query"].isnull().sum()
        if null_count > 0:
            logger.warning(f"Found {null_count} null queries, removing them")
            self._data = self._data.dropna(subset=["query"])

        # Remove empty string queries
        empty_count = (self._data["query"].str.strip() == "").sum()
        if empty_count > 0:
            logger.warning(f"Found {empty_count} empty queries, removing them")
            self._data = self._data[self._data["query"].str.strip() != ""]

        # Check query length (max 500 characters as per PRD)
        long_queries = self._data["query"].str.len() > 500
        if long_queries.any():
            logger.warning(
                f"Found {long_queries.sum()} queries exceeding 500 characters, truncating them"
            )
            self._data.loc[long_queries, "query"] = self._data.loc[
                long_queries, "query"
            ].str[:500]

    def get_queries(self) -> List[str]:
        """
        Extract list of query strings.

        Returns:
            List of query strings.

        Raises:
            ValueError: If no data has been loaded.
        """
        if self._data is None:
            raise ValueError("No data loaded. Call load() first.")

        return self._data["query"].tolist()

    def get_dataframe(self) -> pd.DataFrame:
        """
        Get the full DataFrame with all columns.

        Returns:
            DataFrame containing all data.

        Raises:
            ValueError: If no data has been loaded.
        """
        if self._data is None:
            raise ValueError("No data loaded. Call load() first.")

        return self._data.copy()

    @property
    def query_count(self) -> int:
        """Get the number of queries loaded."""
        return len(self._data) if self._data is not None else 0
