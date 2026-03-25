"""
Unit tests for CSV output writer.
"""
import pandas as pd
import pytest

from src.data.writer import ClassificationWriter


def _make_original_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2024-01-15", "2024-01-16"],
            "query": ["how to tie a tie", "buy shoes"],
            "page": ["https://example.com/a", "https://example.com/b"],
            "country": ["US", "UK"],
            "device": ["desktop", "mobile"],
            "clicks": [450, 200],
            "impressions": [15000, 8000],
            "average_rank": [4.2, 2.1],
            "grain": ["query", "query"],
        }
    )


def _make_results_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "query": ["how to tie a tie", "buy shoes"],
            "primary_intent": ["informational", "transactional"],
            "intent_labels": ["informational", "transactional,commercial"],
            "confidence_scores": ["0.750", "0.850,0.450"],
            "classification_timestamp": [
                "2024-01-15T00:00:00Z",
                "2024-01-15T00:00:00Z",
            ],
        }
    )


class TestClassificationWriter:
    def test_write_appends_intent_columns(self, tmp_path):
        """write() merges original data with classification results."""
        output = tmp_path / "out.csv"
        writer = ClassificationWriter(output, append_to_source=True)
        writer.write(_make_original_df(), _make_results_df())

        df = pd.read_csv(output)
        assert len(df) == 2
        assert "clicks" in df.columns
        assert "primary_intent" in df.columns
        # query appears only once (not duplicated from results)
        assert df.columns.tolist().count("query") == 1

    def test_write_standalone_excludes_original_columns(self, tmp_path):
        """write_standalone() writes classification results only."""
        output = tmp_path / "standalone.csv"
        writer = ClassificationWriter(output, append_to_source=False)
        writer.write_standalone(_make_results_df())

        df = pd.read_csv(output)
        assert len(df) == 2
        assert "primary_intent" in df.columns
        assert "clicks" not in df.columns

    def test_write_creates_parent_directories(self, tmp_path):
        """write() creates missing parent directories."""
        output = tmp_path / "nested" / "deep" / "out.csv"
        writer = ClassificationWriter(output, append_to_source=True)
        writer.write(_make_original_df(), _make_results_df())
        assert output.exists()

    def test_write_raises_on_length_mismatch(self, tmp_path):
        """write() raises ValueError when row counts don't match."""
        output = tmp_path / "out.csv"
        writer = ClassificationWriter(output, append_to_source=True)
        original = _make_original_df()
        results = _make_results_df().iloc[:1]  # Only 1 row

        with pytest.raises(ValueError, match="Data length mismatch"):
            writer.write(original, results)

    def test_write_non_append_mode_uses_results_directly(self, tmp_path):
        """write() with append_to_source=False writes results without merging."""
        output = tmp_path / "out.csv"
        writer = ClassificationWriter(output, append_to_source=False)
        writer.write(_make_original_df(), _make_results_df())

        df = pd.read_csv(output)
        # In non-append mode, only results columns are written
        assert "primary_intent" in df.columns
        assert "clicks" not in df.columns

    def test_write_standalone_creates_parent_directories(self, tmp_path):
        """write_standalone() creates missing parent directories."""
        output = tmp_path / "a" / "b" / "standalone.csv"
        writer = ClassificationWriter(output)
        writer.write_standalone(_make_results_df())
        assert output.exists()
