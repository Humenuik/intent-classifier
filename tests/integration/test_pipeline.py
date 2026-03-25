"""
Integration tests for the full CSV-to-classification pipeline.

These tests mock the transformer model to avoid requiring GPU/model downloads,
but exercise the real loader → processor → writer flow end-to-end.
"""

import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from src.classifier.model import IntentClassificationResult, IntentClassifier
from src.classifier.processor import IntentClassificationProcessor
from src.config.settings import load_config
from src.data.loader import QueryDataLoader
from src.data.writer import ClassificationWriter


def _make_csv(content: str) -> Path:
    """Write CSV content to a temp file and return its path."""
    f = tempfile.NamedTemporaryFile(
        mode="w", suffix=".csv", delete=False, encoding="utf-8"
    )
    f.write(content)
    f.close()
    return Path(f.name)


def _make_config_yaml(device: str = "cpu", batch_size: int = 10) -> Path:
    """Write a minimal config YAML and return its path."""
    yaml_content = f"""
intent_classifier:
  model:
    type: "facebook/bart-large-mnli"
    device: "{device}"
    cache_dir: "./models"
  thresholds:
    default: 0.4
    informational: 0.4
    navigational: 0.5
    commercial: 0.4
    transactional: 0.45
  batch_processing:
    batch_size: {batch_size}
    max_workers: 1
  output:
    format: "csv"
    append_to_source: true
    database_export: false
  retry:
    max_attempts: 1
    base_delay: 0.0
    max_delay: 0.0
logging:
  level: "WARNING"
  format: "%(message)s"
  file: "logs/test.log"
"""
    f = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    )
    f.write(yaml_content)
    f.close()
    return Path(f.name)


def _mock_classify_batch(queries):
    """Return deterministic fake classification results for a batch."""
    results = []
    for query in queries:
        q = query.lower()
        if "buy" in q or "order" in q:
            labels = ["transactional", "commercial", "informational", "navigational"]
            scores = [0.85, 0.45, 0.20, 0.10]
        elif "best" in q or "review" in q:
            labels = ["commercial", "informational", "transactional", "navigational"]
            scores = [0.80, 0.50, 0.30, 0.10]
        elif "login" in q or "facebook" in q:
            labels = ["navigational", "informational", "commercial", "transactional"]
            scores = [0.90, 0.15, 0.10, 0.05]
        else:
            labels = ["informational", "commercial", "navigational", "transactional"]
            scores = [0.75, 0.30, 0.20, 0.10]
        results.append(
            IntentClassificationResult(query=query, labels=labels, scores=scores)
        )
    return results


SAMPLE_CSV = """\
date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,how to tie a tie,https://example.com/guide,US,desktop,450,15000,4.2,query
2024-01-15,how to tie a tie,https://example.com/guide,US,mobile,200,8000,5.1,device
2024-01-16,buy nike shoes online,https://example.com/shop,US,desktop,640,8000,2.1,query
2024-01-16,facebook login,https://example.com,US,desktop,5000,25000,1.5,query
2024-01-17,best running shoes 2025,https://example.com/reviews,UK,mobile,320,12000,3.8,query
"""


@pytest.mark.integration
class TestFullPipeline:
    """End-to-end pipeline tests: CSV load → classify → write."""

    def test_full_pipeline_produces_correct_output(self, tmp_path):
        """Full pipeline: load CSV, classify with mock model, write output."""
        csv_path = _make_csv(SAMPLE_CSV)
        config_path = _make_config_yaml()
        output_path = tmp_path / "output.csv"

        try:
            # Step 1: Load config
            config = load_config(config_path)

            # Step 2: Load data
            loader = QueryDataLoader(csv_path)
            loader.load()
            queries = loader.get_queries()
            original_data = loader.get_dataframe()

            # grain filtering should keep only 4 query rows
            assert len(queries) == 4
            assert len(original_data) == 4

            # Step 3: Classify with mock
            mock_classifier = MagicMock(spec=IntentClassifier)
            mock_classifier.classify_batch.side_effect = _mock_classify_batch
            mock_classifier.is_available.return_value = True

            processor = IntentClassificationProcessor(mock_classifier, config)
            results_df = processor.process_queries(queries, show_progress=False)

            assert len(results_df) == 4
            assert "primary_intent" in results_df.columns
            assert "intent_labels" in results_df.columns
            assert "confidence_scores" in results_df.columns
            assert "classification_timestamp" in results_df.columns

            # Step 4: Write output
            writer = ClassificationWriter(output_path, append_to_source=True)
            writer.write(original_data, results_df)

            assert output_path.exists()

            # Step 5: Verify output CSV
            output_df = pd.read_csv(output_path)
            assert len(output_df) == 4

            # Original columns preserved
            for col in [
                "date",
                "query",
                "page",
                "country",
                "device",
                "clicks",
                "impressions",
                "average_rank",
                "grain",
            ]:
                assert col in output_df.columns

            # Classification columns appended
            for col in [
                "primary_intent",
                "intent_labels",
                "confidence_scores",
                "classification_timestamp",
            ]:
                assert col in output_df.columns

            # Check intent values make sense
            intents = output_df["primary_intent"].tolist()
            assert "informational" in intents
            assert "transactional" in intents
            assert "navigational" in intents

        finally:
            csv_path.unlink(missing_ok=True)
            config_path.unlink(missing_ok=True)

    def test_pipeline_standalone_output(self, tmp_path):
        """Pipeline writes classification-only output when append_to_source=False."""
        csv_path = _make_csv(SAMPLE_CSV)
        config_path = _make_config_yaml()
        output_path = tmp_path / "standalone.csv"

        try:
            config = load_config(config_path)
            loader = QueryDataLoader(csv_path)
            loader.load()
            queries = loader.get_queries()

            mock_classifier = MagicMock(spec=IntentClassifier)
            mock_classifier.classify_batch.side_effect = _mock_classify_batch

            processor = IntentClassificationProcessor(mock_classifier, config)
            results_df = processor.process_queries(queries, show_progress=False)

            writer = ClassificationWriter(output_path, append_to_source=False)
            writer.write_standalone(results_df)

            assert output_path.exists()
            output_df = pd.read_csv(output_path)
            assert len(output_df) == 4
            # Should NOT have original columns like clicks, impressions
            assert "clicks" not in output_df.columns
            assert "primary_intent" in output_df.columns

        finally:
            csv_path.unlink(missing_ok=True)
            config_path.unlink(missing_ok=True)

    def test_pipeline_empty_after_grain_filter(self):
        """Pipeline raises ValueError when no query-grain rows exist."""
        csv_content = """\
date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,test,https://example.com,US,desktop,100,1000,4.2,device
2024-01-15,test,https://example.com,US,mobile,50,500,3.5,page
"""
        csv_path = _make_csv(csv_content)

        try:
            loader = QueryDataLoader(csv_path)
            with pytest.raises(ValueError, match="No rows with grain='query'"):
                loader.load()
        finally:
            csv_path.unlink(missing_ok=True)

    def test_pipeline_handles_special_characters(self, tmp_path):
        """Pipeline handles UTF-8, special chars, and multilingual queries."""
        csv_content = """\
date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,café résumé,https://example.com,FR,desktop,50,1000,4.2,query
2024-01-16,日本語クエリ,https://example.com,JP,desktop,100,2000,3.5,query
2024-01-17,query with "quotes" & ampersand,https://example.com,US,desktop,30,500,2.1,query
"""
        csv_path = _make_csv(csv_content)
        config_path = _make_config_yaml()
        output_path = tmp_path / "special_chars.csv"

        try:
            config = load_config(config_path)
            loader = QueryDataLoader(csv_path)
            loader.load()
            queries = loader.get_queries()

            assert len(queries) == 3
            assert "café résumé" in queries
            assert "日本語クエリ" in queries

            mock_classifier = MagicMock(spec=IntentClassifier)
            mock_classifier.classify_batch.side_effect = _mock_classify_batch

            processor = IntentClassificationProcessor(mock_classifier, config)
            results_df = processor.process_queries(queries, show_progress=False)

            writer = ClassificationWriter(output_path, append_to_source=True)
            writer.write(loader.get_dataframe(), results_df)

            output_df = pd.read_csv(output_path)
            assert len(output_df) == 3
            assert "café résumé" in output_df["query"].values

        finally:
            csv_path.unlink(missing_ok=True)
            config_path.unlink(missing_ok=True)

    def test_pipeline_batch_processing_splits_correctly(self, tmp_path):
        """Processor splits queries into correct batch sizes."""
        # Create CSV with 25 query rows
        rows = ["date,query,page,country,device,clicks,impressions,average_rank,grain"]
        for i in range(25):
            rows.append(
                f"2024-01-15,query number {i},https://example.com,US,desktop,{i},{i*10},4.2,query"
            )
        csv_path = _make_csv("\n".join(rows) + "\n")
        config_path = _make_config_yaml(batch_size=10)

        try:
            config = load_config(config_path)
            loader = QueryDataLoader(csv_path)
            loader.load()
            queries = loader.get_queries()

            assert len(queries) == 25

            mock_classifier = MagicMock(spec=IntentClassifier)
            mock_classifier.classify_batch.side_effect = _mock_classify_batch

            processor = IntentClassificationProcessor(mock_classifier, config)
            results_df = processor.process_queries(queries, show_progress=False)

            # Should have called classify_batch 3 times: 10 + 10 + 5
            assert mock_classifier.classify_batch.call_count == 3
            call_sizes = [
                len(call.args[0])
                for call in mock_classifier.classify_batch.call_args_list
            ]
            assert call_sizes == [10, 10, 5]

            assert len(results_df) == 25

        finally:
            csv_path.unlink(missing_ok=True)
            config_path.unlink(missing_ok=True)

    def test_pipeline_threshold_filtering(self, tmp_path):
        """Thresholds filter out low-confidence intents from results."""
        csv_content = """\
date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,buy shoes,https://example.com,US,desktop,100,1000,4.2,query
"""
        csv_path = _make_csv(csv_content)
        config_path = _make_config_yaml()

        try:
            config = load_config(config_path)
            loader = QueryDataLoader(csv_path)
            loader.load()
            queries = loader.get_queries()

            mock_classifier = MagicMock(spec=IntentClassifier)
            mock_classifier.classify_batch.side_effect = _mock_classify_batch

            processor = IntentClassificationProcessor(mock_classifier, config)
            results_df = processor.process_queries(queries, show_progress=False)

            # "buy shoes" gets: transactional=0.85, commercial=0.45, info=0.20, nav=0.10
            # With thresholds: trans(0.45)=pass, comm(0.4)=pass, info(0.4)=fail, nav(0.5)=fail
            labels = results_df.iloc[0]["intent_labels"]
            assert "transactional" in labels
            assert "commercial" in labels
            assert "informational" not in labels
            assert "navigational" not in labels

        finally:
            csv_path.unlink(missing_ok=True)
            config_path.unlink(missing_ok=True)

    def test_pipeline_config_loading(self):
        """Config loads correctly and applies to processor."""
        config_path = _make_config_yaml(device="cpu", batch_size=42)

        try:
            config = load_config(config_path)
            assert config.intent_classifier.model.device == "cpu"
            assert config.intent_classifier.batch_processing.batch_size == 42
            assert config.intent_classifier.thresholds.navigational == 0.5
            assert config.intent_classifier.retry.max_attempts == 1
        finally:
            config_path.unlink(missing_ok=True)

    def test_writer_length_mismatch_raises(self, tmp_path):
        """Writer raises ValueError when data and results have different lengths."""
        original = pd.DataFrame({"query": ["a", "b", "c"]})
        results = pd.DataFrame(
            {
                "query": ["a"],
                "primary_intent": ["informational"],
                "intent_labels": ["informational"],
                "confidence_scores": ["0.9"],
                "classification_timestamp": ["2024-01-01T00:00:00Z"],
            }
        )

        writer = ClassificationWriter(tmp_path / "out.csv", append_to_source=True)
        with pytest.raises(ValueError, match="Data length mismatch"):
            writer.write(original, results)
