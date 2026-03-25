"""
Unit tests for the main CLI entry point.
"""
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.main import main, parse_args


MINIMAL_CONFIG_YAML = """\
intent_classifier:
  model:
    type: "facebook/bart-large-mnli"
    device: "cpu"
    cache_dir: "./models"
  thresholds:
    default: 0.4
    informational: 0.4
    navigational: 0.5
    commercial: 0.4
    transactional: 0.45
  batch_processing:
    batch_size: 10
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

MINIMAL_CSV = """\
date,query,page,country,device,clicks,impressions,average_rank,grain
2024-01-15,how to tie a tie,https://example.com,US,desktop,100,1000,4.2,query
2024-01-16,buy shoes,https://example.com,US,desktop,200,2000,2.1,query
"""


def _write_temp(content: str, suffix: str) -> Path:
    f = tempfile.NamedTemporaryFile(
        mode="w", suffix=suffix, delete=False, encoding="utf-8"
    )
    f.write(content)
    f.close()
    return Path(f.name)


class TestParseArgs:
    def test_defaults(self):
        """Default argument values are correct."""
        with patch("sys.argv", ["prog"]):
            args = parse_args()
        assert args.input == Path("data/data.csv")
        assert args.output is None
        assert args.config == Path("config.yaml")
        assert args.no_progress is False

    def test_custom_input(self):
        """--input flag is parsed correctly."""
        with patch("sys.argv", ["prog", "--input", "my_data.csv"]):
            args = parse_args()
        assert args.input == Path("my_data.csv")

    def test_no_progress_flag(self):
        """--no-progress flag is parsed correctly."""
        with patch("sys.argv", ["prog", "--no-progress"]):
            args = parse_args()
        assert args.no_progress is True


class TestMain:
    def test_returns_1_when_config_missing(self, tmp_path):
        """main() returns 1 when the config file does not exist."""
        csv_path = _write_temp(MINIMAL_CSV, ".csv")
        try:
            with patch(
                "sys.argv",
                ["prog", "--input", str(csv_path), "--config", str(tmp_path / "no.yaml")],
            ):
                result = main()
            assert result == 1
        finally:
            csv_path.unlink(missing_ok=True)

    def test_returns_1_when_input_missing(self, tmp_path):
        """main() returns 1 when the input CSV does not exist."""
        config_path = _write_temp(MINIMAL_CONFIG_YAML, ".yaml")
        try:
            with patch(
                "sys.argv",
                [
                    "prog",
                    "--input",
                    str(tmp_path / "no.csv"),
                    "--config",
                    str(config_path),
                ],
            ):
                result = main()
            assert result == 1
        finally:
            config_path.unlink(missing_ok=True)

    def test_returns_0_on_success_with_mock_classifier(self, tmp_path):
        """main() returns 0 when pipeline completes successfully."""
        from src.classifier.model import IntentClassificationResult

        csv_path = _write_temp(MINIMAL_CSV, ".csv")
        config_path = _write_temp(MINIMAL_CONFIG_YAML, ".yaml")
        output_path = tmp_path / "out.csv"

        fake_results = [
            IntentClassificationResult(
                query=q,
                labels=["informational"],
                scores=[0.80],
            )
            for q in ["how to tie a tie", "buy shoes"]
        ]

        mock_classifier = MagicMock()
        mock_classifier.classify_batch.return_value = fake_results
        mock_classifier.is_available.return_value = True

        try:
            with (
                patch("sys.argv", [
                    "prog",
                    "--input", str(csv_path),
                    "--config", str(config_path),
                    "--output", str(output_path),
                    "--no-progress",
                ]),
                patch("src.main.RetryHandler") as mock_retry_cls,
            ):
                mock_retry_handler = MagicMock()
                mock_retry_handler.execute.return_value = mock_classifier
                mock_retry_cls.return_value = mock_retry_handler

                result = main()

            assert result == 0
            assert output_path.exists()
        finally:
            csv_path.unlink(missing_ok=True)
            config_path.unlink(missing_ok=True)

    def test_returns_1_when_classifier_unavailable(self, tmp_path):
        """main() returns 1 when classifier reports unavailable."""
        csv_path = _write_temp(MINIMAL_CSV, ".csv")
        config_path = _write_temp(MINIMAL_CONFIG_YAML, ".yaml")

        mock_classifier = MagicMock()
        mock_classifier.is_available.return_value = False

        try:
            with (
                patch("sys.argv", [
                    "prog",
                    "--input", str(csv_path),
                    "--config", str(config_path),
                    "--no-progress",
                ]),
                patch("src.main.RetryHandler") as mock_retry_cls,
            ):
                mock_retry_handler = MagicMock()
                mock_retry_handler.execute.return_value = mock_classifier
                mock_retry_cls.return_value = mock_retry_handler

                result = main()

            assert result == 1
        finally:
            csv_path.unlink(missing_ok=True)
            config_path.unlink(missing_ok=True)

    def test_returns_1_on_unexpected_exception(self, tmp_path):
        """main() returns 1 and logs on unexpected exceptions."""
        config_path = _write_temp(MINIMAL_CONFIG_YAML, ".yaml")

        try:
            with (
                patch("sys.argv", [
                    "prog",
                    "--input", str(tmp_path / "data.csv"),
                    "--config", str(config_path),
                ]),
                patch("src.main.load_config", side_effect=RuntimeError("unexpected")),
            ):
                result = main()
            assert result == 1
        finally:
            config_path.unlink(missing_ok=True)

    def test_default_output_path_derived_from_input(self, tmp_path):
        """Output path defaults to input_classified.csv when not specified."""
        from src.classifier.model import IntentClassificationResult

        csv_path = tmp_path / "queries.csv"
        csv_path.write_text(MINIMAL_CSV, encoding="utf-8")
        config_path = _write_temp(MINIMAL_CONFIG_YAML, ".yaml")

        fake_results = [
            IntentClassificationResult(
                query=q, labels=["informational"], scores=[0.80]
            )
            for q in ["how to tie a tie", "buy shoes"]
        ]
        mock_classifier = MagicMock()
        mock_classifier.classify_batch.return_value = fake_results
        mock_classifier.is_available.return_value = True

        expected_output = tmp_path / "queries_classified.csv"

        try:
            with (
                patch("sys.argv", [
                    "prog",
                    "--input", str(csv_path),
                    "--config", str(config_path),
                    "--no-progress",
                ]),
                patch("src.main.RetryHandler") as mock_retry_cls,
            ):
                mock_retry_handler = MagicMock()
                mock_retry_handler.execute.return_value = mock_classifier
                mock_retry_cls.return_value = mock_retry_handler

                result = main()

            assert result == 0
            assert expected_output.exists()
        finally:
            config_path.unlink(missing_ok=True)
