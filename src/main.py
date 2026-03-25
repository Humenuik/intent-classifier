"""
Main CLI entry point for Intent Classifier.
"""

import argparse
import logging
import sys
from pathlib import Path

from src.classifier.model import IntentClassifier
from src.classifier.processor import IntentClassificationProcessor
from src.config.settings import load_config, setup_logging
from src.data.loader import QueryDataLoader
from src.data.writer import ClassificationWriter
from src.utils.retry import RetryHandler

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Intent Classifier for GSC Query Data",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=Path("data/data.csv"),
        help="Path to input CSV file with query data",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Path to output CSV file (default: input_classified.csv)",
    )

    parser.add_argument(
        "--config",
        "-c",
        type=Path,
        default=Path("config.yaml"),
        help="Path to configuration YAML file",
    )

    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable progress bar during processing",
    )

    return parser.parse_args()


def main() -> int:
    """
    Main execution function.

    Returns:
        Exit code (0 for success, 1 for failure).
    """
    args = parse_args()

    # Determine output path
    if args.output is None:
        output_path = args.input.parent / f"{args.input.stem}_classified.csv"
    else:
        output_path = args.output

    try:
        # Validate config file exists before loading
        if not args.config.exists():
            logger.error(
                f"Configuration file not found: {args.config}\n"
                f"Create a config.yaml or specify one with --config path/to/config.yaml"
            )
            return 1

        # Load configuration
        logger.info("Loading configuration...")
        config = load_config(args.config)
        setup_logging(config)

        # Validate CUDA availability when GPU is configured
        if config.intent_classifier.model.device == "cuda":
            import torch

            if not torch.cuda.is_available():
                logger.error(
                    "CUDA device configured but not available.\n"
                    "Either:\n"
                    "  1. Install PyTorch with CUDA: "
                    "pip install torch torchvision --index-url "
                    "https://download.pytorch.org/whl/cu129\n"
                    "  2. Or set device to 'cpu' in config.yaml"
                )
                return 1

        logger.info("=" * 60)
        logger.info("INTENT CLASSIFIER - GSC Query Analysis")
        logger.info("=" * 60)
        logger.info(f"Input file: {args.input}")
        logger.info(f"Output file: {output_path}")
        logger.info(f"Config file: {args.config}")
        logger.info(f"Model: {config.intent_classifier.model.type}")
        logger.info(f"Device: {config.intent_classifier.model.device}")
        logger.info(
            f"Batch size: {config.intent_classifier.batch_processing.batch_size}"
        )
        logger.info("=" * 60)

        # Validate input file exists
        if not args.input.exists():
            logger.error(
                f"Input CSV file not found: {args.input}\n"
                f"Provide a valid path with --input path/to/data.csv"
            )
            return 1

        # Load data
        logger.info("Loading query data...")
        data_loader = QueryDataLoader(args.input)
        data_loader.load()
        queries = data_loader.get_queries()
        original_data = data_loader.get_dataframe()

        logger.info(f"Loaded {len(queries)} queries")

        # Initialize classifier with retry logic
        logger.info("Initializing classifier...")
        retry_handler = RetryHandler(
            max_attempts=config.intent_classifier.retry.max_attempts,
            base_delay=config.intent_classifier.retry.base_delay,
            max_delay=config.intent_classifier.retry.max_delay,
        )

        classifier = retry_handler.execute(
            IntentClassifier,
            config.intent_classifier.model,
            exceptions=(RuntimeError, OSError),
        )

        if not classifier.is_available():
            logger.error("Classifier failed to initialize")
            return 1

        # Process queries
        logger.info("Starting classification...")
        processor = IntentClassificationProcessor(classifier, config)
        classification_results = processor.process_queries(
            queries, show_progress=not args.no_progress
        )

        # Write results
        logger.info("Writing results...")
        writer = ClassificationWriter(
            output_path,
            append_to_source=config.intent_classifier.output.append_to_source,
        )
        writer.write(original_data, classification_results)

        logger.info("=" * 60)
        logger.info("CLASSIFICATION COMPLETE")
        logger.info(f"Results written to: {output_path}")
        logger.info("=" * 60)

        return 0

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return 1

    except ValueError as e:
        logger.error(f"Invalid data or configuration: {e}")
        return 1

    except Exception as e:
        logger.exception(f"Unexpected error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
