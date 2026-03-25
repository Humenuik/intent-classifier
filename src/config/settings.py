"""
Configuration management for the intent classifier.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import yaml


@dataclass
class ModelConfig:
    """Model configuration settings."""

    type: str = "facebook/bart-large-mnli"
    device: str = "cpu"
    cache_dir: str = "./models"


@dataclass
class ThresholdsConfig:
    """Intent confidence threshold settings."""

    default: float = 0.4
    informational: float = 0.4
    navigational: float = 0.5
    commercial: float = 0.4
    transactional: float = 0.45

    def get_threshold(self, intent: str) -> float:
        """Get threshold for specific intent type."""
        return getattr(self, intent, self.default)


@dataclass
class BatchProcessingConfig:
    """Batch processing configuration."""

    batch_size: int = 500
    max_workers: int = 4


@dataclass
class OutputConfig:
    """Output configuration settings."""

    format: str = "csv"
    append_to_source: bool = True
    database_export: bool = False


@dataclass
class RetryConfig:
    """Retry logic configuration."""

    max_attempts: int = 3
    base_delay: float = 1.0
    max_delay: float = 10.0


@dataclass
class LoggingConfig:
    """Logging configuration."""

    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str = "logs/intent_classifier.log"


@dataclass
class IntentClassifierConfig:
    """Main intent classifier configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    thresholds: ThresholdsConfig = field(default_factory=ThresholdsConfig)
    batch_processing: BatchProcessingConfig = field(
        default_factory=BatchProcessingConfig
    )
    output: OutputConfig = field(default_factory=OutputConfig)
    retry: RetryConfig = field(default_factory=RetryConfig)


@dataclass
class Config:
    """Root configuration object."""

    intent_classifier: IntentClassifierConfig = field(
        default_factory=IntentClassifierConfig
    )
    logging: LoggingConfig = field(default_factory=LoggingConfig)


def load_config(config_path: Optional[Path] = None) -> Config:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to config.yaml file. If None, uses default config.yaml in root.

    Returns:
        Config object with all settings.

    Raises:
        FileNotFoundError: If config file doesn't exist.
        yaml.YAMLError: If config file is invalid YAML.
    """
    if config_path is None:
        config_path = Path("config.yaml")

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config_data = yaml.safe_load(f)

    # Parse nested configuration
    config = Config()

    if "intent_classifier" in config_data:
        ic_data = config_data["intent_classifier"]

        # Model config
        if "model" in ic_data:
            config.intent_classifier.model = ModelConfig(**ic_data["model"])

        # Thresholds config
        if "thresholds" in ic_data:
            config.intent_classifier.thresholds = ThresholdsConfig(
                **ic_data["thresholds"]
            )

        # Batch processing config
        if "batch_processing" in ic_data:
            config.intent_classifier.batch_processing = BatchProcessingConfig(
                **ic_data["batch_processing"]
            )

        # Output config
        if "output" in ic_data:
            config.intent_classifier.output = OutputConfig(**ic_data["output"])

        # Retry config
        if "retry" in ic_data:
            config.intent_classifier.retry = RetryConfig(**ic_data["retry"])

    # Logging config
    if "logging" in config_data:
        config.logging = LoggingConfig(**config_data["logging"])

    return config


def setup_logging(config: Config) -> None:
    """
    Set up logging based on configuration.

    Args:
        config: Configuration object with logging settings.
    """
    import logging

    # Create logs directory if it doesn't exist
    log_file = Path(config.logging.file)
    log_file.parent.mkdir(parents=True, exist_ok=True)

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, config.logging.level),
        format=config.logging.format,
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(),
        ],
    )
