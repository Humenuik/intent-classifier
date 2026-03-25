"""
Unit tests for configuration management.
"""

import tempfile
from pathlib import Path

import pytest

from src.config.settings import (
    Config,
    IntentClassifierConfig,
    ModelConfig,
    ThresholdsConfig,
    load_config,
)


def test_model_config_defaults():
    """Test ModelConfig default values."""
    config = ModelConfig()
    assert config.type == "facebook/bart-large-mnli"
    assert config.device == "cpu"
    assert config.cache_dir == "./models"


def test_thresholds_config_defaults():
    """Test ThresholdsConfig default values."""
    config = ThresholdsConfig()
    assert config.default == 0.4
    assert config.informational == 0.4
    assert config.navigational == 0.5
    assert config.commercial == 0.4
    assert config.transactional == 0.45


def test_thresholds_config_get_threshold():
    """Test getting threshold for specific intent."""
    config = ThresholdsConfig()
    assert config.get_threshold("informational") == 0.4
    assert config.get_threshold("navigational") == 0.5
    assert config.get_threshold("unknown") == 0.4  # fallback to default


def test_load_config_file_not_found():
    """Test loading config with non-existent file."""
    with pytest.raises(FileNotFoundError):
        load_config(Path("nonexistent.yaml"))


def test_load_config_valid():
    """Test loading valid config file."""
    yaml_content = """
intent_classifier:
  model:
    type: "test-model"
    device: "cuda"
  thresholds:
    default: 0.5
logging:
  level: "DEBUG"
"""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        temp_path = Path(f.name)

    try:
        config = load_config(temp_path)
        assert config.intent_classifier.model.type == "test-model"
        assert config.intent_classifier.model.device == "cuda"
        assert config.intent_classifier.thresholds.default == 0.5
        assert config.logging.level == "DEBUG"
    finally:
        temp_path.unlink()


def test_config_defaults():
    """Test Config with default values."""
    config = Config()
    assert isinstance(config.intent_classifier, IntentClassifierConfig)
    assert isinstance(config.intent_classifier.model, ModelConfig)
    assert isinstance(config.intent_classifier.thresholds, ThresholdsConfig)
