"""
Unit tests for intent definitions.
"""

from src.classifier.intents import (
    IntentType,
    get_default_thresholds,
    get_intent_hypotheses,
    get_intent_labels,
)


def test_intent_type_values():
    """Test that IntentType enum has correct values."""
    assert IntentType.INFORMATIONAL.value == "informational"
    assert IntentType.NAVIGATIONAL.value == "navigational"
    assert IntentType.COMMERCIAL.value == "commercial"
    assert IntentType.TRANSACTIONAL.value == "transactional"


def test_intent_type_descriptions():
    """Test that all intents have descriptions."""
    for intent in IntentType:
        assert isinstance(intent.description, str)
        assert len(intent.description) > 0


def test_intent_type_hypotheses():
    """Test that all intents have hypotheses."""
    for intent in IntentType:
        assert isinstance(intent.hypothesis, str)
        assert len(intent.hypothesis) > 0


def test_get_intent_labels():
    """Test getting list of intent labels."""
    labels = get_intent_labels()
    assert len(labels) == 4
    assert "informational" in labels
    assert "navigational" in labels
    assert "commercial" in labels
    assert "transactional" in labels


def test_get_intent_hypotheses():
    """Test getting list of hypotheses."""
    hypotheses = get_intent_hypotheses()
    assert len(hypotheses) == 4
    for hypothesis in hypotheses:
        assert isinstance(hypothesis, str)
        assert len(hypothesis) > 0


def test_get_default_thresholds():
    """Test getting default thresholds."""
    thresholds = get_default_thresholds()
    assert len(thresholds) == 4
    assert "informational" in thresholds
    assert "navigational" in thresholds
    assert "commercial" in thresholds
    assert "transactional" in thresholds

    # Check threshold values are reasonable
    for threshold in thresholds.values():
        assert 0.0 <= threshold <= 1.0
