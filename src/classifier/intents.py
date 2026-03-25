"""
Intent definitions and classifications for search queries.
"""

from enum import Enum
from typing import Dict


class IntentType(Enum):
    """Search intent categories based on user behavior."""

    INFORMATIONAL = "informational"
    NAVIGATIONAL = "navigational"
    COMMERCIAL = "commercial"
    TRANSACTIONAL = "transactional"

    @property
    def description(self) -> str:
        """Get human-readable description of the intent."""
        descriptions = {
            IntentType.INFORMATIONAL: "User seeks knowledge or answers",
            IntentType.NAVIGATIONAL: "User seeks specific website or page",
            IntentType.COMMERCIAL: "User researching products or services",
            IntentType.TRANSACTIONAL: "User ready to take action",
        }
        return descriptions[self]

    @property
    def hypothesis(self) -> str:
        """Get zero-shot classification hypothesis template."""
        hypotheses = {
            IntentType.INFORMATIONAL: "This search query is asking for information or knowledge.",
            IntentType.NAVIGATIONAL: "This search query is looking for a specific website or page.",
            IntentType.COMMERCIAL: (
                "This search query is researching products, services, or comparing options."
            ),
            IntentType.TRANSACTIONAL: (
                "This search query shows intent to buy, subscribe, or take action."
            ),
        }
        return hypotheses[self]


def get_intent_labels() -> list[str]:
    """Get list of all intent labels for classification."""
    return [intent.value for intent in IntentType]


def get_intent_hypotheses() -> list[str]:
    """Get list of hypotheses for zero-shot classification."""
    return [intent.hypothesis for intent in IntentType]


def get_default_thresholds() -> Dict[str, float]:
    """Get default confidence thresholds for each intent type."""
    return {
        IntentType.INFORMATIONAL.value: 0.4,
        IntentType.NAVIGATIONAL.value: 0.5,
        IntentType.COMMERCIAL.value: 0.4,
        IntentType.TRANSACTIONAL.value: 0.45,
    }
