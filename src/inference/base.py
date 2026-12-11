"""Shared inference contract implemented by M2, M3, and M4 predictors and consumed by M5."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class PredictionResult:
    """Standardized structured output for a single input sentence."""

    raw_text: str
    tokens: List[str]
    lid_tags: List[str]
    normalized_text: str
    sentiment: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_text": self.raw_text,
            "tokens": self.tokens,
            "lid_tags": self.lid_tags,
            "normalized_text": self.normalized_text,
            "sentiment": self.sentiment,
            "metadata": self.metadata or {},
        }


class BasePredictor(ABC):
    """Abstract interface that ScratchPredictor, HFPredictor, and MultitaskPredictor must implement."""

    model_name: str = "base"

    @abstractmethod
    def predict_tokens(self, tokens: List[str]) -> List[str]:
        """Predict one LID tag ('AR', 'EN', 'OTHER_NE') per input token."""

    def predict_sentiment(self, text: str) -> Optional[str]:
        """Predict sentence sentiment ('Positive', 'Negative', 'Neutral') if supported."""
        return None

    @abstractmethod
    def predict(self, text: str) -> PredictionResult:
        """Run end-to-end prediction on raw text and return a PredictionResult."""
