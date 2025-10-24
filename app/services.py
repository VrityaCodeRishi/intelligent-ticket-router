import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


class TicketClassifier:
    """Lazy-loading wrapper around the trained routing model."""

    def __init__(self, base_dir: Path):
        models_dir = base_dir / "models"
        self._config = self._load_pickle(models_dir / "config.pkl")
        self._tokenizer = self._load_pickle(models_dir / "tokenizer.pkl")
        self._label_encoder = self._load_pickle(models_dir / "label_encoder.pkl")
        self._model = load_model(models_dir / "best_model.h5")

    @staticmethod
    def _load_pickle(path: Path):
        import pickle

        with path.open("rb") as fh:
            return pickle.load(fh)

    @staticmethod
    def clean_text(text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def predict(self, ticket_text: str) -> Tuple[str, float, Dict[str, float]]:
        cleaned = self.clean_text(ticket_text)
        sequence = self._tokenizer.texts_to_sequences([cleaned])
        padded = pad_sequences(
            sequence,
            maxlen=self._config["max_len"],
            padding="post",
            truncating="post",
        )

        probabilities = self._model.predict(padded, verbose=0)[0]
        predicted_idx = int(np.argmax(probabilities))
        predicted_team = self._label_encoder.inverse_transform([predicted_idx])[0]
        confidence = float(probabilities[predicted_idx] * 100)
        probabilities_dict = {
            team: float(prob * 100)
            for team, prob in zip(self._label_encoder.classes_, probabilities)
        }

        return predicted_team, confidence, probabilities_dict

    def predict_batch(self, arrays: np.ndarray) -> np.ndarray:
        """Return probability distributions for a batch of padded sequences."""
        return self._model.predict(arrays, verbose=0)

    @property
    def label_classes(self) -> np.ndarray:
        return self._label_encoder.classes_

    @property
    def config(self) -> dict:
        return self._config


@lru_cache(maxsize=1)
def get_classifier() -> TicketClassifier:
    base_dir = Path(__file__).resolve().parents[1]
    return TicketClassifier(base_dir)


def format_probabilities(probabilities: Dict[str, float]) -> List[Dict[str, float]]:
    return [
        {"team": team, "probability": round(prob, 2)}
        for team, prob in sorted(probabilities.items(), key=lambda item: item[1], reverse=True)
    ]


def serialize_probabilities(probabilities: Dict[str, float]) -> str:
    return json.dumps(probabilities)


def deserialize_probabilities(payload: str) -> Dict[str, float]:
    try:
        data = json.loads(payload)
        return {team: float(prob) for team, prob in data.items()}
    except (json.JSONDecodeError, TypeError):
        return {}
