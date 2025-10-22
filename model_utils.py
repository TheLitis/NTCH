"""Utility helpers for loading and using the aggression detection model."""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Optional, Tuple

import joblib
import nltk
import numpy as np
from nltk.corpus import stopwords
from tensorflow import keras

LOGGER = logging.getLogger(__name__)

_MODEL: Optional[keras.Model] = None
_VECTORIZER = None
_LABEL_ENCODER = None

_PUNCTUATION_RE = re.compile(r"[^\w\s]")


def load_artifacts(
    model_path: str,
    vectorizer_path: str,
    label_encoder_path: Optional[str] = None,
) -> Tuple[keras.Model, object, Optional[object]]:
    """Load model, vectorizer, and optional label encoder from disk."""
    global _MODEL, _VECTORIZER, _LABEL_ENCODER

    LOGGER.info("Loading model from %s", model_path)
    _MODEL = keras.models.load_model(model_path)
    LOGGER.info("Loading vectorizer from %s", vectorizer_path)
    _VECTORIZER = joblib.load(vectorizer_path)

    if label_encoder_path:
        LOGGER.info("Loading label encoder from %s", label_encoder_path)
        _LABEL_ENCODER = joblib.load(label_encoder_path)
    else:
        _LABEL_ENCODER = None

    return _MODEL, _VECTORIZER, _LABEL_ENCODER


@lru_cache(maxsize=1)
def _get_stopwords() -> set[str]:
    """Return the cached set of Russian stopwords, downloading on demand."""
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        LOGGER.info("Downloading NLTK stopwords corpus")
        nltk.download("stopwords")
    return set(stopwords.words("russian"))


def preprocess_text(text: str) -> str:
    """Preprocess input text to match the training pipeline."""
    lowered = text.lower()
    no_punct = _PUNCTUATION_RE.sub(" ", lowered)
    tokens = no_punct.split()
    filtered_tokens = [token for token in tokens if token not in _get_stopwords()]
    return " ".join(filtered_tokens)


def _ensure_artifacts_loaded() -> None:
    if _MODEL is None or _VECTORIZER is None:
        raise RuntimeError("Model artifacts are not loaded. Call load_artifacts() once at startup.")


def get_vectorizer():
    """Expose the loaded vectorizer instance for diagnostic purposes."""
    _ensure_artifacts_loaded()
    return _VECTORIZER


def predict_is_aggressive(text: str) -> bool:
    """Predict whether the provided text is aggressive."""
    _ensure_artifacts_loaded()

    processed = preprocess_text(text)
    features = _VECTORIZER.transform([processed])

    if hasattr(features, "toarray"):
        features_input = features.toarray()
    else:
        features_input = np.asarray(features)

    try:
        raw_pred = _MODEL.predict(features_input, verbose=0)
    except TypeError:
        raw_pred = _MODEL.predict(features_input)

    probabilities = np.asarray(raw_pred)
    probabilities = np.squeeze(probabilities)

    if probabilities.ndim == 0:
        positive_score = float(probabilities)
    elif probabilities.ndim == 1 and probabilities.shape[0] > 1:
        if _LABEL_ENCODER is not None:
            aggressive_index = int(_LABEL_ENCODER.transform(["aggressive"])[0])
        else:
            aggressive_index = 1
        aggressive_index = min(max(aggressive_index, 0), probabilities.shape[0] - 1)
        positive_score = float(probabilities[aggressive_index])
    else:
        positive_score = float(probabilities[0])

    # Adjust the threshold here if you want to tighten/loosen moderation sensitivity.
    # For example, set THRESHOLD = 0.6 to reduce false positives.
    threshold = 0.5
    is_aggressive = positive_score >= threshold

    # If your LabelEncoder used a different mapping for the "aggressive" class, update
    # the `aggressive_index` resolution logic above accordingly (e.g. use 0 instead of 1).
    return is_aggressive
