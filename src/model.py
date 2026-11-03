"""Baseline model: TF-IDF + class-weighted logistic regression.

Implements the EXACT protocol of the course starter (``baseline.ipynb``), which
is required for the T007 reproduction gate (R12):

    val accuracy  ~= 0.875
    val macro F1  ~= 0.7875
    n features    = 12,589   (on the 600-row course file, 360-row training split)

Text convention
---------------
Models consume the prepared ``text`` column from ``src.data.prepare``:
title + ". " + abstract (title-only when the abstract is empty). This is
token-equivalent to the starter's expression, so feature counts and metrics
are directly comparable to the starter's recorded outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Starter's hyperparameters (do not change without updating the gate, R12).
STARTER_HYPERPARAMS = dict(
    ngram_range=(1, 2),
    min_df=2,
    max_features=20_000,
    sublinear_tf=True,
    class_weight="balanced",
    max_iter=1000,
    random_state=42,
)

# Starter's recorded validation results (reproduction gate, R12).
GATE_EXPECTED = dict(val_accuracy=0.875, val_macro_f1=0.7875, n_features=12_589)


@dataclass
class BaselineModel:
    """TF-IDF vectorizer + class-weighted logistic regression (starter protocol).

    Swappable per R4: any replacement model should expose the same interface
    (fit / predict / predict_proba / n_features / feature_names).
    """

    ngram_range: tuple[int, int] = STARTER_HYPERPARAMS["ngram_range"]
    min_df: int = STARTER_HYPERPARAMS["min_df"]
    max_features: int = STARTER_HYPERPARAMS["max_features"]
    sublinear_tf: bool = STARTER_HYPERPARAMS["sublinear_tf"]
    class_weight: str | None = STARTER_HYPERPARAMS["class_weight"]
    max_iter: int = STARTER_HYPERPARAMS["max_iter"]
    random_state: int = STARTER_HYPERPARAMS["random_state"]
    fitted: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_features=self.max_features,
            sublinear_tf=self.sublinear_tf,
        )
        self.classifier = LogisticRegression(
            class_weight=self.class_weight,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )

    def fit(self, texts: Sequence[str], y: Sequence[int] | pd.Series) -> "BaselineModel":
        X = self.vectorizer.fit_transform(list(texts))
        self.classifier.fit(X, np.asarray(y))
        self.fitted = True
        return self

    def transform(self, texts: Sequence[str]):
        if not self.fitted:
            raise RuntimeError("Model not fitted yet.")
        return self.vectorizer.transform(list(texts))

    def predict(self, texts: Sequence[str]) -> np.ndarray:
        return self.classifier.predict(self.transform(texts))

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Probability of the positive class (label = 1, T/A passed)."""
        return self.classifier.predict_proba(self.transform(texts))[:, 1]

    @property
    def n_features(self) -> int:
        return len(self.vectorizer.get_feature_names_out())

    @property
    def feature_names(self) -> list[str]:
        return list(self.vectorizer.get_feature_names_out())

    def feature_coefs(self) -> pd.Series:
        """Model-intrinsic global importance: LR coefficients aligned to features."""
        if not self.fitted:
            raise RuntimeError("Model not fitted yet.")
        return pd.Series(
            self.classifier.coef_[0], index=self.feature_names
        ).sort_values(key=abs, ascending=False)


def train_baseline(splits) -> BaselineModel:
    """Fit the baseline on the training split only (R11 discipline)."""
    model = BaselineModel()
    model.fit(splits.train["text"], splits.train["label"])
    return model
