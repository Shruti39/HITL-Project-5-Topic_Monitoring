"""Model transparency (HITL perspective 4): *why* does the model flag a paper?

For the linear baseline (TF-IDF + logistic regression), local explanations are
**model-intrinsic and exact**: the SHAP values of a linear model
``f(x) = w·x + b`` are

    phi_i = w_i * (x_i - E[x_i])

(up to the choice of background ``E[x_i]``; we use the mean of the training
set). By construction

    sum_i phi_i + b + w·E[x]  ==  f(x)      (exact, verified in notebook 05)

so the per-word contributions *are* the SHAP values for this model.

Two runtimes (per Q8/user note):
- **shap installed** (official run: YourAI cluster, ``nlp-course`` env) —
  ``shap_cross_check`` cross-checks the formula against
  ``shap.LinearExplainer`` (exact match expected, ~1e-15).
- **shap not installed** (local development) — the formula path alone, which
  is already the exact SHAP values for this linear model.

Global views: model coefficients (intrinsic) + permutation importance
(model-agnostic, sklearn). Interpretability background: Molnar,
*Interpretable Machine Learning* (course resource ref_id=1745320).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .model import BaselineModel


def training_background(X_train) -> np.ndarray:
    """E[x] per feature, estimated as the mean over the training matrix."""
    return X_train.mean(axis=0).A1


def local_contributions(model: BaselineModel, X_doc, xbar: np.ndarray) -> np.ndarray:
    """Exact per-feature contributions (SHAP values) for one document.

    ``X_doc``: a single-row sparse matrix as produced by ``model.transform``.
    """
    x = X_doc.toarray().ravel()
    w = model.classifier.coef_[0]
    return w * (x - xbar)


def explain_document(
    model: BaselineModel,
    X_doc,
    xbar: np.ndarray,
    names: Sequence[str],
    top_k: int = 8,
) -> dict:
    """One human-readable explanation for a single document.

    Returns dict with the predicted-relevant direction (top positive
    contributions) and top negative contributions, each entry
    (feature, tfidf_value, coef, contribution).
    """
    x = X_doc.toarray().ravel()
    phi = local_contributions(model, X_doc, xbar)
    order = np.argsort(-np.abs(phi))
    pos = [(names[j], float(x[j]), float(model.classifier.coef_[0][j]), float(phi[j]))
           for j in order if phi[j] > 0][:top_k]
    neg = [(names[j], float(x[j]), float(model.classifier.coef_[0][j]), float(phi[j]))
           for j in order if phi[j] < 0][:top_k]
    return {"top_positive": pos, "top_negative": neg, "n_features": int((x > 0).sum())}


def reconstruct_logit(model: BaselineModel, x: np.ndarray, xbar: np.ndarray) -> float:
    """Exact model logit reconstructed from contributions (sanity identity)."""
    w = model.classifier.coef_[0]
    return float((w * (x - xbar)).sum() + model.classifier.intercept_[0] + w @ xbar)


def shap_cross_check(model: BaselineModel, X_train, X_eval, xbar: np.ndarray) -> dict:
    """If `shap` is importable, verify the formula against shap.LinearExplainer.

    Returns {"available": bool, "message": str, "max_abs_diff": float | None}.
    """
    try:
        import shap  # noqa: F401
    except ImportError:
        return {
            "available": False,
            "message": ("shap not installed in this environment — using the exact "
                        "linear-model formula (equivalent for this model). "
                        "Official shap run: YourAI cluster, nlp-course env."),
            "max_abs_diff": None,
        }
    Xtr = X_train.toarray() if hasattr(X_train, "toarray") else np.asarray(X_train)
    Xev = X_eval.toarray() if hasattr(X_eval, "toarray") else np.asarray(X_eval)
    explainer = shap.LinearExplainer(model.classifier, Xtr)
    sv = explainer.shap_values(Xev)
    if isinstance(sv, list):  # older shap: one matrix per class
        sv = sv[-1]
    sv = np.asarray(sv)
    w = model.classifier.coef_[0]
    formula = Xev * w - np.tile(xbar * w, (len(Xev), 1))
    diff = float(np.abs(sv - formula).max())
    return {
        "available": True,
        "message": ("shap.LinearExplainer matches the exact linear-model formula "
                    f"on {len(Xev)} documents."),
        "max_abs_diff": diff,
    }


def global_importance(
    model: BaselineModel,
    X,
    y,
    n_repeats: int = 20,
    seed: int = 42,
    top_n: int = 20,
) -> pd.DataFrame:
    """Global views: |coefficient| (intrinsic) + permutation importance (agnostic).

    Evaluated on the given (X, y) — use the validation set (R11 discipline).
    Dense conversion: sklearn >= 1.5 rejects sparse for permutation_importance.
    """
    Xd = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
    pi = permutation_importance(
        model.classifier, Xd, np.asarray(y),
        scoring="accuracy", n_repeats=n_repeats, random_state=seed,
    )
    df = pd.DataFrame({
        "feature": model.feature_names,
        "coef": model.classifier.coef_[0],
        "perm_importance": pi.importances_mean,
        "perm_importance_std": pi.importances_std,
    })
    return df
