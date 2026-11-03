"""Human–AI allocation (HITL perspective 5): what can be deprioritized?

Given the model's predicted relevance probability for each paper, the
allocation question is: which papers can be **confidently auto-excluded**
without human review, and which must the researcher read?

Method (calibration-robust)
---------------------------
Operate on the *ranking* of probabilities, not on absolute values. T007/T011
showed the class-weighted model's probabilities are miscalibrated (mean
p = 0.393 vs. base rate 0.192; see the reliability diagram in notebook 06).
So we auto-exclude the **bottom X% by predicted probability** (a quantile
threshold, which is invariant to monotone miscalibration).

Metrics per auto-exclusion fraction (evaluated on the validation split, R11):

- ``work_saved``: fraction of records the human no longer has to read.
- ``recall_retained``: fraction of truly relevant papers still sent to the human.
- ``missed_relevant``: how many relevant papers were auto-excluded (the cost).
- ``precision_autoexclude``: of the auto-excluded papers, the share that were
  genuinely irrelevant (safety of the automatic exclusion).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def _autoexcluded(labels: np.ndarray, probs: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k lowest-probability records (stable tie-break)."""
    if k <= 0:
        return np.array([], dtype=int)
    return np.argsort(probs, kind="stable")[:k]


def allocation_table(
    labels: np.ndarray,
    probs: np.ndarray,
    fractions: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
) -> pd.DataFrame:
    """Trade-off table: auto-exclude the bottom `fraction` of records by p."""
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=float)
    n, p = len(labels), int(labels.sum())
    rows = []
    for f in fractions:
        k = int(round(f * n))
        ae = _autoexcluded(labels, probs, k)
        missed = int(labels[ae].sum()) if k else 0
        rows.append({
            "auto_exclude": f,
            "n_autoexcluded": k,
            "work_saved": k / n,
            "missed_relevant": missed,
            "recall_retained": (p - missed) / p,
            "precision_autoexclude": (k - missed) / k if k else np.nan,
            "n_to_screen": n - k,
        })
    return pd.DataFrame(rows)


def allocation_curve(
    labels: np.ndarray, probs: np.ndarray, n_points: int = 200
) -> dict:
    """Dense trade-off curve for plotting (x = auto-exclusion fraction)."""
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=float)
    n, p = len(labels), int(labels.sum())
    fracs = np.linspace(0.0, 1.0, n_points)
    work = np.zeros(n_points)
    recall = np.ones(n_points)
    missed = np.zeros(n_points, dtype=int)
    for i, f in enumerate(fracs):
        k = int(round(f * n))
        if k:
            ae = _autoexcluded(labels, probs, k)
            missed[i] = int(labels[ae].sum())
        work[i] = k / n
        recall[i] = (p - missed[i]) / p
    return {"fraction": fracs, "work_saved": work,
            "recall_retained": recall, "missed_relevant": missed}


def best_for_recall_floor(
    labels: np.ndarray, probs: np.ndarray, recall_floor: float
) -> dict:
    """Largest auto-exclusion keeping recall >= `recall_floor`.

    Allowed misses = floor(P * (1 - recall_floor)); the loop grows the
    auto-excluded set (lowest p first) while no more than the allowed number
    of relevant records is included.
    """
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=float)
    n, p = len(labels), int(labels.sum())
    allowed = int(np.floor(p * (1.0 - recall_floor) + 1e-9))
    order = np.argsort(probs, kind="stable")
    y_sorted = labels[order]
    best = 0
    for k in range(1, n):
        if y_sorted[:k].sum() <= allowed:
            best = k
        else:
            break
    ae = _autoexcluded(labels, probs, best)
    missed = int(labels[ae].sum()) if best else 0
    return {
        "recall_floor": recall_floor,
        "allowed_misses": allowed,
        "n_autoexcluded": best,
        "auto_exclude_fraction": best / n,
        "work_saved": best / n,
        "recall_retained": (p - missed) / p,
        "missed_relevant": missed,
        "precision_autoexclude": (best - missed) / best if best else np.nan,
        "n_to_screen": n - best,
    }


def reliability(
    labels: np.ndarray, probs: np.ndarray, n_bins: int = 10
) -> pd.DataFrame:
    """Calibration check: mean predicted p vs. empirical positive rate per bin."""
    labels = np.asarray(labels)
    probs = np.asarray(probs, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        inb = (probs >= lo) & (probs < hi) if hi < 1.0 else (probs >= lo) & (probs <= hi)
        if inb.sum() > 0:
            rows.append({
                "p_bin": f"[{lo:.1f},{hi:.1f})",
                "n": int(inb.sum()),
                "mean_predicted": float(probs[inb].mean()),
                "empirical_rate": float(labels[inb].mean()),
            })
    return pd.DataFrame(rows)
