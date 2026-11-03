"""Screening-effort metrics for the HITL screening study.

Implements the evaluation framework of van de Schoot et al. (2021),
"An open source machine learning framework for efficient and transparent
systematic reviews" (ASReview), which is the standard for this field:

- **WSS@R** (Work Saved by Sampling / Screening at recall R): the fraction of
  records that can be *skipped* while still retrieving at least a fraction R of
  all relevant records.  WSS@95% and WSS@100% are the headline numbers (R7).
- **RRF@e** (Relevant References Found after effort e): the fraction of all
  relevant records found after screening the first e fraction of records
  (conventionally e = 10%).
- recall / precision at effort: full curves for trade-off analysis.

Convention: every function takes labels **already in screening order**
(index 0 = screened first). Callers produce that order from the model's
predicted probabilities (highest first).

Discipline note (R11/A4): these metrics are applied in notebook 02 to the
**validation** ranking only (strict discipline; small n caveat). The
full-dataset active-learning simulation (the field-standard WSS estimation)
is a separate analysis performed in T009, as approved.
"""
from __future__ import annotations

import numpy as np

DEFAULT_RECALL_LEVELS = (0.95, 1.00)
DEFAULT_EFFORT = 0.10


def wss_at(labels: np.ndarray, recall_level: float = 1.00) -> tuple[float, int]:
    """Work Saved by Screening at a given recall level.

    Parameters
    ----------
    labels : 0/1 array **in screening order** (index 0 screened first)
    recall_level : target recall (e.g., 0.95 or 1.00)

    Returns
    -------
    (wss, k)
        wss = 1 - k/n (fraction of records that could be skipped while still
        retrieving >= recall_level of all positives); k = number of records
        that must be screened to reach that recall.
    """
    labels = np.asarray(labels)
    n = len(labels)
    p = int(labels.sum())
    if p == 0:
        raise ValueError("No positive records; WSS undefined.")
    target = int(np.ceil(recall_level * p))
    # first screening position k where the cumulative positive count reaches `target`
    k = int(np.searchsorted(np.cumsum(labels), target, side="left") + 1)
    return 1.0 - k / n, k


def rrf_at(labels: np.ndarray, effort: float = DEFAULT_EFFORT) -> float:
    """Relevant References Found: share of all positives in the first `effort` fraction."""
    labels = np.asarray(labels)
    n = len(labels)
    p = int(labels.sum())
    if p == 0:
        raise ValueError("No positive records; RRF undefined.")
    k = max(1, int(effort * n))
    return float(labels[:k].sum()) / p


def recall_at_effort(labels: np.ndarray, efforts: np.ndarray) -> np.ndarray:
    """Recall (share of all positives found) after each effort fraction (0..1)."""
    labels = np.asarray(labels)
    n = len(labels)
    p = int(labels.sum())
    cum = np.cumsum(labels)
    return cum[np.maximum(1, (np.asarray(efforts) * n).astype(int)) - 1] / p


def precision_at_effort(labels: np.ndarray, efforts: np.ndarray) -> np.ndarray:
    """Precision (share of screened records that are positive) at each effort fraction."""
    labels = np.asarray(labels)
    n = len(labels)
    k = np.maximum(1, (np.asarray(efforts) * n).astype(int))
    return np.cumsum(labels)[k - 1] / k


def screening_order(labels, probs) -> np.ndarray:
    """Index order that screens highest predicted probability first (ties broken by index)."""
    probs = np.asarray(probs, dtype=float)
    return np.argsort(-probs, kind="stable")


def order_labels(labels, probs) -> np.ndarray:
    """Labels rearranged into model screening order (helper for the functions above)."""
    return np.asarray(labels)[screening_order(labels, probs)]


def random_baseline_stats(
    labels,
    n_random: int = 2000,
    seed: int = 42,
    recall_levels: tuple[float, ...] = DEFAULT_RECALL_LEVELS,
    effort: float = DEFAULT_EFFORT,
) -> dict:
    """Reference: the same metrics under uniformly random screening order.

    Returns means/stds over `n_random` random permutations (the null
    performance a researcher would get by screening in arbitrary order).
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    n = len(labels)
    acc = {f"wss@{r:.2f}": [] for r in recall_levels}
    acc["rrf@%.0f%%" % (effort * 100)] = []
    for _ in range(n_random):
        perm = rng.permutation(n)
        lab = labels[perm]
        for r in recall_levels:
            acc[f"wss@{r:.2f}"].append(wss_at(lab, r)[0])
        acc["rrf@%.0f%%" % (effort * 100)].append(rrf_at(lab, effort))
    return {
        k: (float(np.mean(v)), float(np.std(v))) for k, v in acc.items()
    }
