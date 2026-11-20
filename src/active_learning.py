"""Active-learning screening simulation (HITL perspectives 1 & 2).

Simulates the human screening loop in which a researcher, supported by a
model, decides *which paper to screen next* while the model learns from
every human decision. Historical screening labels act as the **proxy
human** (ASReview simulation approach; van de Schoot et al. 2021).

**Scope (approved A4):** this is a *simulation analysis* on the full
600-row labeled set — it studies the screening *workflow*, not the final
model. The final deliverable model keeps the course starter protocol
(R11/R12, notebook 02); nothing here selects it.

Design
------
- **Seeds:** ``n_start`` random positives + ``n_start`` random negatives —
  the researcher's prior knowledge (known relevant papers + a matching
  number of judged-irrelevant ones). Total starting labels = 2 × n_start.
- **Fixed, label-free feature space:** the TF-IDF vocabulary/IDF is fit
  once on *all* documents. A vocabulary carries no labels, so this does
  not leak outcome information; it only keeps the feature space stable
  across rounds and makes the per-round refit fast (ASReview's
  simulation mode likewise works on a fixed dataset). Each round refits
  **only** the class-weighted logistic regression on the currently
  labeled records — exactly what a live system would do as the human
  screens.
- **Query strategies** (which next record to send to the human):
  - ``uncertainty``: unlabeled record with predicted probability closest
    to 0.5 (the record the model is least sure about);
  - ``certainty``: unlabeled record with the highest predicted
    probability (the record the model most wants to confirm);
  - ``random``: uniform over the unlabeled (reference);
  - ``mixed``: alternate uncertainty (even rounds) / certainty (odd
    rounds) — ASReview's "mixed sampling".
- **Loop:** runs until every record has been labeled; after each round
  the current model ranks the remaining unlabeled records, and the WSS is
  computed over [records screened so far, in query order] + [remainder in
  model order]. This yields the per-round WSS learning curve and the
  final screening order.

Deterministic for a given ``seed``.

Extension for Project Deliverable 1 (Active Learning)
-----------------------------------------------------
Two geometric strategies from Lab 04, computed on the same TF-IDF space
(rows are L2-normalised, so a dot product is a cosine similarity):

  - ``novelty`` (diversity-based): unlabeled record whose most similar
    labeled record is least similar, i.e. ``argmax 1 - max_j cos(x, l_j)``.
    With one query per round this is identical to Lab 04's farthest-first
    batch construction.
  - ``representative`` (representativeness-based): Lab 04's relative
    representativeness, ``mean cos(x, other pool records) - mean cos(x,
    labeled records)`` — records typical of what is still unlabeled but
    under-represented in what is already labeled.

Optional held-out evaluation: if ``eval_df`` is given, every round also
records the current model's macro-F1 and WSS@95 on that data (e.g. the
validation split). Pass the *training split* as ``df`` so that validation
and test records never enter the acquisition pool or the vocabulary.
Without ``eval_df`` the function behaves exactly as before (notebook 04).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from .evaluate import order_labels, wss_at

# Strategies of the original screening study (notebook 04).
STRATEGIES = ("uncertainty", "certainty", "random", "mixed")
# The four strategy families required by Project Deliverable 1.
REQUIRED_STRATEGIES = ("random", "uncertainty", "novelty", "representative")
ALL_STRATEGIES = STRATEGIES + ("novelty", "representative")


@dataclass
class ScreeningResult:
    """Outcome of one simulated screening run."""

    strategy: str
    n_start: int
    seed: int
    order: np.ndarray                 # final screening order (row indices)
    wss_curve_95: np.ndarray          # per round (after each labeling)
    wss_curve_100: np.ndarray
    recall_curve: np.ndarray          # cumulative share of positives found
    total_positives: int
    query_log: list[dict] = field(default_factory=list)

    @property
    def rounds(self) -> int:
        return len(self.order)

    @property
    def wss_final_95(self) -> float:
        return float(self.wss_curve_95[-1])

    @property
    def wss_final_100(self) -> float:
        return float(self.wss_curve_100[-1])

    @property
    def found_per_round(self) -> np.ndarray:
        return np.diff(
            np.concatenate([[0], np.round(self.recall_curve * self.total_positives)])
        )

    def rounds_to_recall(self, level: float) -> int:
        """Screening position (1-based, incl. seeds) at which cumulative recall
        first reached `level` (-1 if never).

        Curve entry i (1-based) corresponds to query_order length
        ``i + 2*n_start - 1`` (the first entry covers the 2*n_start seeds).
        """
        target = int(np.ceil(level * self.total_positives))
        hit = np.where(self.found_per_round.cumsum() >= target)[0]
        return int(hit[0]) + 2 * self.n_start if len(hit) else -1


def _make_vectorizer() -> TfidfVectorizer:
    """Starter's TF-IDF params; vocabulary fit on all documents (label-free)."""
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=20_000,
        sublinear_tf=True,
    )


def _novelty_scores(X_pool, X_labeled) -> np.ndarray:
    """Diversity (Lab 04 novelty): 1 - cosine similarity to the nearest
    labeled record. Higher = farther from everything labeled so far."""
    nearest = np.asarray((X_pool @ X_labeled.T).max(axis=1).todense()).ravel()
    return 1.0 - nearest


def _representativeness_scores(X_pool, X_labeled) -> np.ndarray:
    """Representativeness (Lab 04 relative representativeness):
    mean cosine to the *other* unlabeled records minus mean cosine to the
    labeled records. Self-similarity is removed exactly (squared row norm,
    i.e. 1 for non-empty TF-IDF rows, 0 for empty ones)."""
    n = X_pool.shape[0]
    if n == 1:
        return np.zeros(1)
    pool_sum = np.asarray(X_pool.sum(axis=0)).ravel()
    self_sim = np.asarray(X_pool.multiply(X_pool).sum(axis=1)).ravel()
    pool_support = (X_pool @ pool_sum - self_sim) / (n - 1)
    labeled_mean = np.asarray(X_labeled.mean(axis=0)).ravel()
    labeled_support = X_pool @ labeled_mean
    return np.asarray(pool_support - labeled_support).ravel()


def run_screening_simulation(
    df: pd.DataFrame,
    strategy: str = "uncertainty",
    n_start: int = 5,
    seed: int = 42,
    text_col: str = "text",
    label_col: str = "label",
    eval_df: Optional[pd.DataFrame] = None,
) -> ScreeningResult:
    """Run one full simulated screening loop over ``df`` (all rows labeled
    by the end). Deterministic for a given ``seed``.

    ``df`` is the acquisition pool (labels revealed only when queried, except
    for the stratified seed set). ``eval_df`` (optional) is held-out data that
    is scored after every round but never queried."""
    if strategy not in ALL_STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; use one of {ALL_STRATEGIES}.")

    rng = np.random.default_rng(seed)
    n = len(df)
    labels = df[label_col].to_numpy(dtype=int)
    total_positives = int(labels.sum())
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]

    # --- seeds: n_start random positives + n_start random negatives --------
    seed_pos = rng.choice(pos_idx, size=min(n_start, len(pos_idx)), replace=False)
    seed_neg = rng.choice(neg_idx, size=min(n_start, len(neg_idx)), replace=False)
    query_order: list[int] = list(np.concatenate([seed_pos, seed_neg]).tolist())
    labeled = set(query_order)
    found = int(labels[np.array(query_order)].sum())

    # --- fixed label-free feature space -------------------------------------
    vectorizer = _make_vectorizer()
    X_all = vectorizer.fit_transform(df[text_col].fillna(""))
    if eval_df is not None:
        X_eval = vectorizer.transform(eval_df[text_col].fillna(""))
        y_eval = eval_df[label_col].to_numpy(dtype=int)

    def fit_current() -> LogisticRegression:
        lab = labels[np.array(query_order)]
        model = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=seed
        )
        model.fit(X_all[list(query_order)], lab)
        return model

    def wss_now(model: LogisticRegression) -> tuple[float, float]:
        """WSS@95 / WSS@100 over [screened in order] + [remainder ranked]."""
        remaining = [i for i in range(n) if i not in labeled]
        if remaining:
            p = model.predict_proba(X_all[remaining])[:, 1]
            ranked = [remaining[j] for j in np.argsort(-p, kind="stable")]
        else:
            ranked = []
        lab_order = labels[np.array(query_order + ranked)]
        return wss_at(lab_order, 0.95)[0], wss_at(lab_order, 1.00)[0]

    wss95: list[float] = []
    wss100: list[float] = []
    recall: list[float] = []
    log: list[dict] = []

    def record(model: LogisticRegression, entry: dict):
        w, w100 = wss_now(model)
        wss95.append(w)
        wss100.append(w100)
        recall.append(found / total_positives)
        entry.update(n_labeled=len(query_order), wss95=w, wss100=w100,
                     recall=found / total_positives)
        if eval_df is not None:
            p_eval = model.predict_proba(X_eval)[:, 1]
            entry.update(
                eval_macro_f1=f1_score(y_eval, (p_eval >= 0.5).astype(int),
                                       average="macro"),
                eval_wss95=wss_at(order_labels(y_eval, p_eval), 0.95)[0],
            )
        log.append(entry)

    model = fit_current()
    record(model, {"round": len(query_order), "record_id": None,
                   "tag": "seeds", "p_at_query": None, "true_label": None})

    # --- main loop ------------------------------------------------------------
    round_no = 0
    while len(query_order) < n:
        round_no += 1
        remaining = [i for i in range(n) if i not in labeled]
        p = model.predict_proba(X_all[remaining])[:, 1]

        if strategy == "random":
            choice = int(rng.choice(len(remaining)))
            used = "random"
        elif strategy == "uncertainty":
            choice = int(np.argmin(np.abs(p - 0.5)))
            used = "uncertainty"
        elif strategy == "certainty":
            choice = int(np.argmax(p))
            used = "certainty"
        elif strategy == "novelty":
            choice = int(np.argmax(_novelty_scores(X_all[remaining],
                                                   X_all[query_order])))
            used = "novelty"
        elif strategy == "representative":
            choice = int(np.argmax(_representativeness_scores(
                X_all[remaining], X_all[query_order])))
            used = "representative"
        else:  # mixed: even rounds -> uncertainty, odd -> certainty
            if round_no % 2 == 0:
                choice = int(np.argmin(np.abs(p - 0.5)))
                used = "mixed->uncertainty"
            else:
                choice = int(np.argmax(p))
                used = "mixed->certainty"

        idx = remaining[choice]
        labeled.add(idx)
        query_order.append(idx)
        found += int(labels[idx] == 1)

        model = fit_current()
        record(model, {"round": len(query_order),
                       "record_id": int(df.iloc[idx]["record_id"]),
                       "tag": used, "p_at_query": float(p[choice]),
                       "true_label": int(labels[idx])})

    return ScreeningResult(
        strategy=strategy, n_start=n_start, seed=seed,
        order=np.array(query_order, dtype=int),
        wss_curve_95=np.array(wss95), wss_curve_100=np.array(wss100),
        recall_curve=np.array(recall),
        total_positives=total_positives, query_log=log,
    )


def compare_strategies(
    df: pd.DataFrame,
    strategies: Sequence[str] = STRATEGIES,
    n_starts: Sequence[int] = (1, 5, 10),
    seed: int = 42,
    text_col: str = "text",
    label_col: str = "label",
) -> pd.DataFrame:
    """Run all (strategy, n_start) configurations and summarize."""
    rows = []
    for strat in strategies:
        for ns in n_starts:
            res = run_screening_simulation(
                df, strategy=strat, n_start=ns, seed=seed,
                text_col=text_col, label_col=label_col,
            )
            rows.append({
                "strategy": strat,
                "n_start": ns,
                "WSS@95 (final)": res.wss_final_95,
                "WSS@100 (final)": res.wss_final_100,
                "rounds to 95% recall": res.rounds_to_recall(0.95),
                "rounds to 100% recall": res.rounds_to_recall(1.00),
            })
    return pd.DataFrame(rows)
