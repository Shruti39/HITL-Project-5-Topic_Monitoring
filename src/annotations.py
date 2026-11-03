"""Annotation quality (HITL perspective 3): where do humans disagree about relevance?

Design (T010, requirements R5/R9)
---------------------------------
A defined subset of 30 records from the **TRAIN split only** (never the
reserved test set, R11) is presented to the human annotator in
``data/annotations/annotation_sheet.csv``. The sheet is **blind**: it shows
the model's suggestion (``model_says``, at the 0.5 threshold) but NOT the
historical T/A decision — those live in the separate key file
``data/annotations/annotation_key.csv`` and are read by the analysis code
only, *after* the annotations are done. This avoids anchoring the human on
the historical label, so the comparison (R9) stays meaningful.

The sheet's fill-in columns implement the brief's five human–AI interaction
modes (R5):

- ``your_decision``           include / exclude / unsure
- ``confidence``              1 (weak) .. 5 (strong)
- ``your_reason``             exclusion reasons / free text
- ``disagree_with_model``     disagreement resolution (vs. the system)
- ``reason_for_disagreement`` free text

The 30 records are stratified in three bands (terciles of the model's
probabilities on the train split, q1=0.293 / q2=0.367): the high band holds
5 historical passes (3 confident + 2 borderline), 4 near-miss excludes, and
the single train record where the model's 0.5-threshold decision contradicts
the history (rec 699, p=0.504); mid/low hold 10 band-edge excludes each.
Selection is fully deterministic (band edges by rank, no RNG), so the sheet
is reproducible from the gate model.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn.metrics import cohen_kappa_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SHEET_PATH = PROJECT_ROOT / "data" / "annotations" / "annotation_sheet.csv"
KEY_PATH = PROJECT_ROOT / "data" / "annotations" / "annotation_key.csv"
ALT_SHEET_PATH = PROJECT_ROOT / "data" / "annotations" / "annotation_sheet_annotator2.csv"

DECISIONS = ("include", "exclude", "unsure")


def _norm(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()


def load_sheet(path: Path = SHEET_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def load_key(path: Path = KEY_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def is_complete(sheet: pd.DataFrame) -> bool:
    """True when every row has a valid your_decision."""
    return bool(_norm(sheet["your_decision"]).isin(DECISIONS).all())


def status(sheet: pd.DataFrame) -> dict:
    """Design/completion summary for the sheet."""
    d = _norm(sheet["your_decision"])
    filled = d.isin(DECISIONS)
    return {
        "n": len(sheet),
        "n_filled": int(filled.sum()),
        "n_unsure": int((d == "unsure").sum()),
        "n_high": int((sheet["band"] == "high").sum()),
        "n_mid": int((sheet["band"] == "mid").sum()),
        "n_low": int((sheet["band"] == "low").sum()),
        "n_inc_model": int((sheet["model_says"] == "include").sum()),
        "n_exc_model": int((sheet["model_says"] == "exclude").sum()),
        "n_title_only": int((sheet["abstract"].fillna("").str.strip() == "").sum()),
    }


def agreement_vs_history(sheet: pd.DataFrame, key: pd.DataFrame) -> dict:
    """User decisions vs. the historical T/A decisions (R9).

    "unsure" answers are excluded from agreement/kappa and reported
    separately (kappa is defined on the two decision categories).
    """
    m = sheet.merge(key, on="record_id", how="inner")
    yours = _norm(m["your_decision"])
    hist = _norm(m["historical_decision"])
    n_unsure = int((yours == "unsure").sum())
    both = yours.isin(["include", "exclude"])
    a, h = yours[both], hist[both]
    agree = int((a == h).sum())
    n = int(len(a))
    return {
        "n": n,
        "n_unsure": n_unsure,
        "agreement": agree / n if n else float("nan"),
        "kappa": float(cohen_kappa_score(h, a)) if n else float("nan"),
        "confusion": {
            ("you: include", "hist: include"): int(((a == "include") & (h == "include")).sum()),
            ("you: include", "hist: exclude"): int(((a == "include") & (h == "exclude")).sum()),
            ("you: exclude", "hist: include"): int(((a == "exclude") & (h == "include")).sum()),
            ("you: exclude", "hist: exclude"): int(((a == "exclude") & (h == "exclude")).sum()),
        },
        "n_disagree": n - agree,
    }


def disagreement_catalogue(sheet: pd.DataFrame, key: pd.DataFrame) -> pd.DataFrame:
    """Rows where the user's include/exclude decision differs from history,
    with the user's recorded reasons (R5 disagreement resolution)."""
    m = sheet.merge(key, on="record_id", how="inner")
    yours = _norm(m["your_decision"])
    hist = _norm(m["historical_decision"])
    diff = (yours != hist) & yours.isin(["include", "exclude"])
    cols = ["record_id", "band", "model_p", "model_says", "historical_decision",
            "your_decision", "your_reason", "reason_for_disagreement", "title"]
    return m.loc[diff, cols].copy()


def model_vs_human(sheet: pd.DataFrame) -> dict:
    """User decisions vs. the model's 0.5-threshold suggestion (R5 mode 5)."""
    yours = _norm(sheet["your_decision"])
    decided = yours.isin(["include", "exclude"])
    n = int(decided.sum())
    ms = _norm(sheet["model_says"])
    agree = int((yours[decided] == ms[decided]).sum())
    rows = sheet.loc[decided & (yours != ms),
                     ["record_id", "model_p", "model_says", "your_decision",
                      "your_reason", "reason_for_disagreement"]].copy()
    return {"n": n, "n_unsure": int((yours == "unsure").sum()),
            "agree": agree, "n_disagree": n - agree, "rows": rows}


def confidence_summary(sheet: pd.DataFrame) -> pd.DataFrame:
    """Mean reported confidence per decision category (1–5 scale)."""
    d = _norm(sheet["your_decision"])
    df = pd.DataFrame({
        "your_decision": d,
        "confidence": pd.to_numeric(sheet["confidence"], errors="coerce"),
    })
    out = df.groupby("your_decision")["confidence"].agg(["count", "mean"]).reset_index()
    out.columns = ["your_decision", "n", "mean_confidence"]
    out["mean_confidence"] = out["mean_confidence"].round(2)
    return out


def inter_annotator(path_a: Path = SHEET_PATH, path_b: Path = ALT_SHEET_PATH) -> Optional[dict]:
    """Agreement + Cohen's κ between two annotators on shared record_ids.
    Returns None when the second sheet does not exist (optional subtask)."""
    if not Path(path_b).exists():
        return None
    a = pd.read_csv(path_a)
    b = pd.read_csv(path_b)
    m = a[["record_id", "your_decision"]].merge(
        b[["record_id", "your_decision"]], on="record_id", suffixes=("_a", "_b"))
    a_ = _norm(m["your_decision_a"])
    b_ = _norm(m["your_decision_b"])
    both = a_.isin(["include", "exclude"]) & b_.isin(["include", "exclude"])
    if not int(both.sum()):
        return None
    return {
        "n": int(both.sum()),
        "agreement": float((a_[both] == b_[both]).mean()),
        "kappa": float(cohen_kappa_score(a_[both], b_[both])),
    }
