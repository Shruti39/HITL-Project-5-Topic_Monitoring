"""Deliverable 2: parse Label Studio annotations and evaluate their quality.

The annotation task is defined in ``annotation/annotation_specification.md`` and
implemented in Label Studio with ``annotation/label_studio/labeling_config.xml``.
Each team member annotates the same 30 records, which gives 3 overlapping
judgements per record. This module reads the **raw JSON export** of the Label
Studio project (Data Manager -> Export -> JSON). It provides:

* ``load_export``       one row per (record, annotator) judgement
* agreement             raw pairwise agreement, Cohen's kappa per annotator
                        pair, Fleiss' kappa, Krippendorff's alpha (nominal)
* ``disagreements``     items without a unanimous decision, with the reasons given
* ``reason_disagreement`` same decision, different exclusion reason
* quality checks        gold (control) items, completeness and consistency
                        rules, speed, straight-lining
* aggregation           majority vote, confidence-weighted vote,
                        reliability-weighted vote, "any include" screening rule

The historical title/abstract decisions are the reference
(``annotation/label_studio/reference.csv``). They are never shown to the
annotators. They are one reviewer cohort's judgement, not ground truth.
"""
from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = PROJECT_ROOT / "annotation"
EXPORT_PATH = ANN_DIR / "export" / "label_studio_export.json"
EXPORT_DIR = ANN_DIR / "export" / "per_annotator"   # alternative: one export per person
REFERENCE_PATH = ANN_DIR / "label_studio" / "reference.csv"
ANNOTATORS_PATH = ANN_DIR / "annotators.csv"

DECISIONS = ("include", "exclude", "unsure")
BINARY = ("include", "exclude")

# Control names in labeling_config.xml
DECISION_CTRL = "decision"
REASON_CTRL = "exclusion_reason"
CONFIDENCE_CTRL = "confidence"
NOTES_CTRL = "notes"

# Quality-check thresholds (documented in the specification, section 7)
MIN_SECONDS_WITH_ABSTRACT = 15.0   # faster than this cannot be a real read
MIN_SECONDS_TITLE_ONLY = 4.0
GOLD_PASS_THRESHOLD = 0.75         # share of gold items an annotator must get right


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _annotator_id(completed_by) -> str:
    """Label Studio writes ``completed_by`` as an int id or as a dict."""
    if isinstance(completed_by, dict):
        completed_by = completed_by.get("id", completed_by.get("email", "unknown"))
    return f"annotator_{completed_by}"


def _parse_result(result: list) -> dict:
    out = {"decision": None, "exclusion_reason": None,
           "confidence": np.nan, "notes": ""}
    for r in result or []:
        name, value, typ = r.get("from_name"), r.get("value", {}), r.get("type")
        if name == DECISION_CTRL and typ == "choices":
            ch = value.get("choices") or []
            out["decision"] = ch[0].strip().lower() if ch else None
        elif name == REASON_CTRL and typ == "choices":
            ch = value.get("choices") or []
            out["exclusion_reason"] = ch[0] if ch else None
        elif name == CONFIDENCE_CTRL and typ == "rating":
            out["confidence"] = float(value.get("rating", np.nan))
        elif name == NOTES_CTRL and typ == "textarea":
            out["notes"] = " ".join(value.get("text") or []).strip()
    return out


def _load_one(path: Path, prefix: str = "") -> list:
    tasks = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(tasks, list):
        raise ValueError(f"{path}: expected the raw JSON export (a list of tasks), "
                         "not JSON-MIN or CSV.")
    rows = []
    for t in tasks:
        data = t.get("data", {})
        for a in t.get("annotations") or []:
            parsed = _parse_result(a.get("result"))
            if a.get("was_cancelled"):
                parsed["decision"] = "skipped"
            rows.append({
                "task_id": t.get("id"),
                "record_id": int(data.get("record_id")),
                "title": data.get("title", ""),
                "title_only": bool(data.get("title_only", False)),
                "annotator": prefix + _annotator_id(a.get("completed_by")),
                "lead_time": float(a.get("lead_time") or np.nan),
                "created_at": a.get("created_at"),
                **parsed,
            })
    return rows


def load_export(path: Path | str = EXPORT_PATH,
                annotators_path: Path | str = ANNOTATORS_PATH) -> pd.DataFrame:
    """Raw Label Studio JSON export -> one row per submitted judgement.

    ``path`` is one export file (one shared Label Studio instance), or a
    folder of export files (each annotator ran their own instance). In the
    folder case annotator ids are prefixed with the file name, because every
    instance numbers its users from 1.

    Cancelled (skipped) annotations are kept with ``decision = "skipped"`` so
    they can be counted, but they are left out of the agreement figures.
    If an annotator submitted the same task twice, only the latest is kept.
    """
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.json"))
        rows = [r for f in files for r in _load_one(f, prefix=f"{f.stem}:")]
    else:
        rows = _load_one(path)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = (df.sort_values("created_at")
            .drop_duplicates(["record_id", "annotator"], keep="last")
            .reset_index(drop=True))
    # Optional readable aliases (annotator id -> alias). Keep emails out of the repo.
    ap = Path(annotators_path)
    if ap.exists():
        alias = pd.read_csv(ap, dtype=str)
        mapping = dict(zip(alias["annotator_id"], alias["alias"]))
        df["annotator"] = df["annotator"].map(lambda x: mapping.get(x, x))
    return df


def load_reference(path: Path | str = REFERENCE_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def label_matrix(df: pd.DataFrame, labels: Iterable[str] = DECISIONS) -> pd.DataFrame:
    """Items x annotators matrix of decisions (NaN where missing/skipped)."""
    d = df[df["decision"].isin(list(labels))]
    return d.pivot(index="record_id", columns="annotator", values="decision")


# --------------------------------------------------------------------------
# Agreement
# --------------------------------------------------------------------------
def pairwise_agreement(mat: pd.DataFrame) -> pd.DataFrame:
    """Raw agreement and Cohen's kappa for every annotator pair."""
    out = []
    for a, b in itertools.combinations(mat.columns, 2):
        both = mat[[a, b]].dropna()
        n = len(both)
        if n == 0:
            continue
        agree = float((both[a] == both[b]).mean())
        labels = sorted(set(both[a]) | set(both[b]))
        kappa = (float(cohen_kappa_score(both[a], both[b], labels=labels))
                 if len(labels) > 1 else float("nan"))
        out.append({"pair": f"{a} vs {b}", "n_items": n,
                    "raw_agreement": round(agree, 3), "cohen_kappa": round(kappa, 3)})
    return pd.DataFrame(out)


def mean_pairwise_agreement(mat: pd.DataFrame) -> float:
    """Average over items of the share of agreeing annotator pairs."""
    vals = []
    for _, row in mat.iterrows():
        v = row.dropna().tolist()
        if len(v) < 2:
            continue
        pairs = list(itertools.combinations(v, 2))
        vals.append(sum(x == y for x, y in pairs) / len(pairs))
    return float(np.mean(vals)) if vals else float("nan")


def fleiss_kappa(mat: pd.DataFrame) -> float:
    """Fleiss' kappa. Uses only items rated by every annotator."""
    full = mat.dropna()
    if full.empty or full.shape[1] < 2:
        return float("nan")
    cats = sorted(set(full.values.ravel()))
    n = full.shape[1]
    counts = np.array([[(row == c).sum() for c in cats] for _, row in full.iterrows()])
    p_j = counts.sum(axis=0) / counts.sum()
    P_i = (np.sum(counts * (counts - 1), axis=1)) / (n * (n - 1))
    P_bar, P_e = P_i.mean(), np.sum(p_j ** 2)
    return float((P_bar - P_e) / (1 - P_e)) if P_e < 1 else float("nan")


def krippendorff_alpha_nominal(mat: pd.DataFrame) -> float:
    """Krippendorff's alpha for nominal data, 1 - D_o / D_e (as in Lab 07).

    Missing values are allowed. Items with fewer than two ratings are dropped.
    """
    units = [row.dropna().tolist() for _, row in mat.iterrows()]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return float("nan")
    cats = sorted({v for u in units for v in u})
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for u in units:
        m = len(u)
        cnt = Counter(u)
        for c, k in cnt.items():
            for d, l in cnt.items():
                pairs = k * (l - 1) if c == d else k * l
                o[idx[c], idx[d]] += pairs / (m - 1)
    n_c = o.sum(axis=1)
    n = n_c.sum()
    D_o = (n - np.trace(o)) / n
    D_e = (n * n - np.sum(n_c ** 2)) / (n * (n - 1))
    return float(1 - D_o / D_e) if D_e > 0 else float("nan")


def agreement_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Agreement on the three-way decision and on include/exclude only."""
    rows = []
    for name, labels in (("3-way (include/exclude/unsure)", DECISIONS),
                         ("binary (unsure dropped)", BINARY)):
        mat = label_matrix(df, labels)
        rows.append({
            "label set": name,
            "items (2+ ratings)": int((mat.notna().sum(axis=1) >= 2).sum()),
            "items (all raters; Fleiss)": int(mat.notna().all(axis=1).sum()),
            "mean pairwise agreement": round(mean_pairwise_agreement(mat), 3),
            "Fleiss kappa": round(fleiss_kappa(mat), 3),
            "Krippendorff alpha": round(krippendorff_alpha_nominal(mat), 3),
        })
    return pd.DataFrame(rows)


def accuracy_vs_reference(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Per annotator: agreement with the historical decision and Cohen's kappa.

    Unsure answers count as wrong for accuracy and are reported separately.
    """
    m = df[df["decision"].isin(DECISIONS)].merge(ref, on="record_id")
    out = []
    for ann, g in m.groupby("annotator"):
        dec = g[g["decision"].isin(BINARY)]
        recall = dec.loc[dec["reference_label"] == "include", "decision"].eq("include")
        out.append({
            "annotator": ann,
            "n": len(g),
            "unsure": int((g["decision"] == "unsure").sum()),
            "accuracy (unsure = wrong)": round(float((g["decision"] == g["reference_label"]).mean()), 3),
            "accuracy (decided only)": round(float((dec["decision"] == dec["reference_label"]).mean()), 3),
            "recall of historical includes": round(float(recall.mean()), 3) if len(recall) else float("nan"),
            "kappa vs history": round(float(cohen_kappa_score(dec["reference_label"], dec["decision"])), 3)
                                 if dec["decision"].nunique() > 1 or dec["reference_label"].nunique() > 1
                                 else float("nan"),
        })
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# Disagreements
# --------------------------------------------------------------------------
def _entropy(values: list) -> float:
    c = Counter(values)
    n = sum(c.values())
    return float(-sum((k / n) * math.log2(k / n) for k in c.values())) if n else 0.0


def item_table(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """One row per record: votes, entropy, reasons, criteria, reference."""
    d = df[df["decision"].isin(DECISIONS)]
    rows = []
    for rid, g in d.groupby("record_id"):
        votes = Counter(g["decision"])
        rows.append({
            "record_id": rid,
            "title": g["title"].iloc[0],
            "n": len(g),
            "include": votes.get("include", 0),
            "exclude": votes.get("exclude", 0),
            "unsure": votes.get("unsure", 0),
            "unanimous": len(votes) == 1,
            "entropy": round(_entropy(g["decision"].tolist()), 3),
            "mean_confidence": round(float(g["confidence"].mean()), 2),
            "exclusion_reasons": "; ".join(sorted({r for r in g["exclusion_reason"]
                                                    if isinstance(r, str) and r})),
            "notes": " | ".join(n for n in g["notes"] if isinstance(n, str) and n),
        })
    items = pd.DataFrame(rows)
    return items.merge(ref, on="record_id", how="left")


def disagreements(items: pd.DataFrame) -> pd.DataFrame:
    """Items without a unanimous decision, most contested first."""
    return (items[~items["unanimous"]]
            .sort_values(["entropy", "mean_confidence"], ascending=[False, True]))


def reason_disagreement(df: pd.DataFrame) -> pd.DataFrame:
    """Items that two or more annotators excluded, but for different reasons.

    The exclusion reasons map to the eligibility criteria, so this shows which
    criterion annotators read differently even when they agree on "exclude".
    """
    d = df[(df["decision"] == "exclude") & df["exclusion_reason"].notna()]
    g = d.groupby("record_id")["exclusion_reason"].agg(lambda x: sorted(set(x)))
    n = d.groupby("record_id").size()
    out = pd.DataFrame({"n_excluders": n, "reasons": g})
    out = out[(out["n_excluders"] >= 2) & out["reasons"].map(len).gt(1)]
    return out.reset_index()


def reason_counts(df: pd.DataFrame) -> pd.DataFrame:
    """How often each exclusion reason was used, per annotator."""
    d = df[df["decision"] == "exclude"]
    return (d.pivot_table(index="exclusion_reason", columns="annotator",
                          values="record_id", aggfunc="count", fill_value=0))


# --------------------------------------------------------------------------
# Quality checks
# --------------------------------------------------------------------------
def gold_check(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of each annotator on the gold (control) items.

    Gold items are records whose decision follows directly from the stated
    rules (``reference.csv`` column ``gold == 1``). Annotators below
    ``GOLD_PASS_THRESHOLD`` are flagged.
    """
    gold = ref[ref["gold"] == 1][["record_id", "reference_label"]]
    m = df[df["decision"].isin(DECISIONS)].merge(gold, on="record_id")
    out = (m.assign(correct=m["decision"] == m["reference_label"])
             .groupby("annotator")["correct"].agg(["sum", "count"])
             .rename(columns={"sum": "gold_correct", "count": "gold_items"}))
    out["gold_accuracy"] = (out["gold_correct"] / out["gold_items"]).round(3)
    out["passes"] = out["gold_accuracy"] >= GOLD_PASS_THRESHOLD
    return out.reset_index()


def rule_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Per judgement: violations of the completeness/consistency rules of the
    specification, plus implausibly fast annotations."""
    d = df.copy()
    flags = {
        "exclude_without_reason": (d["decision"] == "exclude") & d["exclusion_reason"].isna(),
        "reason_on_non_exclude": d["decision"].isin(["include", "unsure"]) & d["exclusion_reason"].notna(),
        "unsure_without_note": (d["decision"] == "unsure") & (d["notes"] == ""),
        "missing_confidence": d["decision"].isin(DECISIONS) & d["confidence"].isna(),
        "too_fast": d["lead_time"] < np.where(d["title_only"], MIN_SECONDS_TITLE_ONLY,
                                               MIN_SECONDS_WITH_ABSTRACT),
    }
    for k, v in flags.items():
        d[k] = v
    d["any_flag"] = d[list(flags)].any(axis=1)
    return d


def rule_check_summary(checked: pd.DataFrame) -> pd.DataFrame:
    cols = ["exclude_without_reason", "reason_on_non_exclude", "unsure_without_note",
            "missing_confidence", "too_fast", "any_flag"]
    s = checked.groupby("annotator")[cols].sum().astype(int)
    s["n"] = checked.groupby("annotator").size()
    s["median_seconds"] = checked.groupby("annotator")["lead_time"].median().round(1)
    # straight-lining: one decision for (almost) everything
    s["top_decision_share"] = (checked[checked["decision"].isin(DECISIONS)]
                               .groupby("annotator")["decision"]
                               .agg(lambda x: x.value_counts(normalize=True).iloc[0]).round(3))
    return s.reset_index()


# --------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------
def _weighted_vote(g: pd.DataFrame, weights: pd.Series) -> str:
    score = Counter()
    for dec, w in zip(g["decision"], weights):
        if dec in BINARY:
            score[dec] += w
    if not score or score["include"] == score["exclude"]:
        return "needs_discussion"
    return max(score, key=score.get)


def aggregate(df: pd.DataFrame, gold: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Four aggregation strategies, one column each.

    * ``majority``       most frequent of include/exclude; a tie, or an
                         unsure majority, means ``needs_discussion``
    * ``confidence_w``   each vote weighted by its 1-5 confidence
    * ``reliability_w``  each vote weighted by the annotator's log-odds of
                         being right on the gold items (Laplace-smoothed)
    * ``any_include``    include if at least one annotator says include or
                         unsure (the usual liberal title/abstract rule, which
                         favours recall)
    """
    d = df[df["decision"].isin(DECISIONS)].copy()
    rel = {}
    if gold is not None and len(gold):
        for _, r in gold.iterrows():
            p = (r["gold_correct"] + 1) / (r["gold_items"] + 2)
            rel[r["annotator"]] = max(math.log(p / (1 - p)), 0.05)
    rows = []
    for rid, g in d.groupby("record_id"):
        votes = Counter(g["decision"])
        top = votes.most_common()
        if top[0][0] == "unsure" or (len(top) > 1 and top[0][1] == top[1][1]):
            maj = "needs_discussion"
        else:
            maj = top[0][0]
        rows.append({
            "record_id": rid,
            "votes": dict(votes),
            "majority": maj,
            "confidence_w": _weighted_vote(g, g["confidence"].fillna(3)),
            "reliability_w": _weighted_vote(g, g["annotator"].map(rel).fillna(1.0)),
            "any_include": "include" if (votes["include"] + votes["unsure"]) > 0 else "exclude",
        })
    return pd.DataFrame(rows)


def compare_aggregations(agg: pd.DataFrame, ref: pd.DataFrame,
                         strategies=("majority", "confidence_w", "reliability_w", "any_include")
                         ) -> pd.DataFrame:
    """Each strategy vs. the historical decisions. Items left for discussion
    count against accuracy and are reported in their own column."""
    m = agg.merge(ref, on="record_id")
    out = []
    for s in strategies:
        decided = m[m[s].isin(BINARY)]
        pos = m[m["reference_label"] == "include"]
        out.append({
            "strategy": s,
            "decided": len(decided),
            "needs_discussion": int((m[s] == "needs_discussion").sum()),
            "accuracy (all items)": round(float((m[s] == m["reference_label"]).mean()), 3),
            "accuracy (decided)": round(float((decided[s] == decided["reference_label"]).mean()), 3)
                                  if len(decided) else float("nan"),
            "recall of historical includes": round(float((pos[s] == "include").mean()), 3)
                                             if len(pos) else float("nan"),
            "includes passed on": int((m[s] == "include").sum()),
        })
    return pd.DataFrame(out)
