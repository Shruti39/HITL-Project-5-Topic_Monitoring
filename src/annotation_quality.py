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
EXPORT_DIR = ANN_DIR / "export" / "per_annotator"
REFERENCE_PATH = ANN_DIR / "label_studio" / "reference.csv"
ANNOTATORS_PATH = ANN_DIR / "annotators.csv"

DECISIONS = ("include", "exclude", "unsure")
BINARY = ("include", "exclude")

DECISION_CTRL = "decision"
REASON_CTRL = "exclusion_reason"
CONFIDENCE_CTRL = "confidence"
NOTES_CTRL = "notes"

MIN_SECONDS_WITH_ABSTRACT = 15.0
MIN_SECONDS_TITLE_ONLY = 4.0
GOLD_PASS_THRESHOLD = 0.75


def _annotator_id(completed_by) -> str:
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
    ap = Path(annotators_path)
    if ap.exists():
        alias = pd.read_csv(ap, dtype=str)
        mapping = dict(zip(alias["annotator_id"], alias["alias"]))
        df["annotator"] = df["annotator"].map(lambda x: mapping.get(x, x))
    return df


def load_reference(path: Path | str = REFERENCE_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def label_matrix(df: pd.DataFrame, labels: Iterable[str] = DECISIONS) -> pd.DataFrame:
    d = df[df["decision"].isin(list(labels))]
    return d.pivot(index="record_id", columns="annotator", values="decision")


def pairwise_agreement(mat: pd.DataFrame) -> pd.DataFrame:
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
    vals = []
    for _, row in mat.iterrows():
        v = row.dropna().tolist()
        if len(v) < 2:
            continue
        pairs = list(itertools.combinations(v, 2))
        vals.append(sum(x == y for x, y in pairs) / len(pairs))
    return float(np.mean(vals)) if vals else float("nan")


def fleiss_kappa(mat: pd.DataFrame) -> float:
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


def _entropy(values: list) -> float:
    c = Counter(values)
    n = sum(c.values())
    return float(-sum((k / n) * math.log2(k / n) for k in c.values())) if n else 0.0


def item_table(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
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
    return (items[~items["unanimous"]]
            .sort_values(["entropy", "mean_confidence"], ascending=[False, True]))


def reason_disagreement(df: pd.DataFrame) -> pd.DataFrame:
    d = df[(df["decision"] == "exclude") & df["exclusion_reason"].notna()]
    g = d.groupby("record_id")["exclusion_reason"].agg(lambda x: sorted(set(x)))
    n = d.groupby("record_id").size()
    out = pd.DataFrame({"n_excluders": n, "reasons": g})
    out = out[(out["n_excluders"] >= 2) & out["reasons"].map(len).gt(1)]
    return out.reset_index()


def reason_counts(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["decision"] == "exclude"]
    return (d.pivot_table(index="exclusion_reason", columns="annotator",
                          values="record_id", aggfunc="count", fill_value=0))


def gold_check(df: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    gold = ref[ref["gold"] == 1][["record_id", "reference_label"]]
    m = df[df["decision"].isin(DECISIONS)].merge(gold, on="record_id")
    out = (m.assign(correct=m["decision"] == m["reference_label"])
             .groupby("annotator")["correct"].agg(["sum", "count"])
             .rename(columns={"sum": "gold_correct", "count": "gold_items"}))
    out["gold_accuracy"] = (out["gold_correct"] / out["gold_items"]).round(3)
    out["passes"] = out["gold_accuracy"] >= GOLD_PASS_THRESHOLD
    return out.reset_index()


def rule_checks(df: pd.DataFrame) -> pd.DataFrame:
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
    s["top_decision_share"] = (checked[checked["decision"].isin(DECISIONS)]
                               .groupby("annotator")["decision"]
                               .agg(lambda x: x.value_counts(normalize=True).iloc[0]).round(3))
    return s.reset_index()


def _weighted_vote(g: pd.DataFrame, weights: pd.Series) -> str:
    score = Counter()
    for dec, w in zip(g["decision"], weights):
        if dec in BINARY:
            score[dec] += w
    if not score or score["include"] == score["exclude"]:
        return "needs_discussion"
    return max(score, key=score.get)


def _majority(votes: Counter) -> str:
    top = votes.most_common()
    if not top or top[0][0] == "unsure" or (len(top) > 1 and top[0][1] == top[1][1]):
        return "needs_discussion"
    return top[0][0]


def aggregate(df: pd.DataFrame, gold: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    d = df[df["decision"].isin(DECISIONS)].copy()
    rel = {}
    qualified = set(d["annotator"])
    if gold is not None and len(gold):
        for _, r in gold.iterrows():
            p = (r["gold_correct"] + 1) / (r["gold_items"] + 2)
            rel[r["annotator"]] = max(math.log(p / (1 - p)), 0.05)
        qualified = set(gold.loc[gold["gold_correct"] / gold["gold_items"] >= GOLD_PASS_THRESHOLD,
                                 "annotator"])
    rows = []
    for rid, g in d.groupby("record_id"):
        votes = Counter(g["decision"])
        rows.append({
            "record_id": rid,
            "votes": dict(votes),
            "majority": _majority(votes),
            "filtered_majority": _majority(Counter(g.loc[g["annotator"].isin(qualified), "decision"])),
            "confidence_w": _weighted_vote(g, g["confidence"].fillna(3)),
            "reliability_w": _weighted_vote(g, g["annotator"].map(rel).fillna(1.0)),
            "any_include": "include" if (votes["include"] + votes["unsure"]) > 0 else "exclude",
        })
    return pd.DataFrame(rows)


def compare_aggregations(agg: pd.DataFrame, ref: pd.DataFrame,
                         strategies=("majority", "filtered_majority", "confidence_w",
                                     "reliability_w", "any_include")
                         ) -> pd.DataFrame:
    m = agg.merge(ref, on="record_id")
    out = []
    for s in strategies:
        decided = m[m[s].isin(BINARY)]
        pos = m[m["reference_label"] == "include"]
        out.append({
            "strategy": s,
            "decided": len(decided),
            "coverage": round(len(decided) / len(m), 3) if len(m) else float("nan"),
            "needs_discussion": int((m[s] == "needs_discussion").sum()),
            "accuracy (all items)": round(float((m[s] == m["reference_label"]).mean()), 3),
            "accuracy (decided)": round(float((decided[s] == decided["reference_label"]).mean()), 3)
                                  if len(decided) else float("nan"),
            "recall of historical includes": round(float((pos[s] == "include").mean()), 3)
                                             if len(pos) else float("nan"),
            "includes passed on": int((m[s] == "include").sum()),
        })
    return pd.DataFrame(out)
