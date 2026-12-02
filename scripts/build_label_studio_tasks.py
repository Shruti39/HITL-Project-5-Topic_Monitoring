from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHEET = ROOT / "data" / "annotations" / "annotation_sheet.csv"
KEY = ROOT / "data" / "annotations" / "annotation_key.csv"
OUT_DIR = ROOT / "annotation" / "label_studio"

GOLD = {
    42: "Computerised reminders to physicians, RCT: all criteria met",
    434: "Guideline-based decision support for clinicians, controlled trial",
    16: "Veterinary pain-management guideline: not HCPs, not an experiment",
    573: "Ethics essay on drug rechallenge: not an experiment",
}


def main() -> None:
    sheet = pd.read_csv(SHEET)
    key = pd.read_csv(KEY)
    assert len(sheet) == 30 and set(sheet.record_id) == set(key.record_id)

    tasks = []
    for _, r in sheet.sample(frac=1, random_state=42).iterrows():
        abstract = r["abstract"] if isinstance(r["abstract"], str) and r["abstract"].strip() else ""
        tasks.append({"data": {
            "record_id": int(r["record_id"]),
            "title": r["title"],
            "abstract": abstract or "(no abstract available)",
            "title_only": not bool(abstract),
            "title_only_note": "TITLE ONLY: decide from the title (rule R4)." if not abstract else "",
        }})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "tasks.json").write_text(json.dumps(tasks, indent=2, ensure_ascii=False),
                                        encoding="utf-8")

    ref = (sheet[["record_id", "band", "model_p", "model_says"]]
           .merge(key.rename(columns={"historical_decision": "reference_label"}), on="record_id"))
    ref["title_only"] = sheet["abstract"].fillna("").str.strip().eq("").values
    ref["gold"] = ref["record_id"].isin(GOLD).astype(int)
    ref["gold_rationale"] = ref["record_id"].map(GOLD).fillna("")
    for rid in GOLD:
        lab = ref.loc[ref.record_id == rid, "reference_label"].item()
        assert lab in ("include", "exclude"), rid
    ref.to_csv(OUT_DIR / "reference.csv", index=False)
    print(f"wrote {len(tasks)} tasks, {int(ref.gold.sum())} gold items -> {OUT_DIR}")
    build_pilot(set(sheet.record_id))


def build_pilot(exclude_ids: set) -> None:
    import sys
    sys.path.insert(0, str(ROOT))
    from src.data import SYNERGY_CSV, load_all
    if not SYNERGY_CSV.exists():
        print("course dataset not found: pilot tasks not built")
        return
    _, splits = load_all()
    tr = splits.train
    tr = tr[~tr["record_id"].isin(exclude_ids) & tr["abstract"].fillna("").str.strip().ne("")]
    pick = pd.concat([tr[tr["label"] == 1].sample(2, random_state=42),
                      tr[tr["label"] == 0].sample(3, random_state=42)]).sample(frac=1, random_state=42)
    pilot = [{"data": {"record_id": int(r.record_id), "title": r.title, "abstract": r.abstract,
                       "title_only": False, "title_only_note": ""}} for r in pick.itertuples()]
    (OUT_DIR / "pilot_tasks.json").write_text(json.dumps(pilot, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    print(f"wrote {len(pilot)} pilot tasks (records {sorted(pick.record_id)})")


if __name__ == "__main__":
    main()
