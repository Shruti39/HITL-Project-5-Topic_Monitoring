"""Create the Label Studio project for Deliverable 2, or download its export.

Uses the Label Studio REST API, so the project settings are reproducible and
the Community Edition limit on "Annotations per task" is set correctly
(maximum_annotations = number of team members).

    export LS_URL=http://localhost:8080
    export LS_TOKEN=<Account & Settings -> Personal Access Token (or legacy token)>

    python scripts/setup_label_studio.py create --pilot  # pilot project, 5 other records
    python scripts/setup_label_studio.py create          # main project + config + 30 tasks
    python scripts/setup_label_studio.py export --project <id>
        # -> annotation/export/label_studio_export.json (raw JSON export)

Tested with Label Studio Community Edition 1.23.2.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
LS_DIR = ROOT / "annotation" / "label_studio"
EXPORT = ROOT / "annotation" / "export" / "label_studio_export.json"

TITLE = "Research Scout T/A screening (D2)"
INSTRUCTIONS = """
<h3>Title/abstract screening: nudges for healthcare professionals</h3>
<p>Decide for each paper whether it should go on to full-text reading.
Read <b>annotation/annotation_specification.md</b> once before you start.
The rules are also in the collapsible panel above each paper.</p>
<ul>
<li><b>Include</b> if none of C1-C4 is clearly violated (C1 healthcare professionals,
C2 nudge, C3 evidence/guidelines, C4 experiment).</li>
<li><b>Exclude</b> if one is clearly violated, and pick it as the reason.</li>
<li><b>Unsure</b> if you cannot tell and it matters, and write why in the note.</li>
</ul>
<p>Work alone. Do not discuss items with your teammates until everyone has
submitted all 30. Do not look papers up online.</p>
"""


def session(url: str, token: str) -> requests.Session:
    s = requests.Session()
    if token.count(".") == 2:  # personal access token (JWT refresh token)
        r = requests.post(f"{url}/api/token/refresh", json={"refresh": token}, timeout=30)
        r.raise_for_status()
        s.headers["Authorization"] = f"Bearer {r.json()['access']}"
    else:                      # legacy API token
        s.headers["Authorization"] = f"Token {token}"
    return s


def create(s: requests.Session, url: str, n_annotators: int, pilot: bool = False) -> None:
    config = (LS_DIR / "labeling_config.xml").read_text(encoding="utf-8")
    task_file = LS_DIR / ("pilot_tasks.json" if pilot else "tasks.json")
    tasks = json.loads(task_file.read_text(encoding="utf-8"))
    r = s.post(f"{url}/api/projects", json={
        "title": ("PILOT - " if pilot else "") + TITLE,
        "description": "30 records, 3 independent judgements each. See annotation/README.md.",
        "label_config": config,
        "expert_instruction": INSTRUCTIONS,
        "show_instruction": True,
        "show_skip_button": False,
        "maximum_annotations": n_annotators,
        "sampling": "Sequential sampling",
        "show_collab_predictions": False,
    }, timeout=60)
    if not r.ok:
        sys.exit(f"project creation failed: {r.status_code} {r.text[:500]}")
    pid = r.json()["id"]
    r = s.post(f"{url}/api/projects/{pid}/import", json=tasks, timeout=120)
    r.raise_for_status()
    print(f"project {pid} created with {r.json().get('task_count', len(tasks))} tasks, "
          f"maximum_annotations={n_annotators}: {url}/projects/{pid}")


def export(s: requests.Session, url: str, pid: int, out: Path) -> None:
    r = s.get(f"{url}/api/projects/{pid}/export", params={"exportType": "JSON"}, timeout=120)
    r.raise_for_status()
    data = r.json()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    n_ann = sum(len(t.get("annotations") or []) for t in data)
    print(f"exported {len(data)} tasks / {n_ann} annotations -> {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["create", "export"])
    p.add_argument("--url", default=os.environ.get("LS_URL", "http://localhost:8080"))
    p.add_argument("--token", default=os.environ.get("LS_TOKEN"))
    p.add_argument("--project", type=int, help="project id (export)")
    p.add_argument("--annotators", type=int, default=3)
    p.add_argument("--pilot", action="store_true", help="create the pilot project instead")
    p.add_argument("--out", type=Path, default=EXPORT)
    a = p.parse_args()
    if not a.token:
        sys.exit("set LS_TOKEN or pass --token")
    url = a.url.rstrip("/")
    s = session(url, a.token)
    if a.action == "create":
        create(s, url, a.annotators, a.pilot)
    else:
        if a.project is None:
            sys.exit("--project is required for export")
        export(s, url, a.project, a.out)


if __name__ == "__main__":
    main()
