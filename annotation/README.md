# Deliverable 2: running the annotation round

This folder holds everything for the Human Annotation and Quality Evaluation deliverable.

| File | What it is |
|---|---|
| [`annotation_specification.md`](annotation_specification.md) | Task definition, labels, criteria, decision rules, examples, quality control, pilot log |
| [`label_studio/labeling_config.xml`](label_studio/labeling_config.xml) | Label Studio labeling interface (paste into *Settings → Labeling Interface → Code*, or use the setup script) |
| [`label_studio/tasks.json`](label_studio/tasks.json) | The 30 tasks to import (title and abstract only) |
| [`label_studio/pilot_tasks.json`](label_studio/pilot_tasks.json) | 5 other training records for the pilot |
| [`label_studio/reference.csv`](label_studio/reference.csv) | Historical decisions, model band and gold flags. **Annotators must not open this before they finish.** |
| `export/per_annotator/<name>.json` | Raw JSON export of each annotator's main project (30 tasks), committed after annotating |
| `export/pilot/<name>.json` | Raw JSON export of each annotator's pilot project (5 tasks). Kept out of `per_annotator/` so the analysis ignores it |
| `export/aggregated_labels.csv`, `export/adjudication.csv`, `export/final_labels.csv` | Written by the notebook |
| [`../notebooks/07_annotation_quality.ipynb`](../notebooks/07_annotation_quality.ipynb) | Quality evaluation notebook |
| [`../scripts/setup_label_studio.py`](../scripts/setup_label_studio.py) | Creates the project and downloads the export through the API |
| [`../scripts/build_label_studio_tasks.py`](../scripts/build_label_studio_tasks.py) | Regenerates the task and reference files from `data/annotations/` |

## 1. Install and start Label Studio (one person, about 10 minutes)

Use a **separate** virtual environment, because Label Studio pins many packages.
Python 3.10 to 3.12. Tested with Label Studio 1.23.2.

```bash
python3.12 -m venv .venv-ls
source .venv-ls/bin/activate
pip install label-studio
pip install "sentry-sdk<3"     # 1.23.x crashes at start-up with sentry-sdk 3 ("send_default_pii")
label-studio start --internal-host 0.0.0.0 --port 8080
```

Open http://localhost:8080 and **sign up**. This account is local to your machine.

How the other two can annotate:

- **Same Wi-Fi:** they open `http://<host-laptop-IP>:8080`. Invite them via
  *Organization → Add People → copy invite link*, and each signs up with their own account.
- **Not on the same network:** each person can take a turn on the host laptop with their own
  account. Alternatively each runs their own Label Studio and exports separately (see step 5).

## 2. Create the projects (about 2 minutes)

In Label Studio, open *Account & Settings → Personal Access Token*, then create a token and copy it.

```bash
source .venv-ls/bin/activate          # or any env with `requests`
export LS_URL=http://localhost:8080
export LS_TOKEN=<your personal access token>

python scripts/setup_label_studio.py create --pilot   # 5-task pilot project
python scripts/setup_label_studio.py create           # main project, 30 tasks
```

The script sets the labeling config, the instructions, `maximum_annotations = 3` (so every
task waits for all three of you) and disables skipping. You can do the same by hand: create a
project, paste the XML, and import `tasks.json`.

## 3. Pilot (about 15 minutes, all three)

1. Each person annotates the 5 pilot tasks **alone**.
2. Compare answers and discuss what was unclear.
3. Change [`annotation_specification.md`](annotation_specification.md) and, if needed, the guideline
   text in `labeling_config.xml` (then update the project's labeling interface).
4. Write what you found and changed in the **Pilot and refinement log** (section 11 of the spec).

The pilot records are not part of the evaluated sample.

## 4. Annotate (about 30 to 45 minutes each)

- Each person does **all 30 tasks** of the main project.
- Work alone and do not discuss items until all three are finished (rule R7).
- Do not open `reference.csv`, and do not look papers up.
- Take a short break halfway if you need to. Label Studio saves each task as you submit it.

## 5. Export

**Separate instances** (what we did: each annotator ran their own Label Studio):

```bash
python scripts/setup_label_studio.py export --project <main project id> \
       --out annotation/export/per_annotator/<name>.json
python scripts/setup_label_studio.py export --project <pilot project id> \
       --out annotation/export/pilot/<name>.json
```

Or in the UI: *Project → Export → JSON* (the raw format, **not** JSON-MIN or CSV), saved under
the same names. The notebook merges all files in `per_annotator/` automatically. Pilot exports go
in `pilot/` so they are not analysed with the main round.

**Before committing:** Label Studio exports can contain leftover drafts with the account's email
address. Clear them, because the repository is public:

```bash
python -c "import json,sys; p=sys.argv[1]; d=json.load(open(p)); [t.update(drafts=[]) for t in d]; json.dump(d,open(p,'w'),indent=2,ensure_ascii=False)" annotation/export/per_annotator/<name>.json
```

**One shared instance** (alternative): run the export without `--out`. It writes
`annotation/export/label_studio_export.json`, which the notebook also reads.

**Annotator names (optional):** Label Studio exports numeric user ids. To show aliases instead,
create `annotation/annotators.csv`. Use aliases, not emails, because the repo is shared.

```csv
annotator_id,alias
annotator_1,A1
annotator_2,A2
annotator_3,A3
```

(With separate instances the ids look like `yashi:annotator_1`.)

## 6. Analyse

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/07_annotation_quality.ipynb
```

1. The first run writes `annotation/export/adjudication.csv`, listing the items that need
   discussion. Discuss them as a team, fill in `adjudicated_label` and `resolution_note`, and
   run the notebook again.
2. Write the **Findings, limitations and improvements** section at the end of the notebook.
   The "Key numbers" cell gives you the figures to quote.
3. Commit the export, the CSVs written by the notebook, and the executed notebook with its
   outputs.
