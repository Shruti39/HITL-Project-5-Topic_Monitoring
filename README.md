# Research Scout — Human-in-the-Loop Literature Screening (Project 5)

Semester project for **Human-in-the-Loop Machine Learning (HITL 2026)**, Hochschule Bielefeld (HSBI).

Researchers keeping a literature review up to date must screen many new papers by title and
abstract. This project studies how a model and a human screener can work together on that task.
Topics covered: which paper to show the human next (Active Learning), explaining the model's
decisions, splitting work between human and model, annotation quality, and ranking newly
published papers. The data is the Synergy `Nagtegaal_2019` review (nudges for healthcare
professionals); the target is `label_abstract_screening`.

## Team

- Raj Dumbre
- Shruti Edke
- Yashi Jain

## Deliverables

| Deliverable | Main notebook |
|---|---|
| **1 — Active Learning** | **[`notebooks/03_active_learning.ipynb`](notebooks/03_active_learning.ipynb)** |
| **2 — Human Annotation & Quality Evaluation** | **[`notebooks/07_annotation_quality.ipynb`](notebooks/07_annotation_quality.ipynb)** (see [Deliverable 2](#deliverable-2--human-annotation-and-quality-evaluation)) |

The main notebook contains the setup, learning curves (mean ± std over 5 seeds), discussion,
limitations and conclusions. Its outputs are committed, so it can be reviewed without re-running.

**Other notebooks in this repository** (not part of the Deliverable 1 or 2 submissions):

| Notebooks | Purpose |
|---|---|
| `01`, `02` | Data exploration and baseline reproduction / evaluation. Deliverable 1 builds on this baseline |
| `04` | Earlier exploratory screening study (single seed). Superseded by notebook 03 for Deliverable 1 |
| `05`, `06`, `08` | Work in progress for later deliverables (transparency, human–AI allocation, living update) |

**Deliverable 1 in brief.** Random, uncertainty, diversity (novelty) and representative sampling
were compared under identical conditions: the same 20-label initial sets, a 340-query budget, the
baseline TF-IDF + logistic regression model, and the same validation data, over 5 seeds.

- Uncertainty sampling beats random. Validation macro-F1 is 0.786 ± 0.006 after 200 labels vs
  0.735 ± 0.043 for random, close to the full-data model's 0.788.
- Diversity and representative sampling perform worse than random in this setting.
- Optional relevance-driven strategies find 95 % of the relevant papers with about 45 % fewer
  labels than random order.

## Deliverable 2 — Human Annotation and Quality Evaluation

| Material | Link |
|---|---|
| Annotation specification (task, labels, criteria, decision rules, examples, quality control, pilot log) | [`annotation/annotation_specification.md`](annotation/annotation_specification.md) |
| Label Studio labeling config and project instructions | [`labeling_config.xml`](annotation/label_studio/labeling_config.xml), [`instructions.html`](annotation/label_studio/instructions.html) |
| Label Studio project | Not publicly accessible: each annotator ran a local Label Studio instance. The config, instructions, tasks and exports above recreate it (`scripts/setup_label_studio.py`, see [`annotation/README.md`](annotation/README.md)) |
| Label Studio tasks (30 records + 5 pilot records) | [`tasks.json`](annotation/label_studio/tasks.json), [`pilot_tasks.json`](annotation/label_studio/pilot_tasks.json) |
| Exported annotations, main round (raw Label Studio JSON, one file per annotator) | [`annotation/export/per_annotator/`](annotation/export/per_annotator/) |
| Exported annotations, pilot | [`annotation/export/pilot/`](annotation/export/pilot/) |
| Aggregated and final labels (written by the notebook) | [`aggregated_labels.csv`](annotation/export/aggregated_labels.csv), [`final_labels.csv`](annotation/export/final_labels.csv), [`adjudication.csv`](annotation/export/adjudication.csv) |
| Quality evaluation notebook | [`notebooks/07_annotation_quality.ipynb`](notebooks/07_annotation_quality.ipynb) |
| Optional part: hybrid human–ML annotation pipeline | [`notebooks/09_hybrid_annotation_pipeline.ipynb`](notebooks/09_hybrid_annotation_pipeline.ipynb) |
| How to set up Label Studio, annotate, export and reproduce | [`annotation/README.md`](annotation/README.md) |

**Task.** Title/abstract screening of 30 training-split records for the Nagtegaal et al. (2019)
review: *include / exclude / unsure*, plus the main exclusion reason (the review's own
criteria: healthcare professionals, nudge, evidence/guidelines, experiment), a 1–5
confidence rating and a note. Every record is annotated independently by all three team
members, each in their own Label Studio instance, giving 3 judgements per item. The rules were
piloted on 5 other records and refined (rules R8–R10, see the pilot log in the specification). The model prediction and the historical
decision are hidden from annotators. The sample is stratified by the baseline model's
probability (10 high / 10 mid / 10 low).

**Evaluation (notebook 07).**
- Agreement: pairwise agreement, Cohen's κ per pair, Fleiss' κ, Krippendorff's α.
- Comparison with the historical decisions.
- Disagreement catalogue with reasons, by probability band and by criterion.
- Quality checks: 4 gold items, rule consistency, speed, straight-lining.
- Aggregation: majority, confidence-weighted, reliability-weighted and any-include. Final labels
  are the majority vote; records it cannot decide use the any-include rule; optional team
  adjudication overrides both.

**Optional part: hybrid human–ML pipeline (notebook 09).** Following Lab 08, the baseline
model's out-of-fold predictions are combined with our 90 human judgements: model-only vs.
human-only, confidence-based routing, a screening-specific route where the model may only
exclude, and the model as tie-breaker for undecided papers. Notebook 09 needs the course dataset
(see [Getting the dataset](#getting-the-dataset)).

**Reproduce.**

```bash
python scripts/build_label_studio_tasks.py                 # regenerate tasks/reference (optional)
python scripts/setup_label_studio.py create --annotators 1 # Label Studio project via API
python scripts/setup_label_studio.py export --project <id> \
       --out annotation/export/per_annotator/<name>.json    # one export per annotator
jupyter nbconvert --to notebook --execute --inplace notebooks/07_annotation_quality.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/09_hybrid_annotation_pipeline.ipynb
```

Notebook 07 needs only the files in `annotation/`, not the course dataset.
`src/annotation_quality.py` holds the analysis code. Its κ and α match the `krippendorff` and
`statsmodels` implementations.

## Repository structure

```text
├── README.md
├── requirements.txt
├── baseline.ipynb                  # course starter notebook (data path adapted to this repo)
├── notebooks/
│   ├── 01_data_exploration.ipynb   # dataset characteristics
│   ├── 02_baseline_evaluation.ipynb# baseline reproduction, metrics, error analysis, WSS
│   ├── 03_active_learning.ipynb    # ★ Deliverable 1 — Active Learning experiments
│   ├── 04_active_screening.ipynb   # earlier single-seed screening study (exploratory)
│   ├── 05_transparency.ipynb       # word-level explanations
│   ├── 06_allocation.ipynb         # human–AI work allocation
│   ├── 07_annotation_quality.ipynb # ★ Deliverable 2 — annotation quality evaluation
│   ├── 08_living_update.ipynb      # ranking newly published papers (Open Alex snapshot)
│   └── 09_hybrid_annotation_pipeline.ipynb # Deliverable 2 (optional): human–ML pipeline
├── src/                            # shared code used by all notebooks
│   ├── data.py                     # checksum-verified loading + course 60/20/20 split
│   ├── model.py                    # baseline TF-IDF + logistic regression
│   ├── evaluate.py                 # WSS / RRF screening metrics
│   ├── active_learning.py          # simulated screening / Active Learning loop + strategies
│   ├── annotation_quality.py       # Deliverable 2: Label Studio export parsing, agreement, QC, aggregation
│   └── explain.py, allocate.py, annotations.py
├── annotation/                     # ★ Deliverable 2: specification, Label Studio config/tasks, exports
├── scripts/
│   ├── download_sciebo.py          # course script to fetch the dataset
│   ├── build_label_studio_tasks.py # builds annotation/label_studio/ from data/annotations/
│   └── setup_label_studio.py       # creates the Label Studio project / downloads the export
├── data/                           # datasets (CSV files not committed, see below)
└── docs/dev_log.md                 # development log (design decisions, verification history)
```

## Installation

Python 3.10–3.12.

```bash
git clone https://github.com/Shruti39/HITL-Project-5-Topic_Monitoring.git
cd HITL-Project-5-Topic_Monitoring
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On the course's YourAI cluster, the `nlp-course` conda environment already contains the core
packages. Run `pip install -r requirements.txt` there only if something is missing.

## Getting the dataset

The dataset files are not committed. Download the official course file (600 records) into
`data/synergy/`:

```bash
python scripts/download_sciebo.py "https://hsbi.sciebo.de/s/agEfPKycnsM6N69" data/synergy/
```

The file must be `data/synergy/Nagtegaal_2019.csv`. `src/data.py` verifies its SHA-256 checksum
(`9f4b4f6b…b0697b02`) on every load and stops if the file differs.

The full 2,019-record version (`data/full/Nagtegaal_2019.csv`) is **not** needed for any
notebook.

## Running

```bash
jupyter notebook notebooks/03_active_learning.ipynb      # or: jupyter lab
```

Run all cells (about 3–4 minutes on a laptop CPU). To execute from the command line instead:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/03_active_learning.ipynb
```

The other notebooks run the same way. Each one adds the repository root to `sys.path` and
imports from `src/`.

**Reproducibility.** All randomness is seeded (split seed 42; Active Learning seeds 0–4). Library
versions are pinned. Early in the Active Learning loop the model's probabilities are nearly tied,
so floating-point differences between machines can change individual query choices. Exact numbers
may therefore differ slightly across platforms, but the conclusions are based on averages over
seeds (see the limitations in the main notebook).

## References

- Course material: [mbaezpy/hsbi-hitl-2026](https://github.com/mbaezpy/hsbi-hitl-2026)
  (Project 5 baseline, Labs 03–05).
- van de Schoot, R. et al. (2021). An open source machine learning framework for efficient and
  transparent systematic reviews. *Nature Machine Intelligence*, 3, 125–133.
- SYNERGY dataset collection: `Nagtegaal_2019`.
