# Research Scout — Human-in-the-Loop Literature Screening (Project 5)

Semester project for **Human-in-the-Loop Machine Learning (HITL 2026)**, Hochschule Bielefeld (HSBI).

Researchers keeping a literature review up to date must screen many new papers by title and
abstract. This project studies how a model and a human screener can work together on that task.
Topics covered: which paper to show the human next (Active Learning), explaining the model's
decisions, splitting work between human and model, annotation quality, and ranking newly
published papers. The data is the Synergy `Nagtegaal_2019` review (nudges for healthcare
professionals); the target is `label_abstract_screening`.

## Team

| Name | Role |
|---|---|
| Raj Dumbre | Project setup, data pipeline, baseline, screening simulation, transparency, allocation, living update |
| *TODO: full name* | Active Learning deliverable (diversity / representative sampling, repeated experiments) |
| *TODO: full name* | *TODO* |

## Deliverables

| Deliverable | Main notebook |
|---|---|
| **1 — Active Learning** | **[`notebooks/03_active_learning.ipynb`](notebooks/03_active_learning.ipynb)** |

The main notebook contains the setup, learning curves (mean ± std over 5 seeds), discussion,
limitations and conclusions. Its outputs are committed, so it can be reviewed without re-running.

**Deliverable 1 in brief.** Random, uncertainty, diversity (novelty) and representative sampling
were compared under identical conditions: the same 20-label initial sets, a 340-query budget, the
baseline TF-IDF + logistic regression model, and the same validation data, over 5 seeds.

- Uncertainty sampling beats random. Validation macro-F1 is 0.786 ± 0.006 after 200 labels vs
  0.735 ± 0.043 for random, close to the full-data model's 0.788.
- Diversity and representative sampling perform worse than random in this setting.
- Optional relevance-driven strategies find 95 % of the relevant papers with about 45 % fewer
  labels than random order.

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
│   ├── 07_annotation_quality.ipynb # annotation study (awaiting human annotations)
│   └── 08_living_update.ipynb      # ranking newly published papers (Open Alex snapshot)
├── src/                            # shared code used by all notebooks
│   ├── data.py                     # checksum-verified loading + course 60/20/20 split
│   ├── model.py                    # baseline TF-IDF + logistic regression
│   ├── evaluate.py                 # WSS / RRF screening metrics
│   ├── active_learning.py          # simulated screening / Active Learning loop + strategies
│   └── explain.py, allocate.py, annotations.py
├── scripts/download_sciebo.py      # course script to fetch the dataset
├── data/                           # datasets (CSV files not committed, see below)
└── docs/dev_log.md                 # development log (design decisions, verification history)
```

## Installation

Python 3.10–3.12.

```bash
git clone <this-repository-url>
cd hitl2026-research-scout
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
