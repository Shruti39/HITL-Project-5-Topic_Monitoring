# Project 5 — "Research Scout" / Continuous Topic Screening

**Course:** Human in the Loop (HITL), HSBI (Hochschule Bielefeld)
**Project folder:** `C:\Users\Admin\Desktop\Masters\HITL\Project  5 Topic Monitoring`

| Status field            | Value                                                                 |
|-------------------------|-----------------------------------------------------------------------|
| Current phase           | **Phase Three — Implementation** (plan approved 2026-11-03)           |
| Last completed task     | T013 (living update: Open Alex snapshot + model-ranked new papers)       |
| Current task            | T010 — annotation tooling (user approved "yes u can prepare"); the actual annotating is the user's |
| Files changed this session | `README.md`; `baseline.ipynb` (ONE documented path edit per A7 — all other cells untouched); created `src/data.py`, `src/model.py`, `src/evaluate.py`, `src/active_learning.py`, `src/explain.py`, `src/allocate.py`, `notebooks/01`+`02`+`04`+`05`+`06`+`08` (all executed, outputs embedded), `data/new_papers/openalex_snapshot_2026-11-03.json`, `requirements.txt`, `.gitignore`, `data/` (2 datasets), `data/annotations/README.txt`; git initialized (6 commits) |
| Tests executed          | `01`/`02`/`04`/`05`/`06`/`08` notebooks executed end-to-end locally (kernel `python3`; pandas 2.3.0, sklearn 1.7.0): 0 errors, key outputs verified (§I). Datasets SHA-256-verified after copy. **Reproduction gate (R12) passed locally with exact values** — official confirmation on the cluster still pending. WSS unit sanity + 12-config AL consistency verified (caught + fixed 3 bugs before use). **SHAP exactness: formula reconstructs the logit to 2.2e-16** (shap cross-check cell runs on the cluster). **Allocation cross-check: work saved at 95% recall floor (0.467) == T008 WSS@95 (0.467)**. **Living update: live Open Alex re-run (2026-11-03) returned the same 257 works as the frozen snapshot** — snapshot and live source agree at fetch time. |
| Outstanding errors      | None. (2 of 3 Ilias links still HTTP 403 — see Q1.)                   |
| Exact next action       | T010 annotation tooling: `data/annotations/annotation_sheet.csv` (30-record train-split subset) + `src/annotations.py` + `notebooks/07_annotation_quality.ipynb` skeleton with an "awaiting user annotations" guard; then the user annotates at their own pace. T014 (final report + system evaluation) is queued behind. |

> **Session note (2026-11-03):** The user **approved the plan** (T004 complete): A2–A7 + task order. Q7 answered: `baseline.ipynb` was **provided by the lecturer via Ilias** (it is legitimate course material). Q8 answered: **work will run on the YourAI cluster in the course `nlp-course` env** (Python 3.10.19). **T005–T013 are complete and verified** (§I): setup, data module + EDA, exact baseline reproduction + evaluation/error analysis, WSS/RRF framework, active-screening simulation (12 configs), transparency (exact linear-SHAP explanations, 12 case studies, one FP dissected), human–AI allocation (95% floor → 46.7% auto-excluded on val-scale; miscalibration documented), and the living update (Open Alex snapshot of 257 new works, model-ranked, top-10 review list). User decisions this session: **Q3 answered "yes"** — unauthenticated Open Alex, IEEE Xplore skipped; **Q2 answered "yes u can prepare"** — I build the annotation tooling, the user does the actual annotating. User decision on shap: it is in the cluster env (install there if needed) — code targets shap, local runs use the exact formula path. Local machine is development/verification only (pandas 2.3.0, sklearn 1.7.0 — may differ from the cluster). **Only T010 (awaiting the user's annotations) and T014 (final report + system evaluation, behind T010) remain.**

---

## A. Project Overview

**Objective (per project brief `Project5-Research_Scout.pdf`):**
Develop a **human-assisted "living" literature review system** that learns from historical title/abstract (T/A) screening decisions and helps researchers identify which **newly published** papers are most likely to be relevant — i.e., a *topic monitor*.

- The goal is **not** to replace the researcher's final judgment, but to reduce ongoing screening effort while maintaining **high recall** of relevant studies.
- The project explicitly focuses on the **historical title/abstract screening stage** (not final full-text inclusion). Screening decisions are *not* objective universal labels — this subjectivity is a core part of the HITL study.
- The ML task is deliberately modest (TF-IDF + class-weighted logistic regression baseline) so that the semester focuses on the **impact of humans in the ML lifecycle**, not on best-possible model accuracy.

**Course framing (from the new starter notebook `baseline.ipynb`, see §B.4):**
The course frames the work as an **evidence-driven model development cycle** on a provided baseline: (1.1) explore the dataset → (1.2) evaluate the baseline with justified metrics (overall + class-wise, consequences of FP/FN) → (1.3) analyze errors and diagnose limitations (misclassified examples, patterns, evidence vs. hypothesis) → (1.4) investigate improvements (literature-grounded; implement and compare against the baseline under a *consistent* evaluation setup) → (1.5) document findings. **Validation set is for model development; the test set is reserved for final evaluation.**

**Main questions the project must answer (the six HITL perspectives from the brief):**
1. **Learning from limited labels** — Which paper should the researcher screen next?
2. **Active screening** — Can uncertainty or diversity reduce the number of papers that must be reviewed?
3. **Annotation quality** — Where do reviewers disagree about relevance?
4. **Transparency** — Why does the model think a paper is relevant?
5. **Human–AI allocation** — Which papers can be deprioritized confidently and which require human review?
6. **System evaluation** — How much screening work can be saved without missing too many relevant papers?

**Current state of the project:**
- Project is set up and under version control (git, first commits made 2026-11-03). Structure per §E: `data/` (both datasets in place, checksums verified), `src/data.py` (done), `notebooks/01_data_exploration.ipynb` (done, executed with outputs), starter `baseline.ipynb` (one documented path edit, otherwise untouched).
- The **official course dataset (600-row sciebo subset)** is at `data/synergy/Nagtegaal_2019.csv` (SHA-256 verified); the full 2,019-row file is at `data/full/Nagtegaal_2019.csv` (optional extra analyses only).
- Data exploration (starter task 1.1) is done: class balance, label funnel, 54 title-only records, 0 duplicates, text statistics, examples, and the mandated 360/120/120 split are all documented with executed outputs in notebook 01.
- The baseline is **reproduced exactly** (starter task 1.2, gate R12): n_features 12,589, val accuracy 0.875, val macro F1 0.7875103293589896 — digit-for-digit match with the starter's recorded outputs (local sklearn 1.7.0; official cluster confirmation pending). Evaluation + full error analysis done (notebook 02): positive-class recall 0.609 is the critical weakness; WSS@95% 0.467 vs 0.074 random, RRF@10% 0.391 vs 0.101 random (validation-scale estimates).
- The **active-screening loop is simulated** (HITL 1/2, notebook 04): greedy `certainty` selection is the best strategy (WSS@95 0.438; ≈40% less human screening than random to reach 95% recall); the effect of starting labels (1/5/10) is modest; the 100%-recall tail stays hard (WSS@100 ≈ 0.21) → motivates the allocation analysis (T012).
- **Transparency is done** (HITL 4, notebook 05): for the linear baseline, word-level explanations are the *exact* SHAP values (verified to 2e-16); 12 case studies show the model's "reason" is auditable per paper; the worst FP (an antibiotic-prescribing feedback study) is a visible **scope disagreement** — the concrete R9 annotation-quality instance.
- **Allocation is done** (HITL 5, notebook 06): at a 95% recall floor the system can auto-exclude 46.7% of records (val-scale; 98.2% of auto-exclusions safe), 61.7% at a 90% floor; the reliability diagram documents the miscalibration that justifies quantile thresholds; recommended policy = auto-exclude to the floor + human second pass over the skipped batch.
- **Living update is done** (R10, notebook 08): documented Open Alex query (3 AND-pair filters, merged/deduped, polite pool) frozen as `data/new_papers/openalex_snapshot_2026-11-03.json` (257 works, 2024–2026, 229/257 abstracts); the gate model ranks the pool (top-10 = genuinely on-topic electronic-nudge/CDS studies, p 0.631–0.547; bottom = off-topic noise, p ≤ 0.263); recommendation = review the 24 papers with p ≥ 0.5 first; live re-run cell included (verified same 257 works at fetch time). IEEE Xplore skipped by decision (Q3).
- 1 of 3 Ilias course links is accessible (the *Interpretable Machine Learning* book); 2 are behind Ilias login (HTTP 403). Q7 answered: the starter notebook came from the lecturer via Ilias; the *other* blocked link's content (possibly rubric/deadlines) is still unknown (Q1, low priority).

---

## B. Course Material Review

### B.1 Resource 1 — `ref_id=1745320`
- **URL:** `https://www.hsbi.de/elearning/ilias.php?baseClass=ilLinkResourceHandlerGUI&ref_id=1745320&cmd=calldirectlink`
- **Access status:** ✅ **Successfully accessed.** The direct link resolves to the online book site **"Interpretable Machine Learning — A Guide for Making Black Box Models Explainable"** by Christoph Molnar (3rd edition; CC BY-NC-SA 4.0; source on GitHub `christophM/interpretable-ml-book`).
- **Factual summary of accessible content:** A comprehensive practitioner guide to interpreting ML models, organized as: (1) interpretable models (linear/logistic regression, GLM/GAM, decision trees, decision rules, RuleFit); (2) local model-agnostic methods (ceteris paribus, ICE, **LIME**, counterfactuals, anchors, **Shapley values / SHAP**); (3) global model-agnostic methods (PDP, ALE, feature interactions, functional decomposition, **permutation feature importance**, LOFO, surrogate models, prototypes); (4) neural-network interpretation (learned features, saliency maps, concept detection, adversarial examples, influential instances); (5) evaluation of interpretability methods.
- **Requirements relevant to this project:** This resource directly supports HITL perspective #4 (**Transparency**). For our baseline (linear/logistic regression), the natural tools from this book are: model-intrinsic feature coefficients, **SHAP values** for individual paper explanations, and permutation feature importance for global explanations.
- **Important concepts:** model-agnostic vs. model-intrinsic interpretability; local vs. global explanations; Shapley-value axioms; evaluation of explanations.
- **Missing information / open questions:** none for this resource (public book).

### B.2 Resource 2 — `ref_id=1745316`
- **URL:** `https://www.hsbi.de/elearning/ilias.php?baseClass=ilLinkResourceHandlerGUI&ref_id=1745316&cmd=calldirectlink`
- **Access status:** ❌ **NOT accessible** — HTTP 403 on repeated attempts (2026-10-17). Ilias login required. No bypass attempted, per project rules.
- **Content:** Unknown — *possibly* the source of the starter notebook now in the folder (see Q7).
- **Missing information:** **Need the user to confirm** whether this (or the other link) provided `baseline.ipynb`, and to provide any remaining content (e.g., grading rubric, deadlines).

### B.3 Resource 3 — `ref_id=1745310`
- **URL:** `https://www.hsbi.de/elearning/ilias.php?baseClass=ilLinkResourceHandlerGUI&ref_id=1745310&cmd=calldirectlink`
- **Access status:** ❌ **NOT accessible** — HTTP 403 on repeated attempts (2026-10-17). Ilias login required.
- **Content:** Unknown — same as B.2.
- **Missing information:** Same as B.2.

### B.4 NEW course artifact (discovered 2026-11-03): `baseline.ipynb` + sciebo dataset
Not one of the three Ilias links per se, but course material that arrived in the folder after the previous session (file created 2026-11-03 13:52). **Full analysis in §C (row 4). Key facts (all verified, see §I):**

- **What it is:** The course's **starter notebook** for Project 5 ("Topic screening"). Contains (a) task instructions §1.1–1.5 (evidence-driven model development cycle), (b) starter code: load dataset → 3-way stratified split (60/20/20, SEED=42 → 360/120/120) → TF-IDF (1–2 grams, min_df=2, max_features=20,000, sublinear_tf) + `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)` → accuracy & macro F1 on validation, (c) recorded run outputs, (d) an empty "Your experiments" section.
- **Recorded starter results (course kernel "NLP Course" / env `nlp-course`, Python 3.10.19):** dataset shape (600, 6); splits 360/120/120; 12,589 TF-IDF features; **val accuracy 0.875; val macro F1 0.7875**. *These outputs were produced in the course environment and have NOT been re-executed by us yet.*
- **Official dataset distribution:** sciebo public link `https://hsbi.sciebo.de/s/agEfPKycnsM6N69` containing exactly one file, `Nagtegaal_2019.csv` (**600 rows**). Starter's offline download command: `python scripts/download_sciebo.py "https://hsbi.sciebo.de/s/agEfPKycnsM6N69" "data/synergy/"` (for environments without internet, e.g., the YourAI cluster). The `download_sciebo.py` script is **not** in our folder.
- **Evaluation discipline mandated by the course:** "Use the validation set for model development and comparisons. Keep the test set reserved for final evaluation."
- **Template artifacts in the provided file (NOT requirements — do not act on them):** the intro/§2.2 markdown mentions "potentially toxic comments" / "comments" (copy-paste leftovers from a different project's template); §2.1 header names the script `download_dataset.py` while the code block names it `download_sciebo.py`.
- **Relationship to the brief:** the brief only references the *full* GitHub dataset URL and says "around 2,000" papers. The sciebo link, the 600-row subset, the starter notebook, and the split discipline are **not in the brief** — they come from this newer course material. The 600-row file is a **verified strict subset** of the full file (§I), preserving the ~19% positive rate.

---

## C. Existing File Analysis

| # | File path | Type / purpose | Important contents | Status | Dependencies / relations | Issues & recommended next steps |
|---|-----------|----------------|--------------------|--------|--------------------------|---------------------------------|
| 1 | `Project5-Research_Scout.pdf` (86 KB, 3 pp.) | Project brief (official task description) | Problem statement ("Continuous Topic Screening"); baseline description (~2,000 papers, ~19% passed T/A screening, nudges for healthcare professionals); ML task (binary relevance from title+abstract); baseline = TF-IDF + class-weighted logistic regression; five human-in-loop interaction modes; the six expected HITL tasks; dataset links (full Nagtegaal_2019 GitHub URL, ASReview Synergy datasets, Open Alex, IEEE Xplore); note that T/A screening ≠ final inclusion; optional "topic monitor" variant subject to lecturer approval | Read in full (previous session 2026-10-17); references section re-checked this session (2026-11-03) | Authoritative source for the confirmed requirements in §D.1 | Brief says "around 2,000" papers; the course starter uses a 600-row subset (see B.4). Documented inconsistency; resolution in D.1-R3. Keep as-is. |
| 2 | `An open source machine learning framework for efficient and transparent systematic reviews.pdf` (1.3 MB, 9 pp.) | Reference paper: **van de Schoot et al. (2021), Nature Machine Intelligence** — introduces **ASReview**, an open-source active-learning framework for T/A screening | Defines *researcher-in-the-loop* (RiTL) with three properties: (1) the output is a *selection of records*, not a trained model; (2) all selected relevant records are seen by a human; (3) reproducible workflow + full transparency. Catalogs classifiers, feature-extraction, query strategies (uncertainty-, certainty-, random-, mixed-sampling) and balance strategies. Defines the key evaluation metrics: **WSS@95% / WSS@100%** and **RRF@10%**. Shows ~83% average WSS@95% across 4 datasets. ASReview has oracle / simulation / exploration modes | Read in full (previous session; text verified) | Provides the **evaluation framework** (WSS, RRF) and **active-learning design space**; ASReview can optionally serve as a comparison tool (T015) | No issues. Keep as-is. |
| 3 | `CrisisMMD_ Multimodal Twitter Datasets from Natural Disasters.pdf` (2.8 MB, 9 pp.) | Reference paper: **Alam, Öfli & Imran (2018), ICWSM** — the **CrisisMMD** dataset (16,097 annotated tweets + 18,126 images from 7 natural disasters in 2017) | Three annotation tasks (informative vs. not; seven humanitarian categories; damage severity); crowdsourced annotation with quality control and inter-annotator agreement | Read in full (previous session; text verified) | Listed in the brief under *"Interesting alternatives to 'Paper monitoring'"* — the alternative "crisis monitoring" variant requiring **lecturer approval** | Only needed if we switch variants (A2). Dataset not in folder. |
| 4 | `baseline.ipynb` (13.7 KB; created 2026-11-03 13:52; kernel "NLP Course" / `nlp-course`, Python 3.10.19) | **Course starter notebook** (new artifact; see §B.4) | Task instructions 1.1–1.5 (explore → evaluate → error analysis → improvements → document); starter code: `pd.read_csv("../../data/synergy/Nagtegaal_2019.csv")`, 3-way stratified split (360/120/120, SEED=42), TF-IDF (1–2g, min_df=2, max_feat=20k, sublinear) → 12,589 features, `LogisticRegression(class_weight="balanced", max_iter=1000, rs=42)`; **recorded outputs: val accuracy 0.875, val macro F1 0.7875**; empty "Your experiments" section; template leftovers ("toxic comments", `download_dataset.py` vs `download_sciebo.py`) | Inspected in full this session; **not executed, not modified** by us | Source of the official evaluation discipline (val vs. test), the official dataset location (`data/synergy/Nagtegaal_2019.csv` via sciebo), and the baseline protocol to reproduce (T007) | (a) Data path `../../data/synergy/…` does not resolve in our folder → needs the documented one-line path adaptation (A7). (b) "Toxic comments" wording is a template artifact → ignore for requirements. (c) Starter outputs must be reproduced before extending (T007 gate). (d) `scripts/download_sciebo.py` referenced but absent. |

**Plain-language understanding of the project as a whole:**
A systematic review on *nudges aimed at healthcare professionals* was previously screened by humans: ~2,000 candidate papers at the title/abstract stage, ~19% kept. The course gives us a 600-paper subset of that screening history and a working TF-IDF + logistic-regression baseline (val accuracy 0.875, macro F1 0.7875). Our job is to **work together with this model as a human researcher would**: understand the data, evaluate the baseline rigorously (with the course's train/val/test discipline), diagnose where and why it errs, improve it with evidence (literature-grounded), and study the HITL lifecycle — choosing which papers to screen next (active learning), trusting (or not) model rankings (allocation), understanding *why* the model flags papers (transparency/SHAP), adding our own annotations to study disagreement, measuring work saved at acceptable recall (WSS), and applying the model to newly published papers (living update via Open Alex / IEEE Xplore). The end product is a small, transparent, reproducible pipeline + a written report demonstrating the HITL lifecycle — not a state-of-the-art model.

**Verified dataset facts (both files; full details in §I):**
- **Official course file (sciebo, 600 rows):** SHA-256 `9f4b4f6b…b0697b02`; 116/600 = **19.3%** pass `label_abstract_screening`; 34/600 = 5.7% `label_included`; **0 duplicates**; 54 empty abstracts; 600 unique record_ids (range 1–2018); titles consistent with "nudges for healthcare professionals".
- **Full file (brief's GitHub URL, 2,019 rows):** SHA-256 `abfbdb97…cd200f`; 392/2,019 = 19.4% pass T/A; 101/2,019 = 5.0% final inclusion; 11 duplicates; 169 empty abstracts; **no date column** (so a chronological "living" split of either file is impossible — new papers must come from an external query, consistent with the brief).
- The 600-row file is a **strict subset** of the 2,019-row file (every record_id present, **zero field-level mismatches** across title/abstract/both labels/duplicate flag).
- Both files currently live in the approved temp location `D:\Temp\opencode\` only; **neither is in the project folder yet**.

**Other environment facts (re-verified this session):**
- The "git repo" around this folder is the user's home directory with **zero commits** — the project has no version control yet.
- The previous session's temp verification artifacts were cleaned up; `D:\Temp\opencode` now holds unrelated work from another project — **out of scope, do not touch**.

---

## D. Requirements

### D.1 Confirmed requirements
| ID | Requirement | Source | How it will be verified |
|----|-------------|--------|-------------------------|
| R1 | Binary relevance prediction from title + abstract (T/A screening stage) | Brief + starter (`label_abstract_screening` as target) | Model predicts relevant/not-relevant; evaluated against `label_abstract_screening` |
| R2 | Baseline = TF-IDF + **class-weighted** logistic regression | Brief + starter (exact hyperparameters given) | Code reproduces the starter protocol; metrics recorded |
| R3 | Primary dataset = the **course-provided 600-row sciebo file** (Nagtegaal_2019 subset; 19.3% positive). The brief's "around 2,000" refers to the full file, of which the course file is a verified subset | **Course starter (authoritative for the working dataset)** + brief | File copied to `data/synergy/Nagtegaal_2019.csv`; SHA-256 must equal `9f4b4f6b09ede8a2e3290ba9bef3ec7a606da7d7db487de32b2ba7dfb0697b02`; 600 rows, 116 positives |
| R4 | Model may be improved/replaced, but the point is the **HITL lifecycle** + evidence-driven development, not best accuracy | Brief + starter §1.4 | Report narrative covers the six HITL perspectives; every model change justified with evidence |
| R5 | Human interaction modes to support/study: include/exclude/unsure, confidence, exclusion reasons, disagreement resolution, reviewing system-selected papers | Brief | Implemented in the annotation workflow (T010) and/or discussed with evidence per mode |
| R6 | Six HITL perspectives must be addressed (limited labels, active screening, annotation quality, transparency, human–AI allocation, system evaluation) | Brief | One dedicated experiment/notebook section + result per perspective; report section per perspective |
| R7 | High recall must be maintained while reducing screening effort | Brief + van de Schoot et al. | WSS@95% / WSS@100% and recall-at-effort curves reported (metric definitions from van de Schoot et al. 2021) |
| R8 | Focus on T/A screening, **not** final inclusion | Brief + starter (target column stated) | Target label = `label_abstract_screening`; documented |
| R9 | Own human annotations on a small subset, compared with existing labels | Brief | Annotation task executed; agreement (e.g., Cohen's κ) vs. historical labels and (if 2+ annotators) between annotators |
| R10 | Living update: consider query results from Open Alex and/or IEEE Xplore | Brief | Documented query; results ranked by the trained model; top candidates presented for human review |
| R11 | **Evaluation discipline:** 3-way stratified split (60/20/20, SEED=42 → 360/120/120); **validation for all development/comparisons; test set reserved for final evaluation only** | **Course starter (mandated)** | Split code matches starter exactly; test set touched only in the final evaluation step; documented per experiment |
| R12 | **Reproduce the provided baseline** before extending it (starter: val accuracy 0.875, val macro F1 0.7875, 12,589 features) | **Course starter (recorded outputs)** | Our run of the starter protocol on the 600-row file matches the recorded outputs (same protocol/data; investigate any discrepancy before proceeding) |

### D.2 Reasonable assumptions (require user approval — see §G)
| ID | Assumption | Verification |
|----|------------|--------------|
| ~~A1~~ | *(Now CONFIRMED by course material: Nagtegaal_2019, official 600-row sciebo file — see R3/B.4/§I. No approval needed.)* | ✅ Verified 2026-11-03 |
| A2 | Pursue the **primary variant** (systematic review / nudges), **not** the CrisisMMD "crisis monitoring" alternative (alternative explicitly requires lecturer approval) | User confirmation (and/or lecturer) |
| A3 | Tech stack: **Python 3 + scikit-learn** (TF-IDF, LogisticRegression), **shap** (transparency), **pandas/matplotlib** (data & plots); OpenAlex **API** (free, no key needed for basic use) for the living update. Environment per Q8 (course `nlp-course` env on YourAI cluster vs. local) | User confirmation; `requirements.txt` |
| A4 | Evaluation design (updated): **course 3-way split (R11/R12) for the final model**; standard metrics on val + one final test report; **active-learning simulation (T009) is a separate simulation analysis on the full 600-row labeled set** (historical labels as proxy human screener, per ASReview's simulation approach) and is documented as such — it does not select the final model; comparison vs. random screening order | User confirmation |
| A5 | Deliverable = reproducible repo (notebooks + scripts) + written report; report format per course (TBC — possibly in the inaccessible Ilias resources) | User confirmation / Ilias content |
| A6 | Initialize a dedicated **git repository in the project folder** (the surrounding "repo" is the uncommitted home directory) | User confirmation |
| A7 | **Layout & starter adaptation:** keep `baseline.ipynb` at the project root; place the dataset at `data/synergy/Nagtegaal_2019.csv`; make **one documented path edit** in the starter (`../../data/synergy/…` → `data/synergy/…`) so it runs from our folder — all other cells untouched. (Alternative if the course expects its own repo layout on the YourAI cluster: tell me and we adapt.) | User confirmation |

### D.3 Open questions that block (or defer) implementation
| ID | Question | Blocks what | Who answers |
|----|----------|-------------|-------------|
| Q1 | What is in the two inaccessible Ilias resources (ref_id 1745316, 1745310)? May contain grading rubric, deadlines, or additional requirements. **Possibly partially resolved:** `baseline.ipynb` may be the content of one of them (see Q7). | Final confirmation of A5; possible new requirements | **User** |
| Q2 | How exactly is the human-annotation subtask administered (platform, subset size, second annotator, timing)? | T010 design (can start on a self-chosen subset in the meantime) | User / course |
| Q3 | Is an Open Alex API key expected, or is unauthenticated access acceptable? Is IEEE Xplore actually required or optional ("or")? | T013 (living update) | User / lecturer |
| Q4 | Should we use **ASReview itself** as a comparison baseline (simulation mode), or implement everything from scratch? (From-scratch is the default plan.) | Optional extra task T015 | User |
| Q5 | Deliverable details: report length/format, presentation, individual vs. group work, deadline? | Final documentation task | User (probably in Q1 content) |
| Q6 | Handling of the **54 empty-abstract records** in the course file (dedup is now moot: the course file has 0 duplicates). Default proposal: concatenate title + (possibly empty) abstract; model must handle title-only records. | T006 data preparation | User |
| Q7 | **Where did `baseline.ipynb` come from?** Was it downloaded from Ilias ref_id 1745316 or 1745310 (or another source)? If yes — is the *other* link's content still missing/needed? | Whether Q1 is fully or only partially resolved | **User** |
| Q8 | **Work environment:** will the project run on the **YourAI cluster** with the course `nlp-course` conda env (Python 3.10.19, as indicated by the starter's kernel metadata), or in a **local** Python environment? (Affects `requirements.txt`, where to execute, and how the starter's offline-download note applies.) | T005/T007 setup details | User |

---

## E. Proposed Architecture

> **Status:** structure created in T005 (2026-11-03). Done so far: `data/` (datasets in place), `src/data.py`, `notebooks/01_data_exploration.ipynb`, `requirements.txt`, `.gitignore`. Remaining `src/` modules and notebooks 02–09 are created by T007–T014 as approved.

**Decision: combination of Python modules + Jupyter notebooks.**
Justification: the course centers on *interactive exploration, error analysis, and explanation* (HITL perspectives, plots, case studies) → notebooks carry the narrative (and the starter notebook itself is the entry point). But the active-learning loop, metrics (WSS/RRF), and evaluation must be **repeatable and verifiable** → core logic lives in importable Python modules so results are reproducible and testable, while notebooks stay thin (import from `src/`).

```
Project  5 Topic Monitoring/
├── README.md                    # this file: plan, decisions, status, resume instructions
├── requirements.txt             # dependencies (scikit-learn, shap, pandas, matplotlib, requests)
├── .gitignore                   # data/, .ipynb_checkpoints/, venv, etc.
├── baseline.ipynb               # course starter (path edit per A7; then extended in §"Your experiments"
│                                #   or referenced by the numbered notebooks — decided at T004/T005)
├── data/
│   ├── synergy/
│   │   └── Nagtegaal_2019.csv   # official course dataset (sciebo, 600 rows; SHA-256 per R3)
│   ├── full/                    # OPTIONAL: full 2,019-row file for extra analysis (T009 sim, robustness)
│   ├── new_papers/              # Open Alex / IEEE Xplore query results (living update)
│   └── annotations/             # our own human annotations (CSV/JSON) + agreement results
├── src/
│   ├── data.py                  # load, clean (empty-abstract handling), the mandated 3-way split
│   ├── model.py                 # TF-IDF + class-weighted logistic regression baseline (exact starter protocol)
│   ├── active_learning.py       # screening loop + query strategies: uncertainty, certainty, random, mixed
│   ├── evaluate.py              # WSS@95/100, RRF@10%, recall-at-effort, precision/recall, vs. random
│   ├── explain.py               # SHAP / coefficient-based local + global explanations
│   └── allocate.py              # human–AI allocation: confidence thresholds, auto-exclude policy
├── notebooks/
│   ├── 01_data_exploration.ipynb      # starter task 1.1: EDA (balance, empty abstracts, text stats)
│   ├── 02_baseline_evaluation.ipynb   # starter tasks 1.2–1.3: reproduction gate (R12), class-wise metrics,
│   │                                  #   confusion matrix, ROC-AUC, error analysis / misclassified examples
│   ├── 03_improvements.ipynb          # starter task 1.4: literature-grounded improvements vs. baseline,
│   │                                  #   consistent eval setup; final test-set report at the very end
│   ├── 04_active_screening.ipynb      # HITL 1/2: which-to-screen-next; uncertainty vs. diversity vs. random (simulation)
│   ├── 05_transparency.ipynb          # HITL 4: SHAP explanations, per-paper and global; FP/FN case studies
│   ├── 06_allocation.ipynb            # HITL 5: confidence-threshold trade-offs (work saved vs. recall)
│   ├── 07_annotation_quality.ipynb    # HITL 3: our annotations vs. historical labels, agreement stats
│   ├── 08_living_update.ipynb         # R10: Open Alex query → rank new papers → human review list
│   └── 09_system_evaluation.ipynb     # HITL 6: WSS/RRF summary, final trade-off discussion
└── report/
    └── (final written report, format TBC — Q5; covers starter task 1.5 documentation)
```

**Responsibilities (one line each):**
- `baseline.ipynb` — the course's provided starting point; runs unchanged (apart from the one path edit, A7); its recorded outputs are our **reproduction gate** (R12).
- `src/data.py` — single source of truth for dataset loading/cleaning and the **mandated 3-way split** (R11); no other module reads raw CSV.
- `src/model.py` — builds the baseline with the **exact starter protocol** (R2/R12); swappable (per R4) without touching callers.
- `src/active_learning.py` — simulates the human screening loop using historical labels as the "human"; query strategies per van de Schoot et al. (2021). Simulation analysis only (A4) — does not select the final model.
- `src/evaluate.py` — all metric definitions (WSS@r, RRF@10%, class-wise metrics) implemented once; notebooks only plot.
- `src/explain.py` — per-paper SHAP explanations + global importance; outputs JSON/CSV for report use.
- `src/allocate.py` — given predicted probabilities, computes how much work can be skipped at each recall floor.
- Numbered notebooks — one section per experiment, aligned to starter tasks 1.1–1.5 and the six HITL perspectives; import from `src/`; re-runnable top-to-bottom.

---

## F. Actionable Development Plan

- [x] **T001 — Inspect the existing project files.**
  *Deps: — · Output: §C file analysis + plain-language summary · Acceptance: all files listed, typed, and related · Evidence: three PDFs read in full (2026-10-17); **updated 2026-11-03: `baseline.ipynb` inspected in full (4th file), typed as course starter, related.**
- [x] **T002 — Access and summarize the three course resources.**
  *Deps: — · Output: §B · Acceptance: each resource recorded with access status, factual summary, relevant requirements · Evidence: 1745320 accessed (Interpretable ML book); 1745316 & 1745310 → HTTP 403 (login), recorded as Q1. **Note: "complete" only for accessible content; Q7 asks whether `baseline.ipynb` came from one of them.**
- [x] **T003 — Verify the brief-referenced (full) dataset against the brief.**
  *Deps: T001 · Output: dataset facts in §C + §I · Acceptance: record count ≈ 2,000, positive rate ≈ 19%, columns understood, download reproducible · Evidence: full file 2,019 rows; 392/2,019 = 19.4%; re-downloaded 2026-11-03 (3,638,285 bytes, SHA-256 `abfbdb97…`), edge cases documented.*
- [x] **T003a — Investigate the new starter notebook; verify the official course dataset (sciebo).**
  *Deps: T001 · Output: §B.4, §C row 4, updated §D · Acceptance: starter content summarized; official dataset downloaded, checksummed, and related to the full file · Evidence: `baseline.ipynb` read in full (created 2026-11-03 13:52); sciebo link public, single CSV, 1,094,242 bytes, SHA-256 `9f4b4f6b09ede8a2e3290ba9bef3ec7a606da7d7db487de32b2ba7dfb0697b02`; 600 rows; 116/600 = 19.3% T/A positives; 34/600 = 5.7% final inclusion; 0 duplicates; 54 empty abstracts; 600 unique record_ids; **strict subset of the full file with zero field-level mismatches**; starter recorded outputs (360/120/120, 12,589 features, val acc 0.875, val macro F1 0.7875) recorded as *not yet re-executed*.*
- [x] **T004 — Get user approval:** A2 (variant), A3 (stack + environment per Q8), A4 (evaluation design), A5 (deliverable), A6 (git init), A7 (layout + one-line starter path adaptation), task order. *(A1 no longer needed — confirmed by course material.)*
  *Deps: T001–T003a · Output: decisions recorded in §G · Acceptance: explicit user approval (or documented changes) · Evidence: user approval 2026-11-03 ("yes that seems good to go"); Q7 answered (starter provided by lecturer via Ilias); Q8 answered (YourAI cluster, `nlp-course` env). Decisions recorded in §G.1.*
- [x] **T005 — Project setup.**
  *Deps: T004 · Output: folder structure per §E; dataset copied to `data/synergy/Nagtegaal_2019.csv` (SHA-256 must equal `9f4b4f6b…`); one documented path edit in `baseline.ipynb` (A7); `requirements.txt`; `.gitignore`; git init + first commit · Acceptance: structure exists; checksum matches; starter loads data from its new path (load cell only); repo initialized*
  *Evidence (2026-11-03): structure created (`data/{synergy,full,new_papers,annotations}`, `src`, `notebooks`, `report`, `scripts`); both datasets copied with SHA-256 re-verified after copy (both match §I); starter path edit is exactly one line in the load cell (`../../data/synergy/…` → `data/synergy/…`), notebook JSON validated (12 cells), path resolves from notebook location; `requirements.txt` + `.gitignore` created; git initialized with first commit `9806809` (8 files, clean tree).*
- [x] **T006 — Data module + exploration notebook (starter task 1.1).**
  *Deps: T005 · Output: `src/data.py` (incl. mandated split); `notebooks/01_data_exploration.ipynb` (class balance, 54 empty abstracts, 0 duplicates, text length distributions, sample records) · Acceptance: notebook runs end-to-end; findings documented; empty-abstract handling per Q6 decision*
  *Evidence (2026-11-03): `src/data.py` implements checksum-verified loading, `text`/`label` preparation (title-only records tolerated — Q6 default), and the exact mandated split protocol; `01_data_exploration.ipynb` executed end-to-end locally (kernel `python3`, pandas 2.3.0, matplotlib 3.10.0) with **0 error outputs**, 2 figures embedded; key outputs verified: (600, 6); 116/484 (19.3%); 34/566 (5.7%); 0 inclusions outside T/A passes; 54 title-only (3 = 5.6% T/A-passed); 0 duplicates; text lengths (≈277 vs ≈249 words by label); split 360/120/120 with 70/23/23 positives. Findings documented in the notebook's "Findings" + summary cells.*
  *Note: local execution is a development verification; the official run is on the cluster (`nlp-course` env). Outputs will be refreshed by the cluster run.*
- [x] **T007 — Reproduce + evaluate the baseline (starter tasks 1.2–1.3).**
  *Deps: T006 · Output: `src/model.py`; `notebooks/02_baseline_evaluation.ipynb`; **reproduction gate first: starter protocol → val accuracy ≈0.875, val macro F1 ≈0.7875, 12,589 features (R12);** then extension: precision/recall/F1 per class, confusion matrix, ROC-AUC, misclassified-example analysis with patterns (evidence vs. hypothesis) · Acceptance: gate numbers reproduced (discrepancy investigated before proceeding); extension runs on val only; test set untouched*
  *Evidence (2026-11-03, local sklearn 1.7.0): **gate passed with exact values — n_features 12,589; val accuracy 0.875; val macro F1 0.7875103293589896** (all match the starter's recorded outputs digit-for-digit). Extension (val only, test untouched): class-wise P/R/F1 (positive class: P 0.700, R 0.609, F1 0.651 — the critical weakness, 9 FNs); ROC-AUC 0.871, PR-AUC 0.687; all 15 val errors read one-by-one; error patterns documented (FNs = borderline implementation-science papers; FPs look nudge-like → label-boundary observation for R9; calibration drift: mean p 0.393 vs 0.192 base rate); train/val gap (acc 0.997→0.875, macro F1 0.996→0.788, ROC-AUC 1.000→0.871); one-sided global importance (CDS vocabulary). 0 error outputs, 1 figure. Official cluster confirmation of the gate still pending.*
- [x] **T008 — Evaluation framework (WSS, RRF@10, vs. random).**
  *Deps: T007 · Output: `src/evaluate.py`; recall-at-effort + WSS curves vs. random screening · Acceptance: WSS@95% and WSS@100% computed for baseline and random; curves plotted*
  *Evidence (2026-11-03): `src/evaluate.py` implements WSS@R, RRF@e, recall/precision-at-effort, random-permutation reference (van de Schoot et al. 2021 definitions); **unit sanity cases pass** (perfect ordering WSS@100 = 1−P/N, worst = 0, RRF exact) — an off-by-one found by the sanity check was fixed before use. Applied to the validation ranking (strict R11; N=120, 23 positives, indicative estimates): baseline WSS@95% **0.467** vs random 0.074±0.049; WSS@100% **0.092** vs 0.032±0.035 (one positive ranked 109th/120); RRF@10% **0.391** vs 0.101±0.057 (≈4×). Recall-at-effort curve plotted (25% effort → 0.696 recall; 50% → 0.913). Findings + implications recorded in notebook 02 §F. Full-dataset simulation WSS deferred to T009 (A4).*
- [x] **T009 — Active screening loop (HITL 1/2; simulation analysis, A4).**
  *Deps: T008 · Output: `src/active_learning.py`; `notebooks/04_active_screening.ipynb`; query strategies: uncertainty / certainty / random / mixed; effort-vs-recall comparison · Acceptance: loop simulated with historical labels as proxy human on the full 600-row set (documented as simulation, not model selection); at least 3 strategies compared; effect of starting labels (1, 5, 10) shown*
  *Evidence (2026-11-03): full-loop simulation (all 600 records labeled) for 4 strategies × n_start 1/5/10 (deterministic, seed 42). **`certainty` wins**: WSS@95 0.438 (ns=5) vs uncertainty 0.307 vs random 0.073; rounds to 95% recall 337 vs 416 vs 556 (≈40% less human work than random). `mixed` nearly matches certainty. Starting-label effect modest (best WSS@95 0.412–0.438 across ns 1–10). 100%-recall tail hard for all: even best config needs ~476/600 screenings (WSS@100 ≈ 0.21). Two bugs caught+fixed before use (rounds_to_recall seed offset; off-by-one in an earlier draft). Consistency verified for all 12 configs: WSS@100 == 1 − lastPos/N and rounds == lastPos. Case study: first 100 certainty queries 68% relevant (base 19.3%), last 100 → 0 (value is front-loaded). 0 error outputs, 2 figures.*
- [ ] **T010 — Human annotation subtask + annotation quality (HITL 3).** 🔄 *Tooling in progress (user approved: "yes u can prepare"); the actual annotating is the user's.*
  *Deps: T007 (model to compare against); course annotation opportunity (Q2 — answered: prepare tooling, user annotates) · Output: `data/annotations/`; `notebooks/07_annotation_quality.ipynb`; agreement stats (Cohen's κ vs. historical labels; between annotators if available) · Acceptance: a defined subset annotated by us; disagreements catalogued with reasons (per R5); comparison with existing labels reported*
- [x] **T011 — Transparency (HITL 4: why does the model think a paper is relevant?).**
  *Deps: T007 · Output: `src/explain.py`; `notebooks/05_transparency.ipynb`; per-paper SHAP explanations + global importance; case studies of true/false positives · Acceptance: explanations for at least ~10 concrete papers; at least one false positive dissected*
  *Evidence (2026-11-03): `src/explain.py` — for the linear baseline the local explanations are the **exact SHAP values** φᵢ = wᵢ(xᵢ−E[xᵢ]); exactness verified: contributions reconstruct the model logit to 2.2e-16. `shap.LinearExplainer` cross-check cell included (runs officially on the cluster — shap is there per user; not installed locally by decision). `05_transparency.ipynb` executed end-to-end (0 errors, 1 figure): global importance (|coef| + permutation on val; one-sided CDS vocabulary confirmed) + **12 per-paper case studies** (5 TP, 3 TN, 2 FP, 2 FN) with word-level pushes up/down; worst FP (rec 1008, antibiotic-prescribing feedback study) fully dissected — a scope disagreement, not a surface mismatch → concrete R9 annotation-quality instance. Findings documented in-cell.*
- [x] **T012 — Human–AI allocation (HITL 5: what can be deprioritized?).**
  *Deps: T008 · Output: `src/allocate.py`; `notebooks/06_allocation.ipynb`; auto-exclude threshold analysis (work saved vs. recall lost) · Acceptance: threshold table + curve; recommended operating point stated*
  *Evidence (2026-11-03): `src/allocate.py` (quantile-based auto-exclusion — calibration-robust; trade-off table / dense curve / largest-safe-exclusion / reliability diagram). `06_allocation.ipynb` executed, 0 errors, 2 figures, outputs verified. **Recommended operating points (val-scale):** 95% recall floor → auto-exclude **56/120 (46.7%)**, work saved 0.467, recall retained 0.957 (22/23), auto-exclusion precision 0.982 (1 relevant missed); 90% floor → 74/120 (61.7%), work saved 0.617, 2 missed, precision 0.973. **Cross-check: work saved at the 95% floor == T008 WSS@95 (0.467 exactly).** Reliability diagram documents mid-range miscalibration (mean p 0.28–0.44 vs empirical 0.02–0.27) → quantile thresholds justified; recalibration deferred to T014. Trade-off has a clear knee (bottom 40% costs 1 relevant paper; 70% costs 6). Recommended HITL policy: auto-exclude to the 95% floor + human second pass over the skipped batch (T014 quantifies).*
- [x] **T013 — Living update via Open Alex (and/or IEEE Xplore) (R10).**
  *Deps: T007; Q3 answered · Output: `data/new_papers/`; `notebooks/08_living_update.ipynb`; ranked list of new candidate papers + "review these N first" recommendation · Acceptance: query documented (reproducible); model ranks new papers; top list presented*
  *Evidence (2026-11-03): Q3 confirmed by user — unauthenticated Open Alex, IEEE Xplore skipped (brief says "and/or"). **Documented reproducible query:** 3 AND-pair filters (`nudge`+`physician` / `nudge`+`clinician` / `nudge`+`healthcare professional`, `title_and_abstract.search`, per-page 100, `sort=publication_date:desc`, polite-pool mailto), merged + deduped by OpenAlex id; abstracts reconstructed from `abstract_inverted_index` (229/257). Frozen snapshot `data/new_papers/openalex_snapshot_2026-11-03.json` (257 works, 2024: 38, 2025: 73, 2026: 146; newest 2026-10-27). `08_living_update.ipynb` executed, 0 errors, outputs verified: pool scored with the gate model (train only) — p mean 0.379 / median 0.367 / max 0.631 / min 0.241; bands p≥0.5: 24, 0.3–0.5: 197, <0.3: 36. **Top-10 table** (all genuinely on-topic: #1 A1c-testing electronic nudge p=0.631, #2 ALARM-trial CDS p=0.619, #3 PCP decision-making under suggested alternatives p=0.598, #4 electronic alerts for lab test ordering p=0.589); **bottom-5 noise check** (off-topic: philosophy essay, "Data science" record, sharenting paper, dementia editorial; p ≤ 0.263 — clean gap vs top-10 ≥ 0.547). **Top-4 explanations** auditable (CDS vocabulary: electronic, orders, tests, cds, alert, decision support, compliance, laboratory, prescriptions). **Recommendation: review the 24 papers with p ≥ 0.5 first (9.3% of pool)** — quantile-based (probabilities miscalibrated, ranking sound). Live re-run cell (section D) executed: same 257 works as the snapshot at fetch time; degrades gracefully offline; does not write into the repo. Quarterly refresh cadence suggested.*
- [ ] **T014 — System evaluation & final report (HITL 6 + starter task 1.5).**
  *Deps: T008–T013 · Output: `notebooks/09_system_evaluation.ipynb`; **single final test-set evaluation of the final model**; `report/` final report answering all six HITL questions + documentation of the evidence-driven cycle; README updated · Acceptance: each of the six perspectives has a documented result; test set used exactly once; full reproducible run instructions verified from a clean state*

*(Optional, only if Q4 answers yes: T015 — compare against ASReview simulation mode on the same dataset.)*

---

## G. Decisions and Questions

### G.1 Decisions confirmed (user or course material)
- **A1 — Dataset = Nagtegaal_2019, official 600-row sciebo file** — confirmed by the course's own starter material (2026-11-03, §B.4/§I).
- **User approval of the full plan (2026-11-03):** all of A2–A7 + task order approved:
  1. **A2 — Variant:** primary "systematic review / nudges" variant.
  2. **A3 — Stack:** Python 3 + scikit-learn + shap + pandas/matplotlib; OpenAlex API for the living update.
  3. **A4 — Evaluation design:** course 3-way split for the final model (val for development, test reserved); AL simulation as separate analysis on the full 600-row set; WSS@95/100 & RRF@10 vs. random.
  4. **A5 — Deliverable:** reproducible repo + report (format TBC via Q1/Q5).
  5. **A6 — Version control:** `git init` inside the project folder (done, T005).
  6. **A7 — Layout & starter adaptation:** dataset at `data/synergy/Nagtegaal_2019.csv`; one documented path edit in `baseline.ipynb`; starter otherwise untouched (done, T005).
  7. **Task order** per §F (T010/T013 may move earlier if the course timeline requires).
- **Q7 answered (2026-11-03):** `baseline.ipynb` was **provided by the lecturer via Ilias** — legitimate course material, approved for use and extension.
- **Q8 answered (2026-11-03):** official execution environment = **YourAI cluster, course `nlp-course` conda env** (Python 3.10.19). The local Windows machine is for development/verification only (local versions: pandas 2.3.0, sklearn 1.7.0, matplotlib 3.10.0; `shap` not installed locally).
- **shap handling (2026-11-03, user):** shap is available in the cluster env (user will install it there if not); write the code targeting shap, run what is runnable locally. Consequence: T011's local run used the exact linear-formula path (equivalent for this model); the `shap.LinearExplainer` cross-check cell is the official SHAP verification and runs on the cluster.
- **Q3 answered (2026-11-03, user):** proceed with **unauthenticated Open Alex** (no API key; polite-pool mailto `raj.22010810@gmail.com`); **IEEE Xplore skipped** (the brief says "Open Alex and/or IEEE Xplore"). → T013 executed.
- **Q2 answered (2026-11-03, user):** "yes u can prepare" — I build the annotation tooling (sheet, schema with the five R5 interaction modes, agreement-stats code); **the user does the actual annotating** at their own pace. If the course later defines its own official subtask (platform/timing/second annotator — still unknown, see Q1), the tooling is designed to adapt (its schema is a superset of the course's likely requirements).

### G.2 Decisions requiring user approval
- *(none outstanding — all plan items approved 2026-11-03. New items will be recorded here before execution, per project rules.)*

### G.3 Information the user needs to provide
- **Q1:** content of the remaining blocked Ilias link(s) (possibly rubric/deadlines/extra requirements). Low priority — the starter notebook is now the most concrete course instruction we have; share whenever convenient.
- **Q2:** *(partially answered 2026-11-03 — tooling approved for us to prepare, the user will do the annotating; see G.1. If the course defines an official subtask — platform, timing, second annotator — share it and the tooling will be adapted.)*
- **Q3:** *(answered 2026-11-03 — unauthenticated Open Alex, IEEE Xplore skipped; T013 executed. See G.1.)*
- **Q5:** deliverable format, deadlines, individual vs. group. Needed for T014.
- **Q6:** *(default applied in T006: title + possibly-empty abstract concatenated; title-only records tolerated. Raise an objection if you prefer different handling — changing it now is cheap.)*

### G.4 Risks, dependencies, limitations
- **Blocked course resources (Q1):** may contain additional/contradicting requirements — plan may need revision once content is known (partially mitigated: starter notebook already arrived and is now the most concrete course instruction we have).
- **Template artifacts in the starter notebook** ("toxic comments", script-name mismatch): ignored as requirements, but must not be "fixed" silently or copied into our deliverable narrative.
- **No publication dates in either dataset file:** the "living" aspect cannot be evaluated on the files alone; it depends on external queries (Open Alex/IEEE) and their stability. (Mitigation: document query + results snapshot in `data/new_papers/`.)
- **Small dataset (600 records):** model headroom is limited (by design per the brief); overfitting risk with any complex model → baseline stays simple per R2/R4. A 120-record test set has wide confidence intervals → report uncertainty (e.g., bootstrap) where relevant.
- **Label subjectivity:** historical T/A labels are one reviewer cohort's judgments; our annotations may legitimately disagree — this is expected and is itself an analysis object (R9), not an error to eliminate.
- **Starter outputs not yet re-executed by us:** the 0.875/0.7875 numbers are *recorded* course outputs; our reproduction (T007 gate) is the first execution on the official environment.
- **Version drift between local and cluster:** local verification uses pandas 2.3.0 / sklearn 1.7.0; the cluster's `nlp-course` env versions are unverified. The T007 gate is judged on the **cluster** run; a local pre-flight is development aid only. If local and cluster results differ slightly, investigate (sklearn version, BLAS, random-state behavior) before accepting either.
- **`shap` path not yet executed anywhere:** code + cross-check cell are written (T011) and the local run used the exact linear-formula path (verified to 2e-16). The first execution of the shap code path happens on the cluster — if it errors (API/version differences), fix it then and document (small risk: `LinearExplainer` is a stable API).
- **Git identity:** commits use the pre-existing global identity `RajDumbre <raj.22010810@gmail.com>` (verified 2026-11-03; no new identity invented).

---

## H. Instructions for the Next Session

Whenever a new session starts (context lost, model restarted), follow **exactly** this procedure:

1. **Read this README.md first** (it is the source of truth for plan, decisions, and task history).
2. **Inspect the current directory** and relevant files (list contents; open key files; check timestamps).
3. **Compare actual files against the documented state** (e.g., does `data/synergy/Nagtegaal_2019.csv` exist yet? Has `baseline.ipynb` been modified? Which notebooks/scripts exist?).
4. **Revalidate completed tasks where practical** — never trust a checkbox without checking the artifact (run the notebook, diff the file, recompute the checksum against R3's SHA-256).
5. **Reconcile discrepancies** between this README and the actual files: investigate first; do not blindly overwrite either side.
6. **Update this README** with any new verified information (status table at top, §G decisions, §F task statuses).
7. **Identify the earliest unfinished task** in §F whose prerequisites (dependency tasks) are satisfied.
8. **Check authorization:** implementation tasks (T005 onward) require explicit user approval of the plan (T004). "Update the README" / "inspect more" ≠ approval to implement.
9. **Continue only within granted permissions** (no installs, no destructive ops, no dataset/model work without approval).
10. **Report:** what was verified, what changed, what remains, and the single next action.

Never reset the checklist because a new session started. If this README is missing, reconstruct state from the files before proceeding. If the project directory is not writable, state the limitation and provide proposed content instead of claiming it was saved.

---

## I. Verification Log (Phase One evidence)

| Check | Method | Result |
|-------|--------|--------|
| Directory listing (2026-10-17) | `Get-ChildItem -Force` | 3 PDFs; no code, no README (at the time) |
| PDF text extraction (2026-10-17) | `pypdf` (Python 3.12.3, pypdf 6.21.1) → temp .txt | All 3 PDFs extracted cleanly (9+9+3 pages); read in full |
| Course resource 1745320 (2026-10-17) | HTTP GET (direct Ilias link) | 200 → *Interpretable Machine Learning* book site (3rd ed., C. Molnar) |
| Course resources 1745316, 1745310 (2026-10-17) | HTTP GET ×2 each | 403 (Ilias login required); no bypass attempted |
| Full dataset (2026-10-17) | GET from brief's GitHub URL | 3,638,285 bytes; 2,019 rows; 392 pos (19.4%); 101 final inclusion; 169 empty abstracts; 11 duplicates; no date column |
| **Directory listing (2026-11-03)** | `Get-ChildItem -Force` + timestamps | 4 files: 3 PDFs (2026-10-14), `baseline.ipynb` (created **2026-11-03 13:52:09**, 13,658 B), README.md (2026-10-17). No data, no src/, no other files. |
| **`baseline.ipynb` inspection (2026-11-03)** | Full notebook read (cells + metadata) | Starter notebook: tasks 1.1–1.5; data path `../../data/synergy/Nagtegaal_2019.csv`; 3-way split 360/120/120 (SEED 42, stratified); TF-IDF (1–2g, min_df=2, max_features=20k, sublinear) → 12,589 features; LR (balanced, max_iter=1000, rs=42); **recorded outputs: val acc 0.875, val macro F1 0.7875** (kernel "NLP Course", Python 3.10.19); template artifacts noted. Not executed, not modified by us. |
| **sciebo link (2026-11-03)** | HTTP GET (public share) | Accessible without login; contains exactly one file: `Nagtegaal_2019.csv` |
| **sciebo dataset download (2026-11-03)** | GET → `D:\Temp\opencode\Nagtegaal_2019_sciebo.csv` | 1,094,242 bytes; **SHA-256 `9f4b4f6b09ede8a2e3290ba9bef3ec7a606da7d7db487de32b2ba7dfb0697b02`**; 600 rows; 6 columns (same schema); 600 unique record_ids (range 1–2018); **116/600 = 19.3%** T/A positives; 34/600 = 5.7% final inclusion; **0 duplicates**; 54 empty abstracts; titles match nudges topic |
| **Subset check (2026-11-03)** | Re-downloaded full file from brief's URL (3,638,285 B; SHA-256 `abfbdb973aa125f26ce872a5193c931d0690f7fe2e1fb75551de9c0acecd200f`); joined on `record_id`, compared all fields | Full = 2,019 rows (392 pos = 19.4%); **600-row sciebo file is a strict subset: all ids present, 0 field-level mismatches** |
| Brief cross-check (2026-11-03) | Keyword scan of brief text (sciebo/synergy/600/download/notebook/split) | Brief references only the full GitHub URL + "around 2,000"; sciebo link, 600-row subset, starter, and split discipline are **not in the brief** → they originate from the starter material |
| Git state (2026-11-03) | `git status` / `git log` | Repo root = user's home directory, branch `master`, **zero commits** (unchanged) |
| Temp artifacts (2026-11-03) | `Get-ChildItem D:\Temp\opencode` | Previous session's verification artifacts cleaned up; folder now holds unrelated work from another project (out of scope, untouched) |
| User approval (T004, 2026-11-03) | Conversation | Plan approved (A2–A7 + task order); Q7: starter provided by lecturer via Ilias; Q8: YourAI cluster, `nlp-course` env |
| T005 setup (2026-11-03) | `New-Item` dirs; `Copy-Item`; `python hashlib`; `git init/commit` | Structure created; `data/synergy/Nagtegaal_2019.csv` SHA-256 `9f4b4f6b…b0697b02` verified after copy; `data/full/Nagtegaal_2019.csv` SHA-256 `abfbdb97…cd200f` verified after copy; `requirements.txt`, `.gitignore`, `data/annotations/README.txt` created; git root-commit `9806809` (8 files), working tree clean |
| Starter path edit (T005, 2026-11-03) | `edit` (1 replacement) + JSON validation | Exactly one line changed in `baseline.ipynb` load cell: `../../data/synergy/Nagtegaal_2019.csv` → `data/synergy/Nagtegaal_2019.csv`; notebook JSON valid (12 cells); relative path resolves from the notebook's location; all other cells byte-identical |
| Local env survey (2026-11-03) | `importlib` probes | pandas 2.3.0, scikit-learn 1.7.0, matplotlib 3.10.0, nbclient/nbformat/ipykernel available (notebook execution possible locally); **shap missing locally** (T011 concern, cluster env unverified) |
| T006 data module (2026-11-03) | `src/data.py` written; pre-computation script run | Checksum-verified loader (raises on mismatch / duplicate ids); `prepare()` (title+abstract concat, title-only tolerated, `label` = T/A target); `make_splits()` = exact starter protocol (360/120/120 on 600 rows); pre-computed findings: 116 T/A passes → 34 ultimately included (29.3%); 0 inclusions outside T/A passes; 54 title-only (3 = 5.6% passed); text ≈277 vs ≈249 words (pos/neg); split balance 70/23/23 |
| T006 EDA notebook (2026-11-03) | Built with `nbformat`, executed with `nbclient` (kernel `python3`), outputs inspected programmatically | `notebooks/01_data_exploration.ipynb` ran end-to-end, **0 error outputs**, 2 PNG figures embedded; all key outputs verified: (600, 6); 116/484; 34/566; "Of 116 T/A passes, 34"; 54 empty abstracts; 0 duplicates; "train: 360 val: 120 test: 120"; 70/360, 23/120. Findings documented in-cell (incl. implications table) |
| T007 reproduction gate (2026-11-03) | `src/model.py` (exact starter protocol); fit on train (360), evaluate on val (120) | **Exact match with starter's recorded outputs: n_features = 12,589; val accuracy = 0.875; val macro F1 = 0.7875103293589896** (sklearn 1.7.0, local). Gate cell shows `match = True` for all three. Train sanity: acc 0.997, macro F1 0.996, ROC-AUC 1.000 (overfitting gap documented) |
| T007 evaluation + error analysis (2026-11-03) | `notebooks/02_baseline_evaluation.ipynb` executed, 0 error outputs, outputs verified | Val class-wise: pos P 0.700 / R 0.609 / F1 0.651 (9 FN); neg P 0.910 / R 0.938 / F1 0.924 (6 FP); confusion [[91,6],[9,14]]; ROC-AUC 0.8709, PR-AUC 0.6872; all 15 errors read individually; patterns: FN mean p 0.404 (near threshold), FP mean p 0.554; title-only records: 0 errors among them (hypothesis not supported); calibration: mean p 0.393 vs 0.192 base rate; top positive coefs: reminders/system/decision/electronic/computer; strongest negative coef ~1e-4 (one-sided importance) |
| T008 WSS/RRF framework (2026-11-03) | `src/evaluate.py`; unit sanity cases; applied to val ranking; random reference (2,000 perms) | Sanity: perfect ordering WSS@100 = 1−P/N, worst = 0, RRF exact (caught + fixed an off-by-one before first use). Val results: **WSS@95% = 0.467** (screen 64/120 for 22/23 positives) vs random 0.074±0.049; **WSS@100% = 0.092** (screen 109/120 — one positive at rank 109) vs 0.032±0.035; **RRF@10% = 0.391** (9/23 in first 12) vs 0.101±0.057; recall-at-effort curve (0.391@10%, 0.696@25%, 0.913@50%) plotted vs random mean. Full-set simulation WSS: T009 |
| T009 active screening (2026-11-03) | `src/active_learning.py`; 12 full-loop simulations (4 strategies × ns 1/5/10, seed 42, ~225 s); `notebooks/04_active_screening.ipynb` executed, 0 errors, 2 figures, outputs verified | Summary: certainty WSS@95 0.438/0.435/0.412, WSS@100 0.207–0.213, rounds-to-95% 337–353; mixed 0.430–0.433; uncertainty 0.250–0.307 / 0.002–0.003 / 416–450; random 0.035–0.073 / 0.000–0.013 / 556–579. **Consistency check passed for all 12 configs** (WSS@100 == 1 − lastPos/N; rounds_to_recall(1.0) == lastPos) — this check caught a seed-offset bug in `rounds_to_recall`, fixed and re-verified. Case study (certainty ns=5): first 12 queries 9/12 relevant (p≈0.52–0.55); first 100 queries 68% relevant vs 19.3% base; last 100 → 0%; WSS@95 0.215 after 100 labels → 0.438 final |
| T011 transparency (2026-11-03) | `src/explain.py`; pre-computed all cited numbers; `notebooks/05_transparency.ipynb` executed (fallback path — shap absent locally by decision), 0 errors, 1 figure, outputs verified | **Exactness:** contributions reconstruct the model logit to 2.2e-16 (formula = exact SHAP for linear model; background = train mean). shap fallback message printed (cross-check cell will run on cluster). Global: top coefs reminders 0.957 / system 0.838 / decision 0.799 / electronic 0.794 / computer 0.768 / computerized 0.750 / "the intervention" 0.721; permutation importance (val, 20 reps) flatter, max Δacc ≈ 0.008 (top: shared, laboratory, offered, promoting, services). **12 case studies** verified in outputs: TP rec 39/164/288/101/1106 (CDS vocabulary fires); TN rec 293/224/1531 (context words push down); **FP rec 1008 dissected** (p=0.616; "the intervention", feedback, antibiotics, prescriptions, "percentage of" push up — scope disagreement, R9 instance); FN rec 1948 (decision + intervention up, women/informed/mortality down), rec 1034 (weak signal — genuinely borderline) |
| T012 allocation (2026-11-03) | `src/allocate.py`; pre-computed trade-off + operating points; `notebooks/06_allocation.ipynb` executed, 0 errors, 2 figures, outputs verified | Trade-off table (val, N=120, P=23): auto-exclude 10–40% → exactly 1 relevant missed (recall 0.957), prec_autoexcl 0.917→0.979; 50–60% → 2 missed (0.913); 70% → 6 missed (0.739). **Operating points: 95% floor → auto-exclude 56/120 (46.7%), work saved 0.467, recall retained 0.957, precision 0.982; 90% floor → 74/120 (61.7%), 0.617, 0.913, 0.973.** **Cross-check vs T008: work saved @95% floor (0.467) == WSS@95 (0.467).** Reliability: bin mean p 0.281/0.344/0.438 vs empirical 0.053/0.018/0.269 (mid-range overconfidence); p≥0.6 → empirical 0.833–1.000. Knee at ~40–50% documented |
| T013 living update (2026-11-03) | Live Open Alex query (unauthenticated, 3 AND-pair filters, polite pool); snapshot frozen at `data/new_papers/openalex_snapshot_2026-11-03.json`; pre-computed all cited numbers; `notebooks/08_living_update.ipynb` executed (incl. live re-run cell), 0 errors, outputs verified | **Snapshot:** 257 unique works (2024: 38, 2025: 73, 2026: 146), newest 2026-10-27, 229/257 abstracts reconstructed from `abstract_inverted_index`. **Scoring (gate model, train only):** p mean 0.379 / median 0.367 / max 0.631 / min 0.241; p≥0.5: 24, 0.3–0.5: 197, <0.3: 36. **Top-10 verified on-topic** (p 0.631→0.547; A1c electronic nudge, ALARM CDS trial, PCP decision-making, electronic alerts, influenza-vaccine nudges, iNUDGE, EHR alert compliance, NUDG-ED, catheter feedback, nephrology CV-risk); **bottom-5 verified off-topic** (p ≤ 0.263; "the algorithmic patient" essay, "Data science" record, sharenting, dementia editorial). **Top-4 explanations** = learned CDS vocabulary (electronic, orders, tests, cds, alert, decision support, compliance, laboratory, prescriptions). **Live re-run cross-check: same 257 works as the frozen snapshot** at fetch time. Recommendation (quantile-based): review p≥0.5 (24 papers, 9.3% of pool) first |

*Current temp verification artifacts (NOT part of the project, re-downloadable): `D:\Temp\opencode\Nagtegaal_2019_sciebo.csv` (official 600-row file), `D:\Temp\opencode\Nagtegaal_2019_full_github.csv` (full 2,019-row file).*
