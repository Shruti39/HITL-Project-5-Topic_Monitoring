NOTE (Deliverable 2): the annotation round now runs in LABEL STUDIO, not in this
spreadsheet. See annotation/README.md. The two CSVs below remain the source of
the 30-record sample: scripts/build_label_studio_tasks.py builds the Label Studio
tasks from them. Do not fill in annotation_sheet.csv.

Annotation tooling for Project 5 (T010 — HITL perspective 3: annotation quality)
================================================================================

WHAT IS THIS
------------
- annotation_sheet.csv : 30 records from the TRAIN split of the course
  dataset. You are the annotator. Read each title + abstract and fill in the
  blank columns. The model's suggestion (model_says, at the 0.5 threshold) is
  shown so you can agree or disagree with it — that is one of the course's
  five interaction modes. The HISTORICAL screening decision is deliberately
  NOT in this file (blind annotation).
- annotation_key.csv   : the historical decisions for these 30 records.
  DO NOT OPEN before you have finished the sheet; the analysis code reads it
  automatically when comparing your annotations with the history.

HOW TO ANNOTATE
---------------
1. Open annotation_sheet.csv in Excel / Google Sheets / LibreOffice.
2. For every row, fill in:
   - your_decision           include | exclude | unsure
   - confidence              1 (weak) .. 5 (strong)
   - your_reason             one short line (required for "exclude";
                             for "unsure": why unsure)
   - disagree_with_model     yes | no   (does your decision differ from
                             model_says?)
   - reason_for_disagreement one short line, if "yes"
3. Save the file with the SAME name. Do not rename, reorder, or add columns
   (extra free text is fine as long as the existing columns stay as they are).
4. Leave the filled file in this folder and re-run
   notebooks/07_annotation_quality.ipynb top to bottom — all analyses
   activate automatically.

THE 30 RECORDS (why these)
--------------------------
- Drawn from the TRAIN split only (360/120/120 course split, seed 42), so the
  reserved test set is never touched (R11).
- Stratified in three bands by the model's probability (terciles of the train
  probabilities; band edges p = 0.293 / 0.367):
    high (p >= 0.367) : 5 historically included (3 confident, 2 borderline),
                        4 near-miss excludes, and 1 record where the model and
                        the history disagree (rec 699, p = 0.504);
    mid  (0.293-0.367): 5 at the top + 5 at the bottom of the band;
    low  (p < 0.293)  : 5 at the top + 5 at the bottom of the band.
- 3 of the 30 are title-only (no abstract) — annotate from the title alone,
  as the original screeners had to do for 54 such records.
- Selection is fully deterministic (band edges by rank, no random sampling),
  so the sheet is reproducible from the gate model.

WHAT THE ANALYSIS ANSWERS (R9)
------------------------------
- Agreement rate and Cohen's kappa of YOUR decisions vs. the historical T/A
  decisions (one reviewer cohort's judgment — disagreement is EXPECTED and is
  itself the analysis object, not an error to eliminate).
- Where you disagree with the model (at the 0.5 threshold) and why — the five
  interaction modes (R5) are recorded per record.
- How your reported confidence relates to your decisions.
- (Optional) inter-annotator kappa if a second annotator fills a copy at
  data/annotations/annotation_sheet_annotator2.csv.
