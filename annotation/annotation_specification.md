# Annotation Specification: Title/Abstract Screening for "Nudges for Healthcare Professionals"

Project 5 (Research Scout), Deliverable 2: Human Annotation and Quality Evaluation.
HITL 2026, HSBI. Team: Raj Dumbre, Shruti Edke, Yashi Jain.

| | |
|---|---|
| Label Studio config | [`label_studio/labeling_config.xml`](label_studio/labeling_config.xml) |
| Tasks (30 records) | [`label_studio/tasks.json`](label_studio/tasks.json) |
| Reference labels (hidden from annotators) | [`label_studio/reference.csv`](label_studio/reference.csv) |
| Project instructions (shown in Label Studio) | [`label_studio/instructions.html`](label_studio/instructions.html) |
| Exported annotations, main round (one file per annotator) | [`export/per_annotator/`](export/per_annotator/) |
| Exported annotations, pilot | [`export/pilot/`](export/pilot/) |
| Quality notebook | [`../notebooks/07_annotation_quality.ipynb`](../notebooks/07_annotation_quality.ipynb) |

---

## 1. Goal

Decide, from the title and abstract alone, whether a paper should pass to full-text reading
in the systematic review of Nagtegaal et al. (2019), *"Nudging healthcare professionals
towards evidence-based medicine: A systematic scoping review"* (Journal of Behavioral Public
Administration 2(2), doi:10.30636/jbpa.22.71).

The labels are used to:

1. measure how consistently humans apply the review's eligibility criteria (agreement);
2. find where and why they disagree (disagreement catalogue);
3. compare human judgements with the historical screening decisions used to train the
   baseline model (`label_abstract_screening`);
4. test quality checks and aggregation rules before the labels are used for model training.

The screening decision is **not an objective label** (project brief). Two careful reviewers
can read the same abstract differently. Disagreement is something we measure, not only an error.

## 2. Annotation unit

One **paper record**: its title and abstract, exactly as in the course dataset. 3 of the 30
records have no abstract and are judged from the title (rule R4).

Annotators do **not** see the model's prediction, the historical decision, authors, journal
or year. The original review also screened blind to authors and journals.

### 2.1 Context, bias and responsibility

| What | Shown? | Why |
|---|---|---|
| Title and abstract | Shown | The only evidence the original title/abstract screeners had |
| Eligibility criteria, decision rules, examples | Shown (collapsible panel above each task) | Annotators can check the rules without leaving the task |
| Baseline model's prediction | Hidden | Avoids anchoring on the model. This deliverable measures human-only judgements; model-assisted annotation is a separate, optional condition |
| Historical screening decision | Hidden (`reference.csv`, opened only by the analysis) | Avoids copying the label we compare against |
| Authors, journal, year | Hidden | Avoids prestige and recency bias, as in the original review |
| Probability band of the record | Hidden, and task order shuffled | Avoids expecting "easy" or "hard" items in blocks |
| Teammates' answers | Hidden until all three have submitted (R7) | Keeps the judgements independent, which agreement measures assume |

**Privacy.** The papers are published research, so there is no personal data in the items. The
annotators' own data is protected: Label Studio exports identify annotators by numeric ID,
optional aliases (A1–A3) are used in the analysis, and leftover drafts, which contain account
emails, are removed from the exports before they are committed to the public repository.

**Worker safety.** There is no harmful or distressing content. A session takes 30 to 45 minutes,
with a suggested break halfway.

## 3. Sample

30 records from the **training split** of the course dataset (60/20/20, seed 42). The test set
is never annotated. Records are stratified by the baseline model's predicted probability into
three bands of 10 (band edges p = 0.293 / 0.367):

- **high**: 5 historically included records, 4 near-miss excludes, and the one training record
  where the model and the historical decision disagree;
- **mid** and **low**: 10 records each from the band edges.

So the sample deliberately over-represents hard and borderline papers. 5/30 are historical
includes (17 %, close to the dataset's 19 %). The task order in Label Studio is shuffled
(seed 42), so the bands are not shown in blocks.

**Overlap:** every record is annotated independently by all **3 team members**, which gives
3 judgements per item (the course asks for 3 to 5).

### 3.1 Who annotates

The three team members (Raj Dumbre, Shruti Edke, Yashi Jain).

- **Expertise needed:** reading scientific abstracts in English, and enough methods knowledge
  to tell an experiment from a review, survey or opinion piece (C4). Clinical expertise is not
  needed, because the criteria are about who is targeted, what kind of intervention it is and
  what the study design is, not about medical content.
- **Training:** reading this specification once, then the 5-task pilot with a group discussion
  (section 11). The guideline panel in the interface repeats the rules during annotation.
- **Why us:** we know the review question from earlier project work, and the course setting
  makes outside annotators unrealistic. The drawback is that we wrote the rules ourselves, so
  agreement is probably higher than with outside screeners (section 12).
- **Note:** one annotator entered decisions prepared beforehand, so their Label Studio timings
  reflect data entry rather than reading time.
- **Escalation:** cases the rules cannot settle are marked *Unsure* with a note. They are
  handled by aggregation and, if the team chooses, discussed after everyone has finished
  (section 10).

## 4. Labels

### 4.1 Screening decision (required, single choice)

| Label | Meaning |
|---|---|
| **Include** | No eligibility criterion is clearly violated. The paper goes to full-text reading. |
| **Exclude** | At least one criterion is clearly violated. |
| **Unsure** | A criterion cannot be judged from the text, and the answer would change the decision. |

### 4.2 Exclusion reason (required when Exclude, single choice)

The **first** clearly violated criterion in the priority order of R9 (Off-topic → C1 → C2 → C3 → C4). The categories are the exclusion
reasons in the original review's PRISMA flow diagram.

| Reason | Criterion |
|---|---|
| Not on healthcare professionals | C1 |
| Not a nudge | C2 |
| Not on evidence/guidelines or behaviour | C3 |
| Not an experiment | C4 |
| Off-topic | not about healthcare decisions at all |

### 4.3 Confidence (required, 1 to 5 stars)

1 = guess, 3 = probably right, 5 = certain.

### 4.4 Note (required for Unsure, optional otherwise)

Free text: what information was missing, or why the case is difficult.

## 5. Eligibility criteria

These are taken from the original review's *Scope of review* section. A paper is eligible if it
deals with nudges applied to healthcare professionals on the individual level to promote
evidence-based medicine, and reports an experiment.

| | Criterion | Passes | Fails |
|---|---|---|---|
| **C1** | **Target: healthcare professionals** | physicians, GPs, residents, nurses, pharmacists, therapists, clinical teams | interventions aimed at patients, the public, students only, veterinarians, administrators |
| **C2** | **Intervention is a nudge**: it changes how a decision is presented or supported, without ruling out options or changing economic incentives (Münscher et al., 2016 taxonomy) | *decision information*: feedback, peer comparison, simplified or reframed information; *decision structure*: defaults, order sets, changing effort or option order; *decision assistance*: reminders, alerts, prompts, checklists, decision support | financial incentives or pay-for-performance; mandates, bans, restricted formularies; formal education or training alone |
| **C3** | **Aim: evidence-based behaviour**, i.e. decisions in line with evidence or clinical guidelines | guideline adherence, appropriate ordering or prescribing, screening, vaccination, hand hygiene | outcomes only about attitudes, knowledge, costs or patients' health, with no professional behaviour |
| **C4** | **Experiment**: an empirical comparison of two or more conditions | RCT, cluster RCT, controlled trial, before-after study, interrupted time series, a **trial protocol** | systematic or narrative review, the guideline itself, editorial, opinion, legal or ethics essay, case report, cross-sectional survey, purely qualitative study |

## 6. Decision rules

- **R1 (Exclude):** if one criterion is clearly violated, choose *Exclude* and give that
  criterion as the reason. If several fail, give the first in the priority order of R9 (Off-topic → C1 → C4).
- **R2 (Include when not ruled out):** if no criterion is clearly violated, choose *Include*.
  Title/abstract screening is a filter for full-text reading, so a wrongly excluded paper is
  lost for good, while a wrongly included one costs a few minutes later.
- **R3 (Unsure):** use *Unsure* only when you cannot tell whether a criterion holds **and** the
  answer would change the decision. Always write the reason in the note. Do not use *Unsure*
  for "include, but with low confidence"; use a low confidence rating for that.
- **R4 (Title only):** judge from the title with the same rules. Exclude only if the title
  itself clearly violates a criterion (e.g. a guideline or an ethics essay). Otherwise choose
  *Unsure* or *Include*.
- **R5 (Text only):** use only what is written. Do not look the paper up or use knowledge of
  the authors or journal.
- **R6 (Multi-component interventions):** if at least one component is a nudge (e.g.
  education plus reminders, or outreach plus audit and feedback), C2 passes.
- **R7 (Independence):** annotate alone. Do not discuss items with teammates until all three
  of you have submitted all 30 tasks.

The next three rules were added after the pilot (section 11). They do not change C1 to C4.
They only make it clearer how to apply them.

- **R8 (Software, IT and display changes: nudge or general system improvement?):** a change
  to software, an IT system or a data display passes C2 only if it **steers a professional
  towards a specific evidence-based or guideline-based action at the moment of a clinical
  decision**. Ask: *what should the clinician do differently because of this change?*
  - **Nudge (C2 passes):** a reminder, alert or prompt that appears during a consultation or
    order entry; a default or pre-filled order set; a checklist; a risk score or recommendation
    shown **with** the action it calls for; a display that highlights values outside a
    guideline target or flags an overdue test.
  - **General system improvement (C2 fails):** a new or faster system, data migration,
    interoperability or data extraction; reporting or tracking tools aimed only at managers or
    audits; a display redesign that only makes data easier to read or interpret, with no
    targeted action.
  - **Cannot tell:** if the abstract does not say what clinicians see at the moment of the
    decision, and that would change the decision, choose *Unsure* (R3). Write "R8: unclear
    whether shown at decision point" in the note.
- **R9 (Priority when several criteria fail):** check the criteria in this fixed order and
  stop at the **first clear failure**. That one is the exclusion reason:
  1. **Off-topic:** the paper is not about healthcare or clinical decision-making at all (e.g.
     grant writing, driving, veterinary work outside healthcare).
  2. **C1:** not on healthcare professionals.
  3. **C2:** not a nudge.
  4. **C3:** not on evidence or guidelines, or no professional behaviour.
  5. **C4:** not an experiment.

  A clear failure later in the list still decides the case when earlier criteria are only
  unclear. For example, if C1 is unclear but the paper is clearly a narrative review, choose
  *Exclude: Not an experiment*. You may list other failing criteria in the note, but select
  only one reason.
- **R10 (Title and abstract do not match):** sometimes the abstract seems to belong to a
  different paper, or it is only an excerpt such as an introduction or history section and
  does not describe the paper in the title.
  - If they clearly describe **different papers**, ignore the abstract and decide from the
    title alone, as in R4.
  - If they describe the **same paper with a different emphasis**, decide from the abstract,
    because it has more detail.
  - In both cases, write "R10: title/abstract mismatch" in the note and lower your confidence
    rating by at least one star.

## 7. Examples and difficult cases

The examples are made up and are **not** among the 30 annotated records, so they do not give
away answers.

| Example | Decision | Why |
|---|---|---|
| "Randomised trial of electronic prompts to reduce unnecessary laboratory tests ordered by hospital physicians" | Include | C1 to C4 all met |
| "Text-message reminders to improve patients' medication adherence" | Exclude: Not on healthcare professionals | the nudge targets patients |
| "Pay-for-performance and diabetes care quality in general practice" | Exclude: Not a nudge | changes economic incentives |
| "Updated national guideline for the management of hypertension" | Exclude: Not an experiment | a guideline, not a study of how to get clinicians to follow it |
| "A three-day workshop to train nurses in wound-care guidelines: a before-after study" | Exclude: Not a nudge | training alone is not a nudge |
| **Difficult:** "Educational outreach visits with audit and feedback to improve antibiotic prescribing" | Include | feedback is a nudge, so R6 applies |
| **Difficult:** "Qualitative interviews on why GPs override drug-interaction alerts" | Exclude: Not an experiment | the topic fits, but no interventions are compared |
| **Difficult:** "Protocol for a cluster-randomised trial of an order set in primary care" | Include | a trial protocol counts for C4 |
| **Difficult:** "Effect of a clinical decision support system on patient outcomes" (no professional behaviour reported) | Unsure + note | C3 depends on whether ordering or prescribing behaviour is measured, which the abstract does not say |
| **Software (R8):** "An EHR pop-up recommending statins for patients above a risk threshold: a before-after study" | Include | the prompt steers towards a guideline action at the decision point |
| **Software (R8):** "Migrating a hospital to a new electronic health record: effects on documentation time" | Exclude: Not a nudge | a general system improvement with no targeted evidence-based action |
| **Display (R8):** "A redesigned laboratory results screen and how quickly physicians read it" | Exclude: Not a nudge | it only makes data easier to read; no action is targeted |
| **Display (R8):** "Colour-flagging HbA1c values above the guideline target in the results view: cluster RCT on treatment intensification" | Include | the display highlights a guideline target and steers towards an action |
| **Priority (R9):** "A narrative review of reminders for patients' self-care" | Exclude: Not on healthcare professionals | C1 fails first, so the reason is C1 even though C4 also fails |

## 8. Interface (Label Studio)

Label Studio Community Edition (tested with 1.23.2). The config is in
[`label_studio/labeling_config.xml`](label_studio/labeling_config.xml).

- Collapsible panels at the top repeat C1 to C4 and R1 to R10, define every label ("Label
  definitions", following the Lab 06 banking example) and give the examples, so annotators do
  not need this document open.
- Title (bold), then a "TITLE ONLY" warning where applicable, then the abstract.
- Controls: decision (radio), exclusion reason (radio, shown only after *Exclude*),
  confidence (5 stars), note (text).
- Skipping is disabled. Every task needs a decision.
- `maximum_annotations = 3`, so each task stays open until all three annotators have done it.
- Label Studio records the time spent on each task (`lead_time`), which the quality checks use.

Setup and export instructions are in [`README.md`](README.md).

## 9. Quality control

The checks are run in the notebook on the exported data. Thresholds were fixed before
annotation.

1. **Gold (control) items.** 4 of the 30 records are controls whose decision follows directly
   from the rules and agrees with the historical decision: two clear includes (a computerised
   reminder RCT; a guideline-based decision-support trial) and two clear excludes (a veterinary
   guideline; an ethics essay). They look like any other task. An annotator below **75 %** on
   the gold items is flagged. Their judgements are down-weighted in reliability-weighted
   aggregation, and their disagreements are checked first.
2. **Rule consistency.** Flags *Exclude* without a reason, a reason on a non-*Exclude*,
   *Unsure* without a note, and a missing confidence rating.
3. **Speed.** Flags a task submitted in under **15 s** with an abstract, or under **4 s** for a
   title only. Nobody can read an abstract that fast.
4. **Straight-lining.** Reports the share of each annotator's most frequent decision. A value
   near 1.0 means one answer was given almost everywhere.
5. **Agreement with the historical reference.** Accuracy, recall of historical includes, and
   Cohen's κ per annotator. This is used as a check, not as truth (see section 1).

## 10. Agreement and aggregation

- **Agreement:** mean pairwise raw agreement, Cohen's κ for each annotator pair, Fleiss' κ, and
  Krippendorff's α (nominal), computed on the 3-way labels and on include/exclude only.
- **Aggregation strategies**, all compared with the historical decisions:
  - **majority vote** (main strategy): a tie or an *Unsure* majority means *needs discussion*;
  - **confidence-weighted vote**: votes weighted by their 1 to 5 confidence;
  - **filtered majority vote**: majority vote using only annotators who pass the gold items
    (≥ 75 %), i.e. quality control by worker filtering;
  - **reliability-weighted vote**: votes weighted by each annotator's gold-item log-odds;
  - **any-include rule**: include if at least one annotator says include or unsure. This is the
    liberal rule often used at title/abstract stage, and it maximises recall.
- **Disagreement resolution:** items marked *needs discussion* (a tie or an *Unsure* majority)
  are resolved by the **any-include rule**, in line with R2: at title/abstract stage a wrongly
  excluded paper is lost for good. Optionally, the team can review these items after all
  annotation is finished and record an agreed decision in
  [`export/adjudication.csv`](export/adjudication.csv) (written by the notebook as a template).
  An agreed decision overrides the rule.

## 11. Pilot and refinement log

Run the pilot **before** annotating the 30 tasks, on 3 to 5 training records that are **not** in
the sample. Use the same interface, then discuss, then refine this document.

| Date | Pilot items | Problem found | Change made |
|---|---|---|---|
| 2026-12-17 | 5 pilot records (`pilot_tasks.json`), annotated independently by all three, then discussed | C2 was hard to apply to software-based interventions and graphical displays: annotators could not tell a nudge from a general system improvement | Added **R8**: a software, IT or display change is a nudge only if it steers towards a specific evidence-based action at the moment of decision. Otherwise it is a general system improvement (C2 fails) or, if unclear, *Unsure*. Added software examples to section 7 |
| 2026-12-17 | same | When several criteria failed, annotators chose different exclusion reasons for the same paper | Added **R9**: a fixed priority order (Off-topic → C1 → C2 → C3 → C4); the first clear failure is the reason |
| 2026-12-17 | same | One record's abstract did not match its title (it read like an excerpt from another text) | Added **R10**: different papers → decide from the title (as in R4); same paper → decide from the abstract. In both cases note the mismatch and lower the confidence rating |
| 2026-12-17 | same | Overall eligibility criteria | No change to C1 to C4. The new rules only make clear how to apply them |

Problems already found and fixed during design, before any annotation:

| Problem | Change |
|---|---|
| Training-only interventions were ambiguous for C2 (the brief's examples include "education") | Formal training alone = not a nudge. Combined with a nudge component = passes (R6). |
| Trial protocols have no results: are they experiments? | A protocol counts for C4. |
| *Unsure* was used for low-confidence includes, which wasted the label | R3: *Unsure* only when it would change the decision. Low confidence goes in the star rating. |
| Annotators could anchor on the model's suggestion | The model's prediction is not shown in this deliverable (human-only). |

## 12. Known limitations

- 30 items and 3 annotators give wide confidence intervals for κ and α. One item changes raw
  agreement by about 3 percentage points.
- The annotators are the system's designers and wrote these rules, so agreement is probably
  higher than it would be with outside screeners.
- The sample over-samples borderline papers, so agreement here is lower than on a random
  sample of the dataset.
- The historical labels come from the original screeners with their own reading of the
  criteria. Our rules are reconstructed from the published paper, so systematic differences
  (e.g. on feedback interventions) are expected.
- Only 4 gold items, so gold accuracy moves in steps of 25 %.

## 13. Mapping to the course's Annotation Design Canvas (Lab 06)

| Canvas box | Where it is covered |
|---|---|
| 01 Application goal & human contribution | Section 1 |
| 02 Target concept & draft definition | Sections 1 and 5 (criteria C1–C4) |
| 03 Annotation unit | Section 2 |
| 04 Response schema | Section 4 |
| 05 Difficult & exceptional cases | Section 6 (R3, R4, R6, R8–R10) and the difficult cases in section 7 |
| 06 Example archetypes | Section 7 (typical, counterexample, borderline) |
| 07 Who should annotate? | Section 3.1 |
| 08 Instructions & decision path | Section 6 (criteria in R9 order, then R1–R3) and [`label_studio/instructions.html`](label_studio/instructions.html) |
| 09 Context, bias & responsibility | Section 2.1 |
| 10 Annotator's interface | Section 8 and [`label_studio/labeling_config.xml`](label_studio/labeling_config.xml) |
| 11 Pilot plan & what to test | Section 11 |
