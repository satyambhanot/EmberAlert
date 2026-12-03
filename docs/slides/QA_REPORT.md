# Presentation QA report

Deck: `docs/slides/EmberAlert_slides.pptx` (29 slides: 23 recorded, 6 appendix), built on the University of Calgary
`Dynamic.potx` template by `docs/slides/build_deck.py`. Script: `docs/video/script.md`. Date of this check: Thu
Dec 3, 2026.

## 1. Requirement-to-slide coverage

| Requirement | Slides |
|---|---|
| Problem, client, decision moment, why it matters (3a) | 2, 3, 4 |
| Proposal targets, including the one we added (3a) | 4, 16 |
| All eight deviations and their reasons (3a) | 18 (four methods changes), 19 (extra target, no F1, one confusion matrix, no false-alarm limit) |
| Dataset: source, size, target, rarity, missing values (3b) | 5, 6 |
| Timing rule, leakage, named fires, features kept (3b) | 7 |
| Pipeline and honest evaluation (3b, 3c) | 8 |
| Baselines, with the 0.519 vs 0.444 labelling (3c) | 9 |
| The four model families and how they differ (3c) | 10, 11 |
| Tuning, chosen settings, SVC on a quarter of the rows (3c) | 12 |
| Model comparison, top four within 0.011 (3c, 3d) | 13 |
| Ranking changes by evaluation; model chosen using the test set (3c, 3d) | 14 |
| Recall at a 10% budget, with interval and size-only comparison (3d) | 15, 16 |
| Confusion matrix and annual estimates, labelled as estimates (3d, 3e) | 17 |
| "Are our results good enough?" answered (3e) | 20, 21 |
| Limits, next steps, two answers (3e) | 21, 22 |
| Full tables, curves, importance, depth curve, 2022 to 2025 split, references | Appendix A to F (24 to 29) |

## 2. Numbers checked

`build_deck.py` loads the saved results and stops with an error if any headline number changes. Checked this way:
559 named fires, 65.3% large; 27,269 unnamed, 2.1% large; 27,828 fires, 932 large (3.3%); 27.9% missing fuel type; 10.2%
missing weather; test AP 0.610 / 0.604 / 0.601 / 0.599 / 0.581 / 0.568 / 0.444 / 0.033; out-of-fold size-only AP 0.519;
cross-validation leader Linear SVC 0.629 with Gradient Boosting 0.620 fifth of six; 2022 to 2025 leader Linear SVC 0.735
with Gradient Boosting 0.687 fifth of six; recall at 10% 87.1% (82.0 to 91.6) against 74.7%; recall at 5% 68.8%; the 10%
budget counts (557 flagged, TP 162, FP 395, FN 24, TN 4,985); annual estimates 139 / 40 / 99 / 6; 2.44 false alarms per
large fire found.

## 3. Visual inspection

Every slide was exported to PDF through Microsoft PowerPoint (not LibreOffice) and viewed as an image, two rounds.
Round one found: three titles wrapping to two lines (shortened), caption overlap on slides 5 and 13, a caution box
over the logo on slide 14, and weak k-NN and RBF sketches. All were fixed and re-inspected. Final state: no text
overflow, no overlap with the logo or slide number, titles on one line, source line on every content slide.

Type sizes, read from the file: titles use the template's title style (44 pt master); body text is 20 to 28 pt on
the main slides; key numbers are 40 to 60 pt; the matrix labels on slide 17, the sketch captions on slides 10 and 11
and the appendix table captions are 16 to 18 pt; source lines are 14 pt. So the body text is a little below the
22 pt target on some slides (20 to 21 pt) and captions are 14 to 16 pt. The main exception is the picture text inside `recall_vs_budget.png` (slide 15) and the appendix figures, which come
from `figures/` and are small at slide size; slide 15 puts the two numbers that matter next to the chart in large type.

## 4. Known differences and open items

* **Confusion matrix versus the repo figure.** Slide 17 uses the 10% budget (557 flagged: TP 162, FP 395, FN 24, TN
  4,985). `figures/best_model_confusion_matrix.png` uses the training-score cutoff (562 flagged: TP 162, FP 400, FN 24,
  TN 4,980). Both are correct for what they define. Do not show the two together without saying which is which.
* **Permutation importance wording.** The deck says 0.32 and 0.11 (0.1147). Report section 06 says "at most 0.12 for the
  rest" and section 04 says 0.115. All are consistent in value; the report wording should be aligned by whoever owns it.
* **Animations and Morph are not played back.** The XML is validated and PowerPoint opens and exports the file, but
  Slide Show playback was not tested. See `ANIMATIONS.md` for the 10-minute manual check.
* **Timing is an estimate.** `docs/video/timing.py` gives 9:04 at 135 words per minute, about 9:15 with hand-overs.
  No one has recorded it. The limit is 10:00, so there is about 45 seconds of room.
* **Unverified report numbers** that are not on the slides: the grid mean 0.6255 in section 04 and the split counts
  22,262 / 746 and 5,566 / 186 need `scripts/report_numbers.py` with scikit-learn installed. The slides use 5,566 and 186,
  which come from the results files.
* **Template.** `Dynamic.potx` is not in git (university template). To rebuild, put it at `docs/slides/Dynamic.potx`.
* **Speaker notes** are in the pptx, not in the PDF.

## 5. Improvement summary (old deck to new deck)

* New template (University of Calgary), 23 recorded slides instead of 22, one idea per slide, takeaway titles.
* The old deck still carried a stale 42.9% figure for named fires; the new one uses the verified 65.3% of 559.
* Added: the 0.519 vs 0.444 explanation, the "top four within 0.011" slide, the model-selection-on-test-set disclosure,
  the 10% budget matrix and annual estimates, an explicit "are our results good enough?" answer, and all eight
  deviations with reasons.
* Replaced text-only model slides with conceptual boundary sketches (marked "not our data").
* One script, one speaker per block, with `[click]` cues, replaces the eight segment scripts.
* Real click animations and transitions (one Morph), with a spec and a manual test list.
* Generation is scripted and checked: one command rebuilds the pptx, notes and animations from the results files.

## 6. Self-evaluation against the video rubric (18 marks)

Marked as a strict reader would, assuming the video follows this deck and script as planned. These are estimates, not
predictions of the grade.

| Item | Max | Estimate | Reason |
|---|---|---|---|
| 3a Problem and deviations | 3 | 2.5 | Clear problem, targets and all eight deviations with reasons. Deviations are told fast (about 50 seconds). |
| 3b Dataset | 2 | 1.5 to 2 | Source, size, target, missing values and leakage rule are all shown. Little on data quality beyond missingness. |
| 3c Model comparison | 3 | 2.5 | Same workflow, tuning table and four families shown. Honest about a model chosen on the test set. Model slides explain ideas, not much else. |
| 3d Results | 3 | 2.5 | Test, out-of-fold and 2022 to 2025 views, intervals, targets, confusion matrix. Reading the numbers at this speed is demanding. |
| 3e Interpretation and impact | 3 | 2.5 | Answers "good enough?" with three levels, says estimates are estimates, names next steps. The impact has no cost figures. |
| 3f Clarity | 2 | 1.5 | Short slides and plain narration. Risk: the script is dense at 135 words a minute, and one take per speaker. |
| 3g Design | 2 | 1.5 to 2 | Consistent template, large type, native charts, source lines. Appendix figures are small. |
| **Total** | 18 | **about 14.5 to 15.5** | Delivery matters more than any slide change now: a rehearsed, correctly clicked recording. |

The largest remaining risks are not in the deck: the recording has not been made, five voices need to sound consistent,
and the clicks need one live rehearsal.
