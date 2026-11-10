# Video Presentation Plan and Guidelines

This document defines the segment distribution, quality rules, recording deadlines, and script template for the Ember Alert group presentation video (ENSF 611 Project).

---

## 1. Overview & Grading Context

- **Weight:** 18 of 50 project marks (evaluated under Rubrics 3a through 3g).
- **Duration Constraint:** Between **7:00 and 10:00** total length.
- **Target Length:** Exactly **9:00** across 8 coordinated segments.
- **Team Requirement:** All 5 group members must speak on camera/voiceover.
- **Storage Rule:** Video files are large binary assets and **must never be committed to git**. Upload all recordings to the designated shared drive.

---

## 2. Segment Distribution Table

| Segment | Topic / Content | Length | Speaker | Rubric Reference |
|:---:|---|:---:|:---:|:---:|
| **A** | **Problem & Client:** Decision point at initial assessment, operational risk, false alarms vs. missed large fires | 1:00 | **Navjot (WS4)** | 3a |
| **B** | **Dataset & Leakage:** 2006–2025 Alberta wildfire data, target definition, 22 dropped leakage columns | 1:30 | **Satyam (WS1)** | 3b |
| **C** | **Pipeline & Linear Models:** Feature preprocessing, Dummy and size-only baselines, Logistic Regression | 1:30 | **Jubayer (WS3)** | 3c |
| **D** | **Tree Models:** Random Forest (bagging), Gradient Boosting (sample weights), overfitting curve across depths | 1:00 | **Navjot (WS4)** | 3c, 3e |
| **E** | **Kernel & Distance Models:** RBF SVC (subset tuning), k-NN, distance weighting, tie-breaking | 1:00 | **Nikita (WS5)** | 3c |
| **F** | **Results & Success Criteria:** Model comparison table, PR/ROC curves, recall at 10% budget, proposal success criteria | 1:30 | **Iesrat (WS2)** | 3d, 3e |
| **G1** | **Interpretation & Impact:** Permutation feature importance, coefficient interpretation, operational deployment impact | 1:00 | **Jubayer (WS3)** | 3e, 3f |
| **G2** | **Deviations, Limitations & Wrap-Up:** Chronological drift check, known limitations, client recommendations | 0:30 | **Nikita (WS5)** | 3g |
| **Total** | | **9:00** | *(All 5 members)* | |

---

## 3. Production Rules & Quality Standards

1. **One Idea Per Slide:** Avoid cluttered slides. Each slide should convey a single clear message supported by a visual (chart, table, or diagram).
2. **Numbers From Frozen Results:** Every reported metric (AP, ROC-AUC, recall@10%, counts) must come directly from `results/` generated after the **Friday, Nov 20 results freeze**. Never use approximate or prototype figures.
3. **Describe Before Interpreting:** When showing a plot or table, state what the axes and curves represent before explaining the machine-learning takeaway.
4. **Natural Delivery:** Do not read slides word for word. Use conversational, confident delivery matching your prepared script.
5. **Technical Specifications:**
   - **Resolution:** Full HD 1080p (1920 $\times$ 1080), 16:9 widescreen.
   - **Audio:** Dedicated headset microphone or USB condenser microphone in a quiet room with minimal reverb. Avoid laptop built-in microphones.
   - **Buffer:** Include a **10-second silent lead-in** and a **5-second tail** on every recording to ensure smooth cross-fades during final video assembly.
6. **File Naming Convention:**
   - Format: `seg_<letter>_<speaker>.mp4`
   - Examples: `seg_A_navjot.mp4`, `seg_B_satyam.mp4`, `seg_C_jubayer.mp4`, `seg_D_navjot.mp4`
7. **Target Pace:** ~130 to 145 spoken words per minute. (A 1:00 segment is roughly 130–140 words; a 1:30 segment is roughly 200–215 words).

---

## 4. Deadlines & Storage Location

- **Shared Drive Folder:** [Google Drive: EmberAlert_Video_Recordings](https://drive.google.com/) *(access restricted to group members)*
- **Script Drafts Due:** **Sunday, Nov 22, 2026** (reviewed by the team for timing and number consistency)
- **Raw Recordings Due:** **Tuesday, Nov 24, 2026 at 23:59**
- **Video Editing & Final Export (Issue #54):** **Wednesday, Nov 25, 2026**
- **Submission & Link Verification (Issue #55):** **Thursday, Nov 26, 2026**

---

## 5. Segment Script Template

All speakers must format their segment script in `docs/video/scripts/script_<letter>.md` using the following standard template:

```markdown
# Segment <Letter>: <Title>
- **Speaker:** <Name>
- **Target Duration:** <M:SS>
- **Slide Count:** <Number of slides>

---

## Slide 1: <Slide Title>

### What the viewer sees
- Visual description: (e.g., Clean slide with Alberta map showing historical fire points; bulleted decision timeline).
- Graphics / figures: (e.g., `figures/problem_timeline.png`).

### What I say
(Word-for-word spoken transcript for this slide).

### Numbers used (with source file)
- Metric 1: (e.g., 27,828 fires, 932 large (3.3%) from `src/features.py` / `results/comparison_table.csv`).
- Metric 2: (e.g., 99.7% area burned from `scripts/baseline_check.py`).

---

## Slide 2: <Slide Title>
...
```
