# Video plan

The video is worth 18 of 50 marks and has to run between 7 and 10 minutes. We aim for 9:00, with all five of us
speaking.

## Segments

| Segment | Content | Length | Speaker |
|---|---|---|---|
| A | Problem and client: the decision at the first assessment, false alarms against missed large fires | 1:00 | Navjot |
| B | Dataset and leakage: 2006 to 2025 data, target definition, the 22 columns dropped for timing | 1:30 | Satyam |
| C | Pipeline, baselines and logistic regression | 1:30 | Jubayer |
| D | Trees: Random Forest, Gradient Boosting, overfitting curve | 1:00 | Navjot |
| E | SVC and k-NN: subset tuning, distance weighting, ties | 1:00 | Nikita |
| F | Results: comparison table, curves, recall at a 10% budget, the proposal's success criteria | 1:30 | Iesrat |
| G1 | Interpretation and impact: permutation importance, coefficients, what it means for a duty officer | 1:00 | Jubayer |
| G2 | Deviations, limitations, wrap-up | 0:30 | Nikita |

## Rules

1. One idea per slide.
2. Every number comes from `results/` after the results freeze on Fri Nov 20. No prototype figures.
3. Say what a figure shows before saying what it means.
4. Do not read the slides word for word. Aim for about 130 to 145 words per minute (roughly 135 words for a 1:00
   segment).
5. Record at 1080p with a headset microphone in a quiet room. Leave 10 seconds of silence at the start of each file and
   5 seconds at the end.
6. Name files `seg_<letter>_<name>.mp4`, for example `seg_A_navjot.mp4`.
7. Video files never go into git. Upload them to the shared drive folder (Navjot adds the link here once it exists).

## Deadlines

| What | When |
|---|---|
| Script drafts, reviewed by the team for timing and numbers | Sun Nov 22 |
| Raw recordings | Tue Nov 24, 23:59 |
| Edit and export (#54) | Wed Nov 25 |
| Upload and link check (#55) | Thu Nov 26 |

## Script template

Write each script in `docs/video/script_<letter>.md`:

```markdown
# Segment <letter>: <title>
- Speaker:
- Target length:
- Slides:

## Slide 1: <title>

### What the viewer sees
<what is on the slide, which figure files>

### What I say
<the words, as spoken>

### Numbers used (with source file)
- <number> (<file it comes from>)
```
