# Segment G1: Interpretation and impact
- **Speaker:** Md Jubayer Khan
- **Target Duration:** 1:00
- **Slide Count:** 1

---

## Slide 1: A useful ranking is not yet a deployment decision

### What the viewer sees
- Show the frozen model's recall at 10% and the size-only baseline recall at 10%.
- Show the difference in percentage points and the number of large fires found.
- Show about 139 alerts per year at a 10% budget; note the costs of misses and false alarms.
- Source line: `results/test_metrics.csv`; final interpretation in notebook section 6.

### What I say
Our current verdict is: this model is not yet good enough to recommend for deployment. At a ten-percent alert budget, the workload is about 139 fires per year on average. The frozen results must tell us how many large fires that captures and whether it improves on the size-only baseline; those final values are not available yet, so we should not claim a performance gain. A missed large fire can mean delayed crews and greater risk to people, property, and the environment. But every false alarm also draws crews away from other incidents, so recall alone is not enough: precision and the bootstrap intervals matter too. Finally, this is historical Alberta data, not a prospective trial. Even a strong test score would support further evaluation with duty officers, not automatic dispatch.

### Numbers used (with source file)
- About 139 alerts per year: 10% of 27,828 fires over the 20 seasons from 2006 through 2025 (`data/fp-historical-wildfire-data-2006-2025.csv`).
- Winning model recall, large fires found, size-only baseline gap, precision, and intervals: insert from the frozen `results/test_metrics.csv` and confirm against notebook section 6 before recording.

---

## Finalize before recording
- Notebook section 6 is not present in the current `wildfire_project.ipynb`; issue #27 is still open.
- Replace the result-dependent cues with frozen values and confirm the verdict against the comparison.
- Paste the slide into section G1 of the shared deck and apply `docs/slides/DESIGN.md` when available.
- Rehearse to 0:50-1:10; do not record with unfilled result cues.
