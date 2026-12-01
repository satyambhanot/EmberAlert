# Segment F: Results and success criteria
- Speaker: Iesrat Jahan
- Target length: 1:30
- Recording file: `seg_F_iesrat.mp4`
- Slides: 3

## Slide 1: Gradient Boosting has the highest test AP

### What the viewer sees
Table with Gradient Boosting highlighted:

| Model | Test AP | Recall at 10% |
|---|---|---|
| Gradient Boosting | 0.610 | 87.1% |
| SVC (RBF) | 0.604 | 85.5% |
| Linear SVC | 0.601 | 86.0% |
| Logistic Regression | 0.599 | 86.6% |
| Random Forest | 0.581 | 86.6% |
| k-NN | 0.568 | 83.3% |
| Size only (baseline) | 0.444 | 74.7% |

### What I say
> "This table shows the results on the test set. Besides average precision, we report recall at ten percent. That is the share of large fires found among the ten percent of fires with the highest scores. Gradient Boosting has the highest average precision, 0.610. The two support vector machines and logistic regression are very close behind. The size-only baseline is much lower, at 0.444."

### Numbers used (with source file)
- Test AP and recall at 10%: `results/test_metrics.csv`
- The dummy baseline is left off the slide (test AP 0.033, recall 8.6%): `results/test_metrics.csv`

## Slide 2: Full models find more large fires than size alone

### What the viewer sees
- Plot: `figures/recall_vs_budget.png`
- Dashed lines: 5% and 10% of fires flagged
- At 10%: full models 83% to 87%
- At 10%: size only 75%

### What I say
> "This figure shows the share of large fires each model finds as we flag more fires. The dashed lines mark five and ten percent. The curves rise quickly, then level off. The six models that use all the features stay close together, above the size-only baseline. At ten percent, they find 83 to 87 percent of large fires, compared with 75 percent."

### Numbers used (with source file)
- Curves and budget lines: `figures/recall_vs_budget.png`
- Recall at 10%: `results/test_metrics.csv`

## Slide 3: The proposal's targets are met

### What the viewer sees
- Test AP: 0.610, size only 0.444
- Recall at 10%: 87.1%, size only 74.7%
- Target of about 80% met (95% interval: 82.0% to 91.6%)
- Extra 5% target: 68.8% (target 65%)

### What I say
> "Our proposal set three tests: beat the baselines on average precision, find clearly more large fires than size alone, and find about 80 percent of them in the top ten percent. Gradient Boosting passes all three. It finds 87.1 percent, with a 95 percent interval from 82.0 to 91.6. It also passes a stricter five percent target that we added."

### Numbers used (with source file)
- Test AP, recall, interval, and recall at 5% (68.8%): `results/test_metrics.csv`
- Proposal targets: `docs/proposal/proposal_v5.tex`
- The 65% target at 5%: `src/reporting.py`; logged in `docs/DEVIATIONS.md`
