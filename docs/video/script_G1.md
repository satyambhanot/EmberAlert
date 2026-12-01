# Segment G1: Is it good enough?
- Speaker: Md Jubayer Khan
- Target length: 1:00
- Recording file: `seg_G1_jubayer.mp4`
- Slides: 2

## Slide 1: Good enough as a decision aid

### What the viewer sees
- About 139 alerts in an average year
- About 40 large fires caught, 6 missed
- About 99 false alarms (2.44 per large fire)
- Not an automatic dispatch rule

### What I say
> "Is it good enough? We think so, as a decision aid, but not as an automatic dispatch rule. If the test results hold, an average year brings about 139 alerts. About 40 are large fires and 99 are false alarms, while about six large fires are missed. We have no cost figures, so Alberta Wildfire must decide whether that trade-off is acceptable."

### Numbers used (with source file)
- About 47 large fires among 1,391 fires a year; 139 alerts, about 40 large, 99 false, 6 missed, 2.44 false alarms per large fire: `wildfire_project.ipynb`, Step 6
- These apply the test-set rates to an average year; they are not counts from one real year.

## Slide 2: Size matters most; the best model is not settled

### What the viewer sees
- Recall at 10%: 87% against 75% for size only
- Biggest AP drops: size 0.32, spread rate 0.11
- Fires from 2022 to 2025: Gradient Boosting is fifth of six

### What I say
> "Compared with size alone, recall rises from 75 to 87 percent. Still, size at assessment matters most to Gradient Boosting, followed by spread rate. One limitation is that the best model is not settled. On fires from 2022 to 2025, Gradient Boosting drops to fifth of six. So the simpler logistic regression may be the better choice."

### Numbers used (with source file)
- Recall at 10%, 87.1% and 74.7%: `results/test_metrics.csv`
- Permutation importance, AP drop 0.321 and 0.115: `wildfire_project.ipynb`, Step 5
- Later fires: Gradient Boosting AP 0.687, fifth of the six non-baseline models; the two linear models and the RBF SVC reach 0.733 to 0.735: `results/chronological/test_metrics.csv`
