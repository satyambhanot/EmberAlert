# Segment D: Tree Models
- Speaker: Navjot Singh Shienh
- Target length: 1:00 (about 140 words with numbers read aloud, ~62 s at 135 wpm)
- Recording file: `seg_D_navjot.mp4` (pending shared deck consistency pass and recording)
- Slides: 3 (Section D in shared deck)

## Slide 1: Two tree ensembles, weighted for rare large fires

### What the viewer sees
- Random Forest (bagging): 300 deep trees, averaged
- Gradient Boosting (boosting): shallow trees in sequence
- Large fires: 932 of 27,828 (3.3%)
- Forest: balanced class weights
- Boosting: balanced sample weights

### What I say
> "We built two tree ensembles. Random Forest uses bagging: it averages 300 deep trees, each trained on a bootstrap sample, to cut variance. Gradient Boosting adds shallow trees one at a time, each correcting earlier errors, to cut bias.
>
> Because large fires are rare, Random Forest uses balanced class weights. Gradient Boosting has no such option, so we pass it balanced sample weights."

### Numbers used (with source file)
- 300 trees in the Random Forest: `src/models/trees.py`
- 932 of 27,828 fires are large (3.3%): `scripts/baseline_check.py`
- Background, not on the slide: class weights 14.92 (large) and 0.52 (small) on the training split, about 29 times: `docs/report/sections/04_trees.tex`
- Gradient Boosting gets `compute_sample_weight("balanced", y)` as `clf__sample_weight`: `src/models/trees.py`

## Slide 2: Unlimited depth gives the best validation score

### What the viewer sees
- Plot: `figures/random_forest_depth_curve.png`
- Depth 2 underfits: validation AP 0.392
- Gap at depth 12: 0.473; with no limit: 0.422
- No limit: best validation AP, 0.578

### What I say
> "This plot shows Random Forest training and validation average precision by tree depth. At depth 2 it underfits. With deeper trees, training climbs to 1. The gap is widest at depth 12, yet validation is best with no depth limit."

### Numbers used (with source file)
- Training / validation AP: depth 2: 0.415 / 0.392; depth 12: 0.978 / 0.505; no limit: 1.000 / 0.578: `results/depth_curve.csv`
- The gap is training AP minus validation AP; it is widest at depth 12 (0.473) and 0.422 with no limit: `results/depth_curve.csv`

## Slide 3: Gradient Boosting beats Random Forest: 0.610 vs 0.581

### What the viewer sees
- Random Forest: no depth limit, leaf size 1
- Test AP 0.581, recall at 10% 86.6%
- Gradient Boosting: 200 trees, depth 2, rate 0.1
- Test AP 0.610, recall at 10% 87.1%

### What I say
> "The grid search also chose no limit. That forest scores 0.581 on the test set. Gradient Boosting, with 200 shallow trees, has the highest test score, 0.610."

### Numbers used (with source file)
- Chosen settings: Random Forest `max_depth=null`, `min_samples_leaf=1`; Gradient Boosting `n_estimators=200`, `max_depth=2`, `learning_rate=0.1`: `results/best_params.json`
- Test AP and recall in the top 10%: Random Forest 0.581 and 86.6%; Gradient Boosting 0.610 and 87.1%: `results/test_metrics.csv`
- Do not call Gradient Boosting the best overall. Its out-of-fold AP is 0.620 (Random Forest 0.570), fifth of the six non-baseline models; the linear SVC is first at 0.629: `results/cv_summary.csv`
