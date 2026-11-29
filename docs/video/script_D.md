# Segment D: Tree Models
- Speaker: Navjot Singh Shienh
- Target length: 1:00 (142 words, ~63 s at 135 wpm)
- Recording file: `seg_D_navjot.mp4` (pending shared deck consistency pass and recording)
- Slides: 2 (Section D in shared deck)

## Slide 1: Bagging vs. Boosting and Class Imbalance

### What the viewer sees
- Two-column comparison:
  - Random Forest (bagging): 300 deep trees trained in parallel on bootstrap samples to reduce variance.
  - Gradient Boosting (boosting): shallow trees fitted one after another to reduce bias by correcting earlier errors.
- Class-imbalance callout (3.3% large fires, 932 of 27,828):
  - Random Forest: `class_weight="balanced"` (14.92 vs 0.52 on the training split, ~29x weight).
  - Gradient Boosting: no `class_weight` parameter, so `fit_params` passes `compute_sample_weight("balanced", y)` as `clf__sample_weight`.

### What I say
> "To capture weather and fuel interactions, we built two tree ensembles. Random Forest uses bagging, training 300 deep trees in parallel on bootstrap samples to cut variance. Gradient Boosting fits shallow trees sequentially, each fixing earlier errors to cut bias.
>
> For our 3.3 percent large fires, Random Forest sets class weight to balanced. Gradient Boosting lacks that option, so we pass balanced sample weights into fit."

### Numbers used (with source file)
- 300 estimators for Random Forest: `src/models/trees.py`
- 3.3% large fires (932 of 27,828); class weights 14.92 vs 0.52 (~29x): `docs/report/sections/04_trees.tex`, `scripts/baseline_check.py`

## Slide 2: Overfitting Curve and Winning Parameters

### What the viewer sees
- Plot: `figures/random_forest_depth_curve.png` (Random Forest training vs validation AP across `max_depth`).
- Key points from `results/depth_curve.csv`:
  - `max_depth=2`: train AP 0.415, val AP 0.392 (underfits).
  - `max_depth=12`: train AP 0.978, val AP 0.505.
  - `max_depth=None`: train AP 1.000, val AP 0.578 (gap widens to 0.422, but validation AP is highest).
- Tuned winners (`results/best_params.json`, `results/test_metrics.csv`):
  - Random Forest: `max_depth=None`, `min_samples_leaf=1` -> OOF AP 0.570, Test AP 0.581, Recall@10% 86.6%.
  - Gradient Boosting: `n_estimators=200`, `max_depth=2`, `learning_rate=0.1` -> OOF AP 0.620, Test AP 0.610, Recall@10% 87.1%.

### What I say
> "This plot shows Random Forest training and validation average precision across tree depths. At depth 2, the trees underfit at 0.392 validation AP. As depth increases, training AP hits 1.000 and the gap widens, yet validation AP keeps climbing to 0.578 with unlimited depth.
>
> Grid search therefore picked unlimited depth and minimum leaf size 1, reaching 0.581 test AP. Gradient Boosting won overall at 0.610 test AP, using 200 trees, depth 2, and learning rate 0.1."

### Numbers used (with source file)
- Depth curve (depth 2: 0.415 train / 0.392 val; depth 12: 0.978 / 0.505; None: 1.000 / 0.578): `results/depth_curve.csv`, `figures/random_forest_depth_curve.png`
- Winning Random Forest (`max_depth=null`, `min_samples_leaf=1`) and Gradient Boosting (`n_estimators=200`, `max_depth=2`, `learning_rate=0.1`): `results/best_params.json`
- Test AP (0.581 RF, 0.610 GB) and Recall@10% (86.6% RF, 87.1% GB): `results/test_metrics.csv`
- OOF AP (0.570 RF, 0.620 GB): `results/cv_summary.csv`
