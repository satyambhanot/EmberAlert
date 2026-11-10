# Segment C: Pipeline, baselines, and Logistic Regression
- **Speaker:** Md Jubayer Khan
- **Target Duration:** 1:30
- **Slide Count:** 3

---

## Slide 1: From the assessment record to a fire-risk score

### What the viewer sees
- A left-to-right diagram: raw fire record -> safe features -> preprocessing -> model -> score.
- Keep each stage as one labeled box; show the same pipeline for every cross-validation fold.
- Source line: `src/features.py`; model evaluation pipeline from `wildfire_project.ipynb`.

### What I say
We use information available at initial assessment. The target is whether final size class is D or E; later outcomes never become predictors. Within each training fold, the pipeline fills missing values, encodes categories, standardises numeric features, fits a model, and scores held-out fires. This prevents validation leakage. The score ranks fires for follow-up; it is not itself the alert decision.

### Numbers used (with source file)
- No numeric claims on this slide.
- Pipeline steps: `src/features.py` and the model evaluation pipeline in `wildfire_project.ipynb`.

---

## Slide 2: Two baselines answer two different questions

### What the viewer sees
- Two columns: Dummy prior baseline; assessment-size-only logistic baseline.
- Dummy: same training prevalence score for every fire.
- Size-only: rank using log assessment size.
- Source line: `src/models/baselines.py`.

### What I say
Dummy is our floor: every fire gets training prevalence, so it cannot rank fires. The size-only logistic model is a stronger reference, using just the log of initial assessment size. It tests whether assessment size alone can prioritize. We compare the full model with both baselines at the same alert budget. This shows what other features add at fixed capacity, beyond accuracy dominated by small fires.

### Numbers used (with source file)
- Final baseline comparison: use the frozen `results/test_metrics.csv`; do not use preliminary values.
- Baseline definitions: `src/models/baselines.py`.

---

## Slide 3: Logistic Regression makes the feature signal inspectable

### What the viewer sees
- Display the winning `C` and top three signed coefficients from the frozen fit.
- Note that numeric inputs are standardised.
- Caption: coefficients describe fitted associations, not causes.
- Source line: `results/best_params.json` and the frozen model's `explain_logreg` output.

### What I say
Logistic Regression is a fast, interpretable linear model. Standardisation makes numeric coefficients comparable; class weights emphasize rare large fires during fitting. Cross-validation chooses C, the inverse regularisation strength: lower C shrinks coefficients more. After the freeze, we will show the selected C and the top three signed coefficients from the fitted model. Their signs describe associations in these data, not causal effects. This model and the baselines give us transparent reference points for the nonlinear models that follow.

### Numbers used (with source file)
- Insert the winning `C` from `results/best_params.json`; populate the top three features and coefficients using `explain_logreg` from `src/models/linear.py` on the selected frozen model.

---

## Finalize before recording
- Confirm the numbers above against the post-freeze `results/` files and the selected model.
- Replace the coefficient slide with the actual top-three rows; do not infer them from coefficient directions.
- Paste the slide content into section C of the shared deck and apply `docs/slides/DESIGN.md` when available.
- Target pace is approximately 130-145 spoken words per minute; rehearse and trim or expand to 1:20-1:40.
