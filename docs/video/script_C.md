# Segment C: Pipeline, baselines and logistic regression
- Speaker: Md Jubayer Khan
- Target length: 1:30
- Recording file: `seg_C_jubayer.mp4`
- Slides: 3

## Slide 1: Every model uses the same workflow

### What the viewer sees
- Diagram: raw CSV → features → train/test split
- → fill, scale and encode (inside the pipeline)
- → tune with 5-fold cross-validation (AP)
- → set the alert cutoff on training scores
- → score the test set

### What I say
> "Every model follows the same workflow. With the test data set aside, each pipeline fills missing values, encodes categories, and scales numbers when needed. We tune on the training data with five-fold cross-validation, using average precision, which rewards ranking large fires near the top. We also set the alert cutoff using training scores only."

### Numbers used (with source file)
- 5-fold stratified cross-validation: `src/splits.py`
- Preprocessing: `build_preprocessor` in `src/features.py`
- Alert cutoff from out-of-fold training scores: `src/tuning.py`, `src/runner.py`

## Slide 2: A dummy scores 0.033; size alone reaches 0.519

### What the viewer sees
- Dummy, same score for every fire: AP 0.033
- Size at assessment only: AP 0.519
- Both are out-of-fold scores on training data

### What I say
> "We started with two baselines, and tested them on training fires they had not seen. The first gives every fire the same score. Its average precision is 0.033, which is simply the share of large fires. The second is a logistic regression that sees only the size at assessment. It reaches 0.519, so a useful model must do better than that."

### Numbers used (with source file)
- Out-of-fold AP 0.033 (dummy) and 0.519 (size only): `results/cv_summary.csv`

## Slide 3: Logistic regression is easy to read

### What the viewer sees
- Plot: `figures/logreg_coefficients.png`
- Balanced class weights, best C = 0.1
- Out-of-fold AP: 0.625 (linear SVC: 0.629)

### What I say
> "Our main linear model is logistic regression. Balanced class weights make each large fire count about 29 times as much. The search chose a C of 0.1, which scored 0.625. This chart shows the largest coefficients. A location farther north, a bigger size at assessment, and the Rocky Mountain House forest area raise the score. Standing grass fuel lowers it. These are links in the data, not proven causes. We also added a linear support vector machine, which scored about the same."

### Numbers used (with source file)
- Class weights 14.92 and 0.52, about 29 times: `docs/report/sections/04_trees.tex`
- Best C 0.1 and linear SVC C 0.01: `results/best_params.json`
- Out-of-fold AP 0.625 and 0.629: `results/cv_summary.csv`
- Coefficients: latitude +1.28, size at assessment +1.13, Rocky Mountain House +1.04, standing grass (O1b) -0.91: `wildfire_project.ipynb`, Step 3.2
