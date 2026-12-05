# Ember Alert

**Predicting large wildfires in Alberta at initial assessment.**

ENSF 611 (Machine Learning for Software Engineers), Fall 2026, Group 12.

**Client:** Alberta Wildfire duty officers.
**Question:** When Alberta Wildfire first assesses a new wildfire, can we predict whether it will become a *large* fire (final size class D or E, more than 40 ha), so heavy resources can be committed early?

We compare two linear and four non-linear classifiers against two simple baselines, using only what is known at the initial assessment.

**Project report:** [docs/report/Group12_report.pdf](docs/report/Group12_report.pdf)

**Project video:** [ENSF_611_Presentation_Video.mp4](https://uofc-my.sharepoint.com/:v:/r/personal/satyam_bhanot1_ucalgary_ca/Documents/Microsoft%20Teams%20Chat%20Files/ENSF_611_Presentation_Video.mp4?d=wdc8b886984184f5d87b9a2a94db00c9f&csf=1&web=1&e=kIneJK) (UCalgary OneDrive).

## Repository layout

```
├── wildfire_project.ipynb   # main notebook: run this
├── src/
│   ├── features.py          # data loading, target, leakage-safe features, shared preprocessing
│   ├── splits.py            # seeds, train/test split, cross-validation folds
│   ├── contracts.py         # ModelSpec and ModelResult: what every model module provides
│   ├── registry.py          # finds the model modules
│   ├── models/              # baselines, linear, trees, kernel_distance (one get_specs() per module)
│   ├── tuning.py            # grid search, out-of-fold scores, final fit
│   ├── runner.py            # runs every model and writes the tables in results/
│   ├── metrics.py           # recall and precision at an alert budget, alert cutoff
│   ├── stats.py             # bootstrap confidence intervals
│   ├── importance.py        # permutation importance
│   ├── reporting.py         # comparison table and success criteria
│   ├── eda.py               # exploration plots
│   └── plots.py             # result plots: PR and ROC curves, recall versus budget, confusion matrix, importance
├── tests/                   # pytest tests
├── scripts/                 # baseline check, cause_group audit, chronological check, missing-value ablation, report numbers, packaging
├── data/                    # the dataset, its data dictionary, and where it comes from
├── results/                 # final tuned parameters and metric tables written by the notebook
│   └── chronological/       # the same models trained on 2006-2021 and tested on 2022-2025
├── docs/                    # proposal (v5, as submitted), report, deviations log
└── figures/                 # plots saved by the notebook
```

## How to run

1. Install Python 3.11 (the version our CI tests with), then install the dependencies from the repository root:
   ```bash
   pip install -r requirements.txt
   ```
2. Start Jupyter **from the repository root**, so that `from src.features import ...` and the relative `data/` and `figures/` paths resolve:
   ```bash
   jupyter notebook wildfire_project.ipynb
   ```
3. Run all cells (*Kernel → Restart & Run All*). The dataset is already in `data/`, so nothing needs to be downloaded.

`requirements.txt` pins the library versions that the saved results and figures were regenerated and checked with, and CI installs the same pins on Python 3.11. `requirements-dev.txt` adds the test and lint tools (`pytest`, `pytest-cov`, `ruff`).

Other scripts, all run from the repository root:

```bash
python scripts/baseline_check.py        # reproduces the baseline numbers quoted in the proposal
python scripts/cause_audit.py           # checks whether cause_group leaks the outcome (why it was dropped)
python scripts/missing_value_ablation.py  # Gradient Boosting with and without an explicit "missing" level; writes results/missing_value_ablation.csv
python scripts/chronological_check.py   # train 2006-2021, test 2022-2025; writes results/chronological/ (about 5 minutes)
python scripts/report_numbers.py        # coefficients, Random Forest depth table, SVC subset check (about 10 minutes)
(cd docs/report && mkdir -p build && tectonic main.tex --outdir build && cp build/main.pdf build/Group12_report.pdf)   # builds the report
python scripts/package_submission.py    # builds the submission zip once everything listed under Submission is in place
```

## Results

On the 20% test set (5,566 fires, 186 large), Gradient Boosting has the highest average precision, 0.610, against 0.444 for a model that sees only fire size. If crews follow up the 10% of fires with the highest scores, it finds 87.1% of the large fires (95% interval 82.0% to 91.6%) against 74.7% for fire size alone. The top four models are within 0.011 of each other, and we picked Gradient Boosting using the test set, so we treat them as similar. Full tables are in `results/`, and the discussion is in the report (`docs/report/`).

## Submission

`python scripts/package_submission.py` builds `submission/EmberAlert_Group12.zip` with:

- `report/Group12_report.pdf`, built from `docs/report/` with the command above;
- `code/`, the repository as committed on `HEAD`, with the dataset.

The script stops and lists what is missing: the report PDF (or one older than its `.tex` files), a `TODO` in the report, no `Project video` line in `docs/report/main.tex`, or no committed dataset.

Three requirements live outside the repository and are not checked by the script: the project video (linked at the top of this README and in the report's `Project video` line), the demo in the last lab session, and the D2L group survey. Individual reflections are not part of the zip or the repository: each member uploads their own to the separate D2L reflection dropbox.

## Contributing

Install the development tools once, then run the three checks before every pull request:

```bash
pip install -r requirements-dev.txt
ruff check .
ruff format .
pytest -q
pytest -q --cov=src --cov-report=term-missing   # coverage of src/
```

- One issue is one branch and one pull request. Branch name: `ws2/WS2-03-metrics` (workstream, issue ID, short topic).
- The pull request title starts with the issue ID and the body contains `Closes #<issue number>`. We squash merge.
- Nobody edits a file owned by someone else; the ownership table and the shared interfaces are in the pinned
  GitHub issue "[CONV-00]".
- Unit tests use the `wildfire_sample` fixture (3,000 rows). Tests that need the full data carry
  `@pytest.mark.integration`; CI runs them in a separate step. Run only the fast ones with
  `pytest -q -m "not integration"`.

## Data

Government of Alberta, Forestry and Parks. *Historical wildfire data: 2006 to 2025*, published under the Open Government Licence – Alberta.
https://open.alberta.ca/opendata/a221e7a0-4f46-4be7-9c5a-e29de9a3447e

- 27,828 fires × 50 columns; 932 large fires (3.3%).
- Columns recorded after the initial assessment (suppression actions, status updates, investigated causes) are excluded to prevent data leakage. `LEAKAGE_COLUMNS` in `src/features.py` lists each one with the reason.

## Models

| Type | Models |
|---|---|
| Baselines | `DummyClassifier`; `LogisticRegression` on the fire size at assessment only |
| Linear | `LinearSVC`, `LogisticRegression` |
| Non-linear | `RandomForestClassifier`, `GradientBoostingClassifier`, `SVC` (RBF kernel), `KNeighborsClassifier` |

## References

- Government of Alberta (2026). *Historical wildfire data: 2006 to 2025* and *Historical Wildfire Data Dictionary*. Open Government Licence – Alberta.
- Müller, A. C. & Guido, S. (2016). *Introduction to Machine Learning with Python*. O'Reilly.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830.
