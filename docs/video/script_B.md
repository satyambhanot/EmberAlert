# Segment B: Dataset and leakage
- Speaker: Satyam Bhanot
- Target length: 1:30
- Recording file: `seg_B_satyam.mp4`
- Slides: 3

## Slide 1: One row for each Alberta wildfire, 2006 to 2025

### What the viewer sees
- Government of Alberta, Open Government Licence
- 27,828 fires, 50 columns
- Table of fires by size class: A 18,280; B 7,272; C 1,344; D 407; E 525
- D and E (over 40 ha) are "large": 932 fires

### What I say
> "Our data is the Government of Alberta's historical wildfire data for 2006 to 2025, released under the Open Government Licence. Each row is one fire: 27,828 fires and 50 columns. By final size, classes D and E are our large fires: 932 in total."

### Numbers used (with source file)
- Source and licence: `data/README.md`
- 27,828 fires and 50 columns: `wildfire_project.ipynb`, Step 1
- Size-class counts and 932 large fires: `wildfire_project.ipynb`, Step 2.1; `scripts/baseline_check.py`

## Slide 2: Use only what is known at the first assessment

### What the viewer sees
- Named fires: 65.3% large (559 fires)
- Unnamed fires: 2.1% large (27,269 fires)
- Dropped: 24 leakage columns
- Also unused: 9 columns

### What I say
> "Our biggest risk was data leakage: using information that arrives after the decision. For example, about 65 percent of named fires became large, but only 2 percent of unnamed fires. A fire usually gets a name only once it is already significant. So we dropped 24 columns that reveal the outcome or are filled in later. We left out 9 more, including the cause, after an audit showed that our cause feature made almost no difference."

### Numbers used (with source file)
- 65.3% of 559 named fires and 2.1% of 27,269 unnamed fires: `wildfire_project.ipynb`, Step 2.2
- 24 leakage columns (`LEAKAGE_COLUMNS`, which includes the two final-size columns) and 9 unused columns (`UNUSED_COLUMNS`): `src/features.py`
- Cause audit: removing the feature changed out-of-fold AP by 0.000 and 0.003: `docs/DEVIATIONS.md`

## Slide 3: 18 features describe each new fire

### What the viewer sees
- Plot: `figures/numeric_by_class.png`
- 9 categorical and 9 numeric features
- Missing values handled inside each pipeline
- Stratified split: 80% train, 20% test

### What I say
> "That leaves 18 features, such as fuel type, weather, location and size at assessment. This figure compares small and large fires. Large fires tend to start in hotter, drier and windier weather, but the boxes overlap. The clearest gap is the size at first assessment. We hold out 20 percent as a test set, with the same share of large fires."

### Numbers used (with source file)
- 18 features, 9 categorical and 9 numeric: `wildfire_project.ipynb`, Step 2.3
- Medians for small and large fires: temperature 19.0 and 23.8 °C, humidity 41% and 33%, wind 6 and 13 km/h, size at assessment 0.01 and 4 ha: `wildfire_project.ipynb`, Step 2.5
- Split: 22,262 training fires (746 large) and 5,566 test fires (186 large): `wildfire_project.ipynb`, Step 2.6
