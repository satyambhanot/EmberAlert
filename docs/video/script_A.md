# Segment A: Problem and client
- Speaker: Navjot Singh Shienh
- Target length: 1:00 (140 words, ~62 s at 135 wpm)
- Recording file: `seg_A_navjot.mp4` (pending slide check on Nov 23-24)
- Slides: 2 (Section A in shared deck)

## Slide 1: The Initial Assessment Decision

### What the viewer sees
- Simple timeline: fire reported -> crew does initial assessment -> duty officer decides whether to commit heavy resources.
- Definition box:
  - Client: Duty Officer Team, Alberta Wildfire (Forestry and Parks)
  - Target (`large_fire = 1`): final size class D (40.1 to 200 ha) or E (over 200 ha)

### What I say
> "When a wildfire starts in Alberta, duty officers must make a quick decision right after the ground crew's initial assessment: will this fire stay small, or will it escape and require heavy air tankers and extra crews?
>
> We built **Ember Alert** to predict whether an ignition will turn into a large wildfire, officially defined by Alberta Wildfire as size class D or E, exceeding 40 hectares."

### Numbers used (with source file)
- Final size class D (40.1 to 200 ha) and E (over 200 ha): `data/fp-historical-wildfire-data-dictionary-2006-2025.pdf`, `src/features.py` (`LARGE_SIZE_CLASSES = ["D", "E"]`)

## Slide 2: Why Accuracy Fails on 3.3% Large Fires

### What the viewer sees
- Two charts comparing fire count vs area burned:
  - Left: 932 large fires (3.3%) vs 26,896 small fires (96.7%) out of 27,828 total.
  - Right: 99.7% of all burned area (7.3M ha) comes from those 3.3% of fires.
- Callout: predicting "small" every time gives 96.7% accuracy (catches 0 large fires); focus on precision, recall, and average precision at a 10% alert budget.

### What I say
> "Historical Alberta records show that only 3.3 percent of wildfires ever become large, yet those rare fires burn 99.7 percent of the 7.3 million hectares consumed across the province.
>
> Because of this severe class imbalance, accuracy is misleading: predicting 'small' for every single fire gets 96.7 percent accuracy while missing every single disaster. Ember Alert instead evaluates models by precision, recall, and detection rate under a realistic 10 percent alert budget."

### Numbers used (with source file)
- Total fires: 27,828 (`scripts/baseline_check.py` / `src/features.py`)
- Large fires: 932 (3.3%) (`scripts/baseline_check.py` / `results/`)
- Small fires: 26,896 (96.7%) (`scripts/baseline_check.py`)
- Total area burned: 7,298,421 ha; Large fire burned area: 7,274,571 ha (99.7%) (`scripts/baseline_check.py`)
- Trivial baseline accuracy: 96.7% (predicting small for all fires)
