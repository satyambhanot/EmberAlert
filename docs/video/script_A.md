# Segment A: Problem and Client
- **Speaker:** Navjot Singh Shienh (WS4)
- **Target Duration:** 1:00 (allocated range: 0:50 to 1:10)
- **Word Count:** ~150 words (~65 seconds at natural conversational pace)
- **Recording File:** `seg_A_navjot.mp4`
- **Slide Count:** 2 slides (Section A in shared deck)

---

## Slide 1: The Initial Assessment Decision

### What the viewer sees
- Visual of Alberta provincial wildfire management area map with an operational timeline diagram.
- Flow diagram highlighting the single decision point:
  `Report Received` $\rightarrow$ `Initial Assessment (On-Site)` $\rightarrow$ **`Critical Decision Point: Escalate Resources?`**
- Callout definition box:
  - **Client:** Duty Officer Team, Alberta Wildfire (Forestry and Parks)
  - **Target ($y = 1$):** Large Wildfire — Final size class **D** ($40.1 - 200\text{ ha}$) or **E** ($> 200\text{ ha}$)

### What I say
> "When a wildfire starts in Alberta, responders have a narrow window to make a critical call.
>
> Right after a crew first assesses a new fire on the ground, duty officers have to decide: can that initial crew contain it, or do we need to send in air tankers and heavy resources before it gets out of hand?
>
> We built **Ember Alert** to help answer that question. Using only what is known at that first assessment, our model predicts whether an ignition will turn into a large wildfire—officially defined by the province as size class D or E, burning over 40 hectares."

### Numbers used (with source file)
- Final size class definition: Class D ($40.1 - 200\text{ ha}$) and Class E ($> 200\text{ ha}$) from `data/fp-historical-wildfire-data-dictionary-2006-2025.pdf` and `src/features.py` (`LARGE_SIZE_CLASSES = ["D", "E"]`).

---

## Slide 2: The 3.3% Dilemma & Why Accuracy Fails

### What the viewer sees
- Side-by-side contrast graphic:
  - Left: Donut chart showing **3.3%** large fires (932) vs. **96.7%** small fires (26,896).
  - Right: Area burned bar chart showing **99.7%** of all burned area ($7.3\text{M ha}$) consumed by those 3.3% of fires.
- Warning callout:
  - *"Trivial Baseline Accuracy: 96.7% (Catches 0 large fires)"*
  - Key focus: Precision, Recall, and Average Precision at a 10% operational alert budget.

### What I say
> "Historical Alberta records from 2006 to 2025 reveal a striking paradox: only 3.3 percent of wildfires ever grew large—yet those rare fires were responsible for 99.7 percent of the 7.3 million hectares burned across the province.
> 
> Under such extreme class imbalance, raw accuracy is dangerously misleading: a naive baseline predicting 'small' for every single fire achieves 96.7 percent accuracy, yet misses every single disaster. That is why Ember Alert evaluates models on precision, recall, and detection rate under a realistic operational dispatch budget."

### Numbers used (with source file)
- Total fires: 27,828 (`scripts/baseline_check.py` / `src/features.py`)
- Large fires: 932 (3.3%) (`scripts/baseline_check.py` / `results/`)
- Small fires: 26,896 (96.7%) (`scripts/baseline_check.py`)
- Total area burned: 7,337,422 ha; Large fire burned area: 7,314,642 ha (99.7%) (`scripts/baseline_check.py`)
- Trivial baseline accuracy: 96.7% (predicting small for all fires)
