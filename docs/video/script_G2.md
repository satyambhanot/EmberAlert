# Segment G2: Deviations, limitations and wrap-up
- Speaker: Nikita Williams
- Target length: 0:35
- Recording file: `seg_G2_nikita.mp4`
- Slides: 2

## Slide 1: Four changes and four items dropped from the proposal

### What the viewer sees
- Removed the cause feature
- Added: linear SVC, later-years test, 5% target
- SVC tuned on 25% of rows
- No F1 or false-alarm limit
- One confusion matrix only

### What I say
> "What changed? We removed the cause feature, which barely mattered. We added a linear SVC, a later-years test since fire seasons cluster, and a stricter target. Speed forced us to tune the SVC on a quarter of the rows. Instead of F1, we report recall and precision. We drew one confusion matrix, and left the false-alarm limit to the client."

### Numbers used (with source file)
- Every change and its reason: `docs/DEVIATIONS.md`

## Slide 2: Only 186 large test fires, so results are uncertain

### What the viewer sees
- Only 186 large fires in the test set
- One province, past fires only
- Next: check on new fire seasons

### What I say
> "Our test set has only 186 large fires, all from one province. Next, we would check new fire seasons. Thank you."

### Numbers used (with source file)
- 186 large test fires: `wildfire_project.ipynb`, Step 2.6
