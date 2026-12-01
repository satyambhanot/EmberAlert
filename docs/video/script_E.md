# Segment E: SVC and k-nearest neighbours
- Speaker: Nikita Williams
- Target length: 1:00
- Recording file: `seg_E_nikita.mp4`
- Slides: 2

## Slide 1: Two models that compare similar fires

### What the viewer sees
- Both use distances, so numbers are scaled
- RBF SVC: a curved boundary
- C: how strictly it fits
- gamma: how local each fire's influence is
- k-NN: looks at the closest past fires

### What I say
> "These two models compare a new fire with similar past fires. Both depend on distance, so we scale the numbers first. The support vector machine's RBF kernel measures similarity, which gives a curved boundary without building new features. C controls how strictly it fits, and gamma how local that similarity is. K nearest neighbours scores a fire using its closest past fires."

### Numbers used (with source file)
- Model settings and scaling: `src/models/kernel_distance.py`

## Slide 2: Chosen settings

### What the viewer sees
- SVC tuned on 25% of rows: C = 0.5, gamma = 0.003
- Same choice with 50% and 100%
- k-NN: 51 neighbours, weighted by distance
- Out-of-fold AP: SVC 0.626, k-NN 0.623

### What I say
> "The support vector machine is slow, so we tuned it on a quarter of the training rows. Half or all of the rows gave the same choice. K nearest neighbours often gives tied scores. The search chose 51 neighbours weighted by distance, which reduces ties. On unseen training fires, the two scored 0.626 and 0.623."

### Numbers used (with source file)
- C 0.5, gamma 0.003, 51 neighbours, distance weighting: `results/best_params.json`
- Same SVC settings at 25%, 50% and 100% of training rows (cross-validated AP 0.617, 0.631, 0.629): `results/svc_subset_check.csv`
- Out-of-fold AP: `results/cv_summary.csv`
- Ties and distance weighting: `src/models/kernel_distance.py`
- If asked: the SVC's C and gamma are the smallest in their grids, and 51 is the largest neighbour count tried.
