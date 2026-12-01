# Slide design rules

One deck, `EmberAlert_slides.pptx`, holds the slides for all eight video segments (A to G2). Only the PDF export,
`EmberAlert_slides.pdf`, is kept in git. The `.pptx` is shared on the team drive.

## Rules

1. 16:9, white background, black text, one accent colour (blue, `0072B2`). Font: Calibri.
2. One message per slide, written as the slide title. Titles are 34 pt bold.
3. At most 6 short lines of text per slide. Body text is 20 pt or larger. Source lines (12 pt) and slide numbers
   (14 pt) are the only smaller text.
4. Figures come straight from `figures/` (150 dpi). Where a figure is hard to read at slide size, put the key numbers
   next to it in large type.
5. Every slide with numbers has a source line at the bottom: the file the numbers come from.
6. Each slide's speaker notes hold the words spoken for it, copied from `docs/video/script_<segment>.md`.
7. Model colours are the ones in `src/plots.py` (`MODEL_COLORS`), so the same model has the same colour in every figure.

## Colours

| Use | Hex |
|---|---|
| Accent, headings, key numbers | `0072B2` |
| Card background | `EAF3F9` |
| Muted text, source lines | `595959` |
| Table borders | `BFBFBF` |

| Model | Hex |
|---|---|
| dummy | `000000` |
| size_only_logreg | `999999` |
| linear_svc | `56B4E9` |
| logreg | `E69F00` |
| gradient_boosting | `0072B2` |
| knn | `009E73` |
| random_forest | `D55E00` |
| svc_rbf | `CC79A7` |

## Layouts

Title slide, title and text, title and figure, title and table. Slide numbers are on every slide except the title and
the last slide. The deck has a section for each segment.

## Segments and slides

| Segment | Slides | Speaker |
|---|---|---|
| A: problem and client | 2 | Navjot |
| B: dataset and leakage | 3 | Satyam |
| C: workflow, baselines, logistic regression | 3 | Jubayer |
| D: trees | 3 | Navjot |
| E: SVC and k-NN | 2 | Nikita |
| F: results | 3 | Iesrat |
| G1: is it good enough? | 2 | Jubayer |
| G2: changes and limits | 2 | Nikita |

Plus a title slide and a closing slide: 22 slides in all.

## Changing a slide

Edit the `.pptx` directly: titles, text boxes, tables and shapes are all editable. If a script changes, change the
speaker notes of its slides to match. Keep every number tied to its source line, and export the PDF again
(File, Export, PDF) before committing.
