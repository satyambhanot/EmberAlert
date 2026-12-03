# Slide design rules

One deck, `EmberAlert_slides.pptx`, for the whole video. It is built on the University of Calgary template
(`Dynamic.potx`) by `docs/slides/build_deck.py`; only the PDF export, `EmberAlert_slides.pdf`, is kept in git. The
`.pptx` is shared on the team drive, and the template is not in git (put it at `docs/slides/Dynamic.potx` to rebuild).

## Rebuild

```bash
python3 docs/slides/build_deck.py          # needs only the Python standard library
```

This reads `results/`, `figures/` and `docs/video/script.md`, checks the headline numbers, and writes the slides,
speaker notes, animations and transitions. Export the PDF from PowerPoint (File, Export, PDF) and commit it.
Edit text or numbers in `build_deck.py` or `script.md`, not in the `.pptx`, or the next rebuild overwrites them.

## Rules

1. 16:9, University of Calgary template: its master, layouts, fonts (Calibri) and logo. Do not move the logo or the
   slide number.
2. One idea per slide, written as a takeaway title. Titles stay on one line.
3. About 15 to 35 words per slide. Body text 20 pt or larger; key numbers 40 pt or larger; source lines 14 pt.
4. Every slide with numbers has a source line naming the file the numbers come from. Numbers are checked against
   `results/` when the deck is built.
5. Charts are native shapes where possible (they stay editable); figures from `figures/` are used as they are.
6. Sketches of model boundaries are conceptual and say so ("not our data").
7. Estimates are labelled as estimates; anything chosen with the test set is said to be.
8. Animations are click-triggered entrance effects only. What each click shows is in the `Animation` line of each slide in `docs/video/script.md`. Slide 6 has a Morph transition from the shared "3.3%" card; every other slide fades.
9. Each slide's speaker notes hold the speaker, time, animation cues and words from `docs/video/script.md`.

## Colours (on the template's red and orange)

| Use | Hex |
|---|---|
| Key numbers, large fires, highlights | `D6001C` |
| Card background | `FBEAE8` |
| Baselines, small fires, muted numbers | `8C857B` |
| Other models (lighter bars) | `F2A9AD` |
| Lines and table borders | `BFBFBF` |

## Structure

| Slides | Section | Speaker |
|---|---|---|
| 1 to 4 | Problem and goals | Navjot |
| 5 to 8 | Data and workflow | Satyam |
| 9 to 12 | Models | Jubayer |
| 13 to 16 | Results | Iesrat |
| 17 to 21 | Impact, changes and answer | Nikita |
| 22 to 23 | Close | Navjot |
| 24 to 29 | Appendix (not recorded) | |

Layouts used: title (1), title and content (most), statement (20), concluding (23). Slide numbers are on every content slide.
