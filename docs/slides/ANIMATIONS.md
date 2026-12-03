# Animations and transitions

This is the spec for the effects in `EmberAlert_slides.pptx`. Everything is a real PowerPoint effect (Animations
pane, Transitions tab), written by `docs/slides/build_deck.py`, so each one can be edited, reordered or removed in
PowerPoint. Nothing is a video or an image sequence.

## Rules used

* Every slide starts clean: only the title and the items shown before the first click are visible.
* One click reveals one idea. Click order follows the narration, and each `[click]` in `docs/video/script.md` marks
  where the speaker presses the key.
* Entrance effects only: **Fade** (500 ms) for text and cards; **Wipe from left** (500 ms) for bars and class
  rows, so growth reads left to right. The first shape of a click is "On click"; the others in that click are "With
  previous".
* Nothing moves, spins or bounces, and nothing is animated after it has been shown (no exit effects).
* Transitions: **Fade** (500 ms) on every slide. **Morph** (700 ms) only on slide 6: the large "3.3%" card morphs
  from the big count cards of slide 5 (shared shape name `!!stat large`), because the number is the same story. The
  Morph target is not animated, so it stays visible. PowerPoint versions without Morph fall back to Fade.
* Slides 1, 20 and 23 have no animation (title, question and thank-you). Appendix slides 24 to 29 have none either.

## Per slide

| Slide | Title | Speaker | Transition | Animation (all click-triggered) |
|---|---|---|---|---|
| 1 | EmberAlert | Navjot | Fade (500 ms) | none |
| 2 | 3.3% of fires burn 99.7% of the area | Navjot | Fade (500 ms) | click 1 shows the fires bar, click 2 the area bar, click 3 the decision flow |
| 3 | Two questions guide this project | Navjot | Fade (500 ms) | click 1 shows question 1, click 2 shows question 2 |
| 4 | Three targets decide whether the model succeeds | Navjot | Fade (500 ms) | one click for each target, a fourth for our extra target |
| 5 | Large fires are rare: 932 of 27,828 Alberta fires | Satyam | Fade (500 ms) | click 1 shows the fire count, click 2 wipes in the size classes, click 3 shows the large count. Morph transition into slide 6 |
| 6 | Two challenges: rare large fires and missing values | Satyam | Morph (700 ms) | the 3.3 percent card is already on screen after the Morph. Click 1 the accuracy line, click 2 fuel type, click 3 weather, click 4 the closing note |
| 7 | Only what is known at the first assessment is allowed | Satyam | Fade (500 ms) | click 1 the named and unnamed rates, click 2 dropped columns, click 3 unused columns, click 4 features kept |
| 8 | Every model follows the same workflow | Satyam | Fade (500 ms) | one click for each of the six steps, then one for the note |
| 9 | Fire size alone already beats a dummy by a wide margin | Jubayer | Fade (500 ms) | click 1 the table, click 2 the importance number |
| 10 | Linear models are readable; trees can combine features | Jubayer | Fade (500 ms) | click 1 the linear column, click 2 the tree column |
| 11 | Kernel and neighbour models compare similar fires | Jubayer | Fade (500 ms) | click 1 the kernel column, click 2 the neighbour column |
| 12 | All six models were tuned the same way | Jubayer | Fade (500 ms) | click 1 the table, click 2 the method note |
| 13 | Four models score within 0.011 AP of each other | Iesrat | Fade (500 ms) | click 1 wipes in the two baselines, click 2 the six full models, click 3 the top-four bracket |
| 14 | No clear winner: the order changes with how we score | Iesrat | Fade (500 ms) | click 1 the table, click 2 the caution box |
| 15 | A 10% budget finds 83% to 87% of large fires | Iesrat | Fade (500 ms) | click 1 the chart, click 2 the Gradient Boosting number, click 3 the size-only number |
| 16 | Gradient Boosting meets all three proposal targets | Iesrat | Fade (500 ms) | one click for each of the four targets |
| 17 | What a 10% budget could mean in an average year | Nikita | Fade (500 ms) | click 1 the matrix, click 2 alerts a year, click 3 found, click 4 false alarms, click 5 missed and the note |
| 18 | Four changes to our methods, each with a reason | Nikita | Fade (500 ms) | one click for each change |
| 19 | One extra target and three things we did not deliver | Nikita | Fade (500 ms) | one click for each of the four rows |
| 20 | Are our results good enough? | Nikita | Fade (500 ms) | none |
| 21 | Useful as a decision aid, not yet a dispatch rule | Nikita | Fade (500 ms) | click 1 statistical, click 2 operational, click 3 practical |
| 22 | What we found and what comes next | Navjot | Fade (500 ms) | click 1 answer one, click 2 answer two, click 3 next steps |
| 23 | Thank you | Navjot | Fade (500 ms) | none |

Slides 24 to 29 are the appendix and are not recorded.

## Final state

After the last click of each slide, everything is visible, so the PDF export and any screenshot show the complete
slide. In the PDF, all objects appear (PDF export ignores animations).

## What was tested, and what was not

| Check | Result |
|---|---|
| Animation XML is well formed; every animation target and build entry points at a shape that exists; ids unique (script check, all 29 slides) | Passed (186 targets) |
| Deck opens in Microsoft PowerPoint for Mac without a repair prompt and exports to PDF (29 pages) | Passed |
| Click counts per slide match the number of `[click]` cues in `script.md` | Passed (checked from the XML) |
| Effects actually play in the right order in Slide Show mode | **Not tested.** Do this once before recording |
| Morph between slides 5 and 6 looks right | **Not tested** in Slide Show mode |

## Manual steps before recording (10 minutes)

1. Open the deck in PowerPoint, press F5 on slide 2 and click through every slide once. The click count on each
   slide must match the table above and the `[click]` cues in the script.
2. Watch slide 5 to 6 in Slide Show: the cards should slide into the new layout. If the Morph looks odd, set slide
   6's transition to Fade (Transitions tab); nothing else depends on it.
3. In Slide Show, check the speaker notes (Presenter View) show the right speaker and words.
4. Record with "Use timings" off, so the presenter controls every click.
