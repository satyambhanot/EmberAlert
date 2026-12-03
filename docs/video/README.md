# Video plan

The video is worth 18 of 50 marks and has to run between 7 and 10 minutes. The planned length is about 9:15, with
all five of us speaking. The deck is `docs/slides/EmberAlert_slides.pptx` (23 recorded slides plus an appendix that is
not recorded); the words are in `script.md`.

## Speakers and timing

Estimated at 135 words per minute with `python3 docs/video/timing.py` (numbers are counted as spoken). The estimate
has not been checked against a recording.

| Block | Slides | Speaker | Estimated time |
|---|---|---|---|
| Problem and goals, then the close | 1 to 4, 22 to 23 | Navjot | 1:48 |
| Data and workflow | 5 to 8 | Satyam | 1:52 |
| Models | 9 to 12 | Jubayer | 1:36 |
| Results | 13 to 16 | Iesrat | 1:51 |
| Impact, changes and the answer | 17 to 21 | Nikita | 1:56 |
| **Total** | | | **9:04, about 9:15 with hand-overs** |

Navjot's slides 22 to 23 come at the end (the summary and thank-you), so he speaks first and last. Each hand-over is
written into the last line of the block ("Satyam will now describe the data.").

## Files

| File | Use |
|---|---|
| `script.md` | The one script: a block per slide with speaker, time, click cues, emphasis and the quoted words. `build_deck.py` copies each block into that slide's speaker notes |
| `timing.py` | Speaking-time estimate per slide and per speaker |
| `../slides/ANIMATIONS.md` | What each click does, and the manual test to run before recording |
| `../slides/QA_REPORT.md` | Coverage of the rubric, number checks, open items |

After editing `script.md`, run `python3 docs/video/timing.py`, then rebuild the deck
(`python3 docs/slides/build_deck.py`) so the notes match.

## Rules

1. One idea per slide. Say what a slide shows before what it means.
2. Do not read the slides word for word; the script is written to be spoken, so read it naturally and pause at
   `[click]`.
3. Press the click when the cue arrives, not before. Rehearse once in Slide Show mode with Presenter View.
4. Say "estimate" where the slide says estimate (slide 17), and say the top-four models are close (slides 13 and 14).
5. Record at 1080p with a headset microphone in a quiet room. Leave 5 seconds of silence at the start and end of each
   file. Name files `seg_<n>_<name>.mp4`, with `<n>` the order in the video.
6. Video files never go into git. Upload them to the shared drive; the link goes into the report (`main.tex`, issue
   #142).

## Before recording

1. Open the deck in PowerPoint, run Slide Show, and click through once: the click count on each slide must match the
   `[click]` cues in `script.md` (checked from the file, not yet played).
2. Read your own block aloud with a timer. If it is more than 10 seconds over the estimate, cut words rather than
   speaking faster.
3. All numbers come from `results/`; do not change one in the script without changing it in `build_deck.py`.
