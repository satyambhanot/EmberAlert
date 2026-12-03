"""Estimate the speaking time of docs/video/script.md at 135 words per minute.

Run from the repository root: ``python3 docs/video/timing.py``. Numbers are expanded the way they are spoken
("99.7" is "ninety-nine point seven"), and the [click] cues are not counted. Add about two seconds for each
speaker hand-over and the opening pause when planning the final length.
"""

import re
from collections import defaultdict
from pathlib import Path

WORDS_PER_MINUTE = 135


def spoken_words(text):
    """Count the words a speaker says in ``text``, expanding numbers the way they are read aloud."""
    text = re.sub(r"\[click\]", " ", text)
    count = 0
    for token in re.findall(r"[A-Za-z0-9.,'%-]+", text):
        digits = re.sub(r"\D", "", token)
        if digits:
            count += max(1, (len(digits) + 1) // 2) + token.count(".")
            if "%" in token:
                count += 1
        else:
            count += 1
    return count


def main():
    """Print speaking time per slide and per speaker for docs/video/script.md."""
    text = Path("docs/video/script.md").read_text(encoding="utf-8")
    parts = re.split(r"^## Slide (\d+): (.*)$", text, flags=re.M)
    totals, rows = defaultdict(float), []
    for number, title, block in zip(parts[1::3], parts[2::3], parts[3::3], strict=True):
        speaker = re.search(r"^- Speaker: (.*)$", block, flags=re.M).group(1)
        planned = re.search(r"^- Time: (\d+):(\d+)$", block, flags=re.M)
        planned_s = int(planned.group(1)) * 60 + int(planned.group(2))
        quote = " ".join(line[1:] for line in block.splitlines() if line.startswith(">"))
        words = spoken_words(quote)
        seconds = words / WORDS_PER_MINUTE * 60
        totals[speaker] += seconds
        rows.append((int(number), speaker, words, seconds, planned_s, title))
    print(f"{'slide':>5} {'speaker':<7} {'words':>5} {'secs':>5} {'plan':>5}  title")
    for number, speaker, words, seconds, planned_s, title in rows:
        flag = "  <-- over plan" if seconds > planned_s + 3 else ""
        print(f"{number:>5} {speaker:<7} {words:>5} {seconds:>5.0f} {planned_s:>5}  {title[:48]}{flag}")
    total = sum(totals.values())
    print()
    for speaker, seconds in totals.items():
        print(f"{speaker:<8} {int(seconds // 60)}:{int(seconds % 60):02d}")
    print(f"{'Total':<8} {int(total // 60)}:{int(total % 60):02d} (plus hand-overs and pauses)")


if __name__ == "__main__":
    main()
