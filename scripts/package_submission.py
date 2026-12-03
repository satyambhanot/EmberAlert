"""Build the submission zip, but only if nothing is missing.

Run from the repository root: ``python scripts/package_submission.py``

The script checks first and then writes ``submission/EmberAlert_Group12.zip`` with:

* ``report/Group12_report.pdf``, copied from ``docs/report/build/``
* ``reflections/``, one PDF per member, copied from the git-ignored ``reflections/`` folder (the handout lists each
  member's task 5 as part of the compressed folder)
* ``code/``, the repository as committed on ``HEAD`` (``git archive``), dataset included

The report must also say where the project video is (the handout's "Task 3 link"), so the script refuses to build
until ``docs/report/main.tex`` has a "Project video" line.
"""

import io
import re
import subprocess
import tarfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_SOURCE = Path("docs/report/build/Group12_report.pdf")
REPORT_IN_ZIP = "report/Group12_report.pdf"
REFLECTIONS_DIR = Path("reflections")
EXPECTED_REFLECTIONS = 5  # one per group member
OUTPUT = Path("submission/EmberAlert_Group12.zip")
VIDEO_LINE = re.compile(r"Project video")


def _git(root, *args):
    """Run git in ``root`` and return its stdout as bytes."""
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


def check_inputs(root):
    """Return the problems that would make the submission incomplete (an empty list means it is fine)."""
    root = Path(root)
    problems = []

    if not (root / REPORT_SOURCE).is_file():
        problems.append(f"report missing: {REPORT_SOURCE}")

    report_dir = root / "docs/report"
    report_sources = sorted([*report_dir.glob("*.tex"), *report_dir.glob("sections/*.tex")])
    for path in report_sources:
        if "TODO" in path.read_text(encoding="utf-8"):
            problems.append(f"TODO left in {path.relative_to(root).as_posix()}")

    main_tex = root / "docs/report/main.tex"
    if main_tex.is_file() and not VIDEO_LINE.search(main_tex.read_text(encoding="utf-8")):
        problems.append("no 'Project video' line in docs/report/main.tex (say where the video is submitted)")

    reflections = sorted((root / REFLECTIONS_DIR).glob("*.pdf"))
    if len(reflections) != EXPECTED_REFLECTIONS:
        problems.append(
            f"expected {EXPECTED_REFLECTIONS} reflection PDFs in {REFLECTIONS_DIR}/, found {len(reflections)}"
        )
    contents = [path.read_bytes() for path in reflections]
    for path, content in zip(reflections, contents, strict=True):
        if not content.startswith(b"%PDF"):
            problems.append(f"{REFLECTIONS_DIR}/{path.name} is empty or not a PDF")
    if len(set(contents)) < len(contents):
        problems.append(f"two files in {REFLECTIONS_DIR}/ are identical, so one reflection may be missing")

    pdf = root / REPORT_SOURCE
    if pdf.is_file() and any(path.stat().st_mtime > pdf.stat().st_mtime for path in report_sources):
        problems.append(f"report out of date: a .tex file is newer than {REPORT_SOURCE}, so rebuild it")

    try:
        committed = _git(root, "ls-tree", "-r", "--name-only", "HEAD", "data/").decode().split()
    except (subprocess.CalledProcessError, FileNotFoundError):
        problems.append("cannot read the committed files: not a git repository with at least one commit")
    else:
        if not any(name.endswith(".csv") for name in committed):
            problems.append("dataset missing: no data/*.csv is committed, so it would not be in the zip")

    return problems


def uncommitted_changes(root):
    """Return the ``git status`` lines for uncommitted changes (they are not part of ``code/``)."""
    return _git(root, "status", "--porcelain").decode().splitlines()


def build_zip(root, out):
    """Write the zip to ``out`` and return its path."""
    root, out = Path(root), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(root / REPORT_SOURCE, REPORT_IN_ZIP)
        for reflection in sorted((root / REFLECTIONS_DIR).glob("*.pdf")):
            archive.write(reflection, f"{REFLECTIONS_DIR.as_posix()}/{reflection.name}")
        tar_bytes = _git(root, "archive", "--format=tar", "HEAD")
        with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
            for member in tar:
                if member.isfile():
                    archive.writestr(f"code/{member.name}", tar.extractfile(member).read())
    return out


def main(root=REPO_ROOT):
    """Build the zip, or print the problems and exit with code 1."""
    root = Path(root)
    problems = check_inputs(root)
    if problems:
        print("Not building the zip. Fix these first:")
        for problem in problems:
            print(f"  - {problem}")
        raise SystemExit(1)
    changes = uncommitted_changes(root)
    if changes:
        print(f"Warning: {len(changes)} uncommitted change(s) are NOT in code/ (the zip uses the last commit).")
    out = build_zip(root, root / OUTPUT)
    print(f"Built {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
