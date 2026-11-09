"""Build the course submission zip, and refuse to build it if anything is missing.

Run from the repository root: ``python scripts/package_submission.py``

The handout gives a grade of zero to a submission without every member's reflection and the combined group PDF, so
this script checks first and only then builds ``submission/EmberAlert_Group12.zip`` containing:

* ``report/Group12_report.pdf``: copied from ``docs/report/build/Group12_report.pdf``
* ``reflections/<UCID>_reflection.pdf``: one per member, read from the git-ignored folder ``reflections/``
* ``code/``: the repository exactly as committed on ``HEAD`` (``git archive``), so the dataset is inside
"""

import io
import subprocess
import tarfile
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
UCIDS = ["30336297", "30304908", "30336019", "30332849", "30143759"]
REPORT_SOURCE = Path("docs/report/build/Group12_report.pdf")
REPORT_IN_ZIP = "report/Group12_report.pdf"
OUTPUT = Path("submission/EmberAlert_Group12.zip")


def _git(root, *args):
    """Run a git command in ``root`` and return its stdout as bytes (raises CalledProcessError on failure)."""
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True).stdout


def _reflection_path(root, ucid):
    """Location of one member's reflection inside the git-ignored ``reflections/`` folder."""
    return Path(root) / "reflections" / f"{ucid}_reflection.pdf"


def check_inputs(root):
    """List everything that would make the submission incomplete.

    Args:
        root: Repository root.

    Returns:
        A list of human-readable problems; an empty list means the zip can be built.
    """
    root = Path(root)
    problems = []

    if not (root / REPORT_SOURCE).is_file():
        problems.append(f"report missing: {REPORT_SOURCE}")

    for ucid in UCIDS:
        if not _reflection_path(root, ucid).is_file():
            problems.append(f"reflection missing for UCID {ucid}: reflections/{ucid}_reflection.pdf")

    report_sources = [root / "docs/report/main.tex", *sorted((root / "docs/report/sections").glob("*.tex"))]
    for path in report_sources:
        if path.is_file() and "TODO" in path.read_text(encoding="utf-8"):
            problems.append(f"TODO left in {path.relative_to(root).as_posix()}")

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
    """Write the submission zip.

    Args:
        root: Repository root.
        out: Path of the zip to create (parent folders are created).

    Returns:
        The path of the zip as a ``Path``.
    """
    root, out = Path(root), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(root / REPORT_SOURCE, REPORT_IN_ZIP)
        for ucid in UCIDS:
            archive.write(_reflection_path(root, ucid), f"reflections/{ucid}_reflection.pdf")
        tar_bytes = _git(root, "archive", "--format=tar", "HEAD")
        with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
            for member in tar:
                if member.isfile():
                    archive.writestr(f"code/{member.name}", tar.extractfile(member).read())
    return out


def main(root=REPO_ROOT):
    """Check the inputs, then build the zip. Exit with code 1 and print the problems if anything is missing."""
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
