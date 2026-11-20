import subprocess
import zipfile

import pytest

from scripts.package_submission import UCIDS, build_zip, check_inputs, main


def _git(root, *args):
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.com", *args], cwd=root, check=True)


@pytest.fixture
def repo(tmp_path):
    """A fake repository with a report, five reflections, a committed dataset and a code file."""
    (tmp_path / "docs/report/build").mkdir(parents=True)
    (tmp_path / "docs/report/build/Group12_report.pdf").write_bytes(b"%PDF report")
    (tmp_path / "docs/report/sections").mkdir()
    (tmp_path / "docs/report/main.tex").write_text("\\documentclass{article}")
    (tmp_path / "reflections").mkdir()
    for ucid in UCIDS:
        (tmp_path / "reflections" / f"{ucid}_reflection.pdf").write_bytes(b"%PDF")
    (tmp_path / "data").mkdir()
    (tmp_path / "data/fires.csv").write_text("a,b\n1,2\n")
    (tmp_path / "src").mkdir()
    (tmp_path / "src/model.py").write_text("x = 1\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "data", "src")
    _git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def test_complete_submission_builds_the_zip(repo):
    assert check_inputs(repo) == []
    out = build_zip(repo, repo / "submission/out.zip")
    names = set(zipfile.ZipFile(out).namelist())
    assert "report/Group12_report.pdf" in names
    assert {f"reflections/{ucid}_reflection.pdf" for ucid in UCIDS} <= names
    assert "code/data/fires.csv" in names
    assert "code/src/model.py" in names


def test_missing_reflection_names_the_ucid_and_main_exits(repo):
    (repo / "reflections" / "30304908_reflection.pdf").unlink()
    problems = check_inputs(repo)
    assert len(problems) == 1
    assert "30304908" in problems[0]
    with pytest.raises(SystemExit) as exit_info:
        main(repo)
    assert exit_info.value.code == 1


def test_missing_report_is_reported(repo):
    (repo / "docs/report/build/Group12_report.pdf").unlink()
    assert any("report missing" in p for p in check_inputs(repo))


def test_todo_in_report_source_is_reported(repo):
    (repo / "docs/report/main.tex").write_text("\\section{Results} TODO fill in")
    problems = check_inputs(repo)
    assert any("TODO" in p and "main.tex" in p for p in problems)
    with pytest.raises(SystemExit) as exit_info:
        main(repo)
    assert exit_info.value.code == 1


def test_todo_in_a_section_file_is_reported(repo):
    (repo / "docs/report/sections/03_models.tex").write_text("TODO")
    assert any("03_models.tex" in p for p in check_inputs(repo))


def test_missing_dataset_is_reported(repo):
    _git(repo, "rm", "-q", "data/fires.csv")
    _git(repo, "commit", "-q", "-m", "remove data")
    problems = check_inputs(repo)
    assert any("dataset missing" in p for p in problems)
    with pytest.raises(SystemExit) as exit_info:
        main(repo)
    assert exit_info.value.code == 1


def test_main_builds_the_zip_when_complete(repo):
    main(repo)
    assert (repo / "submission/EmberAlert_Group12.zip").is_file()


def test_a_folder_that_is_not_a_git_repository_is_reported(tmp_path):
    assert any("not a git repository" in p for p in check_inputs(tmp_path))
