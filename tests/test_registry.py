import importlib
import itertools
import textwrap

import pytest

from src.registry import discover_specs

_counter = itertools.count()


def _spec_code(name, family, grid="{}"):
    return textwrap.dedent(
        f"""
        from sklearn.dummy import DummyClassifier
        from sklearn.pipeline import Pipeline

        from src.contracts import ModelSpec


        def _spec_{name}():
            return ModelSpec(
                name="{name}",
                family="{family}",
                build_pipeline=lambda: Pipeline([("prep", "passthrough"), ("clf", DummyClassifier())]),
                param_grid={grid},
                score_method="predict_proba",
            )
        """
    )


def _make_package(tmp_path, monkeypatch, modules):
    """Create a throw-away package with the given modules {file name: source}; return its importable name."""
    package = f"fake_models_{next(_counter)}"
    folder = tmp_path / package
    folder.mkdir()
    (folder / "__init__.py").write_text("")
    for file_name, source in modules.items():
        (folder / f"{file_name}.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    return package


def _module(*specs):
    """Source of a model module whose get_specs returns the given (name, family[, grid]) specs."""
    code = "".join(_spec_code(*spec) for spec in specs)
    body = ", ".join(f"_spec_{spec[0]}()" for spec in specs)
    return code + f"\n\ndef get_specs():\n    return [{body}]\n"


def test_specs_are_ordered_by_family(tmp_path, monkeypatch):
    package = _make_package(
        tmp_path,
        monkeypatch,
        {
            "a": _module(("tree", "non-linear")),
            "b": _module(("floor", "baseline")),
            "c": _module(("line", "linear")),
        },
    )
    assert [s.name for s in discover_specs(package)] == ["floor", "line", "tree"]


def test_same_family_is_sorted_by_name(tmp_path, monkeypatch):
    package = _make_package(tmp_path, monkeypatch, {"m": _module(("svc_rbf", "non-linear"), ("knn", "non-linear"))})
    assert [s.name for s in discover_specs(package)] == ["knn", "svc_rbf"]


def test_duplicate_names_raise(tmp_path, monkeypatch):
    package = _make_package(
        tmp_path,
        monkeypatch,
        {"a": _module(("dummy", "baseline")), "b": _module(("dummy", "baseline"))},
    )
    with pytest.raises(ValueError, match="Duplicate model name: dummy"):
        discover_specs(package)


def test_invalid_spec_raises(tmp_path, monkeypatch):
    package = _make_package(tmp_path, monkeypatch, {"bad": _module(("broken", "linear", '{"C": [1]}'))})
    with pytest.raises(ValueError, match="clf__"):
        discover_specs(package)


def test_module_without_get_specs_is_skipped(tmp_path, monkeypatch):
    package = _make_package(tmp_path, monkeypatch, {"helpers": "X = 1\n", "real": _module(("dummy", "baseline"))})
    assert [s.name for s in discover_specs(package)] == ["dummy"]


def test_empty_package_returns_an_empty_list(tmp_path, monkeypatch):
    package = _make_package(tmp_path, monkeypatch, {})
    assert discover_specs(package) == []


def test_real_models_package_is_discovered():
    names = [spec.name for spec in discover_specs()]
    assert names == [
        "dummy",
        "size_only_logreg",
        "linear_svc",
        "logreg",
        "gradient_boosting",
        "knn",
        "random_forest",
        "svc_rbf",
    ]
