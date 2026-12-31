"""Checks the files for the Hugging Face pages."""

import os

from huggingface import build, sync


def test_copies_can_be_replaced(tmp_path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    (source / "cars.csv").write_text("old", encoding="utf-8")
    os.chmod(source / "cars.csv", 0o444)  # downloaded files are read-only
    sync.copy_folder(source, target)
    (target / "cars.csv").write_text("new", encoding="utf-8")
    assert (target / "cars.csv").read_text(encoding="utf-8") == "new"


def test_every_page_is_filled_in(tmp_path):
    build.build(tmp_path)
    for name in ("model", "dataset", "space"):
        text = (tmp_path / name / "README.md").read_text(encoding="utf-8")
        assert text.startswith("---\n")
    assert (tmp_path / "dataset" / "cars.csv.gz").exists()


def test_deep_learning_report():
    row = {"mae": 3000.0, "median_error_pct": 9.0, "within_20_pct": 75.0, "seconds": 60.0}
    models = {"LightGBM": row, "RealMLP": row | {"mae": 3200.0}, "Average of both": row | {"mae": 2900.0}}
    tests = [{"name": name, "learned_from": 100, "tested_on": 50, "models": models} for name in ("Round 1", "Locked")]
    values = build.deep_facts({"machine": {"Graphics card": "GPU"}, "together": 4, "seconds": 600, "tests": tests})
    assert values["DRESULT"].startswith("**Average of both**") and "$2,900" in values["DRESULT"]
    assert values["DROUNDS"] == 1 and "$3,200" in values["DTEST"]


def test_the_report_page_knows_every_name(tmp_path):
    row = {"mae": 1.0, "median_error_pct": 1.0, "within_20_pct": 1.0, "seconds": 1.0}
    test = {"learned_from": 1, "tested_on": 1, "models": {"LightGBM": row, "RealMLP": row}}
    values = build.deep_facts({"machine": {}, "together": 1, "seconds": 1, "tests": [test, test]})
    build.write_page("deep-learning", tmp_path, values, "deep-learning.md")
    assert "{{" not in (tmp_path / "deep-learning.md").read_text(encoding="utf-8")


def test_parts_that_need_the_results_are_hidden_before_training(tmp_path, monkeypatch):
    (tmp_path / "page.md").write_text(
        "<!-- trained -->\nerror {{WMAE}}\n<!-- end -->\n<!-- training -->\nwait\n<!-- end -->\nend\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(build, "HERE", tmp_path)
    for values, expected in (({}, "wait\nend\n"), ({"WMAE": "$1"}, "error $1\nend\n")):
        build.write_page("page", tmp_path / "out", values)
        assert (tmp_path / "out" / "README.md").read_text(encoding="utf-8") == expected
