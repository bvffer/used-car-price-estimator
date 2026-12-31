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
    assert (tmp_path / "model" / "results.json").exists()
    assert (tmp_path / "dataset" / "cars.csv.gz").exists()
