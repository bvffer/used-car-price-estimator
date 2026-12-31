"""Checks the results page made from the trained model's numbers."""

import re

from car_price import site
from car_price.config import CATEGORIES


def test_page_shows_the_results_and_runs_no_model(tmp_path):
    html = (site.write(tmp_path) / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script[^>]*>", html)
    assert scripts == ["<script>", '<script type="module" src="../theme.js">']  # only the light and dark button
    assert all(category in html for category in CATEGORIES)
    pictures = re.findall(r'<img src="([^"]+)" alt="[^"]+"', html)
    assert len(pictures) == html.count("<img") > 5
    assert all((tmp_path / picture).is_file() for picture in pictures)


def test_table_escapes_text():
    assert "<b>" not in site.table(["Name", "Cars"], [["<b>", "1"]], "Test")
