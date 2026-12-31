"""Runs any part of the project on your own computer:

    python run.py app       open the app in your browser
    python run.py update    get the latest models and results from Hugging Face
    python run.py data      download the 30 datasets and build the clean table
    python run.py train     train everything: the Indian model, the classifiers and the 13-country model
    python run.py deep      the deep learning test (needs a graphics card)
    python run.py results   build the website and open its results page
    python run.py test      check the code style and run the tests
"""

import subprocess
import sys
import webbrowser

from car_price.config import ARTIFACTS_DIR, METRICS_FILE, ROOT

UPDATE = ["huggingface.sync"]

COMMANDS = {
    "app": [["streamlit", "run", "streamlit_app.py"]],
    "data": [["market.ingest"]],
    "train": [["car_price.train"], ["car_price.classify"], ["market.ingest"], ["market.train"], ["car_price.charts"]],
    "results": [["car_price.web"]],
    "update": [UPDATE],
    "deep": [["market.deep"]],
    "test": [["ruff", "check", "."], ["pytest", "tests", "-q"]],
}


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        return 2
    commands = COMMANDS[sys.argv[1]]
    if not (ARTIFACTS_DIR / METRICS_FILE).exists() and UPDATE not in commands:
        commands = [UPDATE, *commands]  # the first time, the results are not here yet
    for command in commands:
        code = subprocess.run([sys.executable, "-m", *command], cwd=ROOT).returncode
        if code:
            return code
    if sys.argv[1] == "results":
        webbrowser.open((ROOT / "_site" / "results" / "index.html").as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
