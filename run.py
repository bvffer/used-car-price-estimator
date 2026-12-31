"""Runs any part of the project on your own computer:

    python run.py app       open the app in your browser
    python run.py data      download the 30 datasets and build the clean table
    python run.py train     compare the price models and the classifiers, then draw the charts (about 20 minutes)
    python run.py results   write the results page and open it
    python run.py test      check the code style and run the tests
"""

import subprocess
import sys
import webbrowser

from car_price.config import ROOT

COMMANDS = {
    "app": [["streamlit", "run", "streamlit_app.py"]],
    "data": [["market.ingest"]],
    "train": [["car_price.train"], ["car_price.classify"], ["car_price.charts"]],
    "results": [["car_price.site"]],
    "test": [["ruff", "check", "."], ["pytest", "tests", "-q"]],
}


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1] not in COMMANDS:
        print(__doc__)
        return 2
    for command in COMMANDS[sys.argv[1]]:
        code = subprocess.run([sys.executable, "-m", *command], cwd=ROOT).returncode
        if code:
            return code
    if sys.argv[1] == "results":
        webbrowser.open((ROOT / "_site" / "results" / "index.html").as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
