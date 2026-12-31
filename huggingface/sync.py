"""Gets the trained models, results and charts from Hugging Face. They are not in the GitHub repo.

    python -m huggingface.sync

No account is needed. Files that are already up to date are not downloaded again.
"""

import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

from car_price.config import ARTIFACTS_DIR, CHARTS_DIR, HUB_PAGE, MARKET_DIR, MARKET_MODELS_FILE

RESULTS_FILE = "results.json"  # the name of MARKET_MODELS_FILE on the model page


def sync() -> None:
    model = Path(snapshot_download(HUB_PAGE, allow_patterns=["india/*", "charts/*", RESULTS_FILE]))
    table = Path(snapshot_download(HUB_PAGE, repo_type="dataset", allow_patterns=["*.gz", "*.json"]))
    shutil.copytree(model / "india", ARTIFACTS_DIR, dirs_exist_ok=True)
    shutil.copytree(model / "charts", CHARTS_DIR, dirs_exist_ok=True)
    shutil.copytree(table, MARKET_DIR, dirs_exist_ok=True)
    if (model / RESULTS_FILE).exists():
        shutil.copy(model / RESULTS_FILE, MARKET_DIR / MARKET_MODELS_FILE)


if __name__ == "__main__":
    sync()
    print("The models, results and charts are up to date.")
