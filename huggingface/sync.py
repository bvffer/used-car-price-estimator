"""Gets the trained models, results and charts from Hugging Face. They are not in the GitHub repo.

    python -m huggingface.sync

No account is needed. Files that are already up to date are not downloaded again.
"""

import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

from car_price.config import ARTIFACTS_DIR, CHARTS_DIR, HUB_PAGE, MARKET_DIR, MARKET_MODELS_FILE

RESULTS_FILE = "results.json"  # the name of MARKET_MODELS_FILE on the model page
DEEP_FILE = "deep.json"  # the deep learning test, which runs on a computer with a graphics card


def copy_folder(source: Path, target: Path) -> None:
    """Copy the contents only. The downloaded files are read-only, and training must be able to replace the copies."""
    shutil.copytree(source, target, dirs_exist_ok=True, copy_function=shutil.copyfile)


def sync() -> None:
    model = Path(snapshot_download(HUB_PAGE, allow_patterns=["india/*", "charts/*", RESULTS_FILE, DEEP_FILE]))
    table = Path(snapshot_download(HUB_PAGE, repo_type="dataset", allow_patterns=["*.gz", "*.json"]))
    copy_folder(model / "india", ARTIFACTS_DIR)
    copy_folder(model / "charts", CHARTS_DIR)
    copy_folder(table, MARKET_DIR)
    if (model / RESULTS_FILE).exists():
        shutil.copyfile(model / RESULTS_FILE, MARKET_DIR / MARKET_MODELS_FILE)
    if (model / DEEP_FILE).exists():
        shutil.copyfile(model / DEEP_FILE, MARKET_DIR / DEEP_FILE)


if __name__ == "__main__":
    sync()
    print("The models, results and charts are up to date.")
