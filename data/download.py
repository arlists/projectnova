"""
Phase 1, Step 1: Download SSL replays from Kaggle.

Pulls pre-curated SSL replay datasets from Kaggle (by Rolv-Arild, Necto/Nexto creator).
These are raw .replay files from ballchasing.com, filtered to SSL rank only.

Usage:
    python -m data.download
    python -m data.download --datasets season-14 season-15
    python -m data.download --datasets high-level --max-replays 5000
"""

import argparse
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

KAGGLE_DATASETS = {
    "season-10": "rolvarild/rocket-league-ranked-replays-season-10-ssl",
    "season-11": "rolvarild/rocket-league-ranked-replays-season-11-ssl",
    "season-12": "rolvarild/rocket-league-ranked-replays-season-12-ssl",
    "season-13": "rolvarild/rocket-league-ranked-replays-season-13-ssl",
    "season-14": "rolvarild/rocket-league-ranked-replays-season-14-ssl",
    "season-15": "rolvarild/rocket-league-ranked-replays-season-15-ssl",
    "high-level": "rolvarild/high-level-rocket-league-replay-dataset",
    "2v2-ssl":   "rolvarild/rocket-league-ranked-2v2-replays-ssl-2022",
}

DEFAULT_DATASETS = ["season-14", "season-15"]


def check_kaggle_cli():
    """Verify kaggle CLI is installed and authenticated."""
    try:
        result = subprocess.run(
            ["kaggle", "--version"],
            capture_output=True, text=True, check=True
        )
        print(f"Kaggle CLI: {result.stdout.strip()}")
    except FileNotFoundError:
        print("ERROR: kaggle CLI not found. Install with: pip install kaggle")
        print("Then set up auth: https://www.kaggle.com/docs/api#authentication")
        sys.exit(1)
    except subprocess.CalledProcessError:
        print("ERROR: kaggle CLI found but not authenticated.")
        print("Place kaggle.json in ~/.kaggle/ — see https://www.kaggle.com/docs/api")
        sys.exit(1)


def download_dataset(dataset_key: str, output_dir: Path):
    """Download and extract a single Kaggle dataset."""
    if dataset_key not in KAGGLE_DATASETS:
        print(f"Unknown dataset: {dataset_key}")
        print(f"Available: {list(KAGGLE_DATASETS.keys())}")
        return None

    dataset_slug = KAGGLE_DATASETS[dataset_key]
    dataset_dir = output_dir / dataset_key

    if dataset_dir.exists() and any(dataset_dir.rglob("*.replay")):
        replay_count = len(list(dataset_dir.rglob("*.replay")))
        print(f"[{dataset_key}] Already exists with {replay_count} replays, skipping download")
        return dataset_dir

    dataset_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{dataset_key}] Downloading {dataset_slug}...")

    subprocess.run(
        ["kaggle", "datasets", "download", "-d", dataset_slug, "-p", str(dataset_dir)],
        check=True
    )

    # Extract all zip files
    for zip_path in dataset_dir.glob("*.zip"):
        print(f"[{dataset_key}] Extracting {zip_path.name}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dataset_dir)
        zip_path.unlink()  # Remove zip after extraction

    replay_count = len(list(dataset_dir.rglob("*.replay")))
    print(f"[{dataset_key}] Done — {replay_count} replays")
    return dataset_dir


def collect_replay_paths(output_dir: Path, max_replays: int = None) -> list[Path]:
    """Collect all .replay file paths from downloaded datasets."""
    replays = sorted(output_dir.rglob("*.replay"))
    if max_replays and len(replays) > max_replays:
        print(f"Limiting to {max_replays} replays (from {len(replays)} available)")
        replays = replays[:max_replays]
    return replays


def main():
    parser = argparse.ArgumentParser(description="Download SSL replays from Kaggle")
    parser.add_argument(
        "--datasets", nargs="+", default=DEFAULT_DATASETS,
        choices=list(KAGGLE_DATASETS.keys()),
        help="Which datasets to download"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("data/replays"),
        help="Directory to save replays"
    )
    parser.add_argument(
        "--max-replays", type=int, default=None,
        help="Maximum number of replays to keep"
    )
    args = parser.parse_args()

    check_kaggle_cli()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {args.output_dir.resolve()}")
    print(f"Downloading datasets: {args.datasets}")
    print()

    for dataset_key in args.datasets:
        download_dataset(dataset_key, args.output_dir)
        print()

    replays = collect_replay_paths(args.output_dir, args.max_replays)
    print(f"Total replays available: {len(replays)}")

    # Save manifest for the parser
    manifest_path = args.output_dir / "manifest.txt"
    with open(manifest_path, "w") as f:
        for replay_path in replays:
            f.write(f"{replay_path}\n")
    print(f"Manifest saved to {manifest_path}")


if __name__ == "__main__":
    main()
