"""Download every model used by MyTravelHelper into the local HF cache.

Usage:  python scripts/download_models.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mytravelhelper.config import ALL_MODELS  # noqa: E402
from mytravelhelper.models import download_model, model_size_mb  # noqa: E402

if __name__ == "__main__":
    for key, repo in ALL_MODELS.items():
        print(f"[{key}] {repo} ({model_size_mb(repo)} MB) ...", flush=True)
        print("   ->", download_model(repo), flush=True)
    print("All models downloaded.")
