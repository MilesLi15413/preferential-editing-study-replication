"""Reproduce every paper analysis from the saved data (no model calls, no credentials)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    steps = [
        ["scripts/paper_saved_reviews.py"],
        ["scripts/matched_330_saved_analysis.py"],
        ["scripts/paper_controls.py"],
        ["scripts/paper_own_problem_fe.py"],
        ["scripts/paper_similarity_problem_fe.py"],
        ["scripts/label_bcb_analysis.py"],
        ["scripts/paper_label_fillins.py"],
        ["scripts/restyled_bcb_analysis.py"],
        ["scripts/style_recognition_analysis.py"],
        ["scripts/style_recognition_baseline.py"],
    ]
    for args in steps:
        print(f"Running {' '.join(args)}", flush=True)
        subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)
