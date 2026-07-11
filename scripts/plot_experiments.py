"""从已有实验 JSON 重新生成实验图，无需重新训练。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cs336_basics.plotting import render_experiment_figures


def main() -> None:
    parser = argparse.ArgumentParser(description="Render experiment figures from ablation_results.json")
    parser.add_argument("--results_json", default="results/ablation_results.json")
    parser.add_argument("--output_dir", default="results/figures")
    args = parser.parse_args()

    results = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
    render_experiment_figures(results, args.output_dir)
    print(f"Saved figures to {Path(args.output_dir)}")


if __name__ == "__main__":
    main()
