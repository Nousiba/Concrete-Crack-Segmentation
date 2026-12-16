"""Freeze the best development configuration from the complete ranking.

Reads experiments/studies/ranking_summary.csv, which includes the baselines
and every candidate, and writes the winning pipeline to the configuration
file. It never reads the test split. The earlier selection stays available in
configs/original_selection_B7.json.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from .studies import CANDIDATES, describe


def choose(ranking):
    """Return (pipeline, config, summary row) of the best pipeline row."""
    configs = {f"{name} | {describe(config)}": (name, config)
               for name, config in CANDIDATES}
    pipelines = ranking[ranking["method"].isin(configs)]
    if pipelines.empty:
        raise ValueError("the ranking holds no known pipeline configuration")
    best = pipelines.loc[pipelines["mean_IoU"].idxmax()]
    name, config = configs[best["method"]]
    return name, config, best


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ranking",
                        default="experiments/studies/ranking_summary.csv")
    parser.add_argument("--output", default="configs/final_config.json")
    args = parser.parse_args()
    name, config, best = choose(pd.read_csv(args.ranking))
    frozen = {"pipeline": name, "max_side": 1024, **config,
              "development_mean_IoU": float(best["mean_IoU"]),
              "development_images": int(best["images"]),
              "selection_source": "complete development ranking"}
    Path(args.output).write_text(json.dumps(frozen, indent=2) + "\n",
                                 encoding="utf-8")
    print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
