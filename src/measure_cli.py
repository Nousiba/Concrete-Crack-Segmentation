"""Measurement table and final decision for every image of a split.

Uses the frozen configuration only, so running it on the test split tunes
nothing. The same decision rule is applied to the ground-truth mask, which
shows how often the predicted decision agrees with the reference one.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from .data import load_pair, read_split
from .metrics import crack_measurement, iou_score
from .morphology import component_table, inspection_decision
from .pipeline import run_pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-root", required=True,
                        help="Folder containing rgb/ and BW/.")
    parser.add_argument("--split-csv", default="test_set.csv")
    parser.add_argument("--split-name", default="test")
    parser.add_argument("--config", default="configs/final_config.json")
    parser.add_argument("--largest", type=int, default=5,
                        help="Components per image kept in the box table.")
    parser.add_argument("--output-dir", default="experiments/measurements")
    args = parser.parse_args()

    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    rows, boxes = [], []
    for _, item in read_split(args.dataset_root, args.split_csv).iterrows():
        _, gray, truth = load_pair(args.dataset_root, item["image"],
                                   item["mask"])
        pred, _, measured = run_pipeline(gray, config["pipeline"], config)
        reference = crack_measurement(truth)
        rows.append({
            "image": item["image"], **measured,
            "true_crack_pixels": reference["crack_pixels"],
            "true_crack_area_percent": reference["crack_area_percent"],
            "area_error_points": (measured["crack_area_percent"]
                                  - reference["crack_area_percent"]),
            "IoU": iou_score(truth, pred), **inspection_decision(pred),
            "reference_decision": inspection_decision(truth)["decision"]})
        largest = sorted(component_table(pred),
                         key=lambda r: -r["area_pixels"])[:args.largest]
        boxes += [{"image": item["image"], **box} for box in largest]

    table = pd.DataFrame(rows)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / f"{args.split_name}_measurements.csv",
                 index=False)
    pd.DataFrame(boxes).to_csv(
        output_dir / f"{args.split_name}_largest_components.csv", index=False)
    agreement = (table["decision"] == table["reference_decision"]).mean()
    print(f"Images: {len(table)}")
    print(f"Mean absolute area error: "
          f"{table['area_error_points'].abs().mean():.3f} points")
    print(f"Decision agreement with ground truth: {100 * agreement:.1f} %")
    print(pd.crosstab(table["reference_decision"], table["decision"]))


if __name__ == "__main__":
    main()
