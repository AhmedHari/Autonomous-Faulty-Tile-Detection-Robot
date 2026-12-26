"""Train from the frozen split, then evaluate the two reserved examples."""
from pathlib import Path
from hashlib import sha256
import csv
import json

import numpy as np
import classifier

APP = Path(__file__).resolve().parent
DATASET_NAME = "2026-11-11_Office_Tap_Dataset"


def dataset_folder():
    # Published layout puts the dataset beside this classifier folder.
    candidate = APP.parent / DATASET_NAME
    if not candidate.is_dir():
        raise FileNotFoundError("Place the classifier folder beside its Office Tap Dataset.")
    return candidate


def run(dataset):
    rows = list(csv.DictReader((APP / "split.csv").open()))
    training = [row for row in rows if row["split"] == "train"]
    testing = [row for row in rows if row["split"] == "test"]
    assert len(training) == 20 and len(testing) == 2
    for row in rows:
        path = dataset / row["relative_path"]
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Source clip changed: {row['id']}")
    raw_hits = [classifier.read_hit(dataset / row["relative_path"]) for row in training]
    model, cv = classifier.train_model(raw_hits, [row["surface"] for row in training],
                                       [row["id"] for row in training])
    (APP / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    (APP / "training_cv.json").write_text(json.dumps(cv, indent=2) + "\n")

    test_results = []
    for row in testing:
        result, _ = classifier.predict(classifier.read_hit(dataset / row["relative_path"]), model)
        test_results.append({"id": row["id"], "true_surface": row["surface"], **result})
    report = {"training_count": len(training), "test_count": len(testing),
              "preprocessing": model["preprocessing"]["name"],
              "preprocessing_comparison": model["preprocessing_selection"],
              "thresholds": model["thresholds"], "test_results": test_results,
              "test_correct": sum(row["prediction"] == row["true_surface"] for row in test_results),
              "scope": "Two reserved hits from the same runs. No real third-surface validation yet."}
    (APP / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    run(args.dataset or dataset_folder())
