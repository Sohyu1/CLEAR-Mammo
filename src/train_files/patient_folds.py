"""Reference folds for one four-view examination per patient. No ML dependencies."""
import argparse
import csv
import json
import math
import random
from pathlib import Path


def read_cohort(source):
    with open(source, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        required = {"patient_id", "label", "path", "json_path"}
        if not required.issubset(fields) or len(set(fields)) != len(fields):
            raise ValueError(f"Expected distinct column names including {sorted(required)}")
        rows = list(reader)
    seen = {key: set() for key in ("patient_id", "path", "json_path")}
    for line, row in enumerate(rows, 2):
        if None in row or any(not (row[k] or "").strip() for k in required):
            raise ValueError(f"Missing or malformed data at line {line}")
        if row["label"] not in ("0", "1"):
            raise ValueError(f"Expected binary label at line {line}")
        row["patient_id"] = row["patient_id"].strip()
        for key, values in seen.items():
            value = row[key] if key == "patient_id" else Path(row[key]).resolve()
            if value in values:
                raise ValueError(f"Duplicate {key} at line {line}")
            values.add(value)
    return rows


def check_inputs(rows):
    """Check the canonical filenames documented for this release."""
    for line, row in enumerate(rows, 2):
        for view in ("LCC", "LMLO", "RCC", "RMLO"):
            if not any((Path(row["path"]) / (view + ext)).is_file()
                       for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
                raise ValueError(f"Missing {view} at line {line}")
        with open(row["json_path"], encoding="utf-8") as handle:
            report = json.load(handle)
        if not isinstance(report, dict) or not isinstance(
            report.get("Report_Section_2_Main_Findings"), list
        ):
            raise ValueError(f"Expected a structured report at line {line}")


def write_folds(source, out, folds=5, seed=42, val_ratio=0.15, *, check_files=True):
    rows = read_cohort(source)
    if not 2 <= folds <= len(rows) or not 0 < val_ratio < 1:
        raise ValueError("Invalid fold count or validation ratio")
    if check_files:
        check_inputs(rows)
    order = sorted(range(len(rows)), key=lambda i: rows[i]["patient_id"])
    random.Random(seed).shuffle(order)
    plans = []
    for k in range(folds):
        test = set(order[k::folds])
        dev = [i for i in order if i not in test]
        random.Random(seed + k + 1).shuffle(dev)
        val = set(dev[:math.ceil(len(dev) * val_ratio)])
        roles = ["test" if i in test else "val" if i in val else "train"
                 for i in range(len(rows))]
        # Validate after assignment. Never resample based on class labels.
        for role in ("train", "val", "test"):
            if len({row["label"] for row, part in zip(rows, roles) if part == role}) < 2:
                raise ValueError(f"Fold {k+1} {role} lacks both classes. "
                                 "Review the protocol before computing AUROC.")
        path = Path(out) / f"fold_{k+1}" / "partition.csv"
        if path.parent.exists():
            raise FileExistsError(f"Use an empty output directory. Found {path.parent}")
        plans.append((path, roles))
    for path, roles in plans:
        path.parent.mkdir(parents=True)
        with path.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["patient_id", "path", "json_path",
                                                        "label", "split"], extrasaction="ignore")
            writer.writeheader()
            for row, role in zip(rows, roles):
                writer.writerow(dict(row, split=role))
    return [path for path, _ in plans]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("out")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    args = parser.parse_args()
    for path in write_folds(args.csv, args.out, args.folds, args.seed, args.validation_ratio):
        print(path)
