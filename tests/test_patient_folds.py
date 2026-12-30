"""Synthetic cases only. No images, pretrained weights or network needed."""
import csv
import tempfile
import unittest
from pathlib import Path

from src.train_files.patient_folds import write_folds


class PatientFolds(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.root / "synthetic.csv"
        self.rows = [[f"{i:04}", f"synthetic/{i}", f"synthetic/{i}.npz", i % 2]
                     for i in range(103)]

    def folds(self, out="first"):
        with self.csv.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["patient_id", "path", "inputs_path", "label"])
            writer.writerows(self.rows)
        paths = write_folds(self.csv, self.root / out, check_files=False)
        result = []
        for path in paths:
            with path.open(newline="") as stream:
                result.append({row["patient_id"]: row["split"] for row in csv.DictReader(stream)})
        return result

    def test_coverage_and_disjointness(self):
        parts = self.folds()
        self.assertEqual(len(parts), 5)
        for part in parts:
            self.assertEqual(set(part), {row[0] for row in self.rows})
            self.assertEqual(set(part.values()), {"train", "val", "test"})
        for pid in parts[0]:
            self.assertEqual(sum(p[pid] == "test" for p in parts), 1)

    def test_stratified_folds(self):
        self.rows = self.rows[:75]
        for i, row in enumerate(self.rows):
            row[-1] = int(i < 17)
        parts = self.folds()
        self.rows.reverse()
        self.assertEqual(parts, self.folds("second"))
        labels = {row[0]: row[-1] for row in self.rows}
        for pid in labels:
            self.assertEqual(sum(p[pid] == "test" for p in parts), 1)
        for part in parts:
            for role in ("train", "val", "test"):
                values = [labels[pid] for pid, split in part.items() if split == role]
                self.assertEqual(set(values), {0, 1})
                if role == "test":
                    self.assertEqual(len(values), 15)
                    self.assertIn(sum(values), (3, 4))

    def test_too_few_positives_for_stratification(self):
        for i, row in enumerate(self.rows):
            row[-1] = int(i < 4)
        with self.assertRaisesRegex(ValueError, "one patient per class"):
            self.folds()

    def test_reject_duplicate_patient_or_reused_input(self):
        for col in (0, 1, 2):
            old = self.rows[1][col]
            self.rows[1][col] = self.rows[0][col]
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                self.folds()
            self.rows[1][col] = old

    def test_single_class_does_not_produce_fake_auc(self):
        for row in self.rows:
            row[-1] = 0
        with self.assertRaisesRegex(ValueError, "one patient per class"):
            self.folds()
        self.assertFalse((self.root / "first").exists())

    def test_preflight_and_output_guard(self):
        self.folds()
        with self.assertRaises(FileExistsError):
            self.folds()
        with self.assertRaisesRegex(ValueError, "Missing LCC"):
            write_folds(self.csv, self.root / "missing")
