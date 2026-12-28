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
        self.rows = [[f"{i:04}", f"synthetic/{i}", f"synthetic/{i}.json", i % 2]
                     for i in range(103)]

    def folds(self, out="first"):
        with self.csv.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["patient_id", "path", "json_path", "label"])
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

    def test_assignment_independent_of_row_order_and_labels(self):
        parts = self.folds()
        self.rows.reverse()
        for i, row in enumerate(self.rows):
            row[-1] = (i // 2) % 2
        self.assertEqual(parts, self.folds("second"))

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
        with self.assertRaisesRegex(ValueError, "lacks both classes"):
            self.folds()
        self.assertFalse((self.root / "first").exists())

    def test_preflight_and_output_guard(self):
        self.folds()
        with self.assertRaises(FileExistsError):
            self.folds()
        with self.assertRaisesRegex(ValueError, "Missing LCC"):
            write_folds(self.csv, self.root / "missing")
