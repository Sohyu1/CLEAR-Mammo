"""Exercise the precomputed input boundary and held-out fold summary."""

import copy
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from dataloader.dataloader import INBreastPatientDataset
from src.models.CLEAR_Mammo import _batch_graphs
from src.train_files import train_unified as trainer


class TrainingFrameworkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_precomputed_inputs_and_graph_padding(self):
        path = self.root / "inputs.npz"
        arrays = dict(input_ids=np.ones((4, 77), dtype=int),
                      attention_mask=np.ones((4, 77), dtype=int),
                      node_embeddings=np.ones((2, 512)), adjacency=np.eye(2))
        np.savez(path, **arrays)
        tokens, first = INBreastPatientDataset._read_inputs(path, True)
        self.assertEqual(tokens["input_ids"].shape, (4, 77))
        second = torch.zeros(1, 512), torch.eye(1)
        nodes, adj, mask = _batch_graphs([first, second], 2, 4, "cpu")
        self.assertEqual(nodes.shape, (8, 2, 512))
        self.assertTrue(nodes[:4].eq(1).all())
        self.assertTrue(nodes[4:].eq(0).all())
        self.assertTrue(mask[:4].all())
        self.assertFalse(mask[4:, 1].any())
        self.assertEqual(adj[4:, 1].sum().item(), 0)
        arrays["adjacency"] = np.eye(3)
        np.savez(path, **arrays)
        with self.assertRaisesRegex(ValueError, "adjacency"):
            INBreastPatientDataset._read_inputs(path, True)

    def test_summary_uses_test_scores_only(self):
        cohort = self.root / "cohort.csv"
        with cohort.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["patient_id", "path", "inputs_path", "label"])
            for i in range(31):
                patient = self.root / str(i)
                patient.mkdir()
                for name in ("LCC.png", "LMLO.png", "RCC.png", "RMLO.png", "inputs.npz"):
                    (patient / name).touch()
                writer.writerow([i, patient, patient / "inputs.npz", i % 2])

        expected = [0.511111, 0.62, 0.73, 0.84, 0.95]

        def simulate_fold(config):
            directory = Path(config.save_dir)
            self.assertEqual(Path(config.csv_path), directory / "partition.csv")
            index = int(directory.name.split("_")[1]) - 1
            metrics = {"test_auc": expected[index], "best_val_auc": 1.0}
            (directory / "final_metrics.json").write_text(json.dumps(metrics))
            return 1.0

        config = copy.deepcopy(trainer.PRESET_CONFIGS["clear_mammo_inbreast"])
        config.csv_path = str(cohort)
        config.save_dir = str(self.root)
        with patch.object(trainer, "train_with_config", side_effect=simulate_fold):
            trainer.kfold_train(config, 5)
        summary = json.loads((self.root / "cv_summary.json").read_text())
        self.assertEqual(summary["fold_aurocs"], expected)
        self.assertAlmostEqual(summary["mean_auroc"], sum(expected) / 5)
