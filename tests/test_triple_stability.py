from __future__ import annotations

import unittest

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from dataloader.dataloader import INBreastPatientDataset
    from src.function.rcml_loss import CausalEvidentialLoss
    from src.models.ASI import LearnedConflictSubspace
    from src.models.CLEAR_Mammo import Integrated_Mammo_OGCF_Graph
else:
    Integrated_Mammo_OGCF_Graph = None


def _report():
    return {
        "Report_Section_1_Background": {"breast_composition": "b_Scattered"},
        "Report_Section_2_Main_Findings": [{
            "finding_type": "Mass",
            "localization": {"laterality": "Left", "quadrant": "UOQ"},
            "mass_descriptors": {"shape": "Oval", "margin": "Circumscribed"},
        }],
        "Report_Section_4_Conclusion": {"final_birads_category": "2"},
    }


@unittest.skipIf(torch is None, "PyTorch is not installed")
class CausalObjectiveTests(unittest.TestCase):
    def test_causal_weight_warmup(self):
        loss = CausalEvidentialLoss(
            causal_objective="label_aware",
            lambda_causal=0.2,
            causal_start_epoch=2,
            causal_warmup_epochs=4,
        )
        self.assertEqual(loss.effective_causal_weight(0), 0.0)
        self.assertEqual(loss.effective_causal_weight(2), 0.0)
        self.assertAlmostEqual(loss.effective_causal_weight(4), 0.1)
        self.assertAlmostEqual(loss.effective_causal_weight(6), 0.2)

    def test_wrong_class_evidence_inflation_is_penalized(self):
        loss = CausalEvidentialLoss(
            causal_objective="label_aware",
            probability_margin=0.0,
            uncertainty_weight=0.0,
        )
        labels = torch.tensor([0])
        factual = torch.tensor([[3.0, 2.0]])
        wrong_class_inflated = torch.tensor([[3.0, 8.0]])
        corrected = torch.tensor([[8.0, 3.0]])
        self.assertGreater(
            loss.causal_margin_loss(factual, wrong_class_inflated, labels).item(),
            0.0,
        )
        self.assertEqual(
            loss.causal_margin_loss(factual, corrected, labels).item(),
            0.0,
        )

    def test_focal_edl_downweights_easy_example(self):
        labels = torch.tensor([0])
        easy_alpha = torch.tensor([[12.0, 1.1]])
        plain = CausalEvidentialLoss(focal_gamma=0.0)
        focal = CausalEvidentialLoss(focal_gamma=1.0)
        self.assertLess(
            focal.evidence_loss(easy_alpha, labels, epoch_num=0).item(),
            plain.evidence_loss(easy_alpha, labels, epoch_num=0).item(),
        )

    @unittest.skipIf(
        Integrated_Mammo_OGCF_Graph is None,
        "full model dependencies are not installed",
    )
    def test_zero_strength_intervention_is_exact_identity(self):
        model = Integrated_Mammo_OGCF_Graph.__new__(Integrated_Mammo_OGCF_Graph)
        torch.nn.Module.__init__(model)
        model.causal_proj_t = torch.nn.Sequential(
            torch.nn.Linear(8, 4), torch.nn.LayerNorm(4), torch.nn.Tanh()
        )
        model.causal_proj_t_back = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.LayerNorm(8)
        )
        model.causal_subspace = LearnedConflictSubspace(4, rank=1)
        tokens = torch.randn(2, 5, 8)
        visual = torch.randn(2, 4)
        text = torch.randn(2, 4)
        rho = torch.zeros(2, 1)
        intervened = model._intervene_text_tokens(tokens, visual, text, rho)
        torch.testing.assert_close(intervened, tokens, rtol=0.0, atol=0.0)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class OnlineCorruptionTests(unittest.TestCase):
    def test_training_corruption_is_patient_level(self):
        dataset = object.__new__(INBreastPatientDataset)
        dataset.report_corruption_prob = 1.0
        dataset.report_corruption_max_changes = 2
        dataset.text_override = {}
        dataset.json_override = {}
        dataset._load_json = lambda _: _report()
        info = {"views": {"L_CC": {"json_path": "unused.json"}}}
        torch.manual_seed(7)
        corrupted = dataset._maybe_corrupt_training_report("case", info)
        self.assertIsNotNone(corrupted)
        self.assertNotEqual(corrupted, _report())


if __name__ == "__main__":
    unittest.main()
