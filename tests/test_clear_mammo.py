from __future__ import annotations

import unittest


try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from src.function.losses import PairedEvidentialLoss
    from src.models.ASI import ASI
    from src.models.CLEAR_Mammo import CLEARMammo
else:
    CLEARMammo = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class PairedObjectiveTests(unittest.TestCase):
    def test_asi_weight_warmup(self):
        loss = PairedEvidentialLoss(
            asi_objective="label_aware",
            lambda_asi=0.2,
            asi_start_epoch=2,
            asi_warmup_epochs=4,
        )
        self.assertEqual(loss.effective_asi_weight(0), 0.0)
        self.assertEqual(loss.effective_asi_weight(2), 0.0)
        self.assertAlmostEqual(loss.effective_asi_weight(4), 0.1)
        self.assertAlmostEqual(loss.effective_asi_weight(6), 0.2)

    def test_wrong_class_evidence_inflation_is_penalized(self):
        loss = PairedEvidentialLoss(
            asi_objective="label_aware",
            probability_margin=0.0,
            uncertainty_weight=0.0,
        )
        labels = torch.tensor([0])
        factual = torch.tensor([[3.0, 2.0]])
        wrong_class_inflated = torch.tensor([[3.0, 8.0]])
        corrected = torch.tensor([[8.0, 3.0]])
        self.assertGreater(
            loss.asi_margin_loss(factual, wrong_class_inflated, labels).item(),
            0.0,
        )
        self.assertEqual(
            loss.asi_margin_loss(factual, corrected, labels).item(),
            0.0,
        )

    def test_focal_edl_downweights_easy_example(self):
        labels = torch.tensor([0])
        easy_alpha = torch.tensor([[12.0, 1.1]])
        plain = PairedEvidentialLoss(focal_gamma=0.0)
        focal = PairedEvidentialLoss(focal_gamma=1.0)
        self.assertLess(
            focal.evidence_loss(easy_alpha, labels, epoch_num=0).item(),
            plain.evidence_loss(easy_alpha, labels, epoch_num=0).item(),
        )

    @unittest.skipIf(
        CLEARMammo is None,
        "full model dependencies are not installed",
    )
    def test_zero_strength_intervention_is_exact_identity(self):
        model = CLEARMammo.__new__(CLEARMammo)
        torch.nn.Module.__init__(model)
        model.asi_proj_t = torch.nn.Sequential(
            torch.nn.Linear(8, 4), torch.nn.LayerNorm(4), torch.nn.Tanh()
        )
        model.asi_proj_t_back = torch.nn.Sequential(
            torch.nn.Linear(4, 8), torch.nn.LayerNorm(8)
        )
        model.asi = ASI(4, rank=1)
        tokens = torch.randn(2, 5, 8)
        visual = torch.randn(2, 4)
        text = torch.randn(2, 4)
        rho = torch.zeros(2, 1)
        intervened = model._intervene_text_tokens(tokens, visual, text, rho)
        torch.testing.assert_close(intervened, tokens, rtol=0.0, atol=0.0)
