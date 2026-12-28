from __future__ import annotations

import unittest
from pathlib import Path

try:
    import torch
    import torch.nn.functional as F
except ModuleNotFoundError:
    torch = None

if torch is not None:
    from src.models.DCF import GatedOrthogonalFusion
    from src.models.ASI import LearnedConflictSubspace


class JointPathStaticTests(unittest.TestCase):
    def test_graph_and_causal_heads_cannot_bypass_joint_feature_path(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "src/models/CLEAR_Mammo.py").read_text(encoding="utf-8")

        self.assertIn(
            "graph_logit_delta = torch.zeros_like(graph_aux_logits)", source
        )
        self.assertIn(
            "causal_logit_delta = torch.zeros_like(logits_do)", source
        )
        self.assertNotIn(
            "self.graph_logit_max_strength * torch.tanh", source
        )
        self.assertNotIn("causal_logit_head(causal_context)", source)

    def test_do_path_consumes_graph_enhanced_tokens_through_ogcf(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "src/models/CLEAR_Mammo.py").read_text(encoding="utf-8")

        graph_enhancement = (
            "enhanced_text_tokens = text_tokens + "
            "gate.unsqueeze(1) * graph_feat.unsqueeze(1)"
        )
        self.assertIn(graph_enhancement, source)
        self.assertIn(
            "enhanced_text_tokens_do = self._intervene_text_tokens(", source
        )
        self.assertIn(
            "visual_tokens, enhanced_text_tokens_do, "
            "visual_token_mask, text_token_mask",
            source,
        )


@unittest.skipIf(torch is None, "PyTorch is not installed")
class ConflictSubspaceTests(unittest.TestCase):
    def test_sample_residual_direction_is_the_degenerate_case(self):
        residual = torch.tensor([[1.0, -2.0, 3.0, 0.5]])
        direction = F.normalize(residual, dim=-1)
        projected = torch.sum(
            residual * direction, dim=-1, keepdim=True
        ) * direction
        torch.testing.assert_close(projected, residual)

    def test_low_rank_decomposition_is_orthogonal_and_not_identity(self):
        subspace = LearnedConflictSubspace(feature_dim=4, rank=1)
        with torch.no_grad():
            subspace.raw_basis.copy_(
                torch.tensor([[1.0], [0.0], [0.0], [0.0]])
            )

        residual = torch.tensor([[2.0, 3.0, -1.0, 0.5]])
        conflict, supported = subspace.decompose(residual)

        torch.testing.assert_close(
            conflict, torch.tensor([[2.0, 0.0, 0.0, 0.0]])
        )
        torch.testing.assert_close(conflict + supported, residual)
        torch.testing.assert_close(
            torch.sum(conflict * supported, dim=-1), torch.zeros(1)
        )
        self.assertFalse(torch.allclose(conflict, residual))

    def test_intervention_is_not_a_scalar_visual_text_average(self):
        subspace = LearnedConflictSubspace(feature_dim=4, rank=1)
        with torch.no_grad():
            subspace.raw_basis.copy_(
                torch.tensor([[1.0], [0.0], [0.0], [0.0]])
            )

        text = torch.tensor([[2.0, 3.0, 0.0, 0.0]])
        visual = torch.zeros_like(text)
        strength = torch.tensor([[0.5]])
        intervened = subspace.intervene(text, visual, strength)
        scalar_average = (
            (1.0 - strength) * text + strength * visual
        )

        torch.testing.assert_close(
            intervened, torch.tensor([[1.0, 3.0, 0.0, 0.0]])
        )
        self.assertFalse(torch.allclose(intervened, scalar_average))

    def test_basis_receives_gradient_through_intervention(self):
        torch.manual_seed(11)
        subspace = LearnedConflictSubspace(feature_dim=6, rank=2)
        text = torch.randn(3, 4, 6)
        visual = torch.randn(3, 6)
        strength = torch.full((3, 1), 0.4)

        output = subspace.intervene(text, visual, strength)
        loss = output.square().mean()
        loss.backward()

        self.assertIsNotNone(subspace.raw_basis.grad)
        self.assertTrue(torch.isfinite(subspace.raw_basis.grad).all())
        self.assertGreater(subspace.raw_basis.grad.norm().item(), 0.0)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class OrthogonalFusionTests(unittest.TestCase):
    def test_ogcf_keeps_distinct_parallel_and_orthogonal_components(self):
        torch.manual_seed(7)
        module = GatedOrthogonalFusion(
            hidden_dim=8,
            num_heads=2,
            gate_hidden_dim=4,
            dropout=0.0,
            initial_beta=0.3,
        )
        module.eval()
        visual = torch.randn(2, 3, 8)
        text = torch.randn(2, 4, 8)

        module(visual, text)

        self.assertLess(
            module.last_projection_orthogonality_error.item(), 1e-5
        )
        attended = module.last_attended_text
        rectified = module.last_rectified_text
        uniform_scale = torch.sum(
            attended * rectified, dim=-1, keepdim=True
        ) / (torch.sum(attended.square(), dim=-1, keepdim=True) + 1e-8)
        uniform_residual = (rectified - uniform_scale * attended).norm()
        self.assertGreater(uniform_residual.item(), 1e-5)


if __name__ == "__main__":
    unittest.main()
