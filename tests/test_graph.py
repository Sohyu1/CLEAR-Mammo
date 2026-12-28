"""Check graph topology and gradients without loading a backbone."""
import unittest

import torch

from src.models.TCR import GraphBuilder, GraphRectificationModule


class GraphTests(unittest.TestCase):
    def test_link_points_to_finding_instead_of_descriptor(self):
        obj = {"Report_Section_2_Main_Findings": [
            {"finding_type": "Mass", "mass_descriptors": {"shape": "Oval"},
             "localization": {"laterality": "Left", "quadrant": "UOQ"},
             "linked_to": ["finding_2"]},
            {"finding_type": "Calcification"}
        ]}
        nodes, edges, count = GraphBuilder()._parse_json_to_nodes(obj)
        self.assertEqual(count, len(nodes))
        self.assertIn((nodes.index("Mass"), nodes.index("Calcification")), edges)

    def test_graph_gradients_and_mask(self):
        torch.manual_seed(3)
        layer = GraphRectificationModule(text_embed_dim=8, node_feat_dim=8,
                                         vis_dim=12, model_dim=8, gat_hidden_dim=8,
                                         num_heads=2, dropout=0)
        text = torch.randn(2, 4, 8, requires_grad=True)
        patches = torch.randn(2, 6, 12, requires_grad=True)
        adjacency = torch.eye(4).repeat(2, 1, 1)
        mask = torch.ones(2, 4, dtype=torch.bool)
        mask[1, 3] = False
        result, conflicts = layer(text, adjacency, patches, mask)
        self.assertEqual(result.shape, text.shape)
        self.assertEqual(conflicts[1, 3].item(), 0.0)
        self.assertTrue(((conflicts >= 0) & (conflicts <= 1)).all())
        result.square().mean().backward()
        for grad in (text.grad, patches.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)
