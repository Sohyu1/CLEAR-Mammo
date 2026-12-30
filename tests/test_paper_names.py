"""Keep the paper's method names and the public training interface aligned."""

import unittest

from src.utilities.checkpoint_names import normalize_checkpoint_keys


class CheckpointNameTests(unittest.TestCase):
    def test_old_keys_and_data_parallel_prefix(self):
        state = {"module.graph_module.weight": 1, "module.causal_subspace.raw_basis": 2}
        expected = {"tcr.weight": 1, "asi.raw_basis": 2}
        self.assertEqual(normalize_checkpoint_keys(state), expected)
        self.assertEqual(normalize_checkpoint_keys(expected), expected)

    def test_ambiguous_keys_are_rejected(self):
        with self.assertRaises(ValueError):
            normalize_checkpoint_keys({"graph_module.weight": 1, "tcr.weight": 2})

    def test_dcf_keys_in_classifier_and_full_model(self):
        from src.models.standard_fusion import DCFClassifier

        classifier = DCFClassifier(8, 8, hidden_dim=8, num_heads=2, gate_hidden_dim=4)
        for prefix in ("", "fusion_module."):
            with self.subTest(prefix=prefix):
                state = {prefix + k: v for k, v in classifier.state_dict().items()}
                old = {k.replace("dcf.", "legacy_fusion."): v for k, v in state.items()}
                self.assertNotEqual(old.keys(), state.keys())
                converted = normalize_checkpoint_keys(old)
                self.assertEqual(converted.keys(), state.keys())
                for key, tensor in state.items():
                    self.assertIs(converted[key], tensor)


class PaperPresetTests(unittest.TestCase):
    def test_presets_select_the_named_method(self):
        from src.train_files.train_unified import MODEL_REGISTRY, PRESET_CONFIGS

        methods = ["clear_mammo", "dcf", "dcf_tcr", "dcf_asi"]
        for baseline in ("rcml", "rca"):
            methods.extend(baseline + suffix for suffix in ("", "_tcr", "_asi", "_tcr_asi"))
        for method in methods:
            self.assertIn(method, MODEL_REGISTRY)
            for dataset in ("inbreast", "vindr"):
                with self.subTest(method=method, dataset=dataset):
                    preset = PRESET_CONFIGS[f"{method}_{dataset}"]
                    self.assertEqual(preset.model_name, method)
        for preset in PRESET_CONFIGS.values():
            self.assertIn(preset.model_name, MODEL_REGISTRY)
