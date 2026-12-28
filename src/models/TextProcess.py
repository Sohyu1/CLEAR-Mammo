import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPTextModel

from src.utilities.offline_assets import resolve_clip_path


# ============================================================================
# 1. 文本编码器 (CLIP)
# ============================================================================
class PatientTextEncoder(nn.Module):
    def __init__(self, model_name="openai/clip-vit-base-patch32", freeze=True,
                 projection_dim=512, unfreeze_last_n_layers=0):
        super().__init__()
        model_path = resolve_clip_path(model_name)
        self.bert = CLIPTextModel.from_pretrained(model_path, local_files_only=True)
        if unfreeze_last_n_layers < 0:
            raise ValueError("unfreeze_last_n_layers must be non-negative")

        if freeze:
            for param in self.bert.parameters():
                param.requires_grad = False
        if unfreeze_last_n_layers:
            # Transformers releases expose CLIP's text stack either directly
            # on CLIPTextModel or below ``text_model``.
            text_core = getattr(self.bert, "text_model", self.bert)
            layers = text_core.encoder.layers
            if unfreeze_last_n_layers > len(layers):
                raise ValueError(
                    f"cannot unfreeze {unfreeze_last_n_layers} CLIP layers; "
                    f"backbone contains {len(layers)}"
                )
            # Partial fine-tuning is deliberately limited to the final
            # transformer blocks and output normalization. Embeddings and
            # early blocks remain frozen for stability on small cohorts.
            for param in self.bert.parameters():
                param.requires_grad = False
            for layer in layers[-unfreeze_last_n_layers:]:
                for param in layer.parameters():
                    param.requires_grad = True
            for param in text_core.final_layer_norm.parameters():
                param.requires_grad = True

        self.freeze_backbone = not any(
            param.requires_grad for param in self.bert.parameters()
        )
        if self.freeze_backbone:
            self.bert.eval()

        self.proj = nn.Linear(self.bert.config.hidden_size, projection_dim)

    def train(self, mode=True):
        """Keep a frozen CLIP backbone deterministic while training its projection."""
        super().train(mode)
        if self.freeze_backbone:
            self.bert.eval()
        return self

    def _run_clip(self, input_ids, attention_mask):
        B, V, L = input_ids.shape
        target_device = input_ids.device
        flat_ids = input_ids.reshape(B * V, L)
        flat_mask = attention_mask.reshape(B * V, L)

        if next(self.bert.parameters()).device != target_device:
            self.bert = self.bert.to(target_device)
        if next(self.proj.parameters()).device != target_device:
            self.proj = self.proj.to(target_device)

        if self.freeze_backbone:
            self.bert.eval()
            with torch.no_grad():
                return self.bert(input_ids=flat_ids, attention_mask=flat_mask)
        return self.bert(input_ids=flat_ids, attention_mask=flat_mask)

    @staticmethod
    def _pool_views(features, view_mask, target_device):
        if view_mask is not None:
            valid_mask = (~view_mask.bool()).unsqueeze(-1).float().to(target_device)
            return (features * valid_mask).sum(dim=1) / (valid_mask.sum(dim=1) + 1e-6)
        return features.mean(dim=1)

    def forward(self, input_ids, attention_mask, view_mask=None):
        B, V, L = input_ids.shape
        outputs = self._run_clip(input_ids, attention_mask)
        features = self.proj(outputs.pooler_output).view(B, V, -1)
        return self._pool_views(features, view_mask, input_ids.device)

    def forward_tokens(self, input_ids, attention_mask, view_mask=None):
        """
        Return CLIP token-level report features for token-level multimodal fusion.

        Args:
            input_ids:      [B, V, L]
            attention_mask: [B, V, L], True/1 for valid CLIP tokens
            view_mask:      [B, V], True for missing views

        Returns:
            token_features: [B, V * L, D]
            token_mask:     [B, V * L], True for valid text tokens
        """
        B, V, L = input_ids.shape
        target_device = input_ids.device
        outputs = self._run_clip(input_ids, attention_mask)

        token_features = self.proj(outputs.last_hidden_state)
        token_features = token_features.view(B, V, L, -1)

        token_mask = attention_mask.bool()
        if view_mask is not None:
            valid_views = (~view_mask.bool()).unsqueeze(-1).to(target_device)
            token_mask = token_mask & valid_views

        token_features = token_features * token_mask.unsqueeze(-1).float()
        return token_features.view(B, V * L, -1), token_mask.view(B, V * L)

    def forward_pooled_and_tokens(self, input_ids, attention_mask, view_mask=None):
        """Return pooled and token features from one shared CLIP forward pass."""
        B, V, L = input_ids.shape
        target_device = input_ids.device
        outputs = self._run_clip(input_ids, attention_mask)

        view_features = self.proj(outputs.pooler_output).view(B, V, -1)
        patient_feature = self._pool_views(view_features, view_mask, target_device)

        token_features = self.proj(outputs.last_hidden_state).view(B, V, L, -1)
        token_mask = attention_mask.bool()
        if view_mask is not None:
            token_mask = token_mask & (~view_mask.bool()).unsqueeze(-1).to(target_device)
        token_features = token_features * token_mask.unsqueeze(-1).float()
        return (
            patient_feature,
            token_features.view(B, V * L, -1),
            token_mask.view(B, V * L),
        )


class Text_Only_Model(nn.Module):
    def __init__(self, text_dim=256, freeze_clip=True):
        super().__init__()
        self.text_backbone = PatientTextEncoder(
            model_name="openai/clip-vit-base-patch32",
            freeze=freeze_clip,
            projection_dim=text_dim
        )
        self.classifier = nn.Linear(text_dim, 2)

    def forward(self, imgs, text_inputs, view_mask):
        # 忽略 imgs
        text_feat = self.text_backbone(
            text_inputs['input_ids'],
            text_inputs['attention_mask'],
            view_mask
        )
        if next(self.classifier.parameters()).device != text_feat.device:
            self.classifier = self.classifier.to(text_feat.device)
        logits = self.classifier(text_feat)
        return logits, None # 没有 saliency map
