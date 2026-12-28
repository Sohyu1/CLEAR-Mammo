# — coding: utf-8 –
import math
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.models.ASI import LearnedConflictSubspace
from src.models.TextProcess import PatientTextEncoder
from src.models.DCF import GatedOrthogonalFusion


class GatedOGCFNet(nn.Module):
    def __init__(self, vis_dim, txt_dim, hidden_dim=256, num_heads=4,
                 gate_hidden_dim=128, dropout=0.3, initial_beta=0.2):
        super().__init__()
        self.vis_proj = nn.Sequential(
            nn.Linear(vis_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout * 0.5)
        )
        self.txt_proj = nn.Sequential(
            nn.Linear(txt_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout * 0.5)
        )

        self.ogcf = GatedOrthogonalFusion(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            gate_hidden_dim=gate_hidden_dim,
            dropout=dropout,
            initial_beta=initial_beta,
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 2)
        )

    def _masked_mean(self, x, mask):
        if mask is None:
            return x.mean(dim=1)
        weight = mask.unsqueeze(-1).float()
        return (x * weight).sum(dim=1) / (weight.sum(dim=1) + 1e-8)

    def forward(self, vis_feat, txt_feat, vis_mask=None, txt_mask=None):
        target_device = vis_feat.device
        if txt_feat.device != target_device:
            txt_feat = txt_feat.to(target_device)
        if vis_mask is not None:
            vis_mask = vis_mask.to(target_device).bool()
        if txt_mask is not None:
            txt_mask = txt_mask.to(target_device).bool()

        self.to(target_device)

        if vis_feat.dim() == 2:
            vis_feat = vis_feat.unsqueeze(1)
            vis_mask = torch.ones(vis_feat.shape[:2], dtype=torch.bool, device=target_device)
        if txt_feat.dim() == 2:
            txt_feat = txt_feat.unsqueeze(1)
            txt_mask = torch.ones(txt_feat.shape[:2], dtype=torch.bool, device=target_device)

        v_emb = self.vis_proj(vis_feat)
        t_emb = self.txt_proj(txt_feat)

        fused_tokens, kappa = self.ogcf(v_emb, t_emb, vis_mask, txt_mask)

        v_vec = self._masked_mean(v_emb, vis_mask)
        fused_vec = self._masked_mean(fused_tokens, vis_mask)
        concat_feat = torch.cat([v_vec, fused_vec], dim=1)
        logits = self.classifier(concat_feat)

        return logits, kappa


class Integrated_Mammo_GatedOGCF(nn.Module):
    def __init__(self, gmic_wrapper, text_dim=512, visual_dim=256,
                 freeze_clip=True, hidden_dim=256, gate_hidden_dim=128,
                 dropout=0.3, initial_beta=0.2, causal_gate_init=0.2,
                 causal_max_strength=0.5,
                 causal_logit_max_strength=0.0,
                 causal_subspace_rank=8):
        super().__init__()
        self.visual_backbone = gmic_wrapper

        self.text_backbone = PatientTextEncoder(
            model_name="openai/clip-vit-base-patch32",
            freeze=freeze_clip,
            projection_dim=text_dim
        )
        self.visual_token_proj = nn.Linear(320, visual_dim)

        self.fusion_module = GatedOGCFNet(
            vis_dim=visual_dim,
            txt_dim=text_dim,
            hidden_dim=hidden_dim,
            gate_hidden_dim=gate_hidden_dim,
            dropout=dropout,
            initial_beta=initial_beta,
        )

        # ============================================================
        # 因果干预模块 (Counterfactual Intervention for OGCF)
        # ============================================================
        self.causal_shared_dim = min(128, visual_dim // 2, text_dim // 2)
        self.causal_proj_v = nn.Sequential(
            nn.Linear(visual_dim, self.causal_shared_dim),
            nn.LayerNorm(self.causal_shared_dim),
            nn.Tanh()
        )
        self.causal_proj_t = nn.Sequential(
            nn.Linear(text_dim, self.causal_shared_dim),
            nn.LayerNorm(self.causal_shared_dim),
            nn.Tanh()
        )
        self.causal_proj_t_back = nn.Sequential(
            nn.Linear(self.causal_shared_dim, text_dim),
            nn.LayerNorm(text_dim)
        )
        subspace_rank = min(
            max(1, int(causal_subspace_rank)), self.causal_shared_dim - 1
        )
        self.causal_subspace = LearnedConflictSubspace(
            self.causal_shared_dim, rank=subspace_rank
        )
        self.causal_strength_gate = nn.Sequential(
            nn.Linear(self.causal_shared_dim * 3, self.causal_shared_dim),
            nn.LayerNorm(self.causal_shared_dim),
            nn.Tanh(),
            nn.Linear(self.causal_shared_dim, 1),
            nn.Sigmoid()
        )
        self.causal_logit_head = nn.Sequential(
            nn.LayerNorm(self.causal_shared_dim * 3),
            nn.Linear(self.causal_shared_dim * 3, 2),
        )
        if not 0.0 < causal_gate_init < 1.0:
            raise ValueError("causal_gate_init must be within (0, 1)")
        if not 0.0 < causal_max_strength <= 1.0:
            raise ValueError("causal_max_strength must be within (0, 1]")
        if causal_logit_max_strength < 0.0:
            raise ValueError("causal_logit_max_strength must be non-negative")
        self.causal_max_strength = float(causal_max_strength)
        # Kept for old checkpoint compatibility only. A classifier-space
        # residual can satisfy the causal loss without using the intervened
        # representation, so the shortcut is deliberately disabled.
        self.causal_logit_max_strength = 0.0
        self.requested_causal_logit_max_strength = float(
            causal_logit_max_strength
        )
        nn.init.zeros_(self.causal_strength_gate[3].weight)
        nn.init.constant_(
            self.causal_strength_gate[3].bias,
            math.log(causal_gate_init / (1.0 - causal_gate_init)),
        )
        nn.init.zeros_(self.causal_logit_head[-1].weight)
        nn.init.zeros_(self.causal_logit_head[-1].bias)
        self.causal_logit_head.requires_grad_(False)

    def _build_visual_tokens(self, h_g_maps, imgs_shape, view_mask):
        B, V = imgs_shape[0], imgs_shape[1]
        _, _, H_g, W_g = h_g_maps.shape
        tokens = h_g_maps.view(B, V, 320, H_g * W_g).permute(0, 1, 3, 2)
        tokens = tokens.reshape(B, V * H_g * W_g, 320)
        tokens = self.visual_token_proj(tokens)
        if view_mask is not None:
            valid = (~view_mask.bool()).unsqueeze(-1).expand(B, V, H_g * W_g)
            token_mask = valid.reshape(B, V * H_g * W_g)
        else:
            token_mask = torch.ones(B, V * H_g * W_g, dtype=torch.bool, device=tokens.device)
        tokens = tokens * token_mask.unsqueeze(-1).float()
        return tokens, token_mask

    def _intervene_text_tokens(self, text_tokens, v_shared, t_shared, rho, eps=1e-8):
        token_shared = self.causal_proj_t(text_tokens)
        token_do_shared = self.causal_subspace.intervene(
            token_shared, v_shared, rho
        )
        reconstructed_base = self.causal_proj_t_back(token_shared)
        reconstructed_do = self.causal_proj_t_back(token_do_shared)
        self.last_conflict_projection_fraction = (
            self.causal_subspace.last_projection_fraction
        )
        self.last_conflict_supported_fraction = (
            self.causal_subspace.last_supported_fraction
        )
        self.last_conflict_orthogonality_error = (
            self.causal_subspace.last_orthogonality_error
        )
        return text_tokens + (reconstructed_do - reconstructed_base)

    def forward(self, imgs, text_inputs, view_mask, causal_mode=False,
                return_causal_logits=False):
        patient_logits, visual_feat, h_g_maps = self.visual_backbone(
            imgs, mask=view_mask, return_feature_maps=True
        )
        saliency_map = self.visual_backbone.gmic_model.saliency_map
        text_feat, text_tokens, text_token_mask = self.text_backbone.forward_pooled_and_tokens(
            text_inputs['input_ids'],
            text_inputs['attention_mask'],
            view_mask
        )

        target_device = visual_feat.device
        if text_feat.device != target_device:
            text_feat = text_feat.to(target_device)
        text_tokens = text_tokens.to(target_device)
        text_token_mask = text_token_mask.to(target_device)
        visual_tokens, visual_token_mask = self._build_visual_tokens(
            h_g_maps,
            (imgs.shape[0], imgs.shape[1] if imgs.dim() == 5 else 1),
            view_mask.to(target_device) if view_mask is not None else None
        )

        if not causal_mode:
            logits, kappa = self.fusion_module(
                visual_tokens, text_tokens, visual_token_mask, text_token_mask
            )
            return logits, kappa, saliency_map

        # ===================== 因果干预模式 =====================
        v_shared = self.causal_proj_v(visual_feat)
        t_shared = self.causal_proj_t(text_feat)

        eps = 1e-8
        causal_context = torch.cat(
            [v_shared, t_shared, torch.abs(v_shared - t_shared)], dim=1
        )
        rho = self.causal_max_strength * self.causal_strength_gate(causal_context)
        text_tokens_do = self._intervene_text_tokens(text_tokens, v_shared, t_shared, rho, eps)
        self.last_causal_rho = rho.detach()
        token_delta = text_tokens_do - text_tokens
        valid_text = text_token_mask.unsqueeze(-1).to(dtype=token_delta.dtype)
        delta_norm = torch.sum(token_delta.pow(2) * valid_text).sqrt()
        base_norm = torch.sum(text_tokens.pow(2) * valid_text).sqrt()
        self.last_intervention_relative_norm = (
            delta_norm / (base_norm + eps)
        ).detach()

        # Reuse the same dropout masks in the factual/do pair so their
        # difference is caused only by the intervention.
        target_device = visual_tokens.device
        cpu_rng_state = torch.random.get_rng_state() if self.training else None
        cuda_rng_state = (
            torch.cuda.get_rng_state(target_device)
            if self.training and target_device.type == "cuda" else None
        )
        logits_factual, kappa_factual = self.fusion_module(
            visual_tokens, text_tokens, visual_token_mask, text_token_mask
        )
        if self.training:
            torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state, target_device)
        logits_do, kappa_do = self.fusion_module(
            visual_tokens, text_tokens_do, visual_token_mask, text_token_mask
        )
        # The do prediction is allowed to change only through text_tokens_do.
        # A direct classifier residual would bypass the feature intervention.
        causal_logit_delta = torch.zeros_like(logits_do)
        self.last_causal_logit_delta = causal_logit_delta.new_zeros(())

        if return_causal_logits:
            return logits_factual, saliency_map, logits_do, kappa_factual

        # logits → pseudo-evidence (for CausalEvidentialLoss)
        evidence_factual = F.softplus(logits_factual)
        evidence_do = F.softplus(logits_do)
        alpha_factual = evidence_factual + 1
        alpha_do = evidence_do + 1

        return alpha_factual, saliency_map, alpha_do, kappa_factual

    def load_visual_weights(self, weight_path, device):
        print(f"Loading GMIC weights from: {weight_path}")
        if not weight_path:
            return

        # Use a tensor-only state dictionary or a weights-only compatible checkpoint.
        checkpoint = torch.load(weight_path, map_location=device, weights_only=True)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint

        new_state_dict = {}
        target_keys = set(self.visual_backbone.state_dict().keys())

        for k, v in state_dict.items():
            src_prefix = "four_view_resnet.feature_extractor."
            if src_prefix in k:
                stripped_key = k.replace(src_prefix, "")
                target_key = "gmic_model." + stripped_key
                if target_key in target_keys:
                    new_state_dict[target_key] = v
                elif stripped_key in target_keys:
                    new_state_dict[stripped_key] = v

        # The bundled CoC checkpoint stores bare backbone keys such as
        # ``patch_embed.proj.weight`` rather than the historical GMIC prefix.
        if len(new_state_dict) == 0:
            target_state = self.visual_backbone.state_dict()
            for k, v in state_dict.items():
                bare_key = k.removeprefix("module.")
                target_key = "gmic_model.ds_net." + bare_key
                if target_key in target_state and target_state[target_key].shape == v.shape:
                    new_state_dict[target_key] = v

        if len(new_state_dict) == 0:
            raise ValueError("GMIC checkpoint contains no matching parameters")
        else:
            self.visual_backbone.load_state_dict(new_state_dict, strict=False)
            print(f">>> Success! Loaded {len(new_state_dict)} keys.")


class ConcatFusionNet(nn.Module):
    """Simple concatenation of visual and text features + MLP classifier."""
    def __init__(self, vis_dim, txt_dim, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(vis_dim + txt_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 2)
        )

    def forward(self, vis_feat, txt_feat):
        if txt_feat.device != vis_feat.device:
            txt_feat = txt_feat.to(vis_feat.device)
        fused = torch.cat([vis_feat, txt_feat], dim=1)
        return self.classifier(fused)


class AttentionFusionNet(nn.Module):
    """Cross-attention fusion of visual and text features + MLP classifier."""
    def __init__(self, vis_dim, txt_dim, hidden_dim=256, num_heads=4, dropout=0.3):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads,
            dropout=dropout, batch_first=True
        )
        self.vis_proj = nn.Linear(vis_dim, hidden_dim)
        self.txt_proj = nn.Linear(txt_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 2)
        )

    def forward(self, vis_feat, txt_feat):
        if txt_feat.device != vis_feat.device:
            txt_feat = txt_feat.to(vis_feat.device)
        v = self.vis_proj(vis_feat).unsqueeze(1)  # (B, 1, hidden)
        t = self.txt_proj(txt_feat).unsqueeze(1)   # (B, 1, hidden)
        attn_out, _ = self.cross_attn(v, t, t)
        attn_out = self.norm(attn_out.squeeze(1) + v.squeeze(1))
        fused = torch.cat([attn_out, v.squeeze(1)], dim=1)
        return self.classifier(fused)


class Integrated_Mammo_Concat(nn.Module):
    """Simple concat fusion: GMIC visual + CLIP text → MLP."""
    def __init__(self, gmic_wrapper, text_dim=256, visual_dim=640, freeze_clip=True, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.visual_backbone = gmic_wrapper
        self.text_backbone = PatientTextEncoder(
            model_name="openai/clip-vit-base-patch32",
            freeze=freeze_clip,
            projection_dim=text_dim
        )
        self.fusion_module = ConcatFusionNet(
            vis_dim=visual_dim, txt_dim=text_dim,
            hidden_dim=hidden_dim, dropout=dropout
        )

    def forward(self, imgs, text_inputs, view_mask):
        _, visual_feat, _ = self.visual_backbone(
            imgs, mask=view_mask, return_feature_maps=True
        )
        saliency_map = self.visual_backbone.gmic_model.saliency_map
        text_feat = self.text_backbone(
            text_inputs['input_ids'],
            text_inputs['attention_mask'],
            view_mask
        )
        logits = self.fusion_module(visual_feat, text_feat)
        return logits, visual_feat, saliency_map

    def load_visual_weights(self, weight_path, device):
        print(f"Loading GMIC weights from: {weight_path}")
        if not weight_path:
            return
        checkpoint = torch.load(weight_path, map_location=device, weights_only=True)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        new_state_dict = {}
        target_keys = set(self.visual_backbone.state_dict().keys())
        for k, v in state_dict.items():
            src_prefix = "four_view_resnet.feature_extractor."
            if src_prefix in k:
                stripped_key = k.replace(src_prefix, "")
                target_key = "gmic_model." + stripped_key
                if target_key in target_keys:
                    new_state_dict[target_key] = v
                elif stripped_key in target_keys:
                    new_state_dict[stripped_key] = v
        if len(new_state_dict) == 0:
            target_state = self.visual_backbone.state_dict()
            for k, v in state_dict.items():
                bare_key = k.removeprefix("module.")
                target_key = "gmic_model.ds_net." + bare_key
                if target_key in target_state and target_state[target_key].shape == v.shape:
                    new_state_dict[target_key] = v
        if len(new_state_dict) > 0:
            self.visual_backbone.load_state_dict(new_state_dict, strict=False)
            print(f">>> Loaded {len(new_state_dict)} GMIC keys.")
        else:
            print("Warning: No GMIC weight keys matched.")


class Integrated_Mammo_Attention(nn.Module):
    """Cross-attention fusion: GMIC visual + CLIP text → MLP."""
    def __init__(self, gmic_wrapper, text_dim=256, visual_dim=640, freeze_clip=True, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.visual_backbone = gmic_wrapper
        self.text_backbone = PatientTextEncoder(
            model_name="openai/clip-vit-base-patch32",
            freeze=freeze_clip,
            projection_dim=text_dim
        )
        self.fusion_module = AttentionFusionNet(
            vis_dim=visual_dim, txt_dim=text_dim,
            hidden_dim=hidden_dim, dropout=dropout
        )

    def forward(self, imgs, text_inputs, view_mask):
        _, visual_feat, _ = self.visual_backbone(
            imgs, mask=view_mask, return_feature_maps=True
        )
        saliency_map = self.visual_backbone.gmic_model.saliency_map
        text_feat = self.text_backbone(
            text_inputs['input_ids'],
            text_inputs['attention_mask'],
            view_mask
        )
        logits = self.fusion_module(visual_feat, text_feat)
        return logits, visual_feat, saliency_map

    def load_visual_weights(self, weight_path, device):
        print(f"Loading GMIC weights from: {weight_path}")
        if not weight_path:
            return
        checkpoint = torch.load(weight_path, map_location=device, weights_only=True)
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        new_state_dict = {}
        target_keys = set(self.visual_backbone.state_dict().keys())
        for k, v in state_dict.items():
            src_prefix = "four_view_resnet.feature_extractor."
            if src_prefix in k:
                stripped_key = k.replace(src_prefix, "")
                target_key = "gmic_model." + stripped_key
                if target_key in target_keys:
                    new_state_dict[target_key] = v
                elif stripped_key in target_keys:
                    new_state_dict[stripped_key] = v
        if len(new_state_dict) == 0:
            target_state = self.visual_backbone.state_dict()
            for k, v in state_dict.items():
                bare_key = k.removeprefix("module.")
                target_key = "gmic_model.ds_net." + bare_key
                if target_key in target_state and target_state[target_key].shape == v.shape:
                    new_state_dict[target_key] = v
        if len(new_state_dict) > 0:
            self.visual_backbone.load_state_dict(new_state_dict, strict=False)
            print(f">>> Loaded {len(new_state_dict)} GMIC keys.")
        else:
            print("Warning: No GMIC weight keys matched.")
