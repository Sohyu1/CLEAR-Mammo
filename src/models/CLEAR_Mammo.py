# — coding: utf-8 –
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List
from transformers import CLIPTextModel, CLIPTokenizer
from src.models.Gmic import GMIC_MultiView_Wrapper
from src.models.RCML import EvidenceCollector
from src.models.ASI import LearnedConflictSubspace
from src.models.TextProcess import PatientTextEncoder
from src.models.TCR import GraphBuilder, GraphRectificationModule
from src.utilities.offline_assets import resolve_clip_path


# ==========================================================
# 2. 文本分支
# ==========================================================
class CLIPTextBranch(nn.Module):
    def __init__(self, model_name="openai/clip-vit-base-patch32", feature_dim=256, freeze_backbone=True):
        super().__init__()
        print(f"Loading CLIP Text Backbone: {model_name}")

        model_path = resolve_clip_path(model_name)
        self.clip_text = CLIPTextModel.from_pretrained(model_path, local_files_only=True)

        self.feature_dim = feature_dim

        # 冻结参数逻辑保持不变
        if freeze_backbone:
            for param in self.clip_text.parameters():
                param.requires_grad = False

        # 投影层保持不变
        self.projection = nn.Sequential(
            nn.Linear(512, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU()
        )

    def forward(self, input_ids, attention_mask):
        output = self.clip_text(input_ids=input_ids, attention_mask=attention_mask)
        # pooler_output: [Batch, 512]
        # last_hidden_state: [Batch, Seq, 512]
        text_features = output.pooler_output
        return self.projection(text_features)


# ============================================================================
# 2. 整合模型 (GMIC + CLIP + RCML)
# ============================================================================
class Integrated_Mammo_RCML(nn.Module):
    def __init__(self, gmic_wrapper, rcml_module, text_dim=512, visual_dim=256,
                 freeze_clip=True, causal_subspace_rank=8):
        super().__init__()
        self.visual_backbone = gmic_wrapper  # 你的 GMIC_MultiView_Wrapper

        self.text_backbone = PatientTextEncoder(
            model_name="openai/clip-vit-base-patch32",
            freeze=freeze_clip,
            projection_dim=text_dim
        )

        self.fusion_module = rcml_module  # 你的 RCML 类实例

        # ============================================================
        # 因果干预模块 (Counterfactual Intervention)
        # 将 visual_feat [B, vis_dim] 和 text_feat [B, txt_dim]
        # 投影到共享空间 D_shared，用于计算视觉-文本冲突方向 f_conflict
        # ============================================================
        self.shared_dim = 128  # 共享空间的维度，小于 vis_dim 和 txt_dim 以避免过拟合
        self.causal_proj_v = nn.Sequential(
            nn.Linear(visual_dim, self.shared_dim),
            nn.LayerNorm(self.shared_dim),
            nn.Tanh()
        )
        self.causal_proj_t = nn.Sequential(
            nn.Linear(text_dim, self.shared_dim),
            nn.LayerNorm(self.shared_dim),
            nn.Tanh()
        )
        # 将正交投影后的共享空间特征映射回原始文本特征空间
        self.causal_proj_t_back = nn.Sequential(
            nn.Linear(self.shared_dim, text_dim),
            nn.LayerNorm(text_dim)
        )
        subspace_rank = min(
            max(1, int(causal_subspace_rank)), self.shared_dim - 1
        )
        self.causal_subspace = LearnedConflictSubspace(
            self.shared_dim, rank=subspace_rank
        )
        self.causal_strength_gate = nn.Sequential(
            nn.Linear(self.shared_dim * 3, self.shared_dim),
            nn.LayerNorm(self.shared_dim),
            nn.Tanh(),
            nn.Linear(self.shared_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, imgs, text_inputs, view_mask, causal_mode=False):
        """
        Args:
            imgs: 图像输入
            text_inputs: 文本输入 dict {input_ids, attention_mask}
            view_mask: 视角 mask
            causal_mode: 是否启用因果干预模式 (Counterfactual Intervention)

        返回:
            当 causal_mode=False (原始模式):
                1. alpha_joint: 融合后的 Dirichlet 参数 [B, K]
                2. alpha_list: [alpha_v, alpha_t]
                3. saliency_map

            当 causal_mode=True (因果干预模式):
                1. alpha_factual: 事实状态的融合 Dirichlet 参数 [B, K]
                   (原始文本特征 G_factual + 视觉特征 → EDL → α_factual)
                2. saliency_map
                3. alpha_do: do-干预后的融合 Dirichlet 参数 [B, K]
                   (正交投影剔除冲突分量后的 G_do + 视觉特征 → EDL → α_do)
        """
        # --- 1. Visual Branch ---
        _, visual_feat = self.visual_backbone(imgs, mask=view_mask)

        # 获取 Saliency Map (用于 Loss)
        saliency_map = self.visual_backbone.gmic_model.saliency_map

        # --- 2. Text Branch: 原始文本特征 G_factual ---
        text_feat = self.text_backbone(
            text_inputs['input_ids'],
            text_inputs['attention_mask'],
            view_mask
        )  # [B, text_dim]

        if not causal_mode:
            # ===================== 原始模式 (无因果干预) =====================
            X = [visual_feat, text_feat]
            fusion_output = self.fusion_module(X)
            if isinstance(fusion_output, tuple) and len(fusion_output) == 3:
                evidences, evidence_fused, kappa = fusion_output
            else:
                evidences, evidence_fused = fusion_output
                kappa = None

            alpha_v = evidences[0] + 1
            alpha_t = evidences[1] + 1
            alpha_joint = evidence_fused + 1
            return alpha_joint, [alpha_v, alpha_t], saliency_map

        # ===================== 因果干预模式 =====================
        # 确保 text_feat 与 causal_proj_t 在同一设备 (CLIP冻结时可能在CPU)
        if text_feat.device != visual_feat.device:
            text_feat = text_feat.to(visual_feat.device)

        # ------------------------------------------------------------------
        # Step 1: 将视觉特征和文本特征映射到共享空间
        #         v_shared: [B, D_shared], t_shared: [B, D_shared]
        # ------------------------------------------------------------------
        v_shared = self.causal_proj_v(visual_feat)   # [B, D_shared]
        t_shared = self.causal_proj_t(text_feat)     # [B, D_shared]

        # ------------------------------------------------------------------
        # Step 2: 计算视觉-文本冲突方向 f_conflict
        #         数学含义: f_conflict = v_shared - t_shared
        #         这代表了视觉证据与文本证据在共享空间中不一致的方向
        #         当 LLM 产生幻觉时，f_conflict 的范数会较大
        # ------------------------------------------------------------------

        # ------------------------------------------------------------------
        # Step 3: 正交投影 —— 从 G_factual 中剔除冲突方向分量 (do-操作)
        #         数学公式:
        #         G_do = G_factual - proj_{f_conflict}(G_factual)
        #              = G_factual - (⟨G_factual, f_conflict⟩ / (||f_conflict||² + ε)) · f_conflict
        #
        #         直观含义: 将 t_shared 投影到 f_conflict 的正交补空间上,
        #         得到的 t_do_shared 不再包含与视觉冲突的虚假信息。
        # ------------------------------------------------------------------
        eps = 1e-8  # 防止除零

        rho = self.causal_strength_gate(
            torch.cat([v_shared, t_shared, torch.abs(v_shared - t_shared)], dim=1)
        )
        # Q is learned across the dataset and is independent of this sample's
        # residual. This avoids Proj_{t-v}(t-v) = t-v.
        t_do_shared = self.causal_subspace.intervene(
            t_shared, v_shared, rho
        )

        # 正交投影: 按可学习干预强度 rho 移除沿 f_conflict 方向的分量

        # ------------------------------------------------------------------
        # Step 4: 将净化后的共享空间特征映射回原始文本特征空间
        #         text_feat_do (G_do): [B, text_dim]
        # ------------------------------------------------------------------
        reconstructed_base = self.causal_proj_t_back(t_shared)
        reconstructed_do = self.causal_proj_t_back(t_do_shared)
        text_feat_do = text_feat + (reconstructed_do - reconstructed_base)

        # ------------------------------------------------------------------
        # Step 5: 两条路径分别融合
        #         事实路径 (Factual): visual_feat + text_feat (原始, 含幻觉)
        #         do-干预路径 (Counterfactual): visual_feat + text_feat_do (净化后)
        # ------------------------------------------------------------------
        X_factual = [visual_feat, text_feat]
        X_do = [visual_feat, text_feat_do]

        # 事实路径
        fusion_output_factual = self.fusion_module(X_factual)
        if isinstance(fusion_output_factual, tuple) and len(fusion_output_factual) == 3:
            evidence_fused_factual = fusion_output_factual[1]
        else:
            evidence_fused_factual = fusion_output_factual[1]

        # do-干预路径
        fusion_output_do = self.fusion_module(X_do)
        if isinstance(fusion_output_do, tuple) and len(fusion_output_do) == 3:
            evidence_fused_do = fusion_output_do[1]
        else:
            evidence_fused_do = fusion_output_do[1]

        # ------------------------------------------------------------------
        # Step 6: 转换为 Dirichlet 分布的 Alpha 参数
        #         α = evidence + 1  (EDL 标准做法)
        #         α ∈ [1, +∞)^K, K 为类别数
        # ------------------------------------------------------------------
        alpha_factual = evidence_fused_factual + 1  # [B, K]
        alpha_do = evidence_fused_do + 1              # [B, K]

        return alpha_factual, saliency_map, alpha_do

    # ============================================================
    # 加载 GMIC 权重
    # ============================================================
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

        print(">>> Processing keys with Prefix Transfer...")

        for k, v in state_dict.items():
            # 原始键: four_view_resnet.feature_extractor.ds_net.patch_embed.proj.weight

            # 1. 识别并去除来源前缀
            src_prefix = "four_view_resnet.feature_extractor."
            if src_prefix in k:
                # 变成: ds_net.patch_embed.proj.weight
                stripped_key = k.replace(src_prefix, "")

                # 2. 加上目标前缀 (根据你的日志，目标以 gmic_model. 开头)
                # 变成: gmic_model.ds_net.patch_embed.proj.weight
                target_key = "gmic_model." + stripped_key

                if target_key in target_keys:
                    new_state_dict[target_key] = v
                else:
                    # 备选方案：万一有些键不需要 gmic_model. 前缀 (极少见，防万一)
                    if stripped_key in target_keys:
                        new_state_dict[stripped_key] = v

        # CoC pretraining checkpoints (including dataloader/model_best.pth.tar)
        # store bare keys such as ``patch_embed.proj.weight``. They correspond
        # to GMIC's global downsampling backbone at ``gmic_model.ds_net``.
        if len(new_state_dict) == 0:
            target_state = self.visual_backbone.state_dict()
            for k, v in state_dict.items():
                bare_key = k.removeprefix("module.")
                target_key = "gmic_model.ds_net." + bare_key
                if target_key in target_state and target_state[target_key].shape == v.shape:
                    new_state_dict[target_key] = v

        if len(new_state_dict) == 0:
            raise ValueError("GMIC checkpoint contains no matching parameters")
            print("Please check if the architecture (CoC vs ResNet) matches the config.")
        else:
            msg = self.visual_backbone.load_state_dict(new_state_dict, strict=False)
            print(f">>> Success! Loaded {len(new_state_dict)} keys.")
            print(f">>> Missing keys: {len(msg.missing_keys)} (expected for backbone-only checkpoints)")


# ============================================================================
# 4. 图谱增强 OGCF 整合模型 (GMIC + GraphRectification + OGCF)
# ============================================================================
class Integrated_Mammo_OGCF_Graph(nn.Module):
    """
    将 JSON 报告转化为医学拓扑图谱，经 GraphRectificationModule 纠偏后，
    以残差纠正方式增强 CLIP 文本编码，再输入 OGCF 融合。

    核心设计变更 (v2.0):
        text_feat = CLIP(完整报告)        ← 保留原始语义
        graph_residual = GraphModule(JSON拓扑, h_g视觉Patches)
        enhanced_text = text_feat + γ * graph_residual  ← 残差纠正
        → OGCF(visual_feat, enhanced_text)

    不再用 graph_feat 完全替代 text_feat，而是作为可学习的修正项。
    """

    def __init__(self, gmic_wrapper, ogcf_fusion_net,
                 text_dim=256, visual_dim=640, freeze_clip=True,
                 gat_hidden_dim=None, gat_dropout=0.4, graph_pool_dropout=0.3,
                 graph_gate_init=0.1, causal_gate_init=0.2,
                 graph_max_strength=1.0, causal_max_strength=0.5,
                 graph_logit_max_strength=0.0,
                 causal_logit_max_strength=0.0,
                 causal_subspace_rank=8,
                 unfreeze_clip_layers=0):
        super().__init__()
        self.visual_backbone = gmic_wrapper

        self.text_backbone = PatientTextEncoder(
            model_name="openai/clip-vit-base-patch32",
            freeze=freeze_clip,
            projection_dim=text_dim,
            unfreeze_last_n_layers=unfreeze_clip_layers,
        )
        self.visual_token_proj = nn.Linear(320, visual_dim)

        self.tokenizer = CLIPTokenizer.from_pretrained(resolve_clip_path(), local_files_only=True)

        if gat_hidden_dim is None:
            gat_hidden_dim = max(32, text_dim // 4)
        self.graph_module = GraphRectificationModule(
            text_embed_dim=512,
            node_feat_dim=text_dim,
            vis_dim=320,
            model_dim=text_dim,
            gat_hidden_dim=gat_hidden_dim,
            num_heads=2,
            conflict_threshold=0.3,
            dropout=gat_dropout
        )

        self.graph_pool_proj = nn.Sequential(
            nn.Linear(text_dim, text_dim),
            nn.LayerNorm(text_dim),
            nn.ReLU(),
            nn.Dropout(graph_pool_dropout)
        )
        self.graph_pool_score = nn.Linear(text_dim, 1)
        self.graph_conflict_temperature = nn.Parameter(torch.tensor(1.0))

        self.graph_gate = nn.Sequential(
            nn.Linear(visual_dim + text_dim * 2, text_dim),
            nn.Tanh(),
            nn.Linear(text_dim, 1),
            nn.Sigmoid()
        )
        self.graph_logit_head = nn.Sequential(
            # Keep the decision residual attributable to Graph: every block is
            # graph-dependent, so zero graph evidence produces zero head input.
            nn.LayerNorm(text_dim * 3),
            nn.Dropout(graph_pool_dropout * 0.5),
            nn.Linear(text_dim * 3, 2),
        )

        self.fusion_module = ogcf_fusion_net

        # ============================================================
        # 因果干预模块 — OGCF + Graph + Causal (三重创新组合)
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
        if not 0.0 < graph_gate_init < 1.0:
            raise ValueError("graph_gate_init must be within (0, 1)")
        if not 0.0 < causal_gate_init < 1.0:
            raise ValueError("causal_gate_init must be within (0, 1)")
        if not 0.0 < graph_max_strength <= 1.0:
            raise ValueError("graph_max_strength must be within (0, 1]")
        if not 0.0 < causal_max_strength <= 1.0:
            raise ValueError("causal_max_strength must be within (0, 1]")
        if graph_logit_max_strength < 0.0:
            raise ValueError("graph_logit_max_strength must be non-negative")
        if causal_logit_max_strength < 0.0:
            raise ValueError("causal_logit_max_strength must be non-negative")
        self.graph_max_strength = float(graph_max_strength)
        self.causal_max_strength = float(causal_max_strength)
        # The graph head is auxiliary supervision only. Letting it modify the
        # final logits would bypass the Graph -> OGCF -> Causal joint pathway.
        self.graph_logit_max_strength = 0.0
        self.requested_graph_logit_max_strength = float(
            graph_logit_max_strength
        )
        # Preserve the legacy head in the state dict, but disable its effect.
        # Otherwise the causal objective can be satisfied by editing logits
        # directly instead of using the feature-space do-operation.
        self.causal_logit_max_strength = 0.0
        self.requested_causal_logit_max_strength = float(
            causal_logit_max_strength
        )

        # Both residual branches start near the identity.  Zeroing the final
        # weights makes the requested initial strength independent of random
        # upstream activations.
        nn.init.zeros_(self.graph_gate[2].weight)
        nn.init.constant_(
            self.graph_gate[2].bias,
            math.log(graph_gate_init / (1.0 - graph_gate_init)),
        )
        nn.init.zeros_(self.causal_strength_gate[3].weight)
        nn.init.constant_(
            self.causal_strength_gate[3].bias,
            math.log(causal_gate_init / (1.0 - causal_gate_init)),
        )
        nn.init.zeros_(self.graph_logit_head[-1].weight)
        nn.init.zeros_(self.graph_logit_head[-1].bias)
        nn.init.zeros_(self.causal_logit_head[-1].weight)
        nn.init.zeros_(self.causal_logit_head[-1].bias)
        self.causal_logit_head.requires_grad_(False)
        # Frozen CLIP node embeddings repeat heavily across structured reports.
        # This process-local cache removes redundant work without changing
        # gradients because the CLIP backbone is frozen.
        self._node_embedding_cache = {}
        self._node_embedding_cache_max = 50000

    def _encode_node_texts(self, node_texts: List[str]) -> torch.Tensor:
        if len(node_texts) == 0:
            return torch.empty(0, 512)
        device = next(self.text_backbone.bert.parameters()).device
        if not self.text_backbone.freeze_backbone:
            # The report pathway may update the final CLIP layers. Recompute
            # node embeddings so the graph never consumes stale cached values;
            # gradients are intentionally confined to the report pathway to
            # keep memory bounded.
            tokens = self.tokenizer(
                node_texts, padding='max_length', max_length=77,
                truncation=True, return_tensors='pt'
            )
            with torch.no_grad():
                return self.text_backbone.bert(
                    input_ids=tokens['input_ids'].to(device),
                    attention_mask=tokens['attention_mask'].to(device),
                ).pooler_output.detach()
        misses = list(dict.fromkeys(
            text for text in node_texts if text not in self._node_embedding_cache
        ))
        if misses:
            tokens = self.tokenizer(
                misses, padding='max_length', max_length=77,
                truncation=True, return_tensors='pt'
            )
            input_ids = tokens['input_ids'].to(device)
            attention_mask = tokens['attention_mask'].to(device)
            self.text_backbone.bert.eval()
            with torch.no_grad():
                output = self.text_backbone.bert(
                    input_ids=input_ids, attention_mask=attention_mask
                ).pooler_output.detach()
            for text, embedding in zip(misses, output):
                if len(self._node_embedding_cache) >= self._node_embedding_cache_max:
                    self._node_embedding_cache.pop(next(iter(self._node_embedding_cache)))
                self._node_embedding_cache[text] = embedding
        return torch.stack([
            self._node_embedding_cache[text].to(device) for text in node_texts
        ])

    def _build_graphs_from_json(self, json_list, device):
        B_graph = len(json_list)
        if B_graph == 0:
            return (torch.empty(0, 1, 512, device=device),
                    torch.empty(0, 1, 1, device=device),
                    torch.zeros(0, 1, dtype=torch.bool, device=device),
                    1)

        builder = self.graph_module.graph_builder
        all_node_texts_flat, all_edges, all_num_nodes = [], [], []
        for json_data in json_list:
            if not json_data or not isinstance(json_data, dict):
                json_data = {}
            node_texts, edges, num_nodes = builder._parse_json_to_nodes(json_data)
            if num_nodes == 0:
                node_texts, edges, num_nodes = ["Empty"], [], 1
            all_node_texts_flat.extend(node_texts)
            all_edges.append(edges)
            all_num_nodes.append(num_nodes)

        node_embeddings_flat = self._encode_node_texts(all_node_texts_flat)
        N_max = max(all_num_nodes)
        node_embeddings = torch.zeros(B_graph, N_max, 512, device=device)
        adj_mats = torch.zeros(B_graph, N_max, N_max, device=device)
        node_mask = torch.zeros(B_graph, N_max, dtype=torch.bool, device=device)
        offset = 0
        for i in range(B_graph):
            N = all_num_nodes[i]
            node_embeddings[i, :N] = node_embeddings_flat[offset:offset + N].to(device)
            adj = builder.build_adjacency(all_edges[i], N, device)
            adj_mats[i, :N, :N] = adj
            node_mask[i, :N] = True
            offset += N
        return node_embeddings, adj_mats, node_mask, N_max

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
        # Decode only the intervention delta.  The old implementation decoded
        # every token through a 128-D bottleneck even when rho==0, so the alleged
        # no-op intervention still destroyed text semantics.  This residual
        # form is exactly identity preserving at rho==0.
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

    def _build_graph_feature(self, h_g_maps, json_list, imgs_shape, device):
        B, V = imgs_shape[0], imgs_shape[1]
        flat_json_list = []
        for b in range(B):
            for v in range(V):
                flat_json_list.append(json_list[b][v])

        node_embeddings, adj_mats, node_mask, N_max = \
            self._build_graphs_from_json(flat_json_list, device)

        _, _, H_g, W_g = h_g_maps.shape
        visual_patches = h_g_maps.view(B * V, 320, H_g * W_g).transpose(1, 2)

        rectified_nodes, conflict_scores = self.graph_module(
            node_embeddings, adj_mats, visual_patches, node_mask
        )

        pool_logits = self.graph_pool_score(rectified_nodes).squeeze(-1)
        tau = torch.clamp(self.graph_conflict_temperature, min=0.0)
        pool_logits = pool_logits - tau * conflict_scores
        pool_logits = pool_logits.masked_fill(~node_mask, -1e9)
        pool_weights = F.softmax(pool_logits, dim=1).unsqueeze(-1)
        pooled = torch.sum(rectified_nodes * pool_weights, dim=1)
        pooled = self.graph_pool_proj(pooled)
        pooled = pooled.view(B, V, -1)
        self.last_graph_pool_weights = pool_weights.squeeze(-1)
        valid_conflicts = conflict_scores[node_mask]
        self.last_graph_conflict_mean = (
            valid_conflicts.mean().detach()
            if valid_conflicts.numel() else torch.zeros((), device=device)
        )
        rectification_weight = getattr(
            self.graph_module.orthogonal_rectifier, "last_conflict_weight", None
        )
        if rectification_weight is not None:
            self.last_rectification_weight = rectification_weight[node_mask].mean().detach()
        return pooled, conflict_scores

    def forward(self, imgs, text_inputs, view_mask, json_list,
                causal_mode=False, return_causal_logits=False):
        B, V = imgs.shape[0], imgs.shape[1]
        device = imgs.device

        _, visual_feat, h_g_maps = self.visual_backbone(
            imgs, mask=view_mask, return_feature_maps=True
        )
        saliency_map = self.visual_backbone.gmic_model.saliency_map

        text_feat, text_tokens, text_token_mask = self.text_backbone.forward_pooled_and_tokens(
            text_inputs['input_ids'].to(device),
            text_inputs['attention_mask'].to(device),
            view_mask
        )
        visual_tokens, visual_token_mask = self._build_visual_tokens(
            h_g_maps, (B, V), view_mask.to(device) if view_mask is not None else None
        )

        graph_pooled, conflict_scores = self._build_graph_feature(
            h_g_maps, json_list, (B, V), device
        )

        view_valid = (~view_mask).unsqueeze(-1).float()
        graph_feat = (graph_pooled * view_valid).sum(dim=1) / (view_valid.sum(dim=1) + 1e-8)

        gate_input = torch.cat([visual_feat, text_feat, graph_feat], dim=-1)
        # Bound Graph rectification so it remains a residual refinement of the
        # pretrained OGCF representation instead of replacing it.
        gate = self.graph_max_strength * self.graph_gate(gate_input)
        self.last_graph_gate = gate.detach()
        enhanced_text = text_feat + gate * graph_feat
        enhanced_text_tokens = text_tokens + gate.unsqueeze(1) * graph_feat.unsqueeze(1)
        graph_logit_input = torch.cat(
            [
                graph_feat,
                graph_feat * text_feat,
                graph_feat * torch.tanh(text_feat),
            ],
            dim=-1,
        )
        graph_aux_logits = self.graph_logit_head(graph_logit_input)
        self.last_graph_aux_logits = graph_aux_logits
        graph_logit_delta = torch.zeros_like(graph_aux_logits)
        self.last_graph_logit_delta = graph_logit_delta.new_zeros(())

        if not causal_mode:
            logits, kappa = self.fusion_module(
                visual_tokens, enhanced_text_tokens, visual_token_mask, text_token_mask
            )
            logits = logits + graph_logit_delta
            return logits, kappa, saliency_map, conflict_scores

        # ===================== 因果干预模式 =====================
        v_shared = self.causal_proj_v(visual_feat)
        t_shared = self.causal_proj_t(enhanced_text)

        eps = 1e-8
        causal_context = torch.cat(
            [v_shared, t_shared, torch.abs(v_shared - t_shared)], dim=1
        )
        rho = self.causal_max_strength * self.causal_strength_gate(causal_context)
        # OGCF consumes token-level text features.  The actual do-operation is
        # therefore applied below to every token; keeping a separate pooled
        # ``enhanced_text_do`` here would be dead computation.
        enhanced_text_tokens_do = self._intervene_text_tokens(
            enhanced_text_tokens, v_shared, t_shared, rho, eps
        )
        self.last_causal_rho = rho.detach()
        token_delta = enhanced_text_tokens_do - enhanced_text_tokens
        valid_text = text_token_mask.unsqueeze(-1).to(dtype=token_delta.dtype)
        delta_norm = torch.sum(token_delta.pow(2) * valid_text).sqrt()
        base_norm = torch.sum(enhanced_text_tokens.pow(2) * valid_text).sqrt()
        self.last_intervention_relative_norm = (delta_norm / (base_norm + eps)).detach()

        # Use identical stochastic masks for the paired factual/do forwards.
        # Otherwise training-time dropout is confounded with the intervention
        # and the measured counterfactual effect is not identifiable.
        cpu_rng_state = torch.random.get_rng_state() if self.training else None
        cuda_rng_state = (
            torch.cuda.get_rng_state(device)
            if self.training and device.type == "cuda" else None
        )
        logits_factual, kappa_factual = self.fusion_module(
            visual_tokens, enhanced_text_tokens, visual_token_mask, text_token_mask
        )
        if self.training:
            torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state, device)
        logits_do, kappa_do = self.fusion_module(
            visual_tokens, enhanced_text_tokens_do, visual_token_mask, text_token_mask
        )
        # The do prediction must change only through the intervened text
        # tokens. A direct classifier residual is a shortcut around do(t).
        causal_logit_delta = torch.zeros_like(logits_do)
        logits_factual = logits_factual + graph_logit_delta
        logits_do = logits_do + graph_logit_delta
        self.last_causal_logit_delta = causal_logit_delta.new_zeros(())
        pair_mask = (
            visual_token_mask[:, None, :, None]
            & text_token_mask[:, None, None, :]
        ).expand_as(kappa_factual)
        self.last_kappa_mean = kappa_factual[pair_mask].mean().detach()

        if return_causal_logits:
            return (logits_factual, saliency_map, logits_do,
                    conflict_scores, kappa_factual)

        # logits → pseudo-evidence
        evidence_factual = F.softplus(logits_factual)
        evidence_do = F.softplus(logits_do)
        alpha_factual = evidence_factual + 1
        alpha_do = evidence_do + 1

        return alpha_factual, saliency_map, alpha_do, conflict_scores, kappa_factual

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
        print(">>> Processing keys with Prefix Transfer...")
        for k, v in state_dict.items():
            src_prefix = "four_view_resnet.feature_extractor."
            if src_prefix in k:
                stripped_key = k.replace(src_prefix, "")
                target_key = "gmic_model." + stripped_key
                if target_key in target_keys:
                    new_state_dict[target_key] = v
                elif stripped_key in target_keys:
                    new_state_dict[stripped_key] = v

        # The project checkpoint also contains its trained four-view MIL
        # attention head. Load it when the wrapper was configured with the
        # compatible ``pretrained_mil`` fusion type.
        fusion_prefix = "milpooling_block.model_attention_fusion_img.attention."
        fusion_loaded = 0
        target_state = self.visual_backbone.state_dict()
        for source_key, value in state_dict.items():
            bare_source = source_key.removeprefix("module.")
            if not bare_source.startswith(fusion_prefix):
                continue
            target_key = "fusion_module.attention." + bare_source[len(fusion_prefix):]
            if (target_key in target_state
                    and target_state[target_key].shape == value.shape):
                new_state_dict[target_key] = value
                fusion_loaded += 1
        if hasattr(self.visual_backbone.fusion_module, "attention"):
            if fusion_loaded != 4:
                raise RuntimeError(
                    "pretrained_mil fusion requested but checkpoint provided "
                    f"{fusion_loaded}/4 compatible attention tensors"
                )
            print(">>> Restored 4 pretrained MIL four-view attention tensors")

        # CoC pretraining checkpoints (including dataloader/model_best.pth.tar)
        # store bare keys such as ``patch_embed.proj.weight``.  They correspond
        # to GMIC's global downsampling backbone at ``gmic_model.ds_net``.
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
            msg = self.visual_backbone.load_state_dict(new_state_dict, strict=False)
            print(f">>> Success! Loaded {len(new_state_dict)} keys.")
            print(f">>> Missing keys: {len(msg.missing_keys)} (Should be small, mostly heads)")


# ============================================================================
# 3. 图谱增强整合模型 (GMIC + GraphRectification + CLIP + RCML)
# ============================================================================
class Integrated_Mammo_RCML_Graph(nn.Module):
    """
    将 JSON 报告转化为医学拓扑图谱，经 GraphRectificationModule 纠偏后，
    以残差纠正方式增强 CLIP 文本编码，再输入 RCML 融合。

    核心设计变更 (v2.0):
        text_feat = CLIP(完整报告)        ← 保留原始语义
        graph_residual = GraphModule(JSON拓扑, h_g视觉Patches)
        enhanced_text = text_feat + γ * graph_residual  ← 残差纠正
        → RCML: fusion([visual_feat, enhanced_text])
    """

    def __init__(self, gmic_wrapper, rcml_module,
                 text_dim=256, visual_dim=640, freeze_clip=True,
                 gat_hidden_dim=None, gat_dropout=0.4, graph_pool_dropout=0.3,
                 causal_subspace_rank=8):
        super().__init__()
        self.visual_backbone = gmic_wrapper

        self.text_backbone = PatientTextEncoder(
            model_name="openai/clip-vit-base-patch32",
            freeze=freeze_clip,
            projection_dim=text_dim
        )

        self.tokenizer = CLIPTokenizer.from_pretrained(resolve_clip_path(), local_files_only=True)

        if gat_hidden_dim is None:
            gat_hidden_dim = max(32, text_dim // 4)
        self.graph_module = GraphRectificationModule(
            text_embed_dim=512,
            node_feat_dim=text_dim,
            vis_dim=320,
            model_dim=text_dim,
            gat_hidden_dim=gat_hidden_dim,
            num_heads=2,
            conflict_threshold=0.3,
            dropout=gat_dropout
        )

        self.graph_pool_proj = nn.Sequential(
            nn.Linear(text_dim, text_dim),
            nn.LayerNorm(text_dim),
            nn.ReLU(),
            nn.Dropout(graph_pool_dropout)
        )
        self.graph_pool_score = nn.Linear(text_dim, 1)
        self.graph_conflict_temperature = nn.Parameter(torch.tensor(1.0))

        self.graph_gate = nn.Sequential(
            nn.Linear(visual_dim + text_dim * 2, text_dim),
            nn.Tanh(),
            nn.Linear(text_dim, 1),
            nn.Sigmoid()
        )

        self.fusion_module = rcml_module

        # ============================================================
        # 因果干预模块 (Counterfactual Intervention) — 双重去幻觉
        # 第一道防线: Graph Rectification (图谱纠偏): 用JSON知识图谱修正文本
        # 第二道防线: Orthogonal Projection (正交投影): 剔除视觉-文本冲突分量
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

    def _encode_node_texts(self, node_texts: List[str]) -> torch.Tensor:
        if len(node_texts) == 0:
            return torch.empty(0, 512)
        device = next(self.text_backbone.bert.parameters()).device
        tokens = self.tokenizer(
            node_texts, padding='max_length', max_length=77,
            truncation=True, return_tensors='pt'
        )
        input_ids = tokens['input_ids'].to(device)
        attention_mask = tokens['attention_mask'].to(device)
        with torch.no_grad():
            output = self.text_backbone.bert(
                input_ids=input_ids, attention_mask=attention_mask
            )
        return output.pooler_output

    def _build_graphs_from_json(self, json_list, device):
        B_graph = len(json_list)
        if B_graph == 0:
            return (torch.empty(0, 1, 512, device=device),
                    torch.empty(0, 1, 1, device=device),
                    torch.zeros(0, 1, dtype=torch.bool, device=device),
                    1)

        builder = self.graph_module.graph_builder
        all_node_texts_flat, all_edges, all_num_nodes = [], [], []
        for json_data in json_list:
            if not json_data or not isinstance(json_data, dict):
                json_data = {}
            node_texts, edges, num_nodes = builder._parse_json_to_nodes(json_data)
            if num_nodes == 0:
                node_texts, edges, num_nodes = ["Empty"], [], 1
            all_node_texts_flat.extend(node_texts)
            all_edges.append(edges)
            all_num_nodes.append(num_nodes)

        node_embeddings_flat = self._encode_node_texts(all_node_texts_flat)
        N_max = max(all_num_nodes)
        node_embeddings = torch.zeros(B_graph, N_max, 512, device=device)
        adj_mats = torch.zeros(B_graph, N_max, N_max, device=device)
        node_mask = torch.zeros(B_graph, N_max, dtype=torch.bool, device=device)
        offset = 0
        for i in range(B_graph):
            N = all_num_nodes[i]
            node_embeddings[i, :N] = node_embeddings_flat[offset:offset + N].to(device)
            adj = builder.build_adjacency(all_edges[i], N, device)
            adj_mats[i, :N, :N] = adj
            node_mask[i, :N] = True
            offset += N
        return node_embeddings, adj_mats, node_mask, N_max

    def _build_graph_feature(self, h_g_maps, json_list, imgs_shape, device):
        B, V = imgs_shape[0], imgs_shape[1]
        flat_json_list = []
        for b in range(B):
            for v in range(V):
                flat_json_list.append(json_list[b][v])

        node_embeddings, adj_mats, node_mask, N_max = \
            self._build_graphs_from_json(flat_json_list, device)

        _, _, H_g, W_g = h_g_maps.shape
        visual_patches = h_g_maps.view(B * V, 320, H_g * W_g).transpose(1, 2)

        rectified_nodes, conflict_scores = self.graph_module(
            node_embeddings, adj_mats, visual_patches, node_mask
        )

        pool_logits = self.graph_pool_score(rectified_nodes).squeeze(-1)
        tau = torch.clamp(self.graph_conflict_temperature, min=0.0)
        pool_logits = pool_logits - tau * conflict_scores
        pool_logits = pool_logits.masked_fill(~node_mask, -1e9)
        pool_weights = F.softmax(pool_logits, dim=1).unsqueeze(-1)
        pooled = torch.sum(rectified_nodes * pool_weights, dim=1)
        pooled = self.graph_pool_proj(pooled)
        pooled = pooled.view(B, V, -1)
        self.last_graph_pool_weights = pool_weights.squeeze(-1)
        return pooled, conflict_scores

    def forward(self, imgs, text_inputs, view_mask, json_list, causal_mode=False):
        B, V = imgs.shape[0], imgs.shape[1]
        device = imgs.device

        _, visual_feat, h_g_maps = self.visual_backbone(
            imgs, mask=view_mask, return_feature_maps=True
        )
        saliency_map = self.visual_backbone.gmic_model.saliency_map

        text_feat = self.text_backbone(
            text_inputs['input_ids'].to(device),
            text_inputs['attention_mask'].to(device),
            view_mask
        ).to(device)

        graph_pooled, conflict_scores = self._build_graph_feature(
            h_g_maps, json_list, (B, V), device
        )

        view_valid = (~view_mask).unsqueeze(-1).float()
        graph_feat = (graph_pooled * view_valid).sum(dim=1) / (view_valid.sum(dim=1) + 1e-8)

        gate_input = torch.cat([visual_feat, text_feat, graph_feat], dim=-1)
        gate = self.graph_gate(gate_input)
        enhanced_text = text_feat + gate * graph_feat

        if not causal_mode:
            X = [visual_feat, enhanced_text]
            fusion_output = self.fusion_module(X)
            if isinstance(fusion_output, tuple) and len(fusion_output) == 3:
                evidences, evidence_fused, kappa = fusion_output
            else:
                evidences, evidence_fused = fusion_output
                kappa = None

            alpha_v = evidences[0] + 1
            alpha_t = evidences[1] + 1
            alpha_joint = evidence_fused + 1

            return alpha_joint, [alpha_v, alpha_t], saliency_map, conflict_scores

        # ===================== 因果干预模式 =====================
        # Step 1: 将视觉特征和增强文本特征映射到共享空间
        v_shared = self.causal_proj_v(visual_feat)
        t_shared = self.causal_proj_t(enhanced_text)

        # Step 2: 计算冲突方向

        # Step 3: 正交投影
        rho = self.causal_strength_gate(
            torch.cat([v_shared, t_shared, torch.abs(v_shared - t_shared)], dim=1)
        )
        # Remove only Proj_Q(t-v), not the complete sample residual.
        t_do_shared = self.causal_subspace.intervene(
            t_shared, v_shared, rho
        )

        # Step 4: 映射回文本空间
        reconstructed_base = self.causal_proj_t_back(t_shared)
        reconstructed_do = self.causal_proj_t_back(t_do_shared)
        text_feat_do = enhanced_text + (reconstructed_do - reconstructed_base)

        # Step 5: 双路径
        X_factual = [visual_feat, enhanced_text]
        X_do = [visual_feat, text_feat_do]

        fusion_output_factual = self.fusion_module(X_factual)
        if isinstance(fusion_output_factual, tuple) and len(fusion_output_factual) == 3:
            evidence_fused_factual = fusion_output_factual[1]
        else:
            evidence_fused_factual = fusion_output_factual[1]

        fusion_output_do = self.fusion_module(X_do)
        if isinstance(fusion_output_do, tuple) and len(fusion_output_do) == 3:
            evidence_fused_do = fusion_output_do[1]
        else:
            evidence_fused_do = fusion_output_do[1]

        alpha_factual = evidence_fused_factual + 1
        alpha_do = evidence_fused_do + 1

        return alpha_factual, saliency_map, alpha_do, conflict_scores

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
        print(">>> Processing keys with Prefix Transfer...")
        for k, v in state_dict.items():
            src_prefix = "four_view_resnet.feature_extractor."
            if src_prefix in k:
                stripped_key = k.replace(src_prefix, "")
                target_key = "gmic_model." + stripped_key
                if target_key in target_keys:
                    new_state_dict[target_key] = v
                elif stripped_key in target_keys:
                    new_state_dict[stripped_key] = v
        # CoC checkpoints store bare downsampling-backbone keys.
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
            msg = self.visual_backbone.load_state_dict(new_state_dict, strict=False)
            print(f">>> Success! Loaded {len(new_state_dict)} keys.")
            print(f">>> Missing keys: {len(msg.missing_keys)} (Should be small, mostly heads)")


