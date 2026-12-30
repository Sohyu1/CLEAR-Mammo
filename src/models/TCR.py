import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional


# ============================================================================
# Report graph projection
# ============================================================================

class GraphBuilder(nn.Module):
    """Project precomputed concept embeddings into the graph feature space."""

    def __init__(self, text_embed_dim: int = 768, node_feat_dim: int = 256):
        super().__init__()

        self.text_embed_dim = text_embed_dim
        self.node_feat_dim = node_feat_dim

        self.node_proj = nn.Linear(text_embed_dim, node_feat_dim)

    def forward(self, node_embeddings: torch.Tensor, adj_mats: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project text embeddings and preserve the adjacency matrix."""
        node_features = self.node_proj(node_embeddings)  # [B, N, D_embed] -> [B, N, D_feat]
        return node_features, adj_mats


class GraphAttentionLayer(nn.Module):
    """Aggregate neighboring node features using masked attention."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.1,
                 negative_slope: float = 0.2, eps: float = 1e-8):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.negative_slope = negative_slope
        self.eps = eps

        self.W = nn.Linear(in_dim, out_dim, bias=False)
        self.a_src = nn.Linear(out_dim, 1, bias=False)
        self.a_dst = nn.Linear(out_dim, 1, bias=False)

        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Compute attention over the outgoing neighbors of each node."""
        B, N, _ = h.shape

        Wh = self.W(h)  # [B, N, D_out]

        e_src = self.a_src(Wh)   # [B, N, 1]
        e_dst = self.a_dst(Wh)  # [B, N, 1]

        e = e_src + e_dst.transpose(1, 2)

        e = F.leaky_relu(e, negative_slope=self.negative_slope)

        attn_mask = (adj == 0).float() * (-1e9)
        e_masked = e + attn_mask

        alpha = F.softmax(e_masked, dim=-1)  # [B, N, N]
        alpha = self.dropout(alpha)

        h_prime = torch.bmm(alpha, Wh)  # [B, N, D_out]

        return h_prime


class GraphContextualizer(nn.Module):
    """Apply two graph attention layers with a residual connection."""

    def __init__(self, node_dim: int = 256, hidden_dim: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.gat1 = GraphAttentionLayer(node_dim, hidden_dim, dropout=dropout)
        self.gat2 = GraphAttentionLayer(hidden_dim, node_dim, dropout=dropout)
        self.norm = nn.LayerNorm(node_dim)
        self.dropout = nn.Dropout(dropout)

        if node_dim != hidden_dim:
            self.residual_proj = nn.Linear(node_dim, node_dim, bias=False)
        else:
            self.residual_proj = nn.Identity()

    def forward(self, node_features: torch.Tensor,
                adj_mat: torch.Tensor) -> torch.Tensor:
        """Return contextualized features of shape [batch, nodes, channels]."""
        identity = self.residual_proj(node_features)

        h = self.gat1(node_features, adj_mat)  # [B, N, D_node] -> [B, N, D_hidden]
        h = F.elu(h)
        h = self.dropout(h)

        h = self.gat2(h, adj_mat)  # [B, N, D_hidden] -> [B, N, D_node]
        h = self.dropout(h)

        h = h + identity  # [B, N, D_node]
        h = self.norm(h)  # [B, N, D_node]

        return h


# ============================================================================
# Sub-Module 3: Fine-Grained Patch-to-Node Conflict Detection
# ============================================================================

class ConflictDetector(nn.Module):
    """Estimate visual support and a conflict direction for each report node."""

    def __init__(self, vis_dim: int, txt_dim: int, model_dim: int = 256,
                 num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.head_dim = model_dim // num_heads
        assert model_dim % num_heads == 0

        self.node_query_proj = nn.Linear(txt_dim, model_dim)
        self.node_support_proj = nn.Linear(txt_dim, model_dim)
        self.patch_key_proj = nn.Linear(vis_dim, model_dim)
        self.patch_value_proj = nn.Linear(vis_dim, model_dim)
        self.visual_to_node = nn.Linear(model_dim, txt_dim)
        self.conflict_node_proj = nn.Linear(txt_dim, txt_dim)
        self.conflict_visual_proj = nn.Linear(txt_dim, txt_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, vis_patches: torch.Tensor,
                contextual_nodes: torch.Tensor,
                node_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Attend to visual patches, masking padded nodes."""
        B, N_patches, _ = vis_patches.shape
        _, N_nodes, _ = contextual_nodes.shape

        Q = self.node_query_proj(contextual_nodes)  # [B, N_nodes, D_model]
        K = self.patch_key_proj(vis_patches)        # [B, N_patches, D_model]
        V = self.patch_value_proj(vis_patches)      # [B, N_patches, D_model]

        Q = Q.view(B, N_nodes, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(B, N_patches, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(B, N_patches, self.num_heads, self.head_dim).transpose(1, 2)
        # Q: [B, H, N_nodes, head_dim]
        # K/V: [B, H, N_patches, head_dim]

        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # attn_scores: [B, H, N_nodes, N_patches]

        if node_mask is not None:
            query_mask = node_mask.view(B, 1, N_nodes, 1)
            attn_scores = attn_scores.masked_fill(~query_mask, -1e9)

        attn_weights = F.softmax(attn_scores, dim=-1)  # [B, H, N_nodes, N_patches]
        attn_weights = self.dropout(attn_weights)

        visual_response_model = torch.matmul(attn_weights, V)
        visual_response_model = visual_response_model.transpose(1, 2).contiguous()
        visual_response_model = visual_response_model.view(B, N_nodes, self.model_dim)
        visual_responses = self.visual_to_node(visual_response_model)

        node_for_support = self.node_support_proj(contextual_nodes)
        cosine_support = F.cosine_similarity(
            F.normalize(node_for_support, dim=-1),
            F.normalize(visual_response_model, dim=-1),
            dim=-1
        )
        support_scores = torch.clamp((cosine_support + 1.0) * 0.5, 0.0, 1.0)
        conflict_scores = 1.0 - support_scores

        conflict_directions = F.normalize(
            self.conflict_node_proj(contextual_nodes) -
            self.conflict_visual_proj(visual_responses),
            p=2,
            dim=-1,
            eps=1e-8
        )

        if node_mask is not None:
            mask = node_mask.unsqueeze(-1).float()
            visual_responses = visual_responses * mask
            conflict_directions = conflict_directions * mask
            support_scores = support_scores.masked_fill(~node_mask, 1.0)
            conflict_scores = conflict_scores.masked_fill(~node_mask, 0.0)

        return visual_responses, conflict_directions, conflict_scores, support_scores


# ============================================================================
# Report graph projection
# ============================================================================

class OrthogonalRectifier(nn.Module):
    """Remove the gated projection onto the estimated conflict direction."""

    def __init__(self, node_dim: int = 256, conflict_threshold: float = 0.3,
                 eps: float = 1e-8):
        super().__init__()
        self.node_dim = node_dim
        self.conflict_threshold = conflict_threshold
        self.eps = eps
        self.conflict_gate = nn.Linear(1, 1)
        nn.init.constant_(self.conflict_gate.weight, 4.0)
        # Start close to the identity.  With bias=0, a random detector produces
        # conflict~=0.5 and removes roughly 69% of a node projection before it
        # has learned what visual-text disagreement means.
        nn.init.constant_(self.conflict_gate.bias, -2.0)

    def forward(self, contextual_nodes: torch.Tensor,
                conflict_scores: torch.Tensor,
                conflict_directions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Weight each projected component by its node-specific conflict gate."""
        if conflict_directions is None:
            conflict_directions = contextual_nodes

        # The configured threshold is the midpoint of the intervention gate.
        # With the initial weight of 4, score == threshold gives strength 0.5.
        thresholded_scores = conflict_scores - self.conflict_threshold
        conflict_weight = torch.sigmoid(
            self.conflict_gate(thresholded_scores.unsqueeze(-1))
        ).squeeze(-1)
        self.last_conflict_weight = conflict_weight.detach()

        node_features = contextual_nodes
        directions = conflict_directions

        numerator = torch.sum(node_features * directions, dim=-1, keepdim=True)
        denominator = torch.sum(directions * directions, dim=-1, keepdim=True) + self.eps
        projection = (numerator / denominator) * directions

        rectified_nodes = node_features - conflict_weight.unsqueeze(-1) * projection

        return rectified_nodes


# ============================================================================
# Top-Level Module: TCR
# ============================================================================

class TCR(nn.Module):
    """Traceable Concept Rectification (TCR) grounded in visual patches."""

    def __init__(self,
                 text_embed_dim: int = 768,
                 node_feat_dim: int = 256,
                 vis_dim: int = 640,
                 model_dim: int = 256,
                 gat_hidden_dim: int = 256,
                 num_heads: int = 4,
                 conflict_threshold: float = 0.3,
                 dropout: float = 0.1):
        super().__init__()

        self.graph_builder = GraphBuilder(
            text_embed_dim=text_embed_dim,
            node_feat_dim=node_feat_dim
        )

        self.graph_contextualizer = GraphContextualizer(
            node_dim=node_feat_dim,
            hidden_dim=gat_hidden_dim,
            dropout=dropout
        )

        self.conflict_detector = ConflictDetector(
            vis_dim=vis_dim,
            txt_dim=node_feat_dim,
            model_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        self.orthogonal_rectifier = OrthogonalRectifier(
            node_dim=node_feat_dim,
            conflict_threshold=conflict_threshold
        )

    def forward(self,
                node_embeddings: torch.Tensor,
                adj_mats: torch.Tensor,
                visual_patches: torch.Tensor,
                node_mask: Optional[torch.Tensor] = None
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return rectified nodes and conflict scores."""

        node_features, adj_mats = self.graph_builder(node_embeddings, adj_mats)
        # node_features: [B, N, D_text] -> [B, N, D_node_feat]

        contextual_nodes = self.graph_contextualizer(node_features, adj_mats)
        # contextual_nodes: [B, N, D_node_feat]

        visual_responses, conflict_directions, conflict_scores, support_scores = self.conflict_detector(
            visual_patches, contextual_nodes, node_mask
        )
        # conflict_scores: [B, N]

        rectified_nodes = self.orthogonal_rectifier(
            contextual_nodes, conflict_scores, conflict_directions
        )
        # rectified_nodes: [B, N, D_node_feat]

        self.last_visual_responses = visual_responses
        self.last_support_scores = support_scores

        return rectified_nodes, conflict_scores
