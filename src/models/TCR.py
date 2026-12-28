import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import re
from typing import Tuple, Dict, List, Optional


# ============================================================================
# Report graph construction
# ============================================================================

class GraphBuilder(nn.Module):
    """Convert a structured report into node descriptions and directed edges."""

    def __init__(self, text_embed_dim: int = 768, node_feat_dim: int = 256):
        super().__init__()

        self.text_embed_dim = text_embed_dim
        self.node_feat_dim = node_feat_dim

        self.node_proj = nn.Linear(text_embed_dim, node_feat_dim)

    def _parse_json_to_nodes(self, json_data: dict) -> Tuple[List[str], List[Tuple[int, int]], int]:
        node_texts = []
        edges = []

        # Format A: Gemini narrative (Report_Section_2_Main_Findings)
        # Format B: ChatAnywhere structured (global_context / findings[] / impression)
        # Format C: Old Gemini (meta / findings[] / dense_caption)

        findings_raw = json_data.get("Report_Section_2_Main_Findings", None)
        if findings_raw is not None and isinstance(findings_raw, list):
            findings, laterality, density_str = self._parse_narrative_format(json_data)
        elif "global_context" in json_data:
            findings, laterality, density_str = self._parse_chatanywhere_format(json_data)
        else:
            findings, laterality, density_str = self._parse_legacy_format(json_data)

        breast_idx = len(node_texts)
        node_texts.append(f"{laterality} Breast")

        density_idx = len(node_texts)
        node_texts.append(f"Density: {density_str}")
        edges.append((breast_idx, density_idx))

        # A finding index is not a graph-node index: location and attribute
        # nodes are inserted while the graph is built.  Resolve linked_to only
        # after recording the actual node for each finding.
        finding_node_indices = []
        pending_links = []
        for fi, finding in enumerate(findings):
            ftype = finding.get("type", "Unknown")
            ftype_idx = len(node_texts)
            node_texts.append(f"{ftype}")
            edges.append((breast_idx, ftype_idx))
            finding_node_indices.append(ftype_idx)

            location = finding.get("location", "")
            if location:
                loc_idx = len(node_texts)
                node_texts.append(location)
                edges.append((ftype_idx, loc_idx))

            attrs = finding.get("attributes", "")
            if attrs:
                attr_idx = len(node_texts)
                node_texts.append(attrs)
                edges.append((ftype_idx, attr_idx))

            linked = finding.get("linked_to", [])
            if isinstance(linked, (str, int)):
                linked = [linked]
            pending_links.extend((ftype_idx, fi, other_id) for other_id in linked)

        for source_idx, source_finding_idx, other_id in pending_links:
            if isinstance(other_id, int):
                other_finding_idx = other_id - 1
            elif isinstance(other_id, str):
                match = re.search(r"(?:finding_)?(\d+)$", other_id.strip(), flags=re.IGNORECASE)
                if match is None:
                    continue
                other_finding_idx = int(match.group(1)) - 1
            else:
                continue

            if 0 <= other_finding_idx < len(finding_node_indices) and other_finding_idx != source_finding_idx:
                edges.append((source_idx, finding_node_indices[other_finding_idx]))

        return node_texts, edges, len(node_texts)

    def _parse_narrative_format(self, json_data: dict):
        """Gemini narrative: Report_Section_2_Main_Findings"""
        findings_raw = json_data.get("Report_Section_2_Main_Findings", [])
        if not isinstance(findings_raw, list):
            findings_raw = []
        findings = []
        laterality = "Unknown"
        for item in findings_raw:
            ft = item.get("finding_type", item.get("type", ""))
            loc = item.get("localization", {})
            if isinstance(loc, dict):
                lat = loc.get("laterality", "Unknown")
                quad = loc.get("quadrant", "")
                depth = loc.get("depth", "")
                loc_str = f"{lat} {quad} {depth}".strip()
                if lat != "Unknown":
                    laterality = lat
            else:
                loc_str = str(loc) if loc else ""

            mass = item.get("mass_descriptors", {})
            calc = item.get("calcification_descriptors", {})
            attr_parts = []
            if isinstance(mass, dict):
                for k in ("shape", "margin", "density"):
                    v = mass.get(k, "")
                    if v and v != "N/A":
                        attr_parts.append(v)
            if isinstance(calc, dict):
                for k in ("morphology", "distribution"):
                    v = calc.get(k, "")
                    if v and v != "N/A":
                        attr_parts.append(v)
            findings.append({
                "type": ft,
                "location": loc_str,
                "attributes": ", ".join(attr_parts),
                "linked_to": item.get("linked_to", []),
            })

        # Extract density from Section 1 or Section 4
        density_str = "Unknown"
        bg = json_data.get("Report_Section_1_Background", [])
        if isinstance(bg, list):
            for b in bg:
                if isinstance(b, dict):
                    dc = b.get("breast_composition", b.get("density", ""))
                    if dc:
                        density_str = str(dc)
                        break
        return findings, laterality, density_str

    def _parse_chatanywhere_format(self, json_data: dict):
        """ChatAnywhere structured: global_context / findings[] / impression"""
        ctx = json_data.get("global_context", {})
        findings_raw = json_data.get("findings", [])
        if not isinstance(findings_raw, list):
            findings_raw = []
        laterality = "Unknown"
        findings = []
        for fd in findings_raw:
            loc = fd.get("location", {})
            if isinstance(loc, dict):
                lat = loc.get("laterality", "Unknown")
                quad = loc.get("quadrant", "")
                loc_str = f"{lat} {quad}".strip()
                if lat != "Unknown":
                    laterality = lat
            else:
                loc_str = str(loc) if loc else ""

            attr = fd.get("attributes", {})
            attr_parts = [v for k in ("shape", "margin", "density")
                          if (v := (attr.get(k, "") if isinstance(attr, dict) else "")) and v != "N/A"]
            linked = fd.get("linked_to", [])

            findings.append({
                "type": fd.get("entity_type", ""),
                "location": loc_str,
                "attributes": ", ".join(attr_parts),
                "linked_to": linked,
            })
        density_str = ctx.get("breast_density", "Unknown")
        return findings, laterality, density_str

    def _parse_legacy_format(self, json_data: dict):
        """Old Gemini: meta / findings[{type, location, visual_attributes}] / dense_caption"""
        meta = json_data.get("meta", {})
        findings_raw = json_data.get("findings", [])
        if not isinstance(findings_raw, list):
            findings_raw = []
        laterality = meta.get("laterality", "Unknown")
        findings = []
        for fd in findings_raw:
            ftype = fd.get("type", "")
            loc = fd.get("location", "")
            attr = fd.get("visual_attributes", "")
            if isinstance(attr, list):
                attr = ", ".join(attr)
            findings.append({
                "type": ftype,
                "location": loc,
                "attributes": attr,
                "linked_to": fd.get("linked_to", []),
            })
        density_str = meta.get("density_category", "Unknown")
        return findings, laterality, density_str

    def build_adjacency(self, edges: List[Tuple[int, int]], num_nodes: int,
                        device: torch.device) -> torch.Tensor:
        """Normalize the directed adjacency matrix after adding self-loops."""
        adj = torch.zeros(num_nodes, num_nodes, device=device)
        for src, dst in edges:
            adj[src, dst] = 1.0

        adj = adj + torch.eye(num_nodes, device=device)

        deg = adj.sum(dim=1, keepdim=True)  # [N, 1]
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0

        D_inv_sqrt = torch.diag(deg_inv_sqrt.squeeze(-1))
        adj_norm = D_inv_sqrt @ adj @ D_inv_sqrt  # [N, N]

        return adj_norm

    def forward(self, node_embeddings: torch.Tensor, adj_mats: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project text embeddings and preserve the adjacency matrix."""
        node_features = self.node_proj(node_embeddings)  # [B, N, D_embed] -> [B, N, D_feat]
        return node_features, adj_mats


def parse_json_batch(json_list: List[dict],
                     text_embed_dim: int = 768) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Pad a batch of embedded graphs to the maximum node count."""
    builder = GraphBuilder(text_embed_dim=text_embed_dim)
    all_node_embeddings = []
    all_adj_mats = []

    for json_data in json_list:
        node_texts, edges, num_nodes = builder._parse_json_to_nodes(json_data)

        node_emb = torch.randn(num_nodes, text_embed_dim)

        adj = builder.build_adjacency(edges, num_nodes, device=torch.device('cpu'))

        all_node_embeddings.append(node_emb)
        all_adj_mats.append(adj)

    N_max = max(emb.shape[0] for emb in all_node_embeddings)
    B = len(json_list)

    node_embeddings = torch.zeros(B, N_max, text_embed_dim)
    adj_mats = torch.zeros(B, N_max, N_max)

    for b in range(B):
        N = all_node_embeddings[b].shape[0]
        node_embeddings[b, :N, :] = all_node_embeddings[b]
        adj_mats[b, :N, :N] = all_adj_mats[b]

    return node_embeddings, adj_mats, N_max


# ============================================================================
# Sub-Module 2: Graph Attention Contextualization (GAT-style)
# ============================================================================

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
# Report graph construction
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
# Top-Level Module: GraphRectificationModule
# ============================================================================

class GraphRectificationModule(nn.Module):
    """Contextualize the report graph and rectify it using visual evidence."""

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
