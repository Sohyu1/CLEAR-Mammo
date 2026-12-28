import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class MILGuidedAttention(nn.Module):
    """
    MIL-style Guided Attention mechanism.
    From: "Interpretable Learning for Deep Clustering and Classification"

    门控注意力核心：tanh(V) * sigmoid(U)
    - V分支：提供正值注意力分数
    - U分支：提供0-1门控系数，控制信息流动
    """

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.attn_V = nn.Linear(input_dim, hidden_dim, bias=False)
        self.attn_U = nn.Linear(input_dim, hidden_dim, bias=False)
        self.attn_w = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x):
        """
        Args:
            x: [Batch, Seq, Feature_Dim]
        Returns:
            gate_scores: [Batch, Seq, 1] - 门控分数
        """
        h_reshape = x.view(-1, x.size(-1))
        gate = torch.tanh(self.attn_V(h_reshape)) * torch.sigmoid(self.attn_U(h_reshape))
        scores = self.attn_w(gate)
        return scores.view(x.size(0), x.size(1), -1)


class GatedOrthogonalFusion(nn.Module):
    """
    多模态融合模块：门控正交融合 (Gated Orthogonal Fusion)

    整合了 MILGuidedAttention 的门控思想与多头注意力机制，
    实现细粒度跨模态冲突检测与语义纠正。

    架构：
    1. MIL引导门控投影 - 生成Query/Key的门控注意力
    2. 多头交叉注意力 - 视觉Query × 文本Key → 冲突系数κ
    3. 正交投影语义纠正 - 分解文本为对齐/冲突分量
    4. 动态特征融合 - β控制的文本贡献

    输入：
        v_feat: 视觉特征，Shape [Batch, Seq_v, Dim]
        t_feat: 文本特征，Shape [Batch, Seq_t, Dim]

    输出：
        fused_feat: 融合特征，Shape [Batch, Seq_v, Dim]
        kappa: 冲突系数，Shape [Batch, num_heads, Seq_v, Seq_t]
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        gate_hidden_dim: int = 128,
        dropout: float = 0.2,
        initial_beta: float = 0.2,
        eps: float = 1e-8
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.gate_hidden_dim = gate_hidden_dim
        self.eps = eps

        assert hidden_dim % num_heads == 0, f"hidden_dim {hidden_dim} must be divisible by num_heads {num_heads}"

        self.q_gate = MILGuidedAttention(hidden_dim, gate_hidden_dim)
        self.k_gate = MILGuidedAttention(hidden_dim, gate_hidden_dim)
        self.v_gate = MILGuidedAttention(hidden_dim, gate_hidden_dim)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.feat_dropout = nn.Dropout(dropout)

        if not 0.0 <= initial_beta <= 1.0:
            raise ValueError("initial_beta must be within [0, 1]")
        self.beta = nn.Parameter(torch.tensor(float(initial_beta)), requires_grad=True)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.q_proj.weight)
        nn.init.xavier_uniform_(self.k_proj.weight)
        nn.init.xavier_uniform_(self.v_proj.weight)
        nn.init.xavier_uniform_(self.out_proj.weight)

    def forward(
        self,
        v_feat: torch.Tensor,
        t_feat: torch.Tensor,
        v_mask: torch.Tensor = None,
        t_mask: torch.Tensor = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_v, dim = v_feat.shape
        seq_t = t_feat.shape[1]

        q_raw = self.q_proj(v_feat)
        k_raw = self.k_proj(t_feat)
        v_raw = self.v_proj(t_feat)

        q_gate_scores = self.q_gate(q_raw)
        k_gate_scores = self.k_gate(k_raw)
        v_gate_scores = self.v_gate(v_raw)

        # Identity-preserving residual gates.  The previous ``tanh(score)``
        # formulation initialized near zero, so all Q/K/V features were almost
        # erased before OGCF had received any training signal.  A residual gate
        # starts at one and can still suppress or amplify a token in [0, 2].
        q_gated = q_raw * (1.0 + torch.tanh(q_gate_scores))
        k_gated = k_raw * (1.0 + torch.tanh(k_gate_scores))
        v_gated = v_raw * (1.0 + torch.tanh(v_gate_scores))

        q = q_gated.view(batch_size, seq_v, self.num_heads, self.head_dim).transpose(1, 2)
        k = k_gated.view(batch_size, seq_t, self.num_heads, self.head_dim).transpose(1, 2)
        v = v_gated.view(batch_size, seq_t, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        key_mask = None
        query_mask = None
        if t_mask is not None:
            key_mask = t_mask.bool().view(batch_size, 1, 1, seq_t)
            attn_scores = attn_scores.masked_fill(~key_mask, -1e9)
        if v_mask is not None:
            query_mask = v_mask.bool().view(batch_size, 1, seq_v, 1)
            attn_scores = attn_scores.masked_fill(~query_mask, -1e9)

        # Cross-modal aggregation must be normalized over text tokens.  The
        # previous sigmoid-weighted sum made the feature magnitude depend on
        # report length and conflated attention affinity with conflict.
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)
        t_attended = torch.matmul(attn_weights, v)
        t_attended = t_attended.contiguous().view(batch_size, seq_v, dim)
        t_attended = self.out_proj(t_attended)
        self.last_attended_text = t_attended.detach()

        # Conflict must depend on direction disagreement, not on an uncalibrated
        # dot-product magnitude.  Cosine conflict is bounded, scale invariant,
        # and has the intended semantics: 0=aligned, 1=opposite.
        q_unit = F.normalize(q, p=2, dim=-1, eps=self.eps)
        k_unit = F.normalize(k, p=2, dim=-1, eps=self.eps)
        cosine_agreement = torch.matmul(q_unit, k_unit.transpose(-2, -1))
        kappa = 0.5 * (1.0 - cosine_agreement)
        if key_mask is not None:
            kappa = kappa * key_mask.to(dtype=kappa.dtype)
        if query_mask is not None:
            kappa = kappa * query_mask.to(dtype=kappa.dtype)

        v_norm_sq = torch.sum(v_feat ** 2, dim=-1, keepdim=True) + self.eps
        dot_product = torch.sum(t_attended * v_feat, dim=-1, keepdim=True)
        t_proj = (dot_product / v_norm_sq) * v_feat
        t_ortho = t_attended - t_proj
        projection_orthogonality = torch.sum(
            t_proj * t_ortho, dim=-1
        ).abs() / (
            t_proj.norm(dim=-1) * t_ortho.norm(dim=-1) + self.eps
        )
        self.last_parallel_component = t_proj.detach()
        self.last_orthogonal_component = t_ortho.detach()
        self.last_projection_orthogonality_error = (
            projection_orthogonality.mean().detach()
        )

        kappa_token = kappa.mean(dim=1)
        if t_mask is not None:
            t_mask_f = t_mask.float().unsqueeze(1)
            kappa_v = (kappa_token * t_mask_f).sum(dim=-1) / (t_mask_f.sum(dim=-1) + self.eps)
        else:
            kappa_v = kappa_token.mean(dim=-1)
        self.last_kappa_v = kappa_v.detach()

        t_rectified = t_proj + (1 - kappa_v).unsqueeze(-1) * t_ortho
        self.last_rectified_text = t_rectified.detach()
        t_rectified = self.feat_dropout(t_rectified)

        beta_clamped = torch.clamp(self.beta, min=0.0, max=1.0)
        fused_feat = v_feat + beta_clamped * t_rectified
        if v_mask is not None:
            fused_feat = fused_feat * v_mask.unsqueeze(-1).float()

        return fused_feat, kappa
