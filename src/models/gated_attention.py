import torch
import torch.nn as nn
import torch.nn.functional as F


class MILGatedAttention(nn.Module):
    """
    Gated Attention Module for MIL (Multi-Instance Learning).

    This module implements the gated attention mechanism from:
    "Interpretable Learning for Deep Clustering and Classification"
    (Similar to ILN/GMIC attention implementation)

    Input:  [Batch, Num_Crops, Feature_Dim]
    Output: [Batch, Feature_Dim] (Attention-weighted fused feature)
            [Batch, Num_Crops] (Attention weights for visualization)
    """

    def __init__(self, input_dim=320, hidden_dim=128):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.attn_V = nn.Linear(input_dim, hidden_dim, bias=False)
        self.attn_U = nn.Linear(input_dim, hidden_dim, bias=False)
        self.attn_w = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, h_crops):
        """
        Args:
            h_crops: [Batch, Num_Crops, Feature_Dim]
                     e.g., [B, N, 320] where N is number of ROI crops
        Returns:
            z_weighted_avg: [Batch, Feature_Dim] - Fused feature vector
            attn_weights: [Batch, Num_Crops] - Attention weights for each crop
        """
        batch_size, num_crops, h_dim = h_crops.size()

        h_crops_reshape = h_crops.view(batch_size * num_crops, h_dim)

        attn_projection = torch.tanh(self.attn_V(h_crops_reshape)) * \
                          torch.sigmoid(self.attn_U(h_crops_reshape))

        attn_score = self.attn_w(attn_projection)

        attn_score_reshape = attn_score.view(batch_size, num_crops)
        attn_weights = F.softmax(attn_score_reshape, dim=1)

        z_weighted_avg = torch.sum(attn_weights.unsqueeze(-1) * h_crops, dim=1)

        return z_weighted_avg, attn_weights


class GatedAttention(nn.Module):
    """
    Standard Transformer-style Gated Multi-Head Attention.

    This is a full QKV attention implementation with optional gating,
    suitable for sequence modeling tasks.

    Input:  [Batch, Seq_Len, Hidden_Size]
    Output: [Batch, Seq_Len, Hidden_Size]
    """

    def __init__(self, hidden_size, num_heads, num_key_value_heads=None,
                 headwise_gate=False, elementwise_gate=False,
                 bias=True, dropout=0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.num_key_value_heads = num_key_value_heads if num_key_value_heads is not None else num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads

        self.headwise_gate = headwise_gate
        self.elementwise_gate = elementwise_gate

        if headwise_gate and elementwise_gate:
            raise ValueError("Cannot enable both headwise and elementwise gating simultaneously.")

        if self.headwise_gate:
            self.q_proj_out_dim = self.num_heads * self.head_dim + self.num_heads
        elif self.elementwise_gate:
            self.q_proj_out_dim = self.num_heads * self.head_dim * 2
        else:
            self.q_proj_out_dim = self.num_heads * self.head_dim

        self.q_proj = nn.Linear(hidden_size, self.q_proj_out_dim, bias=bias)
        self.k_proj = nn.Linear(hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden_size, bias=bias)

        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden_states, attention_mask=None):
        bsz, q_len, _ = hidden_states.size()

        query_states_raw = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        if self.headwise_gate:
            query_states_raw = query_states_raw.view(bsz, q_len, self.num_key_value_heads, -1)

            split_sizes = [self.head_dim * self.num_key_value_groups, self.num_key_value_groups]
            query_states, gate_score = torch.split(query_states_raw, split_sizes, dim=-1)

            gate_score = gate_score.reshape(bsz, q_len, self.num_heads, 1).transpose(1, 2)
            query_states = query_states.reshape(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        elif self.elementwise_gate:
            query_states_raw = query_states_raw.view(bsz, q_len, self.num_key_value_heads, -1)

            split_sizes = [self.head_dim * self.num_key_value_groups, self.head_dim * self.num_key_value_groups]
            query_states, gate_score = torch.split(query_states_raw, split_sizes, dim=-1)

            gate_score = gate_score.reshape(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
            query_states = query_states.reshape(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        else:
            gate_score = None
            query_states = query_states_raw.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if self.num_key_value_groups > 1:
            key_states = key_states.repeat_interleave(self.num_key_value_groups, dim=1)
            value_states = value_states.repeat_interleave(self.num_key_value_groups, dim=1)

        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / (self.head_dim ** 0.5)

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, value_states)

        if self.headwise_gate or self.elementwise_gate:
            attn_output = attn_output * torch.sigmoid(gate_score)

        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, self.hidden_size)
        attn_output = self.o_proj(attn_output)

        return attn_output
