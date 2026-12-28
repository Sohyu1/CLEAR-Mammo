# Adapted from GMIC for CLEAR-Mammo. Modified 2026-12-28. See THIRD_PARTY_NOTICES.md.
# — coding: utf-8 –
import math
import torch
import torch.nn as nn
import numpy as np
from timm.layers import trunc_normal_
from torch.nn import TransformerEncoderLayer, TransformerEncoder
import torch.nn.functional as F
from src.utilities import data_augmentation_utils, gmic_utils
from src.models import gmic_modules as m
from src.models.alignment_module import MorphologicalAlignmentModule
from src.models.gated_attention import GatedAttention


# ============================================================================
# PART 1: 基础组件 (Mlp, PositionalEncoding)
# ============================================================================
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None,
                 out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class PositionalEncoding2D(torch.nn.Module):
    def __init__(self, d_model, max_len=1.0):
        super(PositionalEncoding2D, self).__init__()
        self.d_model = d_model
        self.max_len = max_len

    def forward(self, x):
        num, batch_size, _ = x.size()
        pe = torch.zeros(num, batch_size, self.d_model).to(x.device)
        for i in range(num):
            for pos in range(self.d_model // 2):
                div_term = math.exp(pos * -math.log(10000.0) / (self.d_model // 2))
                pe[i, :, 2 * pos] = torch.sin(x[i, :, 0] * div_term)
                pe[i, :, 2 * pos + 1] = torch.cos(x[i, :, 1] * div_term)
        return pe


# ============================================================================
# PART 2: 修复后的 GMIC 核心类
# ============================================================================
class GMIC(nn.Module):
    def __init__(self, parameters=None, feature_dim=320, num_classes=2):
        super(GMIC, self).__init__()

        # === 核心修复 1: 保存配置参数，防止 AttributeError ===
        self.experiment_parameters = parameters if parameters is not None else {}
        self.num_classes = num_classes

        self.cam_size = (84, 28)
        self.mlp = Mlp(feature_dim, feature_dim)

        # Modules
        self.global_network = m.GlobalNetwork(self)
        self.global_network.add_layers()
        self.aggregation_function = m.TopTPercentAggregationFunction(self)
        self.retrieve_roi_crops = m.RetrieveROIModule(self)
        self.roitransform = data_augmentation_utils.ROIRotateTransform([0, 90, 180, 270])
        self.local_network = m.LocalNetwork(self)
        self.local_network.add_layers()

        # 注意: 这里 hidden_dim=128，所以最终特征维度是 320(Global) + 320(Local) = 448
        self.attention_module = m.AttentionModule(input_dim=feature_dim, hidden_dim=128)

        # === 核心修复 2: 增加分类头，为了让 Baseline 可以直接输出 Logits ===
        fusion_dim = 640
        self.classifier_fusion = nn.Linear(fusion_dim, num_classes)

    def _convert_crop_position(self, crops_x_small, cam_size, x_original):
        h, w = cam_size
        _, _, H, W = x_original.size()
        top_k_prop_x = crops_x_small[:, :, 0] / h
        top_k_prop_y = crops_x_small[:, :, 1] / w
        top_k_interpolate_x = np.expand_dims(np.around(top_k_prop_x * H), -1)
        top_k_interpolate_y = np.expand_dims(np.around(top_k_prop_y * W), -1)
        top_k_interpolate_2d = np.concatenate([top_k_interpolate_x, top_k_interpolate_y], axis=-1)
        return top_k_interpolate_2d

    def _retrieve_crop(self, x_original_pytorch, crop_positions, crop_method):
        batch_size, num_crops, _ = crop_positions.shape

        # 确保 parameters 存在
        if not self.experiment_parameters:
            raise ValueError("GMIC experiment_parameters not initialized!")

        crop_h, crop_w = self.experiment_parameters["crop_shape"]
        output = torch.ones((batch_size, num_crops, crop_h, crop_w))

        # 设备处理修复
        gpu_num = self.experiment_parameters.get("gpu_number", 0)
        if isinstance(gpu_num, int):
            device_str = f"cuda:{gpu_num}"
        else:
            device_str = str(gpu_num).replace("gpu", "cuda")

        if torch.cuda.is_available():
            output = output.to(device_str)

        for i in range(batch_size):
            for j in range(num_crops):
                gmic_utils.crop_pytorch(x_original_pytorch[i, 0, :, :],
                                        self.experiment_parameters["crop_shape"],
                                        crop_positions[i, j, :],
                                        output[i, j, :, :],
                                        method=crop_method)
        return output

    def forward(self, x_original, eval_mode=False, return_features=False):
        """
        eval_mode=True: 返回 (logits, saliency_map) -> 用于 Baseline
        eval_mode=False: 返回 (features) -> 用于 Wrapper / RCML
        return_features=True: 返回 (features, h_g, z) -> 用于 Alignment
        """
        # 1. Global Network
        h_g, self.saliency_map, sal_map_before_sigmoid = self.global_network.forward(x_original)

        # 2. Aggregation
        topt_feature, self.y_global = self.aggregation_function.forward(self.saliency_map, sal_map_before_sigmoid)

        # 3. ROI Retrieval
        small_x_locations = self.retrieve_roi_crops.forward(x_original, self.cam_size, self.saliency_map)

        # 4. Extract Feature Map on ROI
        extracted_map = torch.zeros(small_x_locations.shape[0], small_x_locations.shape[1], h_g.shape[1]).to(
            x_original.device)
        for i in range(small_x_locations.shape[0]):
            for j in range(small_x_locations.shape[1]):
                coord = small_x_locations[i, j]
                # 边界保护
                cx, cy = int(coord[0]), int(coord[1])
                cx = min(cx, h_g.shape[2] - 1)
                cy = min(cy, h_g.shape[3] - 1)
                extracted_map[i, j] = h_g[i, :, cx, cy]

        global_feature = self.mlp(extracted_map)

        # 5. Crop Retrieval
        self.patch_locations = self._convert_crop_position(small_x_locations, self.cam_size, x_original)
        crops_variable = self._retrieve_crop(x_original, self.patch_locations, self.retrieve_roi_crops.crop_method)

        # 6. Local Network
        batch_size, num_crops, I, J = crops_variable.size()
        crops_variable = crops_variable.view(batch_size * num_crops, I, J).unsqueeze(1)
        h_crops = self.local_network.forward(crops_variable).view(batch_size, num_crops, -1)

        # 7. Concatenate
        h_g_l = torch.cat([global_feature, h_crops], dim=1)

        # 8. Attention Module
        z, self.patch_attns = self.attention_module.forward(h_g_l)  # z dim is 128

        # 9. Feature Fusion
        # Global Vector (Max pool over spatial dims of h_g)
        # h_g: [B, C, H, W]
        g1, _ = torch.max(h_g, dim=2)
        global_vec, _ = torch.max(g1, dim=2)  # [B, 320]

        concat_vec = torch.cat([global_vec, z], dim=1)

        # === 核心修复 3: 根据模式返回不同内容 ===
        if return_features:
            return concat_vec, h_g, z

        if eval_mode:
            # Baseline 模式：需要 Logits
            logits = self.classifier_fusion(concat_vec)
            return logits, self.saliency_map
        else:
            # Wrapper 模式：需要特征向量进行融合
            return concat_vec


# ============================================================================
# PART 3: 多视角融合模块
# ============================================================================
class GatedMultiViewFusion(nn.Module):
    """
    Gated Attention Fusion for Multi-View Mammography.
    Uses standard GatedAttention (Multi-Head QKV Attention) for view fusion.
    Input: [Batch, Views, Features]
    Output: [Batch, Features] (Fused)
    """
    def __init__(self, input_dim, hidden_dim=128, num_heads=4, elementwise_gate=True):
        super(GatedMultiViewFusion, self).__init__()

        self.gated_attention = GatedAttention(
            hidden_size=input_dim,
            num_heads=num_heads,
            elementwise_gate=elementwise_gate,
            dropout=0.0
        )
        self.input_dim = input_dim

    def forward(self, x, mask=None):
        b, v, d = x.shape

        # ``mask`` follows PyTorch's padding-mask convention in this project:
        # True means that a view is missing.  Missing views still pass through
        # GMIC (as zero-filled images) and therefore can have non-zero features
        # because of biases/normalisation.  They must be excluded both as keys
        # and from patient-level pooling.
        if mask is None:
            valid_mask = torch.ones(b, v, dtype=torch.bool, device=x.device)
        else:
            valid_mask = ~mask.to(device=x.device, dtype=torch.bool)

        key_padding_bias = (~valid_mask).to(dtype=x.dtype)[:, None, None, :] * -1e9
        attn_output = self.gated_attention(x, attention_mask=key_padding_bias)
        pooled = (attn_output * valid_mask.unsqueeze(-1).to(dtype=x.dtype)).sum(dim=1)
        pooled = pooled / valid_mask.sum(dim=1, keepdim=True).clamp_min(1).to(dtype=x.dtype)

        return pooled


class PretrainedMILViewFusion(nn.Module):
    """Legacy GMIC four-view attention compatible with project checkpoints."""

    def __init__(self, input_dim=640, hidden_dim=128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x, mask=None):
        scores = self.attention(x).squeeze(-1)
        if mask is None:
            valid = torch.ones_like(scores, dtype=torch.bool)
        else:
            valid = ~mask.to(device=x.device, dtype=torch.bool)
        scores = scores.masked_fill(~valid, -1e9)
        weights = torch.softmax(scores, dim=1) * valid.to(dtype=x.dtype)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return torch.sum(x * weights.unsqueeze(-1), dim=1)

class MultiViewAttentionFusion(nn.Module):
    def __init__(self, input_dim, num_heads=4, num_layers=1, dropout=0.1):
        super(MultiViewAttentionFusion, self).__init__()
        # 确保 input_dim 能被 num_heads 整除
        if input_dim % num_heads != 0:
            # 自动调整 num_heads
            # 例如 input 448, heads=8 (ok), heads=4 (ok)
            pass

        encoder_layer = TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=input_dim * 2,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.view_embedding = nn.Parameter(torch.randn(1, 4, input_dim))

    def forward(self, x, mask=None):
        b, v, d = x.shape
        if v <= self.view_embedding.shape[1]:
            x = x + self.view_embedding[:, :v, :]
        x = self.transformer_encoder(x, src_key_padding_mask=mask)
        return x


# ============================================================================
# PART 4: Wrapper (用于 RCML)
# ============================================================================
class GMIC_MultiView_Wrapper(nn.Module):
    def __init__(self, config, num_classes=1, input_feature_dim=640):
        # 注意：默认 dim 改为 448 (320+128)，与 GMIC 输出一致
        super(GMIC_MultiView_Wrapper, self).__init__()

        # 初始化 GMIC
        self.gmic_model = GMIC(parameters=config)
        self._inject_config(config)

        # 融合模块 - 根据配置选择
        fusion_type = config.get('multi_view_fusion_type', 'gated') # options: 'gated', 'transformer'
        
        if fusion_type == 'gated':
            self.fusion_module = GatedMultiViewFusion(
                input_dim=input_feature_dim,
                hidden_dim=128
            )
        elif fusion_type == 'pretrained_mil':
            self.fusion_module = PretrainedMILViewFusion(
                input_dim=input_feature_dim,
                hidden_dim=128,
            )
        elif fusion_type == 'transformer':
            self.fusion_module = MultiViewAttentionFusion(
                input_dim=input_feature_dim,
                num_heads=8,
                num_layers=2,
                dropout=0.2
            )
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type}")

        # 形态对齐模块 - 根据配置选择
        self.use_alignment = config.get('use_alignment', False)
        if self.use_alignment:
            # h_g feature dim is 320
            self.alignment_module = MorphologicalAlignmentModule(in_channels=320)
            self.align_loss = 0.0 # 用于存储最近一次的对齐损失

        self.classifier = nn.Linear(input_feature_dim, num_classes)

    def _inject_config(self, config):
        self.gmic_model.experiment_parameters = config
        # 递归注入
        if hasattr(self.gmic_model, 'retrieve_roi_crops'):
            module = self.gmic_model.retrieve_roi_crops
            module.gpu_number = config.get('gpu_number', 0)
            module.device_type = config.get('device_type', 'gpu')

    def forward(self, x, mask=None, return_feature_maps=False):
        if x.dim() == 4:
            x = x.unsqueeze(1)
        b, v, c, h, w = x.shape

        x_reshaped = x.view(b * v, c, h, w)

        h_g_feature_maps = None

        if self.use_alignment:
            # 获取原始特征图和局部特征
            _, h_g, z = self.gmic_model.forward(x_reshaped, return_features=True)
            
            # h_g: [B*V, 320, H, W] -> [B, V, 320, H, W]
            h_g_views = h_g.view(b, v, h_g.shape[1], h_g.shape[2], h_g.shape[3])
            
            # 对齐逻辑 (假设 V=2: CC->MLO; 或 V=4: 0->1, 2->3)
            # 这里简单实现 V=2 的情况，或对偶数视角对齐
            # 策略: 将偶数索引(CC)对齐到奇数索引(MLO)
            
            aligned_h_g_list = []
            total_align_loss = 0.0
            
            # 如果是奇数个视角，最后一个视角不进行对齐
            num_pairs = v // 2
            
            for i in range(num_pairs):
                src_idx = 2 * i
                tgt_idx = 2 * i + 1
                
                src_feat = h_g_views[:, src_idx]
                tgt_feat = h_g_views[:, tgt_idx]
                
                # 计算损失: 训练时计算，推理时不计算(或者根据需求)
                compute_loss = self.training
                
                warped_src, _, loss_dict = self.alignment_module(src_feat, tgt_feat, compute_loss=compute_loss)
                
                if loss_dict is not None:
                    total_align_loss += loss_dict['align_loss']
                
                aligned_h_g_list.append(warped_src)
                aligned_h_g_list.append(tgt_feat) # 目标保持不变
            
            # 处理剩余的视角 (如有)
            if v % 2 != 0:
                aligned_h_g_list.append(h_g_views[:, -1])
            
            # 重组 [B, V, C, H, W] -> [B*V, C, H, W]
            h_g_aligned = torch.stack(aligned_h_g_list, dim=1).view(b * v, -1, h_g.shape[2], h_g.shape[3])
            
            # 重新计算 Global Vector
            # Global Vector (Max pool over spatial dims of h_g)
            g1, _ = torch.max(h_g_aligned, dim=2)
            global_vec_aligned, _ = torch.max(g1, dim=2)  # [B*V, 320]
            
            # 拼接 Local Feature (z 保持不变，因为是基于原始图像的 crops)
            # 注意: 严格来说，如果图像不对齐，local crops 也可能不对齐，但 GMIC 的 local 分支是独立的
            # 这里我们只增强 Global Representation 的对齐性
            vis_features = torch.cat([global_vec_aligned, z], dim=1) # [B*V, 448]
            
            self.align_loss = total_align_loss / (num_pairs if num_pairs > 0 else 1)

            if return_feature_maps:
                h_g_feature_maps = h_g_aligned
            
        else:
            if return_feature_maps:
                vis_features, h_g_feature_maps, _ = self.gmic_model.forward(
                    x_reshaped, eval_mode=False, return_features=True
                )
            else:
                vis_features = self.gmic_model.forward(x_reshaped, eval_mode=False)

        vis_features = vis_features.view(b, v, -1)
        
        # 使用 Gated Attention Fusion 进行多视角融合
        # 直接返回融合后的特征向量 [B, D]
        global_vis_rep = self.fusion_module(vis_features, mask=mask)

        logits = self.classifier(global_vis_rep)
        
        if return_feature_maps:
            return logits, global_vis_rep, h_g_feature_maps
        return logits, global_vis_rep


# ============================================================================
# PART 5: Baseline (仅图像，不含 RCML)
# ============================================================================
class Mammo_Baseline(nn.Module):
    def __init__(self, config, num_classes=2):
        super(Mammo_Baseline, self).__init__()

        # 1. 实例化 GMIC
        self.gmic = GMIC(parameters=config, num_classes=num_classes)
        self.num_classes = num_classes

        # 确保配置注入
        self._inject_config(config)

    def _inject_config(self, config):
        # === 修复：使用正确的成员变量名 self.gmic ===
        self.gmic.experiment_parameters = config

        if hasattr(self.gmic, 'retrieve_roi_crops'):
            module = self.gmic.retrieve_roi_crops
            module.gpu_number = config.get('gpu_number', 0)
            module.device_type = config.get('device_type', 'gpu')

    def forward(self, imgs, mask):
        B, V, C, H, W = imgs.shape
        imgs_flat = imgs.view(B * V, C, H, W)

        # 获取 Logits (Linear层的直接输出)
        output = self.gmic(imgs_flat, eval_mode=True)

        if isinstance(output, tuple):
            logits_flat = output[0]  # [B*4, 2]
            saliency_map = output[1]
        else:
            logits_flat = output
            saliency_map = torch.tensor(0.0).to(logits_flat.device)

        # === 聚合策略修改 ===
        # 原来是: Softmax -> Average -> Log
        # 现在为了 EDL: Logits -> Average -> Return Logits (让 Loss 函数去算 Softplus)

        logits = logits_flat.view(B, V, -1)  # [B, 4, 2]

        # 处理 Mask: 缺失视角的 Logits 不应该影响均值
        mask_expanded = mask.unsqueeze(-1)  # [B, 4, 1]

        # 简单求和聚合 (Sum pooling of logits fits EDL concept well - accumulation of evidence)
        # 或者使用 Mean pooling
        masked_logits = logits * mask_expanded
        sum_logits = torch.sum(masked_logits, dim=1)  # [B, 2]
        count_views = torch.sum(mask_expanded, dim=1)  # [B, 1]
        count_views[count_views == 0] = 1.0

        patient_logits = sum_logits / count_views  # [B, 2] 平均 Logits

        return patient_logits, saliency_map

    def load_weights(self, weight_path, device):
        print(f"Loading GMIC weights from {weight_path}")
        # Use a tensor-only state dictionary or a weights-only compatible checkpoint.
        checkpoint = torch.load(weight_path, map_location=device, weights_only=True)
        state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint

        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace("module.", "")
            new_state_dict[name] = v

        # strict=False 因为我们新增了 classifier_fusion 层，预训练权重里没有
        self.gmic.load_state_dict(new_state_dict, strict=False)
        print("GMIC weights loaded (partial).")
