import torch
import torch.nn as nn
import torch.nn.functional as F

class MorphologicalAlignmentModule(nn.Module):
    """
    即插即用的多视图特征空间对齐模块 (Morphological Alignment Module)
    根据输入的 Source 和 Target 特征图，自动预测形变场，并将 Source 对齐到 Target。
    """
    def __init__(self, in_channels, hidden_channels=128, gamma=0.01, max_displacement=0.5):
        """
        :param in_channels: 输入特征图的通道数
        :param hidden_channels: 内部卷积层的通道数
        :param gamma: 平滑正则化损失的权重系数 (论文中推荐值通常在 0.01 - 0.1 之间)
        :param max_displacement: 允许的最大相对位移幅度 (0.5 表示最多偏移图像宽高的一半)
        """
        super(MorphologicalAlignmentModule, self).__init__()
        self.gamma = gamma
        self.max_displacement = max_displacement

        # 1. 形变场预测网络 (Deformable Geometry Network)
        # 使用了 InstanceNorm 来避免小 Batch-Size 带来的统计量不稳定问题
        self.deform_net = nn.Sequential(
            nn.Conv2d(in_channels * 2, hidden_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.InstanceNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            
            # 输出 2 个通道，分别代表 X (水平) 和 Y (垂直) 方向的位移
            nn.Conv2d(hidden_channels, 2, kernel_size=3, padding=1)
        )

        # 【极其重要】: 将最后一层的权重和偏置初始化为 0
        # 确保网络在初始状态下输出的位移场全为 0，即 Source 特征图在训练初期保持原样，稳定训练过程。
        nn.init.zeros_(self.deform_net[-1].weight)
        nn.init.zeros_(self.deform_net[-1].bias)

    def _warp(self, source_feat, displacement_field):
        """内部方法：执行空间双线性采样"""
        B, C, H, W = source_feat.shape
        device = source_feat.device

        # 生成标准归一化坐标网格 [-1, 1]
        xx = torch.linspace(-1.0, 1.0, W, device=device)
        yy = torch.linspace(-1.0, 1.0, H, device=device)
        grid_y, grid_x = torch.meshgrid(yy, xx, indexing='ij')
        
        # 扩展维度以匹配 Batch Size，shape: [B, H, W, 2]
        base_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)

        # 将位移场 (B, 2, H, W) 转换为 (B, H, W, 2) 并加到基础网格上
        delta_p = displacement_field.permute(0, 2, 3, 1)
        warping_grid = base_grid + delta_p

        # 双线性插值重采样
        warped_feat = F.grid_sample(
            source_feat, 
            warping_grid, 
            mode='bilinear', 
            padding_mode='border', # border 防止边缘出现黑边伪影
            align_corners=True
        )
        return warped_feat

    def _compute_loss(self, warped_src, tgt, displacement_field):
        """内部方法：计算对齐损失 (Reconstruction + Smoothness)"""
        # 1. 重构损失 MSE
        mse_loss = F.mse_loss(warped_src, tgt)

        # 2. 空间梯度平滑正则化 (L1 norm of gradients)
        # 计算 X 和 Y 方向的空间差分
        dx = displacement_field[:, :, :, 1:] - displacement_field[:, :, :, :-1]
        dy = displacement_field[:, :, 1:, :] - displacement_field[:, :, :-1, :]
        smoothness_loss = torch.mean(torch.abs(dx)) + torch.mean(torch.abs(dy))

        # 3. 总损失
        total_loss = mse_loss + self.gamma * smoothness_loss
        
        return {
            'align_loss': total_loss,
            'mse_loss': mse_loss,
            'smooth_loss': smoothness_loss
        }

    def forward(self, src_feat, tgt_feat, compute_loss=True):
        """
        :param src_feat: 源视角特征 (如 CC), shape [B, C, H, W]
        :param tgt_feat: 目标视角特征 (如 MLO), shape [B, C, H, W]
        :param compute_loss: 是否计算损失 (训练阶段为 True, 推理阶段可设为 False)
        :return: (warped_src_feat, displacement_field, loss_dict)
        """
        # 1. 拼接特征并预测形变场
        concat_feat = torch.cat([src_feat, tgt_feat], dim=1)
        raw_displacement = self.deform_net(concat_feat)
        
        # 限制位移幅度，防止网络预测出极端形变导致崩溃
        displacement_field = torch.tanh(raw_displacement) * self.max_displacement

        # 2. 对源特征进行空间扭曲
        warped_src_feat = self._warp(src_feat, displacement_field)

        # 3. 计算损失 (仅在需要时计算)
        loss_dict = None
        if compute_loss:
            loss_dict = self._compute_loss(warped_src_feat, tgt_feat, displacement_field)

        return warped_src_feat, displacement_field, loss_dict