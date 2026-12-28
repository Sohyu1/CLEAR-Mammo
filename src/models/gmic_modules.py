# Adapted from GMIC for CLEAR-Mammo. Modified 2026-12-28. See THIRD_PARTY_NOTICES.md.
# — coding: utf-8 –
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from src.utilities import gmic_utils
from torchvision.models.resnet import conv3x3
from src.models.Coc.context_cluster import coc_tiny


def resolve_coc_pretrained_path():
    env_path = os.environ.get("CLEAR_MAMMO_COC_WEIGHTS")
    if env_path:
        return env_path

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    project_path = os.path.join(project_root, "dataloader", "model_best.pth.tar")
    if os.path.exists(project_path):
        return project_path

    raise FileNotFoundError(
        "CoC pretrained checkpoint not found. Expected one of: "
        f"CLEAR_MAMMO_COC_WEIGHTS or {project_path}"
    )



class BasicBlockV1(nn.Module):
    """
    Basic Residual Block of ResNet V1 (ResNet18)
    """
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlockV1, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNetV2(nn.Module):
    """
    Adapted fom torchvision ResNet, converted to v2
    """

    def __init__(self,
                 input_channels, num_filters,
                 first_layer_kernel_size, first_layer_conv_stride,
                 blocks_per_layer_list, block_strides_list, block_fn,
                 first_layer_padding=0,
                 first_pool_size=None, first_pool_stride=None, first_pool_padding=0,
                 growth_factor=2):
        super(ResNetV2, self).__init__()
        self.first_conv = nn.Conv2d(
            in_channels=input_channels, out_channels=num_filters,
            kernel_size=first_layer_kernel_size,
            stride=first_layer_conv_stride,
            padding=first_layer_padding,
            bias=False,
        )
        self.first_pool = nn.MaxPool2d(
            kernel_size=first_pool_size,
            stride=first_pool_stride,
            padding=first_pool_padding,
        )

        self.layer_list = nn.ModuleList()
        current_num_filters = num_filters
        self.inplanes = num_filters
        for i, (num_blocks, stride) in enumerate(zip(
                blocks_per_layer_list, block_strides_list)):
            self.layer_list.append(self._make_layer(
                block=block_fn,
                planes=current_num_filters,
                blocks=num_blocks,
                stride=stride,
            ))
            current_num_filters *= growth_factor
        self.final_bn = nn.BatchNorm2d(
            current_num_filters // growth_factor * block_fn.expansion
        )
        self.relu = nn.ReLU()

        # Expose attributes for downstream dimension computation
        self.num_filters = num_filters
        self.growth_factor = growth_factor

    def forward(self, x):
        h = self.first_conv(x)
        h = self.first_pool(h)
        for i, layer in enumerate(self.layer_list):
            h = layer(h)
        h = self.final_bn(h)
        h = self.relu(h)
        return h

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = nn.Sequential(
            nn.Conv2d(self.inplanes, planes * block.expansion,
                      kernel_size=1, stride=stride, bias=False),
        )

        layers_ = [
            block(self.inplanes, planes, stride, downsample)
        ]
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers_.append(block(self.inplanes, planes))

        return nn.Sequential(*layers_)


class ResNetV1(nn.Module):
    """
    Class that represents a ResNet with classifier sequence removed
    """

    def __init__(self, initial_filters, block, layers, input_channels=1):

        self.inplanes = initial_filters
        self.num_layers = len(layers)
        super(ResNetV1, self).__init__()

        # initial sequence
        # the first sequence only has 1 input channel which is different from original ResNet
        self.conv1 = nn.Conv2d(input_channels, initial_filters, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(initial_filters)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # residual sequence
        for i in range(self.num_layers):
            num_filters = initial_filters * pow(2, i)
            num_stride = (1 if i == 0 else 2)
            setattr(self, 'layer{0}'.format(i + 1), self._make_layer(block, num_filters, layers[i], stride=num_stride))
        self.num_filter_last_seq = initial_filters * pow(2, self.num_layers - 1)

        # initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        # first sequence
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # residual sequences
        for i in range(self.num_layers):
            x = getattr(self, 'layer{0}'.format(i + 1))(x)
        return x


class DownsampleNetworkResNet18V1(ResNetV1):
    """
    Downsampling using ResNet V1
    First conv is 7*7, stride 2, padding 3, cut 1/2 resolution  第一个conv是7*7，步幅2，填充3，剪切1/2分辨率
    """

    def __init__(self):
        super(DownsampleNetworkResNet18V1, self).__init__(
            initial_filters=64,
            block=BasicBlockV1,
            layers=[2, 2, 2, 2],
            input_channels=3)

    def forward(self, x):
        last_feature_map = super(DownsampleNetworkResNet18V1, self).forward(x)
        return last_feature_map


class DownsampleNetworkResNet34V1(ResNetV1):
    """
    Downsampling using ResNet V1
    First conv is 7*7, stride 2, padding 3, cut 1/2 resolution  第一个conv是7*7，步幅2，填充3，剪切1/2分辨率
    """

    def __init__(self):
        super(DownsampleNetworkResNet34V1, self).__init__(
            initial_filters=64,
            block=BasicBlockV1,
            layers=[3, 4, 6, 3],
            input_channels=3)

    def forward(self, x):
        last_feature_map = super(DownsampleNetworkResNet34V1, self).forward(x)
        return last_feature_map


class AbstractMILUnit:
    """
    An abstract class that represents an MIL unit module  表示MIL单元模块的抽象类
    """

    def __init__(self, parent_module):
        self.parent_module = parent_module


class PostProcessingStandard(nn.Module):
    """
    Unit in Global Network that takes in x_out and produce Atten maps.
    Can switch between standard 1x1 convolution and Gated Attention Mechanism for ablation study.
    """

    def __init__(self, in_channels=320, hidden_channels=128, use_gated_attention=False):
        super(PostProcessingStandard, self).__init__()
        self.use_gated_attention = use_gated_attention
        
        if self.use_gated_attention:
            # Gated Attention Mechanism
            # V: Tanh branch, U: Sigmoid branch
            self.attn_V = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
            self.attn_U = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False)
            self.attn_w = nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=False)
        else:
            # Standard 1x1 Conv (Original GMIC)
            self.gn_conv_last = nn.Conv2d(in_channels, 1, (1, 1), bias=False)

    def forward(self, x_out):
        # x_out: [B, C, H, W]
        
        if self.use_gated_attention:
            # Calculate attention projection: tanh(V*x) * sigmoid(U*x)
            attn_projection = torch.tanh(self.attn_V(x_out)) * torch.sigmoid(self.attn_U(x_out))
            
            # Calculate attention score: w^T * projection
            attn_score = self.attn_w(attn_projection)
            
            # Return raw score (for loss/aggregation) and sigmoid map (probability map)
            return attn_score, torch.sigmoid(attn_score)
        else:
            # Original Logic
            out = self.gn_conv_last(x_out)
            return out, torch.sigmoid(out)


class GlobalNetwork(AbstractMILUnit):
    """
    Implementation of Global Network using ResNet-22
    """

    def __init__(self, parent_module):
        super(GlobalNetwork, self).__init__(parent_module)

        self.downsampling_branch = coc_tiny(pretrained=resolve_coc_pretrained_path())

        params = getattr(parent_module, 'experiment_parameters', {})
        use_gated_saliency = params.get('use_gated_saliency', False)
        
        self.postprocess_module = PostProcessingStandard(use_gated_attention=use_gated_saliency)

    def add_layers(self):
        self.parent_module.ds_net = self.downsampling_branch
        self.parent_module.left_postprocess_net = self.postprocess_module

    def forward(self, x):
        # retrieve results from downsampling network at all 4 levels  从所有4个级别的下采样网络中检索结果 做出特征图
        last_feature_map = self.downsampling_branch.forward(x)

        # feed into postprocessing network  馈入后处理网络  映射到num-class
        cam_before_sigmoid, cam = self.postprocess_module.forward(last_feature_map)
        return last_feature_map, cam, cam_before_sigmoid



class TopTPercentAggregationFunction(AbstractMILUnit):
    """
    An aggregator that uses the SM to compute the y_global.  使用SM（Atten maps）计算y_global的聚合器。
    Use the sum of topK value  使用topK值的总和
    """

    def __init__(self, parent_module):
        super(TopTPercentAggregationFunction, self).__init__(parent_module)
        self.percent_t = 0.02

    def forward(self, cam, cam_before_sig):
        batch_size, num_class, H, W = cam.size()
        cam_flatten = cam.view(batch_size, num_class, -1)
        top_t = int(round(W * H * self.percent_t))  # round函数用来返回一个浮点数的四舍五入值
        selected_area, topt_index = cam_flatten.topk(top_t, dim=2)  # topt_index: N, 1, 110

        return selected_area, selected_area.mean(dim=2)


class RetrieveROIModule(AbstractMILUnit):
    """
    A Regional Proposal Network instance that computes the locations of the crops   v
    Greedy select crops with largest sums  贪婪地选择sums最大的裁剪图
    """

    def __init__(self, parent_module):
        super(RetrieveROIModule, self).__init__(parent_module)
        ROIpatches = 4
        crop_shape = (224, 224)
        self.crop_method = "upper_left"
        self.num_crops_per_class = ROIpatches
        self.crop_shape = crop_shape
        self.gpu_number = 'gpu'

    def forward(self, x_original, cam_size, h_small):
        """
        Function that use the low-res image to determine the position of the high-res crops  使用低分辨率图像确定高分辨率裁剪图位置的函数
        :param x_original: N, C, H, W pytorch tensor
        :param cam_size: (h, w) -> Atten CNN height, width
        :param h_small: N, C, h_h, w_h pytorch tensor
        :return: N, num_classes*k, 2 numpy matrix; returned coordinates are corresponding to x_small
        """
        # retrieve parameters  检索参数
        _, _, H, W = x_original.size()
        (h, w) = cam_size
        N, C, h_h, w_h = h_small.size()

        # make sure that the size of h_small == size of cam_size  确保h_small的大小==cam_size的大小
        assert h_h == h, "h_h!=h"
        assert w_h == w, "w_h!=w"

        # adjust crop_shape since crop shape is based on the original image  调整crop_shape，因为裁剪形状基于原始图像
        crop_x_adjusted = int(np.round(self.crop_shape[0] * h / H))
        crop_y_adjusted = int(np.round(self.crop_shape[1] * w / W))
        crop_shape_adjusted = (crop_x_adjusted, crop_y_adjusted)

        # greedily find the box with max sum of weights  贪婪找权重总和最大的box
        current_images = h_small
        all_max_position = []
        # combine channels  组合通道
        max_vals = current_images.view(N, C, -1).max(dim=2, keepdim=True)[0].unsqueeze(-1)
        min_vals = current_images.view(N, C, -1).min(dim=2, keepdim=True)[0].unsqueeze(-1)
        range_vals = max_vals - min_vals
        normalize_images = current_images - min_vals
        normalize_images = normalize_images / range_vals
        current_images = normalize_images.sum(dim=1, keepdim=True)

        for _ in range(self.num_crops_per_class):
            max_pos = gmic_utils.get_max_window(current_images, crop_shape_adjusted, "avg")
            all_max_position.append(max_pos)
            mask = gmic_utils.generate_mask_uplft(current_images, crop_shape_adjusted, max_pos, self.gpu_number)
            current_images = current_images * mask
        return torch.cat(all_max_position, dim=1).data.cpu().numpy()


class LocalNetwork(AbstractMILUnit):
    """
    The local network that takes a crop and computes its hidden representation  获取裁剪图并计算其隐藏表示的本地网络
    Use ResNet
    """

    def add_layers(self):
        self.parent_module.dn_resnet = coc_tiny(pretrained=resolve_coc_pretrained_path())

    def forward(self, x_crop):
        # forward propagte using ResNet
        res = self.parent_module.dn_resnet(x_crop.expand(-1, 3, -1, -1))

        # global average pooling
        res = res.mean(dim=2).mean(dim=2)
        return res


class AttentionModule(nn.Module):
    """
    Gated Attention Module for MIL (Multi-Instance Learning).
    Input: [Batch, N, Feature_Dim]
    Output: [Batch, Feature_Dim] (Fused Feature), [Batch, N] (Attention Weights)
    """

    def __init__(self, input_dim=320, hidden_dim=128):
        super(AttentionModule, self).__init__()

        from src.models.gated_attention import MILGatedAttention
        self.gated_attention = MILGatedAttention(input_dim=input_dim, hidden_dim=hidden_dim)

    def forward(self, h_crops):
        return self.gated_attention(h_crops)

