import torch
import torch.nn as nn
from torch import linalg as LA
import torch.nn.functional as F

# ============================================================================
# 3. 联合损失函数 (Evidence + Consistency + Saliency)
# ============================================================================
class IntegratedEvidenceLoss(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.num_classes = num_classes

    def kl_divergence(self, alpha):
        beta = torch.ones((1, self.num_classes)).to(alpha.device)
        S_alpha = torch.sum(alpha, dim=1, keepdim=True)
        S_beta = torch.sum(beta, dim=1, keepdim=True)
        lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
        lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)
        dg0 = torch.digamma(S_alpha)
        dg1 = torch.digamma(alpha)
        kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni
        return kl

    def loglikelihood_loss(self, y, alpha):
        S = torch.sum(alpha, dim=1, keepdim=True)
        label = F.one_hot(y, num_classes=self.num_classes).float()
        loss_ce = torch.sum(label * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)
        return loss_ce

    def evidence_loss(self, alpha, y, epoch_num, total_epochs=100):
        # ACE Loss
        loss_ace = torch.mean(self.loglikelihood_loss(y, alpha))

        # KL Annealing (防止一开始就坍缩到均匀分布)
        annealing_coef = min(1.0, epoch_num / 10.0)  # 前10轮线性增加

        kl_alpha = (alpha - 1) * (1 - F.one_hot(y, self.num_classes)) + 1
        loss_kl = annealing_coef * torch.mean(self.kl_divergence(kl_alpha))

        return loss_ace + loss_kl

    def consistency_loss(self, alpha_v, alpha_t):
        # RCML 核心：计算两个视角证据的冲突度
        S_v = torch.sum(alpha_v, dim=1, keepdim=True)
        S_t = torch.sum(alpha_t, dim=1, keepdim=True)

        # 概率分布距离 (Euclidean)
        p_v = alpha_v / S_v
        p_t = alpha_t / S_t
        c_p = torch.sum((p_v - p_t) ** 2, dim=1)

        # 不确定性权重 (两者都确定的情况下，冲突惩罚才大)
        u_v = self.num_classes / S_v
        u_t = self.num_classes / S_t
        c_c = (1 - u_v.squeeze()) * (1 - u_t.squeeze())

        return torch.mean(c_p * c_c)

    def forward(self, alpha_joint, alpha_list, saliency_map, y, epoch):
        alpha_v, alpha_t = alpha_list[0], alpha_list[1]

        # 1. Evidence Loss (分类准确性)
        l_acc = self.evidence_loss(alpha_joint, y, epoch)
        l_v = self.evidence_loss(alpha_v, y, epoch)
        l_t = self.evidence_loss(alpha_t, y, epoch)

        # 2. Consistency Loss (多模态一致性)
        l_con = self.consistency_loss(alpha_v, alpha_t)

        # 3. Mammo Saliency Loss (稀疏性约束)
        # 确保 Saliency Map 是稀疏的 (L1 Norm)，只高亮病灶
        l_map = torch.mean(
            LA.norm(saliency_map.view(saliency_map.shape[0], saliency_map.shape[1], -1), ord=1, dim=2)
        )

        # 总 Loss 权重分配
        # beta = 1e-4 是 GMIC 论文中的常用值，用于防止 l_map 主导 Loss
        loss_total = l_acc + 0.5 * (l_v + l_t) + 0.1 * l_con + 1e-4 * l_map

        return loss_total, {
            "l_acc": l_acc.item(),
            "l_con": l_con.item(),
            "l_map": l_map.item()
        }


# ============================================================================
# 4. 因果感知的证据对比损失 (Causal-aware Evidential Contrastive Loss)
# ============================================================================
class CausalEvidentialLoss(nn.Module):
    """
    因果感知的证据对比损失

    动机:
        LLM 产生的幻觉作为混淆因子, 建立了虚假的因果捷径。
        本 Loss 通过反事实干预 (Counterfactual Intervention) 机制,
        同时优化:
        1. do-干预路径的分类准确性 (EDL Loss on α_do)
        2. 因果对比: 鼓励模型在去除幻觉后信心更足 (不确定性更低)

    数学公式:
        u_factual = K / Σα_factual       (事实状态的不确定性)
        u_do      = K / Σα_do            (do-干预后的不确定性)

        L_causal_margin = max(0, u_do - u_factual + margin)
        含义: 当 do-干预后的不确定性超过事实状态的不确定性 + margin 时进行惩罚,
              推动模型学习到"去除幻觉后反而更有信心"的因果结构。

        L_Total = L_EDL(α_do, Y_true) + λ · L_causal_margin
    """

    def __init__(self, num_classes=2, lambda_causal=0.5, margin=0.05,
                 map_weight=1e-4, kl_annealing_epochs=10, factual_weight=0.25,
                 causal_objective="uncertainty", probability_margin=0.0,
                 uncertainty_weight=0.25, consistency_weight=0.0,
                 causal_start_epoch=0, causal_warmup_epochs=0,
                 focal_gamma=0.0):
        """
        Args:
            num_classes: 类别数 K
            lambda_causal: 因果对比损失的权重 λ
            margin: 因果边距, 控制 u_do 必须比 u_factual 低多少才不惩罚
                    (小数据集建议 0.05, 过大容易导致 L_causal 过早饱和)
            map_weight: 显著性图稀疏正则化的权重 (GMIC 推荐 1e-4)
            kl_annealing_epochs: KL 退火完成的 epoch 数
            factual_weight: factual 路径的分类监督权重；保留反事实比较
                的同时，避免 factual 分支只受不确定性边际的间接约束。
        """
        super().__init__()
        self.num_classes = num_classes
        self.lambda_causal = lambda_causal
        self.margin = margin
        self.map_weight = map_weight
        self.kl_annealing_epochs = kl_annealing_epochs
        self.factual_weight = factual_weight
        if causal_objective not in {"uncertainty", "label_aware"}:
            raise ValueError(
                "causal_objective must be 'uncertainty' or 'label_aware'"
            )
        if causal_start_epoch < 0 or causal_warmup_epochs < 0:
            raise ValueError("causal start/warmup epochs must be non-negative")
        self.causal_objective = causal_objective
        self.probability_margin = probability_margin
        self.uncertainty_weight = uncertainty_weight
        self.consistency_weight = consistency_weight
        self.causal_start_epoch = causal_start_epoch
        self.causal_warmup_epochs = causal_warmup_epochs
        if focal_gamma < 0:
            raise ValueError("focal_gamma must be non-negative")
        self.focal_gamma = float(focal_gamma)

    # ------------------------------------------------------------------
    # KL 散度: KL[Dir(α) || Dir(1, 1, ..., 1)]
    # 即当前 Dirichlet 分布与均匀 Dirichlet 分布之间的 KL 散度
    # ------------------------------------------------------------------
    def kl_divergence(self, alpha):
        """
        KL[Dir(α) || Dir(1)],
        其中 β = ones(1, K) 表示均匀先验 (无信息先验)

        数学推导:
            KL[Dir(α) || Dir(β)] =
                ln Γ(S_α) - Σ ln Γ(α_k) - ln Γ(S_β) + Σ ln Γ(β_k)
                + Σ (α_k - β_k) · [ψ(α_k) - ψ(S_α)]

        其中 ψ 是 digamma 函数 (对数 Gamma 函数的导数)
        """
        beta = torch.ones((1, self.num_classes)).to(alpha.device)  # [1, K]
        S_alpha = torch.sum(alpha, dim=1, keepdim=True)            # [B, 1]
        S_beta = torch.sum(beta, dim=1, keepdim=True)              # [1, 1]

        # 对数 Gamma 项
        lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
        lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)

        # Digamma 项
        dg0 = torch.digamma(S_alpha)       # [B, 1]
        dg1 = torch.digamma(alpha)         # [B, K]

        kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni
        return kl  # [B, 1]

    # ------------------------------------------------------------------
    # 对数似然损失 (Type II Maximum Likelihood / ACE Loss)
    # L_ace = -E_{p~Dir(α)}[log p(y|p)]
    #       = Σ y_k · [ψ(S) - ψ(α_k)]
    # ------------------------------------------------------------------
    def loglikelihood_loss(self, y, alpha):
        """
        Dirichlet 分布下的负对数似然期望

        Args:
            y: [B] 真实标签 (int)
            alpha: [B, K] Dirichlet 浓度参数
        Returns:
            loss: [B, 1] 每个样本的 ACE Loss
        """
        S = torch.sum(alpha, dim=1, keepdim=True)           # [B, 1]
        label = F.one_hot(y, num_classes=self.num_classes).float()  # [B, K]
        loss_ce = torch.sum(
            label * (torch.digamma(S) - torch.digamma(alpha)),
            dim=1, keepdim=True
        )  # [B, 1]
        return loss_ce

    # ------------------------------------------------------------------
    # EDL 损失: ACE + KL Annealing
    # ------------------------------------------------------------------
    def evidence_loss(self, alpha, y, epoch_num, total_epochs=100):
        """
        证据深度学习损失 (Sensoy et al., NeurIPS 2018)

        组成:
            L_ace: 分类损失, 鼓励正确类别有高证据
            L_kl:  KL 正则化, 惩罚错误类别有高证据
                   (带退火系数, 防止训练初期过早坍缩到均匀分布)
        """
        # L_ace: 最大化正确类别的证据
        loss_per_sample = self.loglikelihood_loss(y, alpha)
        if self.focal_gamma > 0:
            probabilities = alpha / torch.sum(alpha, dim=1, keepdim=True)
            true_probability = probabilities.gather(1, y.view(-1, 1))
            focal_weight = (1.0 - true_probability).clamp(min=0.0).pow(
                self.focal_gamma
            )
            loss_per_sample = focal_weight * loss_per_sample
        loss_ace = torch.mean(loss_per_sample)

        # KL 退火系数: 前 N 个 epoch 从 0 → 1 线性增长
        annealing_coef = min(1.0, epoch_num / float(self.kl_annealing_epochs))

        # kl_alpha: 将真实类别对应的 alpha 替换为 1 (移除正确类别的证据),
        #           对错误类别施加均匀先验正则化
        kl_alpha = (alpha - 1) * (1 - F.one_hot(y, self.num_classes)) + 1
        loss_kl = annealing_coef * torch.mean(self.kl_divergence(kl_alpha))

        return loss_ace + loss_kl

    # ------------------------------------------------------------------
    # 因果边际损失 (Causal Margin Loss)
    # L_causal = max(0, u_do - u_factual + margin)
    # ------------------------------------------------------------------
    def causal_margin_loss(self, alpha_factual, alpha_do, y=None):
        """
        计算因果边距损失

        不确定性 u = K / Σα  (EDL 标准定义)
        - 当证据 (α-1) 越大 → S 越大 → u 越小 → 模型越确定
        - 如果模型依赖幻觉做出预测, u_factual 会很小 (虚假自信)
        - 但去除幻觉后 (do-干预), 如果模型找不到足够的真实证据, u_do 会变大
        - 本 Loss 惩罚 u_do > u_factual 的情况, 推动模型学习到真正的因果结构

        Args:
            alpha_factual: [B, K] 事实状态的 Dirichlet 参数
            alpha_do:      [B, K] do-干预状态的 Dirichlet 参数
        Returns:
            L_causal: 标量
        """
        K = self.num_classes

        # 计算不确定性 u = K / S (K 为类别数, S = Σα)
        S_factual = torch.sum(alpha_factual, dim=1, keepdim=True)  # [B, 1]
        S_do = torch.sum(alpha_do, dim=1, keepdim=True)            # [B, 1]

        # 添加极小 epsilon 防止 S=0 (理论上 α≥1 不会出现, 但作数值保护)
        eps = 1e-8
        u_factual = K / (S_factual + eps)  # [B, 1]
        u_do = K / (S_do + eps)            # [B, 1]

        # L_causal_margin = max(0, u_do - u_factual + margin)
        # 当 u_do 比 u_factual 大超过 margin 时产生惩罚
        if self.causal_objective == "uncertainty":
            # Legacy objective retained for existing causal-model presets.
            margin_loss = torch.clamp(u_do - u_factual + self.margin, min=0.0)
            return torch.mean(margin_loss)

        if y is None:
            raise ValueError("label-aware causal loss requires ground-truth labels")

        # A confidence-only ranking can be minimized by inflating evidence for
        # the wrong class. Rank the ground-truth probability instead, and keep
        # uncertainty as a weak no-regression constraint.
        p_factual = alpha_factual / (S_factual + eps)
        p_do = alpha_do / (S_do + eps)
        label_index = y.view(-1, 1)
        p_true_factual = p_factual.gather(1, label_index)
        p_true_do = p_do.gather(1, label_index)
        correctness_rank = torch.clamp(
            p_true_factual - p_true_do + self.probability_margin,
            min=0.0,
        )
        uncertainty_regression = torch.clamp(u_do - u_factual, min=0.0)
        return torch.mean(
            correctness_rank + self.uncertainty_weight * uncertainty_regression
        )

    def effective_causal_weight(self, epoch):
        """Warm the causal constraint up after the classifier has a signal."""
        if epoch < self.causal_start_epoch:
            return 0.0
        if self.causal_warmup_epochs == 0:
            return self.lambda_causal
        progress = min(
            1.0,
            max(0.0, (epoch - self.causal_start_epoch) / float(self.causal_warmup_epochs)),
        )
        return self.lambda_causal * progress

    # ------------------------------------------------------------------
    # 总损失前向传播
    # ------------------------------------------------------------------
    def forward(self, alpha_factual, alpha_do, saliency_map, y, epoch):
        """
        Args:
            alpha_factual: [B, K] 事实状态的 Dirichlet 参数
            alpha_do:      [B, K] do-干预状态的 Dirichlet 参数
            saliency_map:  GMIC 显著性图 (用于稀疏正则化)
            y:             [B] 真实标签
            epoch:         int 当前 epoch 序号 (用于 KL 退火)
        Returns:
            loss_total: 标量
            loss_dict:  dict 包含各分量值 (用于日志)
        """
        # ------------------------------------------------------------------
        # 1. EDL 损失: do 路径为主，factual 路径保留较弱的直接监督。
        #    我们希望模型学习到: 即使去除了文本中的幻觉分量,
        #    仍然能通过视觉证据正确分类
        # ------------------------------------------------------------------
        l_edl = self.evidence_loss(alpha_do, y, epoch)
        l_factual = self.evidence_loss(alpha_factual, y, epoch)

        # ------------------------------------------------------------------
        # 2. 因果边际损失: 推动 u_do < u_factual
        #    目标: 去除幻觉后模型更确定 (不确定性更低),
        #    即真正的分类能力不应依赖 LLM 的幻觉捷径
        # ------------------------------------------------------------------
        l_causal = self.causal_margin_loss(alpha_factual, alpha_do, y)
        p_factual = alpha_factual / torch.sum(alpha_factual, dim=1, keepdim=True)
        p_do = alpha_do / torch.sum(alpha_do, dim=1, keepdim=True)
        l_consistency = F.mse_loss(p_do, p_factual)
        lambda_causal_effective = self.effective_causal_weight(epoch)

        # ------------------------------------------------------------------
        # 3. 显著性图稀疏正则化 (GMIC 标准做法)
        #    约束热力图只高亮真正重要的病灶区域
        # ------------------------------------------------------------------
        if saliency_map is not None and saliency_map.dim() > 1:
            l_map = torch.mean(
                LA.norm(
                    saliency_map.view(saliency_map.shape[0], saliency_map.shape[1], -1),
                    ord=1, dim=2
                )
            )
        else:
            l_map = torch.tensor(0.0, device=alpha_do.device)

        # ------------------------------------------------------------------
        # 4. 总损失组合
        #    L_Total = L_EDL(α_do, y) + λ_causal · L_causal_margin + map_weight · L_map
        # ------------------------------------------------------------------
        loss_total = (
            l_edl
            + self.factual_weight * l_factual
            + lambda_causal_effective * (
                l_causal + self.consistency_weight * l_consistency
            )
            + self.map_weight * l_map
        )

        loss_dict = {
            "l_edl": l_edl.item(),
            "l_factual": l_factual.item(),
            "l_causal": l_causal.item(),
            "l_consistency": l_consistency.item(),
            "lambda_causal_effective": lambda_causal_effective,
            "l_map": l_map.item(),                       # 原始 L1 值 (用于监控稀疏度)
            "l_map_weighted": (self.map_weight * l_map).item(),  # 加权后贡献
        }

        return loss_total, loss_dict


class EvidentialVisionLoss(nn.Module):
    def __init__(self, num_classes=2, annealing_epoch=10):
        super(EvidentialVisionLoss, self).__init__()
        self.num_classes = num_classes
        self.annealing_epoch = annealing_epoch

    def kl_divergence(self, alpha):
        beta = torch.ones((1, self.num_classes)).to(alpha.device)
        S_alpha = torch.sum(alpha, dim=1, keepdim=True)
        S_beta = torch.sum(beta, dim=1, keepdim=True)
        lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
        lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)
        dg0 = torch.digamma(S_alpha)
        dg1 = torch.digamma(alpha)
        kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni
        return kl

    def loglikelihood_loss(self, y, alpha):
        S = torch.sum(alpha, dim=1, keepdim=True)
        label = F.one_hot(y, num_classes=self.num_classes).float()
        # LogLikelihood for Dirichlet distribution
        loss_ce = torch.sum(label * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)
        return loss_ce

    def forward(self, logits, saliency_map, y, epoch):
        """
        Args:
            logits: 模型直接输出的 Linear 层结果 (未经过 Softmax/Softplus)
            saliency_map: GMIC 的显著性图
            y: 真实标签
            epoch: 当前轮次
        """
        # 1. 将 Logits 转换为 Evidence (必须非负)
        # evidence = softplus(logits)
        evidence = F.softplus(logits)
        alpha = evidence + 1  # Alpha = Evidence + 1

        # 2. EDL Loss (ACE + KL)
        loss_ace = torch.mean(self.loglikelihood_loss(y, alpha))

        # KL Annealing: 随着训练进行，逐渐增加 KL 惩罚，防止初期就收敛到均匀分布
        annealing_coef = min(1.0, epoch / self.annealing_epoch)

        # KL Divergence from Uniform Distribution (for misclassified samples/regularization)
        # 只对标签对应的 alpha 进行惩罚不太对，通常是对 alpha_tilde (去除真实类别的 alpha) 做 KL
        # 这里使用标准的 EDL 实现方式：
        kl_alpha = (alpha - 1) * (1 - F.one_hot(y, self.num_classes)) + 1
        loss_kl = annealing_coef * torch.mean(self.kl_divergence(kl_alpha))

        l_edl = loss_ace + loss_kl

        # 3. Saliency Loss (GMIC 特有)
        # 约束显著性图稀疏 (L1 Norm)
        if isinstance(saliency_map, torch.Tensor) and saliency_map.dim() > 1:
            l_map = torch.mean(
                LA.norm(saliency_map.view(saliency_map.shape[0], saliency_map.shape[1], -1), ord=1, dim=2)
            )
        else:
            l_map = torch.tensor(0.0).to(logits.device)

        # 4. 总 Loss
        # 1e-4 是 GMIC 论文推荐的 lambda 值
        total_loss = l_edl + 1e-4 * l_map

        return total_loss, {
            "loss_ace": loss_ace.item(),
            "loss_kl": loss_kl.item(),
            "loss_map": l_map.item()
        }


class IntegratedAttentionLoss(nn.Module):
    def __init__(self, map_weight=1e-4):
        """
        Args:
            map_weight: 控制 saliency map 稀疏性约束的权重 (GMIC 论文推荐 1e-4)
        """
        super().__init__()
        self.map_weight = map_weight
        # 标准分类损失
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, logits, saliency_map, labels):
        """
        Args:
            logits: [Batch, 2] 模型输出的分类分数
            saliency_map: [Batch, 1, H, W] GMIC 生成的显著性图
            labels: [Batch] 真实标签 (0 或 1)
        """
        # 1. 主分类 Loss (Cross Entropy)
        # 自动包含 Softmax 计算
        loss_cls = self.ce_loss(logits, labels)

        # 2. Saliency Map Regularization (L1 Loss)
        # 约束热力图是稀疏的（背景为0，只有病灶区域高亮）
        # 如果不加这一项，可视化图可能会充满噪声
        if saliency_map is not None:
            loss_map = torch.mean(
                LA.norm(saliency_map.view(saliency_map.shape[0], saliency_map.shape[1], -1), ord=1, dim=2)
            )
        else:
            loss_map = torch.tensor(0.0, device=logits.device)

        # 3. 总 Loss
        total_loss = loss_cls + self.map_weight * loss_map

        return total_loss, {
            "loss_cls": loss_cls.item(),
            "loss_map": loss_map.item()
        }


class OGCFLoss(nn.Module):
    def __init__(self, map_weight=1e-4, kappa_sparsity=0.0, kappa_entropy=0.005):
        super().__init__()
        self.map_weight = map_weight
        self.kappa_sparsity = kappa_sparsity
        self.kappa_entropy = kappa_entropy
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, logits, kappa, saliency_map, labels):
        loss_cls = self.ce_loss(logits, labels)

        if saliency_map is not None:
            loss_map = torch.mean(
                LA.norm(saliency_map.view(saliency_map.shape[0], saliency_map.shape[1], -1), ord=1, dim=2)
            )
        else:
            loss_map = torch.tensor(0.0, device=logits.device)

        loss_kappa_sparse = torch.tensor(0.0, device=logits.device)
        loss_kappa_ent = torch.tensor(0.0, device=logits.device)

        if kappa is not None:
            loss_kappa_sparse = self.kappa_sparsity * kappa.mean()

            p = kappa
            eps = 1e-8
            entropy = -(p * torch.log(p + eps) + (1 - p) * torch.log(1 - p + eps))
            loss_kappa_ent = self.kappa_entropy * entropy.mean()

        total_loss = loss_cls + self.map_weight * loss_map + loss_kappa_sparse + loss_kappa_ent

        return total_loss, {
            "loss_cls": loss_cls.item(),
            "loss_map": loss_map.item(),
            "loss_kappa_sparse": loss_kappa_sparse.item(),
            "loss_kappa_ent": loss_kappa_ent.item()
        }


class CausalOGCFLoss(nn.Module):
    """Baseline-compatible objective for OGCF counterfactual training.

    The previous triple model replaced OGCF cross-entropy with an evidential
    objective and evaluated normalized softplus evidence.  That changed both
    optimization and prediction semantics, so an ablation could not attribute
    a difference to Graph/Causal modules.  This loss retains OGCF's logits and
    classification objective, then adds a counterfactual true-class ranking
    term and a weak factual/do consistency constraint.
    """

    def __init__(self, lambda_causal=0.1, probability_margin=0.01,
                 consistency_weight=0.05, factual_weight=0.5,
                 map_weight=5e-5, kappa_entropy=0.005,
                 causal_start_epoch=0, causal_warmup_epochs=3,
                 focal_gamma=0.0):
        super().__init__()
        self.lambda_causal = float(lambda_causal)
        self.probability_margin = float(probability_margin)
        self.consistency_weight = float(consistency_weight)
        self.factual_weight = float(factual_weight)
        self.map_weight = float(map_weight)
        self.kappa_entropy = float(kappa_entropy)
        self.causal_start_epoch = int(causal_start_epoch)
        self.causal_warmup_epochs = int(causal_warmup_epochs)
        self.focal_gamma = float(focal_gamma)

    def _classification_loss(self, logits, labels):
        per_sample = F.cross_entropy(logits, labels, reduction="none")
        if self.focal_gamma > 0:
            true_probability = torch.softmax(logits, dim=1).gather(
                1, labels.view(-1, 1)
            ).squeeze(1)
            per_sample = (
                (1.0 - true_probability).clamp(min=0.0).pow(self.focal_gamma)
                * per_sample
            )
        return per_sample.mean()

    def effective_causal_weight(self, epoch):
        if epoch < self.causal_start_epoch:
            return 0.0
        if self.causal_warmup_epochs == 0:
            return self.lambda_causal
        progress = min(
            1.0,
            max(
                0.0,
                (epoch - self.causal_start_epoch + 1)
                / float(self.causal_warmup_epochs),
            ),
        )
        return self.lambda_causal * progress

    def forward(self, logits_factual, logits_do, kappa, saliency_map,
                labels, epoch):
        l_do = self._classification_loss(logits_do, labels)
        l_factual = self._classification_loss(logits_factual, labels)

        p_factual = torch.softmax(logits_factual, dim=1)
        p_do = torch.softmax(logits_do, dim=1)
        label_index = labels.view(-1, 1)
        p_true_factual = p_factual.gather(1, label_index)
        p_true_do = p_do.gather(1, label_index)
        l_causal = torch.clamp(
            p_true_factual - p_true_do + self.probability_margin,
            min=0.0,
        ).mean()
        l_consistency = F.mse_loss(p_do, p_factual)
        lambda_effective = self.effective_causal_weight(epoch)

        if saliency_map is not None:
            l_map = torch.mean(
                LA.norm(
                    saliency_map.view(
                        saliency_map.shape[0], saliency_map.shape[1], -1
                    ),
                    ord=1,
                    dim=2,
                )
            )
        else:
            l_map = torch.zeros((), device=logits_do.device)

        if kappa is not None:
            eps = 1e-8
            kappa_entropy = -(
                kappa * torch.log(kappa + eps)
                + (1.0 - kappa) * torch.log(1.0 - kappa + eps)
            ).mean()
        else:
            kappa_entropy = torch.zeros((), device=logits_do.device)

        loss_total = (
            l_do
            + self.factual_weight * l_factual
            + lambda_effective * (
                l_causal + self.consistency_weight * l_consistency
            )
            + self.map_weight * l_map
            + self.kappa_entropy * kappa_entropy
        )
        return loss_total, {
            "l_edl": l_do.item(),
            "l_factual": l_factual.item(),
            "l_causal": l_causal.item(),
            "l_consistency": l_consistency.item(),
            "lambda_causal_effective": lambda_effective,
            "l_map": l_map.item(),
            "l_map_weighted": (self.map_weight * l_map).item(),
            "l_kappa_entropy": (self.kappa_entropy * kappa_entropy).item(),
        }
