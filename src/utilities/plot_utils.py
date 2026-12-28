# — coding: utf-8 –
import random
import numpy as np
import matplotlib.pyplot as plt
import os
import torch


def set_seed(seed, deterministic=True):
    # 固定随机种子
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def plot_training_curves(train_losses, val_aucs, save_dir, exp_name):
    """
    绘制 Loss 下降曲线和 AUC 上升曲线 (双轴图)
    """
    epochs = range(1, len(train_losses) + 1)

    fig, ax1 = plt.subplots(figsize=(10, 6))

    # 绘制 Loss (左轴，红色)
    color = 'tab:red'
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Training Loss', color=color)
    ax1.plot(epochs, train_losses, color=color, label='Train Loss', linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.5)

    # 实例化共享 x 轴的第二个轴
    ax2 = ax1.twinx()

    # 绘制 AUC (右轴，蓝色)
    color = 'tab:blue'
    ax2.set_ylabel('Validation AUC', color=color)
    ax2.plot(epochs, val_aucs, color=color, label='Val AUC', linewidth=2, linestyle='-')
    ax2.tick_params(axis='y', labelcolor=color)

    # 标题
    plt.title(f'Training Progress: {exp_name}')

    # 保存
    save_path = os.path.join(save_dir, f'train_curve.png')
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Curve saved to {save_path}")
