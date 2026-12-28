# — coding: utf-8 –
import json
import os
import re
import sys

# 离线模式：不从 HuggingFace 下载，只用本地缓存
if "HF_HUB_OFFLINE" not in os.environ:
    os.environ["HF_HUB_OFFLINE"] = "1"
if "TRANSFORMERS_OFFLINE" not in os.environ:
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATALOADER_DIR = os.environ.get("CLEAR_MAMMO_CSV_ROOT", os.path.join(PROJECT_ROOT, "dataloader"))

sys.path.append(PROJECT_ROOT)

import argparse
import copy
import numpy as np
import torch
import torch.nn.functional as F

import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader, default_collate
from sklearn.metrics import (accuracy_score, average_precision_score, roc_auc_score,
                             f1_score, roc_curve, confusion_matrix)

from dataloader.dataloader import INBreastPatientDataset
from src.utilities.plot_utils import plot_training_curves, set_seed


MODEL_REGISTRY = {}


def register_model(name):
    def decorator(cls):
        MODEL_REGISTRY[name] = cls
        return cls
    return decorator


def get_model(name):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name]


class TrainerConfig:
    def __init__(
        self,
        model_name: str,
        dataset_name: str,
        csv_path: str,
        save_dir: str,
        gmic_weights: str = None,
        epochs: int = 50,
        batch_size: int = 4,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-4,
        vis_dim: int = 640,
        txt_dim: int = 256,
        num_classes: int = 2,
        gradient_accumulation_steps: int = 1,
        scheduler_type: str = "cosine",
        loss_type: str = "evidence",
        use_ddp: bool = False,
        freeze_conflict_net_epochs: int = 0,
        freeze_visual_backbone: bool = False,
        freeze_visual_backbone_epochs: int = 0,
        train_ratio: float = 0.9,
        seed: int = 42,
        num_workers: int = 4,
        **kwargs
    ):
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.csv_path = csv_path
        self.save_dir = save_dir
        self.gmic_weights = gmic_weights
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.vis_dim = vis_dim
        self.txt_dim = txt_dim
        self.num_classes = num_classes
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.scheduler_type = scheduler_type
        self.loss_type = loss_type
        self.use_ddp = use_ddp
        self.freeze_conflict_net_epochs = freeze_conflict_net_epochs
        self.freeze_visual_backbone = freeze_visual_backbone
        self.freeze_visual_backbone_epochs = freeze_visual_backbone_epochs
        self.train_ratio = train_ratio
        self.seed = seed
        self.num_workers = num_workers
        self.extra = kwargs


def _dataset_csv_path(dataset_name: str, fallback_path: str) -> str:
    csv_names = {
        "inbreast": "INBreast.csv",
        "vindr": "Vindr_mammo_all.csv",  # Full 4,999-patient cohort
        "cdd": "cdd_cesm.csv",
    }
    csv_name = csv_names.get(dataset_name.lower())
    if not csv_name:
        return fallback_path

    project_csv = os.path.join(DATALOADER_DIR, csv_name)
    if os.path.exists(project_csv):
        return project_csv

    if os.name != "nt" and fallback_path and re.match(r"^[A-Za-z]:\\", fallback_path):
        return project_csv

    return fallback_path


def _optional_weight_path(fallback_path: str):
    env_path = os.environ.get("CLEAR_MAMMO_GMIC_WEIGHTS")
    if env_path:
        env_path = os.path.abspath(os.path.expanduser(env_path))
        if not os.path.isfile(env_path):
            raise FileNotFoundError(
                f"CLEAR_MAMMO_GMIC_WEIGHTS does not exist: {env_path}"
            )
        return env_path
    if fallback_path and os.path.exists(fallback_path):
        return fallback_path
    return None


def _normalize_preset_paths(presets):
    for cfg in presets.values():
        cfg.csv_path = _dataset_csv_path(cfg.dataset_name, cfg.csv_path)
        cfg.gmic_weights = _optional_weight_path(cfg.gmic_weights)
    return presets


PRESET_CONFIGS = {
    "rcmammo_inbreast": TrainerConfig(
        model_name="rcmammo",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_inbreast",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=5e-5,
        weight_decay=1e-4,
        vis_dim=640,
        freeze_visual_backbone=False,
        train_ratio=0.85,
    ),
    "rcmammo_cdd": TrainerConfig(
        model_name="rcmammo",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_cdd_1",
        epochs=50,
        batch_size=2,
        vis_dim=640,
    ),
    "rca_inbreast": TrainerConfig(
        model_name="rca",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCA_inbreast",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=2,
        vis_dim=640,
        learning_rate=1e-5,
        freeze_conflict_net_epochs=10,  # 前 10 个 epoch 冻结 conflict_net
    ),
    "rca_cdd": TrainerConfig(
        model_name="rca",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCA_cdd",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=2,
        vis_dim=640,
        learning_rate=1e-5,
        freeze_conflict_net_epochs=10,
    ),
    "rca_vindr": TrainerConfig(
        model_name="rca",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCA_vindr",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=2,
        vis_dim=640,
        learning_rate=1e-5,
        freeze_conflict_net_epochs=10,
        train_ratio=0.85,
    ),
    "rca_graph_inbreast": TrainerConfig(
        model_name="rca_graph", dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/RCML_RCA_Graph_inbreast",
        epochs=50, batch_size=2, gradient_accumulation_steps=4,
        learning_rate=5e-5, weight_decay=1e-4, vis_dim=640,
        freeze_visual_backbone=False, train_ratio=0.85,
        gat_hidden_dim=64, gat_dropout=0.3, early_stopping_patience=15,
    ),
    "rca_causal_inbreast": TrainerConfig(
        model_name="rca_causal", dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/RCML_RCA_Causal_inbreast",
        epochs=50, batch_size=2, gradient_accumulation_steps=4,
        learning_rate=1e-4, weight_decay=5e-5, vis_dim=640,
        freeze_visual_backbone=False, train_ratio=0.85,
        lambda_causal=0.5, causal_margin=0.05, map_weight=5e-5, warmup_epochs=5,
        early_stopping_patience=15,
    ),
    "rca_causal_graph_inbreast": TrainerConfig(
        model_name="rca_causal_graph", dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/RCML_RCA_CausalGraph_inbreast",
        epochs=50, batch_size=2, gradient_accumulation_steps=4,
        learning_rate=1e-4, weight_decay=5e-5, vis_dim=640,
        freeze_visual_backbone=False, train_ratio=0.85,
        gat_hidden_dim=64, gat_dropout=0.3,
        lambda_causal=0.5, causal_margin=0.05, map_weight=5e-5, warmup_epochs=5,
        early_stopping_patience=15,
    ),
    "rca_graph_vindr": TrainerConfig(
        model_name="rca_graph", dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/RCML_RCA_Graph_vindr",
        epochs=50, batch_size=2, gradient_accumulation_steps=4,
        learning_rate=1e-4, weight_decay=5e-5, vis_dim=640,
        freeze_visual_backbone=False, train_ratio=0.85,
        warmup_epochs=5,
    ),
    "rca_causal_vindr": TrainerConfig(
        model_name="rca_causal", dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/RCML_RCA_Causal_vindr",
        epochs=50, batch_size=2, gradient_accumulation_steps=4,
        learning_rate=1e-4, weight_decay=5e-5, vis_dim=640,
        freeze_visual_backbone=False, train_ratio=0.85,
        lambda_causal=0.5, causal_margin=0.05, warmup_epochs=5,
    ),
    "rca_causal_graph_vindr": TrainerConfig(
        model_name="rca_causal_graph", dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/RCML_RCA_CausalGraph_vindr",
        epochs=50, batch_size=2, gradient_accumulation_steps=4,
        learning_rate=1e-4, weight_decay=5e-5, vis_dim=640,
        freeze_visual_backbone=False, train_ratio=0.85,
        lambda_causal=0.5, causal_margin=0.05, warmup_epochs=5,
    ),
    "concat_cdd": TrainerConfig(
        model_name="concat",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/Mammo_Concat_cdd",
        epochs=50,
        batch_size=4,
        vis_dim=640,
    ),
    "concat_vindr": TrainerConfig(
        model_name="concat",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/Mammo_Concat_vindr",
        epochs=50,
        batch_size=4,
        vis_dim=640,
        train_ratio=0.85,
    ),
    "attention_cdd": TrainerConfig(
        model_name="attention",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/Mammo_Attention_cdd",
        epochs=50,
        batch_size=4,
        vis_dim=640,
    ),
    "attention_vindr": TrainerConfig(
        model_name="attention",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/Mammo_Attention_vindr",
        epochs=50,
        batch_size=4,
        vis_dim=640,
        train_ratio=0.85,
    ),
    "baseline_cdd": TrainerConfig(
        model_name="baseline",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/Mammo_Baseline_cdd",
        epochs=50,
        batch_size=2,
        vis_dim=640,
    ),
    "baseline_inbreast": TrainerConfig(
        model_name="baseline",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/Mammo_Baseline_inbreast",
        epochs=50,
        batch_size=2,
        vis_dim=640,
    ),
    "baseline_vindr": TrainerConfig(
        model_name="baseline",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/Mammo_Baseline_vindr",
        epochs=50,
        batch_size=2,
        vis_dim=640,
        train_ratio=0.85,
    ),
    "resnet18_cdd": TrainerConfig(
        model_name="resnet18",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        save_dir=r"./checkpoints/ResNet18_v1_cdd",
        epochs=50,
        batch_size=2,
        vis_dim=512,
    ),
    "resnet18_inbreast": TrainerConfig(
        model_name="resnet18",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        save_dir=r"./checkpoints/ResNet18_v1_inbreast",
        epochs=50,
        batch_size=2,
        vis_dim=512,
    ),
    "resnet18_vindr": TrainerConfig(
        model_name="resnet18",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        save_dir=r"./checkpoints/ResNet18_v1_vindr",
        epochs=50,
        batch_size=4,
        vis_dim=512,
        train_ratio=0.85,
    ),
    "ogcf_inbreast": TrainerConfig(
        model_name="ogcf",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/GatedOGCF_inbreast",
        epochs=30,
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=5e-5,
        weight_decay=1e-4,
        vis_dim=640,
        freeze_visual_backbone=False,
        train_ratio=0.85,
        map_weight=3e-4,
        kappa_entropy=0.01,
    ),
    "ogcf_vindr": TrainerConfig(
        model_name="ogcf",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/GatedOGCF_vindr",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        weight_decay=5e-5,
        vis_dim=640,
        freeze_visual_backbone=False,
        train_ratio=0.85,
        ogcf_dropout=0.15,
    ),
    "ogcf_cdd": TrainerConfig(
        model_name="ogcf",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/GatedOGCF_cdd",
        epochs=80,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        weight_decay=5e-5,
        vis_dim=640,
        freeze_visual_backbone=True,
        freeze_visual_backbone_epochs=5,
        train_ratio=0.85,
    ),
    "ogcf_causal_inbreast": TrainerConfig(
        model_name="ogcf_causal",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/GatedOGCF_Causal_inbreast",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,
        weight_decay=5e-5,
        vis_dim=640,
        freeze_visual_backbone=False,
        train_ratio=0.85,
        lambda_causal=0.5,
        causal_margin=0.05,
        map_weight=5e-5,
        warmup_epochs=5,
        ogcf_dropout=0.15,
    ),
    "ogcf_causal_vindr": TrainerConfig(
        model_name="ogcf_causal",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/GatedOGCF_Causal_vindr",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        vis_dim=640,
        train_ratio=0.85,
        lambda_causal=0.5,
        causal_margin=0.05,
        warmup_epochs=5,
        ogcf_dropout=0.15,
    ),
    "ogcf_causal_graph_inbreast": TrainerConfig(
        model_name="ogcf_causal_graph",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/GatedOGCF_CausalGraph_inbreast_v2",  # v2: corrected report text
        epochs=80,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        weight_decay=5e-5,
        vis_dim=640,
        freeze_visual_backbone=False,
        freeze_visual_backbone_epochs=0,
        train_ratio=0.85,
        gat_hidden_dim=64,
        gat_dropout=0.15,
        lambda_causal=0.15,
        causal_margin=0.05,
        map_weight=5e-5,
        warmup_epochs=5,
        causal_objective="label_aware",
        probability_margin=0.01,
        uncertainty_weight=0.25,
        consistency_weight=0.05,
        causal_start_epoch=2,
        causal_warmup_epochs=8,
        factual_weight=0.5,
        report_corruption_prob=0.2,
        report_corruption_max_changes=2,
        early_stopping_patience=15,
        backbone_lr_ratio=0.03,
        ogcf_beta_init=0.2,
        graph_gate_init=0.1,
        causal_gate_init=0.2,
        causal_max_strength=0.5,
        causal_subspace_rank=8,
        split_mode="csv",
        positive_sampling_fraction=0.35,
    ),
    "ogcf_causal_graph_vindr": TrainerConfig(
        model_name="ogcf_causal_graph",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/GatedOGCF_CausalGraph_vindr_v3",  # v3: new dataset version
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        weight_decay=1e-4,
        vis_dim=640,
        freeze_visual_backbone=True,
        freeze_visual_backbone_epochs=5,
        train_ratio=0.85,
        gat_hidden_dim=64,
        gat_dropout=0.15,
        lambda_causal=0.15,
        causal_margin=0.05,
        map_weight=5e-5,
        warmup_epochs=5,
        causal_objective="label_aware",
        probability_margin=0.01,
        uncertainty_weight=0.25,
        consistency_weight=0.05,
        causal_start_epoch=2,
        causal_warmup_epochs=8,
        factual_weight=0.5,
        report_corruption_prob=0.2,
        report_corruption_max_changes=2,
        early_stopping_patience=12,
        backbone_lr_ratio=0.03,
        ogcf_beta_init=0.2,
        graph_gate_init=0.1,
        causal_gate_init=0.2,
        causal_max_strength=0.5,
        causal_subspace_rank=8,
        split_mode="csv",
    ),
    "rcmammo_causal_inbreast": TrainerConfig(
        model_name="rcmammo_causal",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_Causal_inbreast",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        weight_decay=5e-5,
        vis_dim=640,
        freeze_visual_backbone=False,
        train_ratio=0.85,
        lambda_causal=0.5,
        causal_margin=0.05,
        map_weight=5e-5,
        warmup_epochs=5,
    ),
    "rcmammo_causal_cdd": TrainerConfig(
        model_name="rcmammo_causal",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_Causal_cdd",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        vis_dim=640,
        lambda_causal=0.5,
        causal_margin=0.05,
        warmup_epochs=5,
    ),
    "rcmammo_causal_vindr": TrainerConfig(
        model_name="rcmammo_causal",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_Causal_vindr",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        weight_decay=1e-4,
        vis_dim=640,
        freeze_visual_backbone=False,
        train_ratio=0.85,
        lambda_causal=0.5,
        causal_margin=0.05,
        warmup_epochs=5,
    ),
    "rcmammo_graph_inbreast": TrainerConfig(
        model_name="rcmammo_graph",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_Graph_inbreast",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=5e-5,
        weight_decay=1e-4,
        vis_dim=640,
        freeze_visual_backbone=False,
        train_ratio=0.85,
        gat_hidden_dim=64,
        gat_dropout=0.3,
    ),
    "rcmammo_graph_cdd": TrainerConfig(
        model_name="rcmammo_graph",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_Graph_cdd",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=2,
        vis_dim=640,
    ),
    "rcmammo_causal_graph_inbreast": TrainerConfig(
        model_name="rcmammo_causal_graph",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_CausalGraph_inbreast",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        weight_decay=5e-5,
        vis_dim=640,
        freeze_visual_backbone=False,
        train_ratio=0.85,
        gat_hidden_dim=64,
        gat_dropout=0.3,
        lambda_causal=0.5,
        causal_margin=0.05,
        map_weight=5e-5,
        warmup_epochs=5,
    ),
    "rcmammo_causal_graph_cdd": TrainerConfig(
        model_name="rcmammo_causal_graph",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_CausalGraph_cdd",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        vis_dim=640,
        lambda_causal=0.5,
        causal_margin=0.05,
        warmup_epochs=5,
    ),
    "rcmammo_causal_graph_vindr": TrainerConfig(
        model_name="rcmammo_causal_graph",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_CausalGraph_vindr",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        weight_decay=1e-4,
        vis_dim=640,
        freeze_visual_backbone=False,
        train_ratio=0.85,
        lambda_causal=0.5,
        causal_margin=0.05,
        warmup_epochs=5,
    ),
    "ogcf_graph_inbreast": TrainerConfig(
        model_name="ogcf_graph",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/GatedOGCF_Graph_inbreast",
        epochs=30,
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=1e-4,
        weight_decay=1e-4,
        vis_dim=640,
        freeze_visual_backbone=False,
        freeze_visual_backbone_epochs=0,
        train_ratio=0.85,
        map_weight=5e-5,
        kappa_entropy=0.08,
        gat_hidden_dim=64,
        gat_dropout=0.3,
        ogcf_dropout=0.3,
        warmup_epochs=5,
    ),
    "ogcf_graph_cdd": TrainerConfig(
        model_name="ogcf_graph",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/GatedOGCF_Graph_cdd",
        epochs=80,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        weight_decay=5e-5,
        vis_dim=640,
        freeze_visual_backbone=True,
        freeze_visual_backbone_epochs=5,
        train_ratio=0.85,
        map_weight=1e-4,
        kappa_entropy=0.01,
    ),
    "text_only_inbreast": TrainerConfig(
        model_name="text_only",
        dataset_name="inbreast",
        csv_path=os.path.join(DATALOADER_DIR, "INBreast.csv"),
        save_dir=r"./checkpoints/Mammo_TextOnly_inbreast",
        epochs=50,
        batch_size=16,
        vis_dim=512,
        loss_type="ce",
    ),
    "text_only_cdd": TrainerConfig(
        model_name="text_only",
        dataset_name="cdd",
        csv_path=os.path.join(DATALOADER_DIR, "cdd_cesm.csv"),
        save_dir=r"./checkpoints/Mammo_TextOnly_cdd",
        epochs=50,
        batch_size=16,
        vis_dim=512,
        loss_type="ce",
    ),
    "text_only_vindr": TrainerConfig(
        model_name="text_only",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        save_dir=r"./checkpoints/Mammo_TextOnly_vindr",
        epochs=50,
        batch_size=16,
        vis_dim=512,
        loss_type="ce",
        train_ratio=0.85,
    ),
    "rcmammo_vindr": TrainerConfig(
        model_name="rcmammo",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_vindr",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=5e-5,
        weight_decay=1e-4,
        vis_dim=640,
        freeze_visual_backbone=False,
        train_ratio=0.85,
    ),
    "rcmammo_graph_vindr": TrainerConfig(
        model_name="rcmammo_graph",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/MammoRCML_Graph_vindr",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=5e-5,
        weight_decay=1e-4,
        vis_dim=640,
        freeze_visual_backbone=False,
        train_ratio=0.85,
    ),
    "ogcf_graph_vindr": TrainerConfig(
        model_name="ogcf_graph",
        dataset_name="vindr",
        csv_path=os.path.join(DATALOADER_DIR, "Vindr_mammo_all.csv"),
        gmic_weights=None,
        save_dir=r"./checkpoints/GatedOGCF_Graph_vindr",
        epochs=50,
        batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=1e-4,
        weight_decay=1e-4,
        vis_dim=640,
        freeze_visual_backbone=False,
        freeze_visual_backbone_epochs=0,
        train_ratio=0.85,
        map_weight=5e-5,
        kappa_entropy=0.03,
    ),
}


def _register_formal_module_ablation_presets():
    """Create clean RCML/RCA module ablations from family baselines.

    The historical Graph/Causal presets also changed optimizer and freezing
    settings, which confounds a module ablation. These formal presets clone
    the matching dataset baseline and change only the model variant plus the
    parameters required by the added module.
    """
    graph_options = {"gat_hidden_dim": 64, "gat_dropout": 0.3}
    causal_options = {
        "lambda_causal": 0.5,
        "causal_margin": 0.05,
        "map_weight": 5e-5,
        "warmup_epochs": 5,
    }
    variants = {
        "graph": graph_options,
        "causal": causal_options,
        "causal_graph": {**graph_options, **causal_options},
    }
    for family in ("rcmammo", "rca"):
        for dataset in ("vindr", "inbreast"):
            baseline = PRESET_CONFIGS[f"{family}_{dataset}"]
            for suffix, module_options in variants.items():
                config = copy.deepcopy(baseline)
                config.model_name = f"{family}_{suffix}"
                config.save_dir = f"./checkpoints/formal_{family}_{suffix}_{dataset}"
                config.extra = {**config.extra, **module_options}
                PRESET_CONFIGS[f"{family}_{suffix}_formal_{dataset}"] = config


_register_formal_module_ablation_presets()

PRESET_CONFIGS = _normalize_preset_paths(PRESET_CONFIGS)


def create_model(config: TrainerConfig, device):
    model_cls = get_model(config.model_name)
    return model_cls(config, device)


GRAPH_NEW_MODULE_PREFIXES = (
    "graph_module.",
    "graph_pool_proj.",
    "graph_pool_score.",
    "graph_conflict_temperature",
    "graph_gate.",
    "graph_logit_head.",
)

CAUSAL_NEW_MODULE_PREFIXES = (
    "causal_proj_v.",
    "causal_proj_t.",
    "causal_proj_t_back.",
    "causal_subspace.",
    "causal_strength_gate.",
    "causal_logit_head.",
)

CLEAR_NEW_MODULE_PREFIXES = (
    *GRAPH_NEW_MODULE_PREFIXES,
    *CAUSAL_NEW_MODULE_PREFIXES,
)


def warmstart_scope_allows(name, scope):
    """Return whether *name* is intentionally loaded for a warm-start scope."""
    if scope == "all":
        return True
    if scope == "graph":
        return not name.startswith(CAUSAL_NEW_MODULE_PREFIXES)
    if scope == "causal":
        return not name.startswith(GRAPH_NEW_MODULE_PREFIXES)
    if scope == "shared":
        return not name.startswith(CLEAR_NEW_MODULE_PREFIXES)
    raise ValueError(f"unknown warm-start scope: {scope}")


def load_warmstart_checkpoint(model, checkpoint_path, device, scope="shared"):
    """Load every shape-compatible tensor from a trained CLEAR-Mammo model."""
    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    if "model_state_dict" in checkpoint:
        source_state = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        source_state = checkpoint["state_dict"]
    else:
        source_state = checkpoint

    target_state = model.state_dict()
    matched = {}
    skipped_shape = []
    for name, value in source_state.items():
        clean_name = name.removeprefix("module.")
        if not warmstart_scope_allows(clean_name, scope):
            continue
        if clean_name not in target_state:
            continue
        if target_state[clean_name].shape != value.shape:
            skipped_shape.append(clean_name)
            continue
        matched[clean_name] = value
    if not matched:
        raise ValueError(
            f"warm-start checkpoint has no compatible model tensors: "
            f"{checkpoint_path}"
        )
    message = model.load_state_dict(matched, strict=False)
    scope_label = {
        "shared": "shared OGCF only",
        "graph": "shared OGCF + Graph",
        "causal": "shared OGCF + Causal",
        "all": "all compatible modules",
    }[scope]
    print(f">>> Warm-start checkpoint ({scope_label}): {checkpoint_path}")
    print(
        f">>> Warm-start loaded {len(matched)}/{len(target_state)} target tensors; "
        f"new_or_missing={len(message.missing_keys)}, "
        f"shape_mismatch={len(skipped_shape)}"
    )
    return len(matched)


def file_fingerprint(path):
    """Return a reproducible identity for an experiment input file."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": os.path.abspath(path),
        "size_bytes": os.path.getsize(path),
        "sha256": digest.hexdigest(),
    }


@register_model("rcmammo")
def create_rcmammo(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.RCML import RCML
    from src.models.CLEAR_Mammo import Integrated_Mammo_RCML
    from src.function.rcml_loss import IntegratedEvidenceLoss

    gmic_config = {
        "device_type": "gpu",
        "gpu_number": 0,
        "crop_shape": (224, 224),
        "use_gated_saliency": True,
        "multi_view_fusion_type": "gated",
        "use_alignment": False
    }

    visual_net = GMIC_MultiView_Wrapper(
        config=gmic_config,
        num_classes=config.num_classes,
        input_feature_dim=config.vis_dim
    )

    rcml_net = RCML(
        num_views=2,
        dims=[[config.vis_dim, 256], [config.txt_dim, 256]],
        num_classes=config.num_classes
    )

    model = Integrated_Mammo_RCML(
        visual_net, rcml_net,
        text_dim=config.txt_dim,
        visual_dim=config.vis_dim,
        freeze_clip=True,
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_visual_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    criterion = IntegratedEvidenceLoss(num_classes=config.num_classes).to(device)
    return model, criterion


@register_model("rcmammo_causal")
def create_rcmammo_causal(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.RCML import RCML
    from src.models.CLEAR_Mammo import Integrated_Mammo_RCML
    from src.function.rcml_loss import CausalEvidentialLoss

    gmic_config = {
        "device_type": "gpu",
        "gpu_number": 0,
        "crop_shape": (224, 224),
        "use_gated_saliency": True,
        "multi_view_fusion_type": "gated",
        "use_alignment": False
    }

    visual_net = GMIC_MultiView_Wrapper(
        config=gmic_config,
        num_classes=config.num_classes,
        input_feature_dim=config.vis_dim
    )

    rcml_net = RCML(
        num_views=2,
        dims=[[config.vis_dim, 256], [config.txt_dim, 256]],
        num_classes=config.num_classes
    )

    model = Integrated_Mammo_RCML(
        visual_net, rcml_net,
        text_dim=config.txt_dim,
        visual_dim=config.vis_dim,
        freeze_clip=True,
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_visual_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    lambda_causal = config.extra.get("lambda_causal", 0.5)
    causal_margin = config.extra.get("causal_margin", 0.05)
    map_weight = config.extra.get("map_weight", 1e-4)
    criterion = CausalEvidentialLoss(
        num_classes=config.num_classes,
        lambda_causal=lambda_causal,
        margin=causal_margin,
        map_weight=map_weight,
        factual_weight=config.extra.get("factual_weight", 0.25),
        causal_objective=config.extra.get("causal_objective", "uncertainty"),
        probability_margin=config.extra.get("probability_margin", 0.0),
        uncertainty_weight=config.extra.get("uncertainty_weight", 0.25),
        consistency_weight=config.extra.get("consistency_weight", 0.0),
        causal_start_epoch=config.extra.get("causal_start_epoch", 0),
        causal_warmup_epochs=config.extra.get("causal_warmup_epochs", 0),
    ).to(device)
    return model, criterion


@register_model("rca")
def create_rca(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.RCML import RCA
    from src.models.CLEAR_Mammo import Integrated_Mammo_RCML
    from src.function.rcml_loss import IntegratedEvidenceLoss

    gmic_config = {
        "device_type": "gpu",
        "gpu_number": 0,
        "crop_shape": (224, 224),
        "use_gated_saliency": True,
        "multi_view_fusion_type": "gated",
        "use_alignment": False
    }

    visual_net = GMIC_MultiView_Wrapper(
        config=gmic_config,
        num_classes=config.num_classes,
        input_feature_dim=config.vis_dim
    )

    rca_net = RCA(
        num_views=2,
        dims=[[config.vis_dim, 256], [config.txt_dim, 256]],
        num_classes=config.num_classes,
        beta=0.9  # RCA 默认设置
    )

    model = Integrated_Mammo_RCML(
        visual_net, rca_net,
        text_dim=config.txt_dim,
        visual_dim=config.vis_dim,
        freeze_clip=True,
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
    ).to(device)

    model = model.to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_visual_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    criterion = IntegratedEvidenceLoss(num_classes=config.num_classes).to(device)
    return model, criterion


@register_model("rca_graph")
def create_rca_graph(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.RCML import RCA
    from src.models.CLEAR_Mammo import Integrated_Mammo_RCML_Graph
    from src.function.rcml_loss import IntegratedEvidenceLoss

    gmic_config = {
        "device_type": "gpu", "gpu_number": 0,
        "crop_shape": (224, 224), "use_gated_saliency": True,
        "multi_view_fusion_type": "gated", "use_alignment": False
    }
    visual_net = GMIC_MultiView_Wrapper(config=gmic_config, num_classes=config.num_classes,
                                         input_feature_dim=config.vis_dim)
    rca_net = RCA(num_views=2, dims=[[config.vis_dim, 256], [config.txt_dim, 256]],
                  num_classes=config.num_classes, beta=0.9)

    graph_gat_dim = config.extra.get("gat_hidden_dim", None)
    graph_dropout = config.extra.get("gat_dropout", 0.4)
    model = Integrated_Mammo_RCML_Graph(
        visual_net, rca_net, text_dim=config.txt_dim, visual_dim=config.vis_dim,
        freeze_clip=True, gat_hidden_dim=graph_gat_dim,
        gat_dropout=graph_dropout, graph_pool_dropout=graph_dropout,
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try: model.load_visual_weights(config.gmic_weights, device)
        except Exception as e: print(f"Warning: Failed to load GMIC weights: {e}")

    criterion = IntegratedEvidenceLoss(num_classes=config.num_classes).to(device)
    return model, criterion


@register_model("rca_causal")
def create_rca_causal(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.RCML import RCA
    from src.models.CLEAR_Mammo import Integrated_Mammo_RCML
    from src.function.rcml_loss import CausalEvidentialLoss

    gmic_config = {
        "device_type": "gpu", "gpu_number": 0,
        "crop_shape": (224, 224), "use_gated_saliency": True,
        "multi_view_fusion_type": "gated", "use_alignment": False
    }
    visual_net = GMIC_MultiView_Wrapper(config=gmic_config, num_classes=config.num_classes,
                                         input_feature_dim=config.vis_dim)
    rca_net = RCA(num_views=2, dims=[[config.vis_dim, 256], [config.txt_dim, 256]],
                  num_classes=config.num_classes, beta=0.9)

    model = Integrated_Mammo_RCML(
        visual_net, rca_net, text_dim=config.txt_dim,
        visual_dim=config.vis_dim, freeze_clip=True,
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try: model.load_visual_weights(config.gmic_weights, device)
        except Exception as e: print(f"Warning: Failed to load GMIC weights: {e}")

    lambda_causal = config.extra.get("lambda_causal", 0.5)
    causal_margin = config.extra.get("causal_margin", 0.05)
    map_weight = config.extra.get("map_weight", 5e-5)
    criterion = CausalEvidentialLoss(num_classes=config.num_classes, lambda_causal=lambda_causal,
                                      margin=causal_margin, map_weight=map_weight).to(device)
    return model, criterion


@register_model("rca_causal_graph")
def create_rca_causal_graph(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.RCML import RCA
    from src.models.CLEAR_Mammo import Integrated_Mammo_RCML_Graph
    from src.function.rcml_loss import CausalEvidentialLoss

    gmic_config = {
        "device_type": "gpu", "gpu_number": 0,
        "crop_shape": (224, 224), "use_gated_saliency": True,
        "multi_view_fusion_type": "gated", "use_alignment": False
    }
    visual_net = GMIC_MultiView_Wrapper(config=gmic_config, num_classes=config.num_classes,
                                         input_feature_dim=config.vis_dim)
    rca_net = RCA(num_views=2, dims=[[config.vis_dim, 256], [config.txt_dim, 256]],
                  num_classes=config.num_classes, beta=0.9)

    graph_gat_dim = config.extra.get("gat_hidden_dim", None)
    graph_dropout = config.extra.get("gat_dropout", 0.4)
    model = Integrated_Mammo_RCML_Graph(
        visual_net, rca_net, text_dim=config.txt_dim, visual_dim=config.vis_dim,
        freeze_clip=True, gat_hidden_dim=graph_gat_dim,
        gat_dropout=graph_dropout, graph_pool_dropout=graph_dropout,
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try: model.load_visual_weights(config.gmic_weights, device)
        except Exception as e: print(f"Warning: Failed to load GMIC weights: {e}")

    lambda_causal = config.extra.get("lambda_causal", 0.5)
    causal_margin = config.extra.get("causal_margin", 0.05)
    map_weight = config.extra.get("map_weight", 5e-5)
    criterion = CausalEvidentialLoss(num_classes=config.num_classes, lambda_causal=lambda_causal,
                                      margin=causal_margin, map_weight=map_weight).to(device)
    return model, criterion


@register_model("rcmammo_graph")
def create_rcmammo_graph(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.RCML import RCML
    from src.models.CLEAR_Mammo import Integrated_Mammo_RCML_Graph
    from src.function.rcml_loss import IntegratedEvidenceLoss

    gmic_config = {
        "device_type": "gpu",
        "gpu_number": 0,
        "crop_shape": (224, 224),
        "use_gated_saliency": True,
        "multi_view_fusion_type": "gated",
        "use_alignment": False
    }

    visual_net = GMIC_MultiView_Wrapper(
        config=gmic_config,
        num_classes=config.num_classes,
        input_feature_dim=config.vis_dim
    )

    rcml_net = RCML(
        num_views=2,
        dims=[[config.vis_dim, 256], [config.txt_dim, 256]],
        num_classes=config.num_classes
    )

    graph_gat_dim = config.extra.get("gat_hidden_dim", None)
    graph_dropout = config.extra.get("gat_dropout", 0.4)

    model = Integrated_Mammo_RCML_Graph(
        visual_net, rcml_net,
        text_dim=config.txt_dim,
        visual_dim=config.vis_dim,
        freeze_clip=True,
        gat_hidden_dim=graph_gat_dim,
        gat_dropout=graph_dropout,
        graph_pool_dropout=graph_dropout,
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_visual_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    criterion = IntegratedEvidenceLoss(num_classes=config.num_classes).to(device)
    return model, criterion


@register_model("rcmammo_causal_graph")
def create_rcmammo_causal_graph(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.RCML import RCML
    from src.models.CLEAR_Mammo import Integrated_Mammo_RCML_Graph
    from src.function.rcml_loss import CausalEvidentialLoss

    gmic_config = {
        "device_type": "gpu",
        "gpu_number": 0,
        "crop_shape": (224, 224),
        "use_gated_saliency": True,
        "multi_view_fusion_type": "gated",
        "use_alignment": False
    }

    visual_net = GMIC_MultiView_Wrapper(
        config=gmic_config,
        num_classes=config.num_classes,
        input_feature_dim=config.vis_dim
    )

    rcml_net = RCML(
        num_views=2,
        dims=[[config.vis_dim, 256], [config.txt_dim, 256]],
        num_classes=config.num_classes
    )

    graph_gat_dim = config.extra.get("gat_hidden_dim", None)
    graph_dropout = config.extra.get("gat_dropout", 0.4)

    model = Integrated_Mammo_RCML_Graph(
        visual_net, rcml_net,
        text_dim=config.txt_dim,
        visual_dim=config.vis_dim,
        freeze_clip=True,
        gat_hidden_dim=graph_gat_dim,
        gat_dropout=graph_dropout,
        graph_pool_dropout=graph_dropout,
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_visual_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    lambda_causal = config.extra.get("lambda_causal", 0.5)
    causal_margin = config.extra.get("causal_margin", 0.05)
    map_weight = config.extra.get("map_weight", 1e-4)
    criterion = CausalEvidentialLoss(
        num_classes=config.num_classes,
        lambda_causal=lambda_causal,
        margin=causal_margin,
        map_weight=map_weight,
    ).to(device)
    return model, criterion


@register_model("ogcf_graph")
def create_ogcf_graph(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.CLEAR_Mammo import Integrated_Mammo_OGCF_Graph
    from src.models.standard_fusion import GatedOGCFNet
    from src.function.rcml_loss import OGCFLoss

    gmic_config = {
        "device_type": "gpu",
        "gpu_number": 0,
        "crop_shape": (224, 224),
        "use_gated_saliency": True,
        "multi_view_fusion_type": "gated",
        "use_alignment": False
    }

    visual_net = GMIC_MultiView_Wrapper(
        config=gmic_config,
        num_classes=config.num_classes,
        input_feature_dim=config.vis_dim
    )

    ogcf_net = GatedOGCFNet(
        vis_dim=config.vis_dim,
        txt_dim=config.txt_dim,
        hidden_dim=256,
        gate_hidden_dim=128,
        dropout=config.extra.get("ogcf_dropout", 0.15)
    )

    graph_gat_dim = config.extra.get("gat_hidden_dim", None)
    graph_dropout = config.extra.get("gat_dropout", 0.4)

    model = Integrated_Mammo_OGCF_Graph(
        visual_net, ogcf_net,
        text_dim=config.txt_dim,
        visual_dim=config.vis_dim,
        freeze_clip=True,
        gat_hidden_dim=graph_gat_dim,
        gat_dropout=graph_dropout,
        graph_pool_dropout=graph_dropout,
        graph_gate_init=config.extra.get("graph_gate_init", 0.1),
        graph_max_strength=config.extra.get("graph_max_strength", 1.0),
        graph_logit_max_strength=config.extra.get(
            "graph_logit_max_strength", 0.0
        ),
        causal_logit_max_strength=config.extra.get(
            "causal_logit_max_strength", 0.0
        ),
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_visual_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    graph_map_weight = config.extra.get("map_weight", 1e-4)
    graph_kappa_entropy = config.extra.get("kappa_entropy", 0.01)
    criterion = OGCFLoss(
        map_weight=graph_map_weight,
        kappa_sparsity=0.0,
        kappa_entropy=graph_kappa_entropy
    ).to(device)
    return model, criterion


@register_model("ogcf_causal_graph")
def create_ogcf_causal_graph(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.CLEAR_Mammo import Integrated_Mammo_OGCF_Graph
    from src.models.standard_fusion import GatedOGCFNet
    from src.function.rcml_loss import CausalEvidentialLoss, CausalOGCFLoss

    gmic_config = {
        "device_type": "gpu", "gpu_number": 0,
        "crop_shape": (224, 224),
        "use_gated_saliency": True,
        "multi_view_fusion_type": config.extra.get(
            "multi_view_fusion_type", "gated"
        ),
        "use_alignment": False
    }

    visual_net = GMIC_MultiView_Wrapper(
        config=gmic_config,
        num_classes=config.num_classes,
        input_feature_dim=config.vis_dim
    )

    ogcf_net = GatedOGCFNet(
        vis_dim=config.vis_dim, txt_dim=config.txt_dim,
        hidden_dim=256, gate_hidden_dim=128,
        dropout=config.extra.get("ogcf_dropout", 0.15),
        initial_beta=config.extra.get("ogcf_beta_init", 0.2),
    )

    graph_gat_dim = config.extra.get("gat_hidden_dim", None)
    graph_dropout = config.extra.get("gat_dropout", 0.4)

    model = Integrated_Mammo_OGCF_Graph(
        visual_net, ogcf_net,
        text_dim=config.txt_dim,
        visual_dim=config.vis_dim,
        freeze_clip=True,
        gat_hidden_dim=graph_gat_dim,
        gat_dropout=graph_dropout,
        graph_pool_dropout=graph_dropout,
        graph_gate_init=config.extra.get("graph_gate_init", 0.1),
        causal_gate_init=config.extra.get("causal_gate_init", 0.2),
        graph_max_strength=config.extra.get("graph_max_strength", 1.0),
        causal_max_strength=config.extra.get("causal_max_strength", 0.5),
        graph_logit_max_strength=config.extra.get(
            "graph_logit_max_strength", 0.0
        ),
        causal_logit_max_strength=config.extra.get(
            "causal_logit_max_strength", 0.0
        ),
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
        unfreeze_clip_layers=config.extra.get("unfreeze_clip_layers", 0),
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_visual_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    lambda_causal = config.extra.get("lambda_causal", 0.5)
    causal_margin = config.extra.get("causal_margin", 0.05)
    map_weight = config.extra.get("map_weight", 5e-5)
    if config.extra.get("causal_loss_family", "edl") == "ogcf_ce":
        criterion = CausalOGCFLoss(
            lambda_causal=lambda_causal,
            probability_margin=config.extra.get("probability_margin", 0.01),
            consistency_weight=config.extra.get("consistency_weight", 0.05),
            factual_weight=config.extra.get("factual_weight", 0.5),
            map_weight=map_weight,
            kappa_entropy=config.extra.get("kappa_entropy", 0.005),
            causal_start_epoch=config.extra.get("causal_start_epoch", 0),
            causal_warmup_epochs=config.extra.get("causal_warmup_epochs", 3),
            focal_gamma=config.extra.get("focal_gamma", 0.0),
        ).to(device)
    else:
        criterion = CausalEvidentialLoss(
            num_classes=config.num_classes,
            lambda_causal=lambda_causal,
            margin=causal_margin,
            map_weight=map_weight,
            factual_weight=config.extra.get("factual_weight", 0.5),
            causal_objective=config.extra.get("causal_objective", "label_aware"),
            probability_margin=config.extra.get("probability_margin", 0.01),
            uncertainty_weight=config.extra.get("uncertainty_weight", 0.25),
            consistency_weight=config.extra.get("consistency_weight", 0.05),
            causal_start_epoch=config.extra.get("causal_start_epoch", 2),
            causal_warmup_epochs=config.extra.get("causal_warmup_epochs", 8),
            focal_gamma=config.extra.get("focal_gamma", 0.0),
        ).to(device)
    return model, criterion


@register_model("concat")
def create_concat(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.standard_fusion import Integrated_Mammo_Concat
    from src.function.rcml_loss import IntegratedAttentionLoss

    gmic_config = {"device_type": "gpu", "gpu_number": 0, "crop_shape": (224, 224)}

    visual_net = GMIC_MultiView_Wrapper(
        config=gmic_config,
        num_classes=config.num_classes,
        input_feature_dim=config.vis_dim
    )

    model = Integrated_Mammo_Concat(
        gmic_wrapper=visual_net,
        text_dim=config.txt_dim,
        visual_dim=config.vis_dim,
        freeze_clip=True
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_visual_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    criterion = IntegratedAttentionLoss(map_weight=1e-6).to(device)
    return model, criterion


@register_model("ogcf")
def create_ogcf(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.standard_fusion import Integrated_Mammo_GatedOGCF
    from src.function.rcml_loss import OGCFLoss

    gmic_config = {"device_type": "gpu", "gpu_number": 0, "crop_shape": (224, 224)}

    visual_net = GMIC_MultiView_Wrapper(
        config=gmic_config,
        num_classes=config.num_classes,
        input_feature_dim=config.vis_dim
    )

    model = Integrated_Mammo_GatedOGCF(
        gmic_wrapper=visual_net,
        text_dim=config.txt_dim,
        visual_dim=config.vis_dim,
        freeze_clip=True,
        gate_hidden_dim=128,
        dropout=config.extra.get("ogcf_dropout", 0.15),
        initial_beta=config.extra.get("ogcf_beta_init", 0.2),
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_visual_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    criterion = OGCFLoss(
        map_weight=config.extra.get("map_weight", 1e-4),
        kappa_sparsity=0.0,
        kappa_entropy=config.extra.get("kappa_entropy", 0.005)
    ).to(device)
    return model, criterion


@register_model("ogcf_causal")
def create_ogcf_causal(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.standard_fusion import Integrated_Mammo_GatedOGCF
    from src.function.rcml_loss import CausalEvidentialLoss, CausalOGCFLoss

    gmic_config = {"device_type": "gpu", "gpu_number": 0, "crop_shape": (224, 224)}

    visual_net = GMIC_MultiView_Wrapper(
        config=gmic_config,
        num_classes=config.num_classes,
        input_feature_dim=config.vis_dim
    )

    model = Integrated_Mammo_GatedOGCF(
        gmic_wrapper=visual_net,
        text_dim=config.txt_dim,
        visual_dim=config.vis_dim,
        freeze_clip=True,
        gate_hidden_dim=128,
        dropout=config.extra.get("ogcf_dropout", 0.15),
        initial_beta=config.extra.get("ogcf_beta_init", 0.2),
        causal_gate_init=config.extra.get("causal_gate_init", 0.2),
        causal_max_strength=config.extra.get("causal_max_strength", 0.5),
        causal_logit_max_strength=config.extra.get(
            "causal_logit_max_strength", 0.0
        ),
        causal_subspace_rank=config.extra.get("causal_subspace_rank", 8),
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_visual_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    lambda_causal = config.extra.get("lambda_causal", 0.5)
    causal_margin = config.extra.get("causal_margin", 0.05)
    map_weight = config.extra.get("map_weight", 5e-5)
    if config.extra.get("causal_loss_family", "edl") == "ogcf_ce":
        criterion = CausalOGCFLoss(
            lambda_causal=lambda_causal,
            probability_margin=config.extra.get("probability_margin", 0.01),
            consistency_weight=config.extra.get("consistency_weight", 0.05),
            factual_weight=config.extra.get("factual_weight", 0.5),
            map_weight=map_weight,
            kappa_entropy=config.extra.get("kappa_entropy", 0.005),
            causal_start_epoch=config.extra.get("causal_start_epoch", 0),
            causal_warmup_epochs=config.extra.get("causal_warmup_epochs", 3),
            focal_gamma=config.extra.get("focal_gamma", 0.0),
        ).to(device)
    else:
        criterion = CausalEvidentialLoss(
            num_classes=config.num_classes,
            lambda_causal=lambda_causal,
            margin=causal_margin,
            map_weight=map_weight,
            factual_weight=config.extra.get("factual_weight", 0.25),
            causal_objective=config.extra.get("causal_objective", "uncertainty"),
            probability_margin=config.extra.get("probability_margin", 0.0),
            uncertainty_weight=config.extra.get("uncertainty_weight", 0.25),
            consistency_weight=config.extra.get("consistency_weight", 0.0),
            causal_start_epoch=config.extra.get("causal_start_epoch", 0),
            causal_warmup_epochs=config.extra.get("causal_warmup_epochs", 0),
        ).to(device)
    return model, criterion


@register_model("attention")
def create_attention(config: TrainerConfig, device):
    from src.models.Gmic import GMIC_MultiView_Wrapper
    from src.models.standard_fusion import Integrated_Mammo_Attention
    from src.function.rcml_loss import IntegratedAttentionLoss

    gmic_config = {"device_type": "gpu", "gpu_number": 0, "crop_shape": (224, 224)}

    visual_net = GMIC_MultiView_Wrapper(
        config=gmic_config,
        num_classes=config.num_classes,
        input_feature_dim=config.vis_dim
    )

    model = Integrated_Mammo_Attention(
        gmic_wrapper=visual_net,
        text_dim=config.txt_dim,
        visual_dim=config.vis_dim,
        freeze_clip=True
    ).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_visual_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    criterion = IntegratedAttentionLoss(map_weight=1e-5).to(device)
    return model, criterion


@register_model("baseline")
def create_baseline(config: TrainerConfig, device):
    from src.models.Gmic import Mammo_Baseline
    from src.function.rcml_loss import EvidentialVisionLoss

    gmic_config = {
        "device_type": "gpu" if "cuda" in str(device) else "cpu",
        "gpu_number": 0,
        "crop_shape": (224, 224),
        "image_shape": (2688, 896)
    }

    model = Mammo_Baseline(gmic_config).to(device)

    if config.gmic_weights and os.path.exists(config.gmic_weights):
        try:
            model.load_weights(config.gmic_weights, device)
        except Exception as e:
            raise RuntimeError("Cannot load the supplied GMIC weights") from e

    criterion = EvidentialVisionLoss(num_classes=config.num_classes, annealing_epoch=10)
    return model, criterion


@register_model("resnet18")
def create_resnet18(config: TrainerConfig, device):
    import torchvision.models as models
    from src.utilities.offline_assets import resolve_resnet18_path

    class AnatomyAwareResNet(nn.Module):
        def __init__(self, num_classes=2):
            super().__init__()
            base_model = models.resnet18(weights=None)
            state_dict = torch.load(
                resolve_resnet18_path(), map_location="cpu", weights_only=True
            )
            base_model.load_state_dict(state_dict, strict=True)
            self.feature_extractor = nn.Sequential(*list(base_model.children())[:-1])
            self.feature_dim = 512

            self.fc_pair_cc = nn.Sequential(
                nn.Linear(self.feature_dim * 2, self.feature_dim),
                nn.ReLU()
            )
            self.fc_pair_mlo = nn.Sequential(
                nn.Linear(self.feature_dim * 2, self.feature_dim),
                nn.ReLU()
            )

            self.head_cc = nn.Linear(self.feature_dim, num_classes)
            self.head_mlo = nn.Linear(self.feature_dim, num_classes)

        def forward(self, x, mask):
            b, v, c, h, w = x.shape

            x = x.view(b * v, c, h, w)
            features = self.feature_extractor(x).squeeze(-1).squeeze(-1)
            features = features.view(b, v, self.feature_dim)

            f_lcc, f_lmlo = features[:, 0], features[:, 1]
            f_rcc, f_rmlo = features[:, 2], features[:, 3]

            # Dataset mask semantics: True means the view is missing.
            # Convert once to a positive valid-view mask before fusion.
            valid = ~mask.bool()
            m_lcc, m_lmlo = valid[:, 0], valid[:, 1]
            m_rcc, m_rmlo = valid[:, 2], valid[:, 3]

            batch_logits_list = []

            for i in range(b):
                valid_logits = []

                if m_lcc[i] and m_rcc[i]:
                    cat_feat = torch.cat([f_lcc[i], f_rcc[i]], dim=0)
                    f_pair = self.fc_pair_cc(cat_feat)
                    logits = self.head_cc(f_pair)
                    valid_logits.append(logits)
                else:
                    if m_lcc[i]:
                        valid_logits.append(self.head_cc(f_lcc[i]))
                    if m_rcc[i]:
                        valid_logits.append(self.head_cc(f_rcc[i]))

                if m_lmlo[i] and m_rmlo[i]:
                    cat_feat = torch.cat([f_lmlo[i], f_rmlo[i]], dim=0)
                    f_pair = self.fc_pair_mlo(cat_feat)
                    logits = self.head_mlo(f_pair)
                    valid_logits.append(logits)
                else:
                    if m_lmlo[i]:
                        valid_logits.append(self.head_mlo(f_lmlo[i]))
                    if m_rmlo[i]:
                        valid_logits.append(self.head_mlo(f_rmlo[i]))

                if len(valid_logits) > 0:
                    sample_logit = torch.stack(valid_logits).mean(dim=0)
                else:
                    sample_logit = self.head_cc(f_lcc[i]) * 0

                batch_logits_list.append(sample_logit)

            return torch.stack(batch_logits_list)

    model = AnatomyAwareResNet(num_classes=config.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    return model, criterion


@register_model("text_only")
def create_text_only(config: TrainerConfig, device):
    from src.models.TextProcess import Text_Only_Model

    model = Text_Only_Model(text_dim=config.txt_dim, freeze_clip=True).to(device)
    criterion = nn.CrossEntropyLoss()
    return model, criterion


def evaluate_model(model, dataloader, device, config: TrainerConfig):
    model.eval()
    all_targets, all_probs = [], []
    all_probs_factual = []
    is_graph = (config.model_name in ["rcmammo_graph", "ogcf_graph", "rcmammo_causal_graph",
                                       "ogcf_causal_graph", "rca_graph", "rca_causal_graph"])
    is_ogcf_graph = (config.model_name == "ogcf_graph")
    is_causal_graph = (config.model_name == "rcmammo_causal_graph")
    is_ogcf_causal_graph = (config.model_name == "ogcf_causal_graph")
    is_ogcf_causal = (config.model_name == "ogcf_causal")
    is_rca_causal = (config.model_name == "rca_causal")
    is_rca_causal_graph = (config.model_name == "rca_causal_graph")
    is_rca_graph = (config.model_name == "rca_graph")

    with torch.no_grad():
        for batch_data in dataloader:
            if is_graph:
                imgs, text_inputs, mask, labels, json_list = batch_data
            else:
                imgs, text_inputs, mask, labels = batch_data

            imgs, labels = imgs.to(device), labels.to(device)
            mask = mask.to(device)
            text_inputs = ({k: v.to(device) for k, v in text_inputs.items()}
                           if hasattr(text_inputs, "items") else text_inputs)

            if is_ogcf_causal_graph:
                if config.extra.get("causal_loss_family", "edl") == "ogcf_ce":
                    logits_factual, _, logits_do, _, _ = model(
                        imgs, text_inputs, mask, json_list,
                        causal_mode=True, return_causal_logits=True,
                    )
                    probs_factual = torch.softmax(logits_factual, dim=1)
                    probs = torch.softmax(logits_do, dim=1)
                else:
                    alpha_factual, _, alpha_do, _, _ = model(
                        imgs, text_inputs, mask, json_list, causal_mode=True
                    )
                    probs_factual = alpha_factual / torch.sum(
                        alpha_factual, dim=1, keepdim=True
                    )
                    probs = alpha_do / torch.sum(alpha_do, dim=1, keepdim=True)
                all_probs_factual.extend(probs_factual[:, 1].cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif is_ogcf_graph:
                logits, _, _, _ = model(imgs, text_inputs, mask, json_list)
                probs = torch.softmax(logits, dim=1)
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif is_causal_graph:
                alpha_factual, _, alpha_do, _ = model(imgs, text_inputs, mask, json_list, causal_mode=True)
                probs = alpha_do / torch.sum(alpha_do, dim=1, keepdim=True)
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif is_rca_causal_graph:
                alpha_factual, _, alpha_do, _ = model(imgs, text_inputs, mask, json_list, causal_mode=True)
                probs = alpha_do / torch.sum(alpha_do, dim=1, keepdim=True)
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif is_rca_graph:
                alpha_joint, _, _, _ = model(imgs, text_inputs, mask, json_list)
                probs = alpha_joint / torch.sum(alpha_joint, dim=1, keepdim=True)
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif is_graph:
                alpha_joint, _, _, _ = model(imgs, text_inputs, mask, json_list)
                probs = alpha_joint / torch.sum(alpha_joint, dim=1, keepdim=True)
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif is_ogcf_causal:
                if config.extra.get("causal_loss_family", "edl") == "ogcf_ce":
                    logits_factual, _, logits_do, _ = model(
                        imgs, text_inputs, mask,
                        causal_mode=True, return_causal_logits=True,
                    )
                    probs_factual = torch.softmax(logits_factual, dim=1)
                    probs = torch.softmax(logits_do, dim=1)
                else:
                    alpha_factual, _, alpha_do, _ = model(
                        imgs, text_inputs, mask, causal_mode=True
                    )
                    probs_factual = alpha_factual / torch.sum(
                        alpha_factual, dim=1, keepdim=True
                    )
                    probs = alpha_do / torch.sum(alpha_do, dim=1, keepdim=True)
                all_probs_factual.extend(probs_factual[:, 1].cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif is_rca_causal:
                alpha_factual, _, alpha_do = model(imgs, text_inputs, mask, causal_mode=True)
                probs = alpha_do / torch.sum(alpha_do, dim=1, keepdim=True)
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif config.model_name in ["rcmammo", "rca"]:
                alpha_joint, _, _ = model(imgs, text_inputs, mask)
                probs = alpha_joint / torch.sum(alpha_joint, dim=1, keepdim=True)
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif config.model_name == "rcmammo_causal":
                alpha_factual, _, alpha_do = model(imgs, text_inputs, mask, causal_mode=True)
                probs = alpha_do / torch.sum(alpha_do, dim=1, keepdim=True)
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif config.model_name in ["concat", "attention", "ogcf"]:
                logits, _, _ = model(imgs, text_inputs, mask)
                probs = torch.softmax(logits, dim=1)
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif config.model_name == "baseline":
                logits, _ = model(imgs, mask)
                evidence = torch.nn.functional.softplus(logits)
                alpha = evidence + 1
                strength = torch.sum(alpha, dim=1, keepdim=True)
                probs = alpha / strength
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif config.model_name == "resnet18":
                logits = model(imgs, mask)
                probs = torch.softmax(logits, dim=1)
                all_probs.extend(probs[:, 1].cpu().numpy())
            elif config.model_name == "text_only":
                logits, _ = model(None, text_inputs, mask)
                probs = torch.softmax(logits, dim=1)
                all_probs.extend(probs[:, 1].cpu().numpy())

            all_targets.extend(labels.cpu().numpy())

    if len(np.unique(all_targets)) < 2:
        raise ValueError("AUROC is undefined for a single-class evaluation split")
    auc = float(roc_auc_score(all_targets, all_probs))

    preds = (np.array(all_probs) >= 0.5).astype(int)
    targets = np.array(all_targets).astype(int)
    acc = accuracy_score(targets, preds) if len(targets) > 0 else 0.0
    f1 = f1_score(targets, preds, zero_division=0) if len(np.unique(targets)) > 1 else 0.0
    ap = average_precision_score(targets, all_probs) if len(np.unique(targets)) > 1 else 0.0

    metrics = {"auc": auc, "ap": ap, "acc": acc, "f1": f1,
               "preds": all_probs, "targets": all_targets}
    if all_probs_factual:
        metrics["factual_auc"] = (
            roc_auc_score(targets, all_probs_factual)
            if len(np.unique(targets)) > 1 else 0.5
        )
        metrics["factual_ap"] = (
            average_precision_score(targets, all_probs_factual)
            if len(np.unique(targets)) > 1 else 0.0
        )
        metrics["factual_preds"] = all_probs_factual
    return metrics


def kfold_train(config: TrainerConfig, n_folds: int = 5):
    """Reference patient-level folds. Use explicit CSV splits to replay a run."""
    from src.train_files.patient_folds import write_folds
    if config.extra.get("train_test_only") or config.extra.get("evaluation_checkpoint"):
        raise ValueError("Use a fixed split for train_test_only or evaluation_checkpoint")
    if config.extra.get("warmstart_checkpoint"):
        raise ValueError("Use a separate fold-specific warm start with each explicit CSV")
    paths = write_folds(
        config.csv_path, config.save_dir, n_folds,
        config.extra.get("split_seed", config.seed),
        config.extra.get("validation_ratio", 0.15),
    )
    for path in paths:
        fold = copy.deepcopy(config)
        fold.csv_path = str(path)
        fold.save_dir = str(path.parent)
        fold.extra.update(split_mode="csv", train_test_only=False)
        train_with_config(fold)


def graph_collate_fn(batch):
    imgs = default_collate([item[0] for item in batch])
    text_inputs = default_collate([item[1] for item in batch])
    mask = default_collate([item[2] for item in batch])
    labels = default_collate([item[3] for item in batch])
    json_list = [item[4] for item in batch]
    return imgs, text_inputs, mask, labels, json_list


def train_with_config(config: TrainerConfig):
    set_seed(config.seed)
    os.makedirs(config.save_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_graph = (config.model_name in ["rcmammo_graph", "ogcf_graph", "rcmammo_causal_graph",
                                       "ogcf_causal_graph", "rca_graph", "rca_causal_graph"])
    is_ogcf_graph = (config.model_name == "ogcf_graph")
    is_causal_graph = (config.model_name == "rcmammo_causal_graph")
    is_ogcf_causal_graph = (config.model_name == "ogcf_causal_graph")
    is_ogcf_causal = (config.model_name == "ogcf_causal")
    is_rca_causal = (config.model_name == "rca_causal")
    is_rca_causal_graph = (config.model_name == "rca_causal_graph")
    is_rca_graph = (config.model_name == "rca_graph")

    collate_fn = graph_collate_fn if is_graph else None

    dataset_kwargs = dict(
        csv_path=config.csv_path,
        tokenizer_name=("openai/clip-vit-base-patch32"
                        if config.model_name not in ["baseline", "resnet18"] else None),
        return_json=is_graph,
        load_images=config.model_name != "text_only",
    )
    # Training corruption is sampled online, while validation must remain
    # strictly clean.  Separate dataset instances prevent a shared Subset from
    # silently perturbing validation reports as well.
    train_dataset = INBreastPatientDataset(
        **dataset_kwargs,
        report_corruption_prob=config.extra.get("report_corruption_prob", 0.0),
        report_corruption_max_changes=config.extra.get(
            "report_corruption_max_changes", 2
        ),
    )
    val_dataset = INBreastPatientDataset(**dataset_kwargs)
    train_size = int(config.train_ratio * len(val_dataset))
    val_size = len(val_dataset) - train_size

    # Stratified split: label is at index 3 (regardless of return_json mode)
    from sklearn.model_selection import train_test_split
    # Read labels directly from CSV to avoid loading all images
    import pandas as _pd
    _df = _pd.read_csv(config.csv_path, dtype={"patient_id": str})
    all_labels = _df["label"].tolist()
    split_mode = config.extra.get("split_mode", "random")
    train_test_only = bool(config.extra.get("train_test_only", False))
    split_seed = int(config.extra.get("split_seed", config.seed))
    test_indices = []
    if train_test_only:
        test_size = len(val_dataset) - int(config.train_ratio * len(val_dataset))
        if test_size <= 0 or test_size >= len(val_dataset):
            raise ValueError(
                "train_test_only requires train_ratio to leave non-empty "
                "training and test cohorts"
            )
        train_indices, test_indices = train_test_split(
            range(len(val_dataset)),
            test_size=test_size,
            stratify=all_labels,
            random_state=split_seed,
        )
        val_indices = []
        train_size, val_size = len(train_indices), 0
        split_mode = "train_test_only"
    elif split_mode == "csv":
        if "split" not in _df.columns:
            raise ValueError("split_mode='csv' requires a split column")
        split_values = _df["split"].fillna("").astype(str).str.lower().str.strip()
        train_pool_indices = [
            index for index, value in enumerate(split_values)
            if value in {"train", "training"}
        ]
        explicit_val_indices = [
            index for index, value in enumerate(split_values)
            if value in {"val", "valid", "validation"}
        ]
        test_indices = [
            index for index, value in enumerate(split_values)
            if value in {"test", "testing"}
        ]
        if not train_pool_indices or not test_indices:
            raise ValueError(
                "CSV split must contain non-empty training and test rows"
            )
        unknown_splits = sorted(
            set(split_values) - {
                "train", "training", "val", "valid", "validation", "test", "testing"
            }
        )
        if unknown_splits:
            raise ValueError(f"unrecognized CSV split values: {unknown_splits}")
        if explicit_val_indices:
            train_indices = train_pool_indices
            val_indices = explicit_val_indices
        else:
            validation_ratio = float(config.extra.get("validation_ratio", 0.15))
            if not 0.0 < validation_ratio < 1.0:
                raise ValueError("validation_ratio must be within (0, 1)")
            train_indices, val_indices = train_test_split(
                train_pool_indices,
                test_size=validation_ratio,
                stratify=[all_labels[index] for index in train_pool_indices],
                random_state=config.seed,
            )
        train_size, val_size = len(train_indices), len(val_indices)
    elif split_mode == "random":
        train_indices, val_indices = train_test_split(
            range(len(val_dataset)), test_size=val_size / len(val_dataset),
            stratify=all_labels, random_state=config.seed
        )
    else:
        raise ValueError(f"unknown split_mode: {split_mode}")
    train_set = torch.utils.data.Subset(train_dataset, train_indices)
    val_set = torch.utils.data.Subset(val_dataset, val_indices)
    test_set = (
        torch.utils.data.Subset(val_dataset, test_indices)
        if test_indices else None
    )

    split_manifest = {
        "csv": file_fingerprint(config.csv_path),
        "split_mode": split_mode,
        "seed": int(config.seed),
        "split_seed": split_seed,
        "train_test_only": train_test_only,
        "train_indices": [int(index) for index in train_indices],
        "val_indices": [int(index) for index in val_indices],
        "test_indices": [int(index) for index in test_indices],
    }
    with open(
        os.path.join(config.save_dir, "split_manifest.json"), "w",
        encoding="utf-8",
    ) as handle:
        json.dump(split_manifest, handle, indent=2)

    run_manifest = {
        "model_name": config.model_name,
        "dataset_name": config.dataset_name,
        "epochs": int(config.epochs),
        "batch_size": int(config.batch_size),
        "gradient_accumulation_steps": int(
            config.gradient_accumulation_steps
        ),
        "learning_rate": float(config.learning_rate),
        "weight_decay": float(config.weight_decay),
        "seed": int(config.seed),
        "train_ratio": float(config.train_ratio),
        "split_seed": split_seed,
        "train_test_only": train_test_only,
        "extra": config.extra,
        "gmic_weights": (
            file_fingerprint(config.gmic_weights)
            if config.gmic_weights else None
        ),
        "warmstart_checkpoint": (
            file_fingerprint(config.extra["warmstart_checkpoint"])
            if config.extra.get("warmstart_checkpoint") else None
        ),
        "evaluation_checkpoint": (
            file_fingerprint(config.extra["evaluation_checkpoint"])
            if config.extra.get("evaluation_checkpoint") else None
        ),
        "code": {
            "train_unified": file_fingerprint(__file__),
            "model": file_fingerprint(
                os.path.join(PROJECT_ROOT, "src", "models", "CLEAR_Mammo.py")
            ),
            "standard_fusion": file_fingerprint(
                os.path.join(
                    PROJECT_ROOT, "src", "models", "standard_fusion.py"
                )
            ),
            "graph_parser": file_fingerprint(
                os.path.join(
                    PROJECT_ROOT, "src", "models", "TCR.py"
                )
            ),
            "loss": file_fingerprint(
                os.path.join(PROJECT_ROOT, "src", "function", "rcml_loss.py")
            ),
            "dataloader": file_fingerprint(
                os.path.join(PROJECT_ROOT, "dataloader", "dataloader.py")
            ),
        },
    }
    with open(
        os.path.join(config.save_dir, "run_manifest.json"), "w",
        encoding="utf-8",
    ) as handle:
        json.dump(run_manifest, handle, indent=2, default=str)

    train_sampler = None
    positive_sampling_fraction = config.extra.get("positive_sampling_fraction")
    if positive_sampling_fraction is not None:
        positive_sampling_fraction = float(positive_sampling_fraction)
        if not 0.0 < positive_sampling_fraction < 1.0:
            raise ValueError("positive_sampling_fraction must be within (0, 1)")
        train_labels = [int(all_labels[index]) for index in train_indices]
        positive_count = sum(train_labels)
        negative_count = len(train_labels) - positive_count
        if positive_count == 0 or negative_count == 0:
            raise ValueError("balanced sampling requires both classes in training")
        positive_weight = positive_sampling_fraction / positive_count
        negative_weight = (1.0 - positive_sampling_fraction) / negative_count
        sample_weights = [
            positive_weight if label == 1 else negative_weight
            for label in train_labels
        ]
        sampler_generator = torch.Generator().manual_seed(config.seed)
        train_sampler = torch.utils.data.WeightedRandomSampler(
            sample_weights,
            num_samples=len(train_indices),
            replacement=True,
            generator=sampler_generator,
        )

    train_loader = DataLoader(train_set, batch_size=config.batch_size,
                              shuffle=train_sampler is None, sampler=train_sampler,
                              drop_last=True, collate_fn=collate_fn,
                              num_workers=config.num_workers,
                              pin_memory=device.type == "cuda",
                              persistent_workers=config.num_workers > 0)
    val_loader = (
        DataLoader(
            val_set, batch_size=config.batch_size, collate_fn=collate_fn,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=config.num_workers > 0,
        )
        if val_size else None
    )
    test_loader = (
        DataLoader(
            test_set, batch_size=config.batch_size, collate_fn=collate_fn,
            num_workers=config.num_workers,
            pin_memory=device.type == "cuda",
            persistent_workers=config.num_workers > 0,
        )
        if test_set is not None else None
    )

    print(f">>> Config: {config.model_name} | Dataset: {config.dataset_name}")
    print(
        f">>> Train: {train_size} | Val: {val_size} | Test: {len(test_indices)} | "
        f"Split: {split_mode} | Device: {device}"
    )
    if train_sampler is not None:
        print(
            ">>> Long-tail sampler: "
            f"natural_positive={positive_count / len(train_indices):.3f}, "
            f"target_positive={positive_sampling_fraction:.3f} (training only)"
        )
    if config.extra.get("report_corruption_prob", 0.0) > 0:
        print(
            ">>> Online report corruption: "
            f"p={config.extra['report_corruption_prob']:.2f}, "
            f"max_changes={config.extra.get('report_corruption_max_changes', 2)} "
            "(training only; validation clean)"
        )

    model, criterion = create_model(config, device)

    evaluation_checkpoint = config.extra.get("evaluation_checkpoint")
    if evaluation_checkpoint:
        checkpoint = torch.load(
            evaluation_checkpoint, map_location=device, weights_only=True
        )
        evaluation_state = checkpoint.get(
            "model_state_dict", checkpoint.get("state_dict", checkpoint)
        )
        load_message = model.load_state_dict(evaluation_state, strict=False)
        invalid_missing = [
            name for name in load_message.missing_keys
            if not name.startswith(CLEAR_NEW_MODULE_PREFIXES)
        ]
        if invalid_missing or load_message.unexpected_keys:
            raise RuntimeError(
                "evaluation checkpoint is incompatible with shared model "
                f"parameters: missing={invalid_missing}, "
                f"unexpected={load_message.unexpected_keys}"
            )
        if load_message.missing_keys:
            print(
                ">>> Evaluation initialized unused/new modules from defaults: "
                f"{len(load_message.missing_keys)} tensor(s)"
            )
        evaluation_loader = val_loader if val_loader is not None else test_loader
        evaluation_indices = (
            val_indices if val_loader is not None else test_indices
        )
        evaluation_prefix = "val" if val_loader is not None else "test"
        if evaluation_loader is None:
            raise ValueError("evaluation requires a validation or test cohort")
        val_metrics = evaluate_model(model, evaluation_loader, device, config)
        scalar_metrics = {
            f"{evaluation_prefix}_auc": val_metrics["auc"],
            f"{evaluation_prefix}_ap": val_metrics["ap"],
            f"{evaluation_prefix}_acc": val_metrics["acc"],
            f"{evaluation_prefix}_f1": val_metrics["f1"],
        }
        val_prediction_frame = _pd.DataFrame({
            "row_index": [int(index) for index in evaluation_indices],
            "target": np.asarray(val_metrics["targets"], dtype=int),
            "probability": np.asarray(val_metrics["preds"], dtype=float),
        })
        if "factual_preds" in val_metrics:
            val_prediction_frame["factual_probability"] = np.asarray(
                val_metrics["factual_preds"], dtype=float
            )
            scalar_metrics[f"{evaluation_prefix}_factual_auc"] = (
                val_metrics["factual_auc"]
            )
            scalar_metrics[f"{evaluation_prefix}_factual_ap"] = (
                val_metrics["factual_ap"]
            )
        val_prediction_frame.to_csv(
            os.path.join(
                config.save_dir, f"{evaluation_prefix}_predictions.csv"
            ),
            index=False,
        )

        if (val_loader is not None and test_loader is not None
                and config.extra.get("evaluate_test", True)):
            test_metrics = evaluate_model(model, test_loader, device, config)
            scalar_metrics.update({
                "test_auc": test_metrics["auc"],
                "test_ap": test_metrics["ap"],
                "test_acc": test_metrics["acc"],
                "test_f1": test_metrics["f1"],
            })
            test_prediction_frame = _pd.DataFrame({
                "row_index": [int(index) for index in test_indices],
                "target": np.asarray(test_metrics["targets"], dtype=int),
                "probability": np.asarray(
                    test_metrics["preds"], dtype=float
                ),
            })
            if "factual_preds" in test_metrics:
                test_prediction_frame["factual_probability"] = np.asarray(
                    test_metrics["factual_preds"], dtype=float
                )
                scalar_metrics["test_factual_auc"] = test_metrics["factual_auc"]
                scalar_metrics["test_factual_ap"] = test_metrics["factual_ap"]
            test_prediction_frame.to_csv(
                os.path.join(config.save_dir, "test_predictions.csv"),
                index=False,
            )
        with open(
            os.path.join(config.save_dir, "evaluation_metrics.json"), "w",
            encoding="utf-8",
        ) as handle:
            json.dump(scalar_metrics, handle, indent=2)
        print(f">>> Evaluation Complete: {scalar_metrics}")
        return scalar_metrics

    warmstart_checkpoint = config.extra.get("warmstart_checkpoint")
    warmstart_scope = config.extra.get("warmstart_scope", "shared")
    if warmstart_checkpoint:
        load_warmstart_checkpoint(
            model,
            warmstart_checkpoint,
            device,
            scope=warmstart_scope,
        )

    if config.freeze_visual_backbone:
        freeze_vis_epochs = getattr(config, 'freeze_visual_backbone_epochs', 0)
        if freeze_vis_epochs > 0:
            print(
                f">>> Freezing pretrained GMIC feature extractor for first "
                f"{freeze_vis_epochs} epochs"
            )
        else:
            print(">>> Freezing pretrained GMIC feature extractor permanently")
        for param in model.visual_backbone.parameters():
            param.requires_grad = False
        # The project GMIC checkpoint does not contain the multi-view fusion
        # head. Keeping that randomly initialized head frozen discards useful
        # visual signal during warm-up. Train it from the first batch while
        # the expensive pretrained image extractor remains frozen.
        wrapper_fusion = getattr(model.visual_backbone, "fusion_module", None)
        if wrapper_fusion is not None:
            for param in wrapper_fusion.parameters():
                param.requires_grad = True
            print(">>> Multi-view fusion head remains trainable during visual warm-up")

    backbone_params = []
    clip_params = []
    new_module_params = []
    head_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "visual_backbone.gmic_model" in name:
            backbone_params.append(param)
        elif "text_backbone.bert" in name:
            clip_params.append(param)
        elif (
            warmstart_checkpoint
            and not warmstart_scope_allows(name, warmstart_scope)
        ):
            new_module_params.append(param)
        else:
            # Random wrapper components such as the multi-view fusion head
            # need the full head LR; only the pretrained GMIC extractor uses
            # the reduced backbone LR.
            head_params.append(param)

    parameter_groups = []
    if backbone_params:
        parameter_groups.append({
            'params': backbone_params,
            'lr': config.learning_rate * config.extra.get("backbone_lr_ratio", 0.1),
        })
    if clip_params:
        parameter_groups.append({
            'params': clip_params,
            'lr': config.learning_rate * config.extra.get("clip_lr_ratio", 0.05),
        })
        print(
            f">>> Partial CLIP fine-tuning: {config.extra.get('unfreeze_clip_layers', 0)} "
            f"layer(s), lr={parameter_groups[-1]['lr']:.2e}"
        )
    warmstart_lr_ratio = (
        config.extra.get("warmstart_lr_ratio", 0.1)
        if warmstart_checkpoint else 1.0
    )
    if head_params:
        parameter_groups.append({
            'params': head_params,
            'lr': config.learning_rate * warmstart_lr_ratio,
        })
    if new_module_params:
        new_module_lr = config.extra.get("new_module_lr", config.learning_rate)
        parameter_groups.append({
            'params': new_module_params,
            'lr': new_module_lr,
        })
    else:
        new_module_lr = 0.0
    print(
        ">>> Optimizer trainable parameters: "
        f"pretrained_visual={sum(p.numel() for p in backbone_params):,}, "
        f"partial_clip={sum(p.numel() for p in clip_params):,}, "
        f"warmstarted_heads={sum(p.numel() for p in head_params):,}, "
        f"new_modules={sum(p.numel() for p in new_module_params):,}, "
        f"warmstart_lr_ratio={warmstart_lr_ratio:.3f}, "
        f"new_module_lr={new_module_lr:.2e}"
    )
    optimizer = optim.AdamW(parameter_groups, weight_decay=config.weight_decay)

    if config.scheduler_type == "cosine":
        warmup_epochs = config.extra.get("warmup_epochs", 5)
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs),
                optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs - warmup_epochs, eta_min=1e-6)
            ],
            milestones=[warmup_epochs]
        )
    else:
        scheduler = None

    history = {'loss': [], 'auc': []}
    best_auc = -float("inf")
    patience = config.extra.get("early_stopping_patience", 5)
    patience_counter = 0
    smoke_batches = max(0, int(config.extra.get("smoke_batches", 0)))

    def save_best_validation(metrics, checkpoint_epoch):
        """Persist a selected validation point, including epoch-0 warm-start."""
        torch.save({
            'epoch': checkpoint_epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'auc': float(metrics["auc"]),
        }, os.path.join(config.save_dir, "best_model.pth"))
        prediction_frame = _pd.DataFrame({
            "row_index": [int(index) for index in val_indices],
            "target": np.asarray(metrics["targets"], dtype=int),
            "probability": np.asarray(metrics["preds"], dtype=float),
        })
        if "factual_preds" in metrics:
            prediction_frame["factual_probability"] = np.asarray(
                metrics["factual_preds"], dtype=float
            )
        prediction_frame.to_csv(
            os.path.join(config.save_dir, "best_val_predictions.csv"),
            index=False,
        )

    if warmstart_checkpoint and not smoke_batches and val_loader is not None:
        initial_metrics = evaluate_model(model, val_loader, device, config)
        best_auc = initial_metrics["auc"]
        save_best_validation(initial_metrics, checkpoint_epoch=-1)
        initial_message = (
            f"Warm-start [epoch 0] | Val AUC: {best_auc:.4f} "
            f"| Val AP: {initial_metrics['ap']:.4f}"
        )
        if "factual_auc" in initial_metrics:
            initial_message += (
                f" | Val Factual AUC: {initial_metrics['factual_auc']:.4f}"
                f" | Val Factual AP: {initial_metrics['factual_ap']:.4f}"
            )
        print(initial_message)
        with open(
            os.path.join(config.save_dir, "training_log.txt"), "a"
        ) as handle:
            handle.write(initial_message + "\n")

    # RCA 冻结策略
    freeze_conflict_epochs = getattr(config, 'freeze_conflict_net_epochs', 0)
    if config.model_name in ["rca", "rca_graph", "rca_causal", "rca_causal_graph"] and freeze_conflict_epochs > 0:
        print(f">>> RCA Freeze Strategy: Freezing conflict_net for first {freeze_conflict_epochs} epochs")
        # 冻结 conflict_net
        for name, param in model.fusion_module.conflict_net.named_parameters():
            param.requires_grad = False

    print(f">>> Start Training...")
    trained_epochs = 0
    for epoch in range(config.epochs):
        model.train()
        # ``requires_grad=False`` alone does not stop dropout or running-stat
        # updates. Keep the frozen pretrained image extractor deterministic
        # while the wrapper fusion head and CLEAR-Mammo modules train.
        if config.freeze_visual_backbone:
            freeze_vis_epochs = getattr(config, 'freeze_visual_backbone_epochs', 0)
            extractor_is_frozen = freeze_vis_epochs == 0 or epoch < freeze_vis_epochs
            frozen_extractor = getattr(model.visual_backbone, "gmic_model", None)
            visual_scope = config.extra.get("visual_unfreeze_scope", "all")
            if (extractor_is_frozen or visual_scope == "last") and frozen_extractor is not None:
                frozen_extractor.eval()
        
        # RCA 解冻策略
        if config.model_name in ["rca", "rca_graph", "rca_causal", "rca_causal_graph"] and epoch == freeze_conflict_epochs:
            print(f">>> Unfreezing conflict_net at epoch {epoch + 1}")
            for name, param in model.fusion_module.conflict_net.named_parameters():
                param.requires_grad = True

        # 视觉backbone渐进解冻
        if config.freeze_visual_backbone:
            freeze_vis_epochs = getattr(config, 'freeze_visual_backbone_epochs', 0)
            if freeze_vis_epochs > 0 and epoch == freeze_vis_epochs:
                visual_scope = config.extra.get("visual_unfreeze_scope", "all")
                print(
                    f">>> Unfreezing visual backbone ({visual_scope}) "
                    f"at epoch {epoch + 1}"
                )
                if visual_scope == "all":
                    for param in model.visual_backbone.parameters():
                        param.requires_grad = True
                else:
                    late_prefixes = (
                        "gmic_model.ds_net.network.6.",
                        "gmic_model.ds_net.norm.",
                        "gmic_model.dn_resnet.network.6.",
                        "gmic_model.dn_resnet.norm.",
                        "gmic_model.mil_attn_",
                        "gmic_model.left_postprocess_net.",
                    )
                    for name, param in model.visual_backbone.named_parameters():
                        if name.startswith("gmic_model."):
                            param.requires_grad = name.startswith(late_prefixes)
                    # The wrapper view-fusion head is always trainable.
                    wrapper_fusion = getattr(model.visual_backbone, "fusion_module", None)
                    if wrapper_fusion is not None:
                        for param in wrapper_fusion.parameters():
                            param.requires_grad = True
                existing_optimizer_params = {
                    id(param)
                    for group in optimizer.param_groups
                    for param in group["params"]
                }
                newly_unfrozen_params = [
                    param for param in model.visual_backbone.parameters()
                    if param.requires_grad and id(param) not in existing_optimizer_params
                ]
                if newly_unfrozen_params:
                    print(
                        ">>> Newly unfrozen visual parameters: "
                        f"{sum(param.numel() for param in newly_unfrozen_params):,}"
                    )
                    optimizer.add_param_group({
                        'params': newly_unfrozen_params,
                        'lr': config.learning_rate * config.extra.get("backbone_lr_ratio", 0.1)
                    })
                    # Rebuild scheduler to include new param group
                    if config.scheduler_type == "cosine":
                        scheduler = optim.lr_scheduler.SequentialLR(
                            optimizer,
                            schedulers=[
                                optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs),
                                optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs - warmup_epochs, eta_min=1e-6)
                            ],
                            milestones=[warmup_epochs]
                        )
                        # Step scheduler to current epoch (suppress order warning:
                        # optimizer hasn't stepped in this epoch yet, but we're
                        # merely catching up the rebuilt scheduler)
                        import warnings
                        with warnings.catch_warnings():
                            warnings.filterwarnings("ignore",
                                message="Detected call of `lr_scheduler.step()`")
                            for _ in range(epoch):
                                scheduler.step()

        epoch_loss = 0
        steps = 0
        ogcf_loss_components = {"cls": 0, "map": 0, "kappa_sparse": 0, "kappa_ent": 0}
        causal_loss_components = {
            "l_edl": 0, "l_factual": 0, "l_causal": 0,
            "l_consistency": 0, "lambda_causal_effective": 0,
            "l_map_raw": 0, "l_map_weighted": 0,
        }
        triple_diagnostics = {
            "rho": 0, "graph_gate": 0, "graph_conflict": 0,
            "rectification": 0, "kappa": 0, "intervention_delta": 0,
            "graph_logit_delta": 0, "causal_logit_delta": 0, "beta": 0,
            "conflict_projection": 0, "supported_residual": 0,
            "subspace_orthogonality": 0,
        }
        triple_diagnostic_steps = 0
        accumulation_steps = max(1, config.gradient_accumulation_steps)
        accumulated_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch_data in enumerate(train_loader):
            if is_graph:
                imgs, text_inputs, mask, labels, json_list = batch_data
            else:
                imgs, text_inputs, mask, labels = batch_data

            imgs, labels = imgs.to(device), labels.to(device)
            mask = mask.to(device)
            text_inputs = ({k: v.to(device) for k, v in text_inputs.items()}
                           if hasattr(text_inputs, "items") else text_inputs)

            if is_ogcf_causal_graph:
                if config.extra.get("causal_loss_family", "edl") == "ogcf_ce":
                    logits_factual, saliency_map, logits_do, conflict_scores, kappa = model(
                        imgs, text_inputs, mask, json_list,
                        causal_mode=True, return_causal_logits=True,
                    )
                    loss, loss_info = criterion(
                        logits_factual, logits_do, kappa, saliency_map,
                        labels, epoch,
                    )
                else:
                    alpha_factual, saliency_map, alpha_do, conflict_scores, kappa = model(
                        imgs, text_inputs, mask, json_list, causal_mode=True
                    )
                    loss, loss_info = criterion(
                        alpha_factual, alpha_do, saliency_map, labels, epoch
                    )
                graph_aux_weight = float(
                    config.extra.get("graph_aux_weight", 0.0)
                )
                if graph_aux_weight > 0.0:
                    graph_aux_loss = F.cross_entropy(
                        model.last_graph_aux_logits, labels
                    )
                    loss = loss + graph_aux_weight * graph_aux_loss
                    loss_info["graph_aux"] = graph_aux_loss.detach().item()
                causal_loss_components["l_edl"] += loss_info.get("l_edl", 0)
                causal_loss_components["l_factual"] += loss_info.get("l_factual", 0)
                causal_loss_components["l_causal"] += loss_info.get("l_causal", 0)
                causal_loss_components["l_consistency"] += loss_info.get("l_consistency", 0)
                causal_loss_components["lambda_causal_effective"] += loss_info.get(
                    "lambda_causal_effective", 0
                )
                causal_loss_components["l_map_raw"] += loss_info.get("l_map", 0)
                causal_loss_components["l_map_weighted"] += loss_info.get("l_map_weighted", 0)
                diagnostic_attrs = {
                    "rho": "last_causal_rho",
                    "graph_gate": "last_graph_gate",
                    "graph_conflict": "last_graph_conflict_mean",
                    "rectification": "last_rectification_weight",
                    "kappa": "last_kappa_mean",
                    "intervention_delta": "last_intervention_relative_norm",
                    "graph_logit_delta": "last_graph_logit_delta",
                    "causal_logit_delta": "last_causal_logit_delta",
                    "conflict_projection": "last_conflict_projection_fraction",
                    "supported_residual": "last_conflict_supported_fraction",
                    "subspace_orthogonality": "last_conflict_orthogonality_error",
                }
                for diagnostic_name, attribute_name in diagnostic_attrs.items():
                    value = getattr(model, attribute_name, None)
                    if value is not None:
                        triple_diagnostics[diagnostic_name] += float(
                            value.detach().mean().item()
                        )
                triple_diagnostics["beta"] += float(
                    model.fusion_module.ogcf.beta.detach().clamp(0.0, 1.0).item()
                )
                triple_diagnostic_steps += 1
            elif is_ogcf_graph:
                logits, kappa, saliency_map, conflict_scores = model(imgs, text_inputs, mask, json_list)
                loss, loss_info = criterion(logits, kappa, saliency_map, labels)
                graph_aux_weight = float(
                    config.extra.get("graph_aux_weight", 0.0)
                )
                if graph_aux_weight > 0.0:
                    graph_aux_loss = F.cross_entropy(
                        model.last_graph_aux_logits, labels
                    )
                    loss = loss + graph_aux_weight * graph_aux_loss
                    loss_info["graph_aux"] = graph_aux_loss.detach().item()
                for key in ogcf_loss_components:
                    ogcf_loss_components[key] += loss_info.get(f"loss_{key}", 0)
            elif is_causal_graph:
                alpha_factual, saliency_map, alpha_do, conflict_scores = model(imgs, text_inputs, mask, json_list, causal_mode=True)
                loss, loss_info = criterion(alpha_factual, alpha_do, saliency_map, labels, epoch)
                causal_loss_components["l_edl"] += loss_info.get("l_edl", 0)
                causal_loss_components["l_causal"] += loss_info.get("l_causal", 0)
                causal_loss_components["l_map_raw"] += loss_info.get("l_map", 0)
                causal_loss_components["l_map_weighted"] += loss_info.get("l_map_weighted", 0)
            elif is_rca_causal_graph:
                alpha_factual, saliency_map, alpha_do, _ = model(imgs, text_inputs, mask, json_list, causal_mode=True)
                loss, loss_info = criterion(alpha_factual, alpha_do, saliency_map, labels, epoch)
                causal_loss_components["l_edl"] += loss_info.get("l_edl", 0)
                causal_loss_components["l_causal"] += loss_info.get("l_causal", 0)
                causal_loss_components["l_map_raw"] += loss_info.get("l_map", 0)
                causal_loss_components["l_map_weighted"] += loss_info.get("l_map_weighted", 0)
            elif is_rca_graph:
                alpha_joint, alpha_list, saliency_map, _ = model(imgs, text_inputs, mask, json_list)
                loss, _ = criterion(alpha_joint, alpha_list, saliency_map, labels, epoch)
            elif is_rca_causal:
                alpha_factual, saliency_map, alpha_do = model(imgs, text_inputs, mask, causal_mode=True)
                loss, loss_info = criterion(alpha_factual, alpha_do, saliency_map, labels, epoch)
                causal_loss_components["l_edl"] += loss_info.get("l_edl", 0)
                causal_loss_components["l_causal"] += loss_info.get("l_causal", 0)
                causal_loss_components["l_map_raw"] += loss_info.get("l_map", 0)
                causal_loss_components["l_map_weighted"] += loss_info.get("l_map_weighted", 0)
            elif is_graph:
                alpha_joint, alpha_list, saliency_map, conflict_scores = model(imgs, text_inputs, mask, json_list)
                loss, _ = criterion(alpha_joint, alpha_list, saliency_map, labels, epoch)
            elif config.model_name in ["rcmammo", "rca"]:
                alpha_joint, alpha_list, saliency_map = model(imgs, text_inputs, mask)
                loss, _ = criterion(alpha_joint, alpha_list, saliency_map, labels, epoch)
            elif config.model_name == "rcmammo_causal":
                alpha_factual, saliency_map, alpha_do = model(imgs, text_inputs, mask, causal_mode=True)
                loss, loss_info = criterion(alpha_factual, alpha_do, saliency_map, labels, epoch)
                causal_loss_components["l_edl"] += loss_info.get("l_edl", 0)
                causal_loss_components["l_causal"] += loss_info.get("l_causal", 0)
                causal_loss_components["l_map_raw"] += loss_info.get("l_map", 0)
                causal_loss_components["l_map_weighted"] += loss_info.get("l_map_weighted", 0)
            elif config.model_name in ["concat", "attention"]:
                logits, _, saliency_map = model(imgs, text_inputs, mask)
                loss, _ = criterion(logits, saliency_map, labels)
            elif is_ogcf_causal:
                if config.extra.get("causal_loss_family", "edl") == "ogcf_ce":
                    logits_factual, saliency_map, logits_do, kappa = model(
                        imgs, text_inputs, mask,
                        causal_mode=True, return_causal_logits=True,
                    )
                    loss, loss_info = criterion(
                        logits_factual, logits_do, kappa, saliency_map,
                        labels, epoch,
                    )
                else:
                    alpha_factual, saliency_map, alpha_do, kappa = model(
                        imgs, text_inputs, mask, causal_mode=True
                    )
                    loss, loss_info = criterion(
                        alpha_factual, alpha_do, saliency_map, labels, epoch
                    )
                causal_loss_components["l_edl"] += loss_info.get("l_edl", 0)
                causal_loss_components["l_factual"] += loss_info.get("l_factual", 0)
                causal_loss_components["l_causal"] += loss_info.get("l_causal", 0)
                causal_loss_components["l_consistency"] += loss_info.get("l_consistency", 0)
                causal_loss_components["lambda_causal_effective"] += loss_info.get(
                    "lambda_causal_effective", 0
                )
                causal_loss_components["l_map_raw"] += loss_info.get("l_map", 0)
                causal_loss_components["l_map_weighted"] += loss_info.get("l_map_weighted", 0)
            elif config.model_name == "ogcf":
                logits, kappa, saliency_map = model(imgs, text_inputs, mask)
                loss, loss_info = criterion(logits, kappa, saliency_map, labels)
                for key in ogcf_loss_components:
                    ogcf_loss_components[key] += loss_info.get(f"loss_{key}", 0)
            elif config.model_name == "baseline":
                logits, saliency_map = model(imgs, mask)
                loss, _ = criterion(logits, saliency_map, labels, epoch)
            elif config.model_name == "resnet18":
                logits = model(imgs, mask)
                loss = criterion(logits, labels)
            elif config.model_name == "text_only":
                logits, _ = model(None, text_inputs, mask)
                loss = criterion(logits, labels)

            if torch.isnan(loss) or torch.isinf(loss):
                print(f"[WARN] NaN/Inf loss detected at epoch {epoch+1} batch {batch_idx}, skipping step")
                optimizer.zero_grad(set_to_none=True)
                accumulated_batches = 0
                continue

            unscaled_loss = loss.detach().item()
            (loss / accumulation_steps).backward()
            accumulated_batches += 1

            # Update after the requested number of micro-batches. Also flush
            # a partial accumulation at the end of the epoch.
            if accumulated_batches == accumulation_steps or batch_idx + 1 == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                has_nan = any(
                    p.grad is not None and (torch.isnan(p.grad).any() or torch.isinf(p.grad).any())
                    for p in model.parameters()
                )
                if has_nan:
                    print(f"[WARN] NaN/Inf grad detected at epoch {epoch+1} batch {batch_idx}, skipping step")
                    optimizer.zero_grad(set_to_none=True)
                    accumulated_batches = 0
                    continue
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                accumulated_batches = 0

            epoch_loss += unscaled_loss
            steps += 1

            if smoke_batches and steps >= smoke_batches:
                break

        if smoke_batches:
            peak_gib = (torch.cuda.max_memory_allocated(device) / 1024**3
                        if device.type == "cuda" else 0.0)
            print(
                f">>> Smoke test passed: {steps} batch(es), "
                f"batch_size={config.batch_size}, peak_allocated={peak_gib:.2f} GiB"
            )
            return peak_gib

        if scheduler:
            scheduler.step()

        avg_loss = epoch_loss / steps if steps > 0 else 0
        val_metrics = (
            evaluate_model(model, val_loader, device, config)
            if val_loader is not None else None
        )
        val_auc = val_metrics["auc"] if val_metrics is not None else None
        val_ap = val_metrics["ap"] if val_metrics is not None else None

        if config.model_name in ["ogcf", "ogcf_graph"]:
            avg_cls = ogcf_loss_components["cls"] / steps if steps > 0 else 0
            avg_map = ogcf_loss_components["map"] / steps if steps > 0 else 0
            avg_ksp = ogcf_loss_components["kappa_sparse"] / steps if steps > 0 else 0
            avg_kent = ogcf_loss_components["kappa_ent"] / steps if steps > 0 else 0
            log_msg = (f"Epoch [{epoch + 1}/{config.epochs}] Loss: {avg_loss:.4f} "
                       f"(cls:{avg_cls:.4f} map:{avg_map:.4f} k_sp:{avg_ksp:.4f} k_ent:{avg_kent:.4f})")
            if val_metrics is not None:
                log_msg += (
                    f" | Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}"
                )
            if config.model_name == "ogcf_graph":
                graph_gate = getattr(model, "last_graph_gate", None)
                graph_conflict = getattr(model, "last_graph_conflict_mean", None)
                graph_logit = getattr(model, "last_graph_logit_delta", None)
                if graph_gate is not None:
                    log_msg += (
                        f" | Graph{'Val' if val_metrics is not None else 'Train'}Diag "
                        f"gate:{float(graph_gate.float().mean().item()):.3f} "
                        f"conf:{float(graph_conflict.float().mean().item()):.3f} "
                        f"g_logit:{float(graph_logit.float().mean().item()):.3f}"
                    )
        elif config.model_name in ["rcmammo_causal", "rcmammo_causal_graph",
                                     "ogcf_causal", "ogcf_causal_graph",
                                     "rca_causal", "rca_causal_graph"]:
            avg_edl = causal_loss_components["l_edl"] / steps if steps > 0 else 0
            avg_factual = causal_loss_components["l_factual"] / steps if steps > 0 else 0
            avg_causal = causal_loss_components["l_causal"] / steps if steps > 0 else 0
            avg_consistency = causal_loss_components["l_consistency"] / steps if steps > 0 else 0
            avg_causal_weight = causal_loss_components["lambda_causal_effective"] / steps if steps > 0 else 0
            avg_map_raw = causal_loss_components["l_map_raw"] / steps if steps > 0 else 0
            avg_map_w = causal_loss_components["l_map_weighted"] / steps if steps > 0 else 0
            causal_loss_label = (
                "CLS" if config.extra.get("causal_loss_family", "edl") == "ogcf_ce"
                else "EDL"
            )
            log_msg = (f"Epoch [{epoch + 1}/{config.epochs}] Loss: {avg_loss:.4f} "
                       f"({causal_loss_label}_do:{avg_edl:.4f} "
                       f"{causal_loss_label}_f:{avg_factual:.4f} "
                       f"causal:{avg_causal:.4f} cons:{avg_consistency:.4f} "
                       f"lambda:{avg_causal_weight:.3f} "
                       f"map_w:{avg_map_w:.4f} map_raw:{avg_map_raw:.1f})")
            if val_metrics is not None:
                log_msg += (
                    f" | Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}"
                )
            if val_metrics is not None and "factual_auc" in val_metrics:
                log_msg += (
                    f" | Val Factual AUC: {val_metrics['factual_auc']:.4f}"
                    f" | Val Factual AP: {val_metrics['factual_ap']:.4f}"
                )
            if is_ogcf_causal:
                rho = getattr(model, "last_causal_rho", None)
                intervention_delta = getattr(
                    model, "last_intervention_relative_norm", None
                )
                causal_logit = getattr(model, "last_causal_logit_delta", None)
                if rho is not None:
                    log_msg += (
                        f" | Causal{'Val' if val_metrics is not None else 'Train'}Diag "
                        f"rho:{float(rho.float().mean().item()):.3f} "
                        f"delta:{float(intervention_delta.float().mean().item()):.3f} "
                        f"c_logit:{float(causal_logit.float().mean().item()):.3f}"
                    )
            if is_ogcf_causal_graph and triple_diagnostic_steps > 0:
                diagnostics = {
                    key: value / triple_diagnostic_steps
                    for key, value in triple_diagnostics.items()
                }
                log_msg += (
                    " | TripleDiag "
                    f"rho:{diagnostics['rho']:.3f} "
                    f"g_gate:{diagnostics['graph_gate']:.3f} "
                    f"g_conf:{diagnostics['graph_conflict']:.3f} "
                    f"rect:{diagnostics['rectification']:.3f} "
                    f"kappa:{diagnostics['kappa']:.3f} "
                    f"delta:{diagnostics['intervention_delta']:.3f} "
                    f"g_logit:{diagnostics['graph_logit_delta']:.3f} "
                    f"c_logit:{diagnostics['causal_logit_delta']:.3f} "
                    f"conf_proj:{diagnostics['conflict_projection']:.3f} "
                    f"support:{diagnostics['supported_residual']:.3f} "
                    f"orth_err:{diagnostics['subspace_orthogonality']:.2e} "
                    f"beta:{diagnostics['beta']:.3f}"
                )
        else:
            log_msg = f"Epoch [{epoch + 1}/{config.epochs}] Loss: {avg_loss:.4f}"
            if val_metrics is not None:
                log_msg += (
                    f" | Val AUC: {val_auc:.4f} | Val AP: {val_ap:.4f}"
                )

        print(log_msg)

        history['loss'].append(avg_loss)
        if val_metrics is not None:
            history['auc'].append(val_auc)
        trained_epochs = epoch + 1

        log_file = os.path.join(config.save_dir, "training_log.txt")
        with open(log_file, "a") as f:
            f.write(log_msg + "\n")

        if val_metrics is not None:
            plot_training_curves(history['loss'], history['auc'], config.save_dir, f"{config.model_name}_{config.dataset_name}")

        if val_metrics is not None and val_auc > best_auc:
            best_auc = val_auc
            save_best_validation(val_metrics, checkpoint_epoch=epoch)
            print(f"Saved best model with AUC: {best_auc:.4f}")
            patience_counter = 0
        elif val_metrics is not None:
            patience_counter += 1
            if patience_counter >= patience:
                print(f">>> Early stopping triggered at epoch {epoch + 1}")
                break

    if val_loader is None:
        checkpoint_path = os.path.join(config.save_dir, "final_model.pth")
        checkpoint = {
            "epoch": trained_epochs - 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "selection": "fixed_final_epoch",
        }
        torch.save(checkpoint, checkpoint_path)
        final_metrics = {
            "training_protocol": "train_test_only",
            "checkpoint_selection": "fixed_final_epoch",
            "trained_epochs": trained_epochs,
        }
    else:
        checkpoint_path = os.path.join(config.save_dir, "best_model.pth")
        final_metrics = {"best_val_auc": best_auc}
    if test_loader is not None and config.extra.get("evaluate_test", True):
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=True
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        test_metrics = evaluate_model(model, test_loader, device, config)
        final_metrics.update({
            "test_auc": test_metrics["auc"],
            "test_ap": test_metrics["ap"],
            "test_acc": test_metrics["acc"],
            "test_f1": test_metrics["f1"],
            "test_samples": len(test_indices),
            "best_epoch": int(checkpoint["epoch"]) + 1,
        })
        test_prediction_frame = _pd.DataFrame({
            "row_index": [int(index) for index in test_indices],
            "target": np.asarray(test_metrics["targets"], dtype=int),
            "probability": np.asarray(test_metrics["preds"], dtype=float),
        })
        if "factual_preds" in test_metrics:
            test_prediction_frame["factual_probability"] = np.asarray(
                test_metrics["factual_preds"], dtype=float
            )
            final_metrics["test_factual_auc"] = test_metrics["factual_auc"]
            final_metrics["test_factual_ap"] = test_metrics["factual_ap"]
        test_prediction_frame.to_csv(
            os.path.join(config.save_dir, "test_predictions.csv"), index=False
        )
        checkpoint_label = (
            "fixed final-epoch checkpoint"
            if val_loader is None else "best validation checkpoint"
        )
        test_message = (
            f">>> Final Test ({checkpoint_label}): "
            f"AUC={test_metrics['auc']:.4f} AP={test_metrics['ap']:.4f} "
            f"Acc={test_metrics['acc']:.4f} "
            f"F1={test_metrics['f1']:.4f} N={len(test_indices)}"
        )
        print(test_message)
        with open(os.path.join(config.save_dir, "training_log.txt"), "a") as handle:
            handle.write(test_message + "\n")
    with open(os.path.join(config.save_dir, "final_metrics.json"), "w") as handle:
        json.dump(final_metrics, handle, indent=2)
    if val_loader is None:
        print(
            f">>> Training Complete! Fixed epochs: {trained_epochs}; "
            "test evaluated once."
        )
        return final_metrics.get("test_auc")
    print(f">>> Training Complete! Best validation AUC: {best_auc:.4f}")
    return best_auc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unified Training Script")
    parser.add_argument("--config", type=str, default="ogcf_causal_graph_inbreast",
                        help=f"Preset config name. Available: {list(PRESET_CONFIGS.keys())}")
    parser.add_argument("--model", type=str, default=None, help="Override model name")
    parser.add_argument("--dataset", type=str, default=None, help="Override dataset (inbreast/cdd)")
    parser.add_argument("--csv_path", type=str, default=None, help="Override CSV path")
    parser.add_argument("--save_dir", type=str, default=None, help="Override save directory")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--vis_dim", type=int, default=None, help="Override visual dimension")
    parser.add_argument("--kfold", type=int, default=0, help="Run K-Fold CV (e.g. --kfold 5)")
    parser.add_argument("--clip_path", type=str, default=None,
                        help="Local CLIP text model directory (offline)")
    parser.add_argument("--gmic_weights", type=str, default=None,
                        help="Local GMIC checkpoint path")
    parser.add_argument("--warmstart_checkpoint", type=str, default=None,
                        help="Trained CLEAR-Mammo checkpoint used to initialize compatible modules")
    parser.add_argument("--evaluation_checkpoint", type=str, default=None,
                        help="Evaluate a trained checkpoint without updating parameters")
    parser.add_argument("--warmstart_lr_ratio", type=float, default=None,
                        help="LR multiplier for parameters loaded from warm-start checkpoint")
    parser.add_argument("--warmstart_scope",
                        choices=["shared", "graph", "causal", "all"],
                        default=None,
                        help="Select compatible components to load from a CLEAR checkpoint")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--num_workers", type=int, default=None,
                        help="DataLoader worker processes")
    parser.add_argument("--train_ratio", type=float, default=None,
                        help="Override train split ratio")
    parser.add_argument(
        "--train_test_only", action="store_true",
        help=(
            "Create a stratified train/test split from the complete dataset, "
            "train for fixed epochs without validation or early stopping, and "
            "evaluate the test cohort once at the end"
        ),
    )
    parser.add_argument(
        "--split_seed", type=int, default=None,
        help="Independent random seed for a reproducible data split",
    )
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None,
                        help="Override gradient accumulation steps")
    parser.add_argument("--early_stopping_patience", type=int, default=None,
                        help="Override early stopping patience")
    parser.add_argument("--lambda_causal", type=float, default=None)
    parser.add_argument("--causal_loss_family", choices=["edl", "ogcf_ce"],
                        default=None)
    parser.add_argument("--causal_objective", choices=["uncertainty", "label_aware"],
                        default=None)
    parser.add_argument("--probability_margin", type=float, default=None)
    parser.add_argument("--consistency_weight", type=float, default=None)
    parser.add_argument("--causal_start_epoch", type=int, default=None)
    parser.add_argument("--causal_warmup_epochs", type=int, default=None)
    parser.add_argument("--factual_weight", type=float, default=None)
    parser.add_argument("--report_corruption_prob", type=float, default=None)
    parser.add_argument("--report_corruption_max_changes", type=int, default=None)
    parser.add_argument("--gat_dropout", type=float, default=None)
    parser.add_argument("--graph_gate_init", type=float, default=None)
    parser.add_argument("--graph_max_strength", type=float, default=None)
    parser.add_argument(
        "--graph_logit_max_strength", type=float, default=None,
        help="Deprecated compatibility option; graph logits cannot bypass OGCF",
    )
    parser.add_argument("--graph_aux_weight", type=float, default=None,
                        help="Training-only CE weight for the Graph auxiliary classifier")
    parser.add_argument("--causal_gate_init", type=float, default=None)
    parser.add_argument("--causal_max_strength", type=float, default=None)
    parser.add_argument(
        "--causal_logit_max_strength", type=float, default=None,
        help="Deprecated compatibility option; direct causal logit residuals are disabled",
    )
    parser.add_argument("--causal_subspace_rank", type=int, default=None)
    parser.add_argument("--map_weight", type=float, default=None)
    parser.add_argument("--kappa_entropy", type=float, default=None)
    parser.add_argument("--ogcf_dropout", type=float, default=None)
    parser.add_argument("--ogcf_beta_init", type=float, default=None)
    parser.add_argument("--backbone_lr_ratio", type=float, default=None)
    parser.add_argument("--warmup_epochs", type=int, default=None)
    parser.add_argument("--new_module_lr", type=float, default=None)
    parser.add_argument("--freeze_visual_backbone_epochs", type=int, default=None)
    parser.add_argument("--split_mode", choices=["random", "csv"], default=None)
    parser.add_argument("--validation_ratio", type=float, default=None)
    parser.add_argument("--positive_sampling_fraction", type=float, default=None)
    parser.add_argument("--disable_balanced_sampling", action="store_true")
    parser.add_argument("--focal_gamma", type=float, default=None)
    parser.add_argument("--unfreeze_clip_layers", type=int, default=None)
    parser.add_argument("--clip_lr_ratio", type=float, default=None)
    parser.add_argument("--multi_view_fusion_type",
                        choices=["gated", "pretrained_mil"], default=None)
    parser.add_argument("--visual_unfreeze_scope", choices=["all", "last"],
                        default=None)
    parser.add_argument("--skip_final_test", action="store_true",
                        help="Do not evaluate the held-out official test split")
    parser.add_argument("--smoke_batches", type=int, default=0,
                        help="Run only N training batches, report peak GPU memory, then exit")

    args = parser.parse_args()

    if args.clip_path:
        clip_path = os.path.abspath(os.path.expanduser(args.clip_path))
        if not os.path.isdir(clip_path):
            parser.error(f"--clip_path is not a directory: {clip_path}")
        os.environ["CLEAR_MAMMO_CLIP_PATH"] = clip_path

    if args.config in PRESET_CONFIGS:
        config = PRESET_CONFIGS[args.config]
    else:
        parser.error(f"Unknown config: {args.config}")

    if args.model:
        config.model_name = args.model
    if args.dataset:
        config.dataset_name = args.dataset
    if args.csv_path:
        config.csv_path = args.csv_path
    if args.save_dir:
        config.save_dir = args.save_dir
    if args.epochs:
        config.epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.learning_rate = args.lr
    if args.vis_dim:
        config.vis_dim = args.vis_dim
    if args.gmic_weights:
        gmic_weights = os.path.abspath(os.path.expanduser(args.gmic_weights))
        if not os.path.isfile(gmic_weights):
            parser.error(f"--gmic_weights does not exist: {gmic_weights}")
        config.gmic_weights = gmic_weights
    if args.warmstart_checkpoint:
        warmstart_checkpoint = os.path.abspath(
            os.path.expanduser(args.warmstart_checkpoint)
        )
        if not os.path.isfile(warmstart_checkpoint):
            parser.error(
                f"--warmstart_checkpoint does not exist: {warmstart_checkpoint}"
            )
        config.extra["warmstart_checkpoint"] = warmstart_checkpoint
    if args.evaluation_checkpoint:
        evaluation_checkpoint = os.path.abspath(
            os.path.expanduser(args.evaluation_checkpoint)
        )
        if not os.path.isfile(evaluation_checkpoint):
            parser.error(
                f"--evaluation_checkpoint does not exist: {evaluation_checkpoint}"
            )
        config.extra["evaluation_checkpoint"] = evaluation_checkpoint
    if args.seed is not None:
        config.seed = args.seed
    if args.num_workers is not None:
        if args.num_workers < 0:
            parser.error("--num_workers must be >= 0")
        config.num_workers = args.num_workers
    if args.train_ratio is not None:
        if not 0.0 < args.train_ratio < 1.0:
            parser.error("--train_ratio must be between 0 and 1")
        config.train_ratio = args.train_ratio
    if args.gradient_accumulation_steps is not None:
        if args.gradient_accumulation_steps < 1:
            parser.error("--gradient_accumulation_steps must be >= 1")
        config.gradient_accumulation_steps = args.gradient_accumulation_steps
    if args.early_stopping_patience is not None:
        if args.early_stopping_patience < 1:
            parser.error("--early_stopping_patience must be >= 1")
        config.extra["early_stopping_patience"] = args.early_stopping_patience
    extra_overrides = {
        "lambda_causal": args.lambda_causal,
        "causal_loss_family": args.causal_loss_family,
        "causal_objective": args.causal_objective,
        "probability_margin": args.probability_margin,
        "consistency_weight": args.consistency_weight,
        "causal_start_epoch": args.causal_start_epoch,
        "causal_warmup_epochs": args.causal_warmup_epochs,
        "factual_weight": args.factual_weight,
        "report_corruption_prob": args.report_corruption_prob,
        "report_corruption_max_changes": args.report_corruption_max_changes,
        "gat_dropout": args.gat_dropout,
        "graph_gate_init": args.graph_gate_init,
        "graph_max_strength": args.graph_max_strength,
        "graph_logit_max_strength": args.graph_logit_max_strength,
        "graph_aux_weight": args.graph_aux_weight,
        "causal_gate_init": args.causal_gate_init,
        "causal_max_strength": args.causal_max_strength,
        "causal_logit_max_strength": args.causal_logit_max_strength,
        "causal_subspace_rank": args.causal_subspace_rank,
        "map_weight": args.map_weight,
        "kappa_entropy": args.kappa_entropy,
        "ogcf_dropout": args.ogcf_dropout,
        "ogcf_beta_init": args.ogcf_beta_init,
        "backbone_lr_ratio": args.backbone_lr_ratio,
        "warmup_epochs": args.warmup_epochs,
        "new_module_lr": args.new_module_lr,
        "warmstart_lr_ratio": args.warmstart_lr_ratio,
        "warmstart_scope": args.warmstart_scope,
        "split_mode": args.split_mode,
        "split_seed": args.split_seed,
        "validation_ratio": args.validation_ratio,
        "positive_sampling_fraction": args.positive_sampling_fraction,
        "focal_gamma": args.focal_gamma,
        "unfreeze_clip_layers": args.unfreeze_clip_layers,
        "clip_lr_ratio": args.clip_lr_ratio,
        "multi_view_fusion_type": args.multi_view_fusion_type,
        "visual_unfreeze_scope": args.visual_unfreeze_scope,
    }
    for key, value in extra_overrides.items():
        if value is not None:
            config.extra[key] = value
    if args.report_corruption_prob is not None and not 0.0 <= args.report_corruption_prob <= 1.0:
        parser.error("--report_corruption_prob must be within [0, 1]")
    if args.report_corruption_max_changes is not None and args.report_corruption_max_changes < 1:
        parser.error("--report_corruption_max_changes must be >= 1")
    if args.causal_start_epoch is not None and args.causal_start_epoch < 0:
        parser.error("--causal_start_epoch must be >= 0")
    if args.causal_warmup_epochs is not None and args.causal_warmup_epochs < 0:
        parser.error("--causal_warmup_epochs must be >= 0")
    if args.gat_dropout is not None and not 0.0 <= args.gat_dropout < 1.0:
        parser.error("--gat_dropout must be within [0, 1)")
    if args.graph_gate_init is not None and not 0.0 < args.graph_gate_init < 1.0:
        parser.error("--graph_gate_init must be within (0, 1)")
    if args.graph_max_strength is not None and not 0.0 < args.graph_max_strength <= 1.0:
        parser.error("--graph_max_strength must be within (0, 1]")
    if args.graph_logit_max_strength is not None and args.graph_logit_max_strength < 0:
        parser.error("--graph_logit_max_strength must be non-negative")
    if args.graph_aux_weight is not None and args.graph_aux_weight < 0:
        parser.error("--graph_aux_weight cannot be negative")
    if args.causal_gate_init is not None and not 0.0 < args.causal_gate_init < 1.0:
        parser.error("--causal_gate_init must be within (0, 1)")
    if args.causal_max_strength is not None and not 0.0 < args.causal_max_strength <= 1.0:
        parser.error("--causal_max_strength must be within (0, 1]")
    if args.causal_logit_max_strength is not None and args.causal_logit_max_strength < 0:
        parser.error("--causal_logit_max_strength must be non-negative")
    if args.causal_subspace_rank is not None and args.causal_subspace_rank < 1:
        parser.error("--causal_subspace_rank must be at least 1")
    if args.map_weight is not None and args.map_weight < 0:
        parser.error("--map_weight must be non-negative")
    if args.kappa_entropy is not None and args.kappa_entropy < 0:
        parser.error("--kappa_entropy must be non-negative")
    if args.ogcf_dropout is not None and not 0.0 <= args.ogcf_dropout < 1.0:
        parser.error("--ogcf_dropout must be within [0, 1)")
    if args.ogcf_beta_init is not None and not 0.0 <= args.ogcf_beta_init <= 1.0:
        parser.error("--ogcf_beta_init must be within [0, 1]")
    if args.backbone_lr_ratio is not None and args.backbone_lr_ratio <= 0:
        parser.error("--backbone_lr_ratio must be positive")
    if args.warmup_epochs is not None and args.warmup_epochs < 1:
        parser.error("--warmup_epochs must be >= 1")
    if args.new_module_lr is not None and args.new_module_lr <= 0:
        parser.error("--new_module_lr must be positive")
    if args.warmstart_lr_ratio is not None and not 0.0 < args.warmstart_lr_ratio <= 1.0:
        parser.error("--warmstart_lr_ratio must be within (0, 1]")
    if args.freeze_visual_backbone_epochs is not None:
        if args.freeze_visual_backbone_epochs < 0:
            parser.error("--freeze_visual_backbone_epochs must be >= 0")
        # A zero-length freeze is the explicit "train the visual backbone from
        # epoch 1" setting.  Treating zero as a permanent freeze both reverses
        # that meaning and crashes modality-specific baselines that do not own
        # a visual_backbone attribute.
        config.freeze_visual_backbone = args.freeze_visual_backbone_epochs > 0
        config.freeze_visual_backbone_epochs = args.freeze_visual_backbone_epochs
    if args.validation_ratio is not None and not 0.0 < args.validation_ratio < 1.0:
        parser.error("--validation_ratio must be within (0, 1)")
    if args.train_test_only:
        config.extra["train_test_only"] = True
    if (args.positive_sampling_fraction is not None
            and not 0.0 < args.positive_sampling_fraction < 1.0):
        parser.error("--positive_sampling_fraction must be within (0, 1)")
    if args.disable_balanced_sampling:
        config.extra["positive_sampling_fraction"] = None
    if args.focal_gamma is not None and args.focal_gamma < 0:
        parser.error("--focal_gamma must be non-negative")
    if args.unfreeze_clip_layers is not None and args.unfreeze_clip_layers < 0:
        parser.error("--unfreeze_clip_layers must be non-negative")
    if args.clip_lr_ratio is not None and args.clip_lr_ratio <= 0:
        parser.error("--clip_lr_ratio must be positive")
    if args.skip_final_test:
        config.extra["evaluate_test"] = False
    if args.smoke_batches < 0:
        parser.error("--smoke_batches must be >= 0")
    config.extra["smoke_batches"] = args.smoke_batches

    if args.kfold < 0 or args.kfold == 1:
        parser.error("--kfold requires at least two folds or zero to disable")
    if args.kfold > 0:
        if args.split_mode == "random":
            parser.error("--kfold creates explicit patient-level partitions")
        if args.epochs is None:
            config.epochs = 50
        if args.early_stopping_patience is None:
            config.extra["early_stopping_patience"] = 5
        kfold_train(config, n_folds=args.kfold)
    else:
        train_with_config(config)
