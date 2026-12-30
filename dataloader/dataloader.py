# -*- coding: utf-8 -*-
import os
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
FOLDER_VIEW_MAP = {
    "L_CC":  ["LCC", "L-CC", "L_CC"],
    "L_MLO": ["LMLO", "L-MLO", "L_MLO"],
    "R_CC":  ["RCC", "R-CC", "R_CC"],
    "R_MLO": ["RMLO", "R-MLO", "R_MLO"],
}

VIEW_ORDER = ["L_CC", "L_MLO", "R_CC", "R_MLO"]


class INBreastPatientDataset(Dataset):
    """Load four mammograms and precomputed model inputs for one patient."""

    def __init__(self, csv_path, use_text=True, return_graph=False, load_images=True):
        self.use_text = use_text
        self.return_graph = return_graph
        self.load_images = load_images
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        self.normalize = transforms.Normalize(mean=self.mean, std=self.std)
        df = pd.read_csv(csv_path, dtype={"patient_id": str}, keep_default_na=False)
        df["patient_id"] = df["patient_id"].str.strip()
        if df["patient_id"].eq("").any() or df["patient_id"].duplicated().any():
            raise ValueError("Expected a unique, non-empty patient_id per row")
        self.patient_data = {}
        for _, row in df.iterrows():
            pid = row["patient_id"]
            folder = row["path"]
            view_dict = {}
            for view_name, candidates in FOLDER_VIEW_MAP.items():
                for cand in candidates:
                    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tiff"):
                        full = os.path.join(folder, f"{cand}{ext}")
                        if os.path.exists(full):
                            r = row.copy()
                            r["path"] = full
                            view_dict[view_name] = r
                            break
                    if view_name in view_dict:
                        break
            self.patient_data[pid] = {
                "label": int(row["label"]),
                "inputs": row["inputs_path"] if use_text else None,
                "views": view_dict,
            }

        self.patient_ids = list(self.patient_data.keys())

    def __len__(self):
        return len(self.patient_ids)

    # ================================================================
    # Image processing
    # ================================================================
    def _process_image(self, img_path):
        TARGET_H, TARGET_W = 2688, 896
        if os.path.exists(img_path):
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                img = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)
        else:
            img = np.zeros((TARGET_H, TARGET_W), dtype=np.uint8)

        h, w = img.shape
        canvas = np.zeros((TARGET_H, TARGET_W), dtype=img.dtype)

        if h <= TARGET_H:
            h_start, h_end, img_h_start, img_h_end = 0, h, 0, h
        else:
            start = (h - TARGET_H) // 2
            h_start, h_end, img_h_start, img_h_end = 0, TARGET_H, start, start + TARGET_H

        if w <= TARGET_W:
            w_start, w_end, img_w_start, img_w_end = (TARGET_W - w) // 2, (TARGET_W - w) // 2 + w, 0, w
        else:
            start = (w - TARGET_W) // 2
            w_start, w_end, img_w_start, img_w_end = 0, TARGET_W, start, start + TARGET_W

        canvas[h_start:h_end, w_start:w_end] = img[img_h_start:img_h_end, img_w_start:img_w_end]
        img_float = canvas.astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_float).unsqueeze(0).repeat(3, 1, 1)
        return self.normalize(img_tensor)

    @staticmethod
    def _read_inputs(path, return_graph):
        with np.load(path, allow_pickle=False) as archive:
            ids = torch.as_tensor(archive["input_ids"], dtype=torch.long)
            mask = torch.as_tensor(archive["attention_mask"], dtype=torch.long)
            if ids.shape != (4, 77) or mask.shape != ids.shape:
                raise ValueError("Expected input_ids and attention_mask of shape (4, 77)")
            if (ids < 0).any() or (ids >= 49408).any() or not ((mask == 0) | (mask == 1)).all():
                raise ValueError("Invalid CLIP input IDs or attention mask")
            if (mask.sum(dim=1) == 0).any():
                raise ValueError("Each view requires at least one valid token")
            text = {"input_ids": ids, "attention_mask": mask}
            if not return_graph:
                return text, None
            nodes = torch.as_tensor(archive["node_embeddings"], dtype=torch.float32)
            adj = torch.as_tensor(archive["adjacency"], dtype=torch.float32)
            if nodes.ndim != 2 or nodes.shape[1] != 512 or nodes.shape[0] < 1:
                raise ValueError("Expected node_embeddings of shape (N, 512) with N >= 1")
            if adj.shape != (len(nodes), len(nodes)):
                raise ValueError("Expected a square adjacency matrix matching the nodes")
            if not torch.isfinite(nodes).all() or not torch.isfinite(adj).all():
                raise ValueError("Non-finite graph input")
            return text, (nodes, adj)

    def __getitem__(self, idx):
        info = self.patient_data[self.patient_ids[idx]]
        images, missing = [], []
        for view in VIEW_ORDER:
            row = info["views"].get(view)
            missing.append(row is None)
            if not self.load_images:
                images.append(torch.zeros(3, 1, 1))
            elif row is None:
                images.append(torch.zeros(3, 2688, 896))
            else:
                images.append(self._process_image(row["path"]))
        text, graph = self._read_inputs(info["inputs"], self.return_graph) if self.use_text else ({}, None)
        result = (torch.stack(images), text, torch.tensor(missing, dtype=torch.bool),
                  torch.tensor(info["label"], dtype=torch.long))
        return result + (graph,) if self.return_graph else result
