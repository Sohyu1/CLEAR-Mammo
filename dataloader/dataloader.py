# -*- coding: utf-8 -*-
import os
import re
import cv2
import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import CLIPTokenizer

from src.utilities.offline_assets import resolve_clip_path


FOLDER_VIEW_MAP = {
    "L_CC":  ["LCC", "L-CC", "L_CC"],
    "L_MLO": ["LMLO", "L-MLO", "L_MLO"],
    "R_CC":  ["RCC", "R-CC", "R_CC"],
    "R_MLO": ["RMLO", "R-MLO", "R_MLO"],
}

VIEW_ORDER = ["L_CC", "L_MLO", "R_CC", "R_MLO"]


class INBreastPatientDataset(Dataset):
    """
    统一数据集: 每个患者一行 CSV, path 指向包含 4 张图像的文件夹。

    CSV 格式:
        patient_id,path,density,birads,label,split,json_path

    文件夹内图像命名规则 (自动匹配): LCC.png / LMLO.png / RCC.png / RMLO.png
    """

    def __init__(self, csv_path, tokenizer_name="openai/clip-vit-base-patch32",
                 return_json=False, text_override=None, json_override=None,
                 load_images=True, report_corruption_prob=0.0,
                 report_corruption_max_changes=2):
        self.mean = [0.485, 0.456, 0.406]
        self.std = [0.229, 0.224, 0.225]
        self.normalize = transforms.Normalize(mean=self.mean, std=self.std)
        self.return_json = return_json
        self.load_images = load_images
        if not 0.0 <= report_corruption_prob <= 1.0:
            raise ValueError("report_corruption_prob must be within [0, 1]")
        if report_corruption_max_changes < 1:
            raise ValueError("report_corruption_max_changes must be >= 1")
        self.report_corruption_prob = float(report_corruption_prob)
        self.report_corruption_max_changes = int(report_corruption_max_changes)
        # Overrides are keyed by patient_id in JSON files, so their keys are
        # always strings.  CSV readers may infer a numeric patient_id; normalize
        # both maps here so a valid override cannot be silently ignored.
        self.text_override = {
            str(pid): text for pid, text in (text_override or {}).items()
        }
        # Graph-based models must see the same perturbed report as the text
        # encoder.  Otherwise the graph branch would still consume the clean
        # JSON during a report-corruption experiment.
        self.json_override = {
            str(pid): report for pid, report in (json_override or {}).items()
        }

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
                "views": view_dict,
            }

        self.patient_ids = list(self.patient_data.keys())
        self.use_text = tokenizer_name is not None
        if self.use_text:
            tokenizer_path = resolve_clip_path(tokenizer_name)
            self.tokenizer = CLIPTokenizer.from_pretrained(tokenizer_path, local_files_only=True)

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

    # ================================================================
    # JSON / Text helpers
    # ================================================================
    def _load_json(self, json_path):
        if pd.notna(json_path) and isinstance(json_path, str) and os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                return {}
        return {}

    def _get_json_for_view(self, row_data, pid=None):
        if row_data is None:
            return {}
        pid_key = str(pid) if pid is not None else None
        if pid_key is not None and pid_key in self.json_override:
            return self.json_override[pid_key]
        return self._load_json(row_data.get("json_path", ""))

    def _get_text_for_view(self, row_data, view_name, pid=None):
        if not self.use_text:
            return ""
        # Hallucination robustness eval: if a text override exists for this
        # patient, use it directly (the override already encodes the report
        # semantics, clean or corrupted). View prefix is still prepended.
        pid_key = str(pid) if pid is not None else None
        if pid_key is not None and pid_key in self.text_override:
            return f"Mammogram view {view_name}. {self.text_override[pid_key]}"
        if row_data is None:
            return "Missing view."

        data = self._load_json(row_data.get("json_path", ""))
        return self._text_from_json(data, view_name)

    def _text_from_json(self, data, view_name):
        """Serialize one supplied report for a view."""

        # Use the corrected json_to_text that reads Report_Section_* schema
        # (The previous code read stale global_context/meta/findings fields)
        try:
            from src.utilities.report_perturbation import json_to_text
            report_text = json_to_text(data)
            return f"Mammogram view {view_name}. {report_text}"
        except ImportError:
            # Fallback: minimal text if perturbation module unavailable
            return f"Mammogram view {view_name}. Mammogram report."

    def _maybe_corrupt_training_report(self, pid, info):
        """Sample one patient-level semantic corruption for this fetch.

        PyTorch seeds each DataLoader worker, so using its RNG here provides
        reproducible but changing perturbations across epochs.  The same JSON
        object is then used by both the CLIP and graph branches for all views.
        """
        if self.report_corruption_prob <= 0.0:
            return None
        pid_key = str(pid)
        if pid_key in self.text_override or pid_key in self.json_override:
            return None
        if torch.rand(()).item() >= self.report_corruption_prob:
            return None

        from src.utilities.report_perturbation import perturb_report

        for view_name in VIEW_ORDER:
            row_data = info["views"].get(view_name)
            if row_data is None:
                continue
            clean_report = self._load_json(row_data.get("json_path", ""))
            if not clean_report:
                continue
            n_changes = int(torch.randint(
                1, self.report_corruption_max_changes + 1, (1,)
            ).item())
            rng_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
            corrupted, changes = perturb_report(
                clean_report,
                np.random.default_rng(rng_seed),
                n_changes=n_changes,
            )
            if changes:
                return corrupted
        return None

    # ================================================================
    # Main getitem
    # ================================================================
    def __getitem__(self, idx):
        pid = self.patient_ids[idx]
        info = self.patient_data[pid]
        corrupted_report = self._maybe_corrupt_training_report(pid, info)

        imgs, raw_texts, mask_list, json_list = [], [], [], []

        for view_name in VIEW_ORDER:
            if view_name in info["views"]:
                row_data = info["views"][view_name]
                if self.load_images:
                    imgs.append(self._process_image(row_data["path"]))
                else:
                    imgs.append(torch.zeros((3, 1, 1)))
                if corrupted_report is not None:
                    raw_texts.append(self._text_from_json(corrupted_report, view_name))
                    json_list.append(corrupted_report)
                else:
                    raw_texts.append(self._get_text_for_view(row_data, view_name, pid=pid))
                    json_list.append(self._get_json_for_view(row_data, pid=pid))
                mask_list.append(False)
            else:
                image_shape = (3, 2688, 896) if self.load_images else (3, 1, 1)
                imgs.append(torch.zeros(image_shape))
                raw_texts.append("Missing mammogram view.")
                json_list.append({})
                mask_list.append(True)

        imgs_tensor = torch.stack(imgs)
        mask_tensor = torch.tensor(mask_list, dtype=torch.bool)

        if self.use_text:
            text_inputs = self.tokenizer(
                raw_texts, padding="max_length", max_length=77,
                truncation=True, return_tensors="pt"
            )
        else:
            text_inputs = {}

        label = torch.tensor(info["label"], dtype=torch.long)

        if self.return_json:
            return imgs_tensor, text_inputs, mask_tensor, label, json_list
        return imgs_tensor, text_inputs, mask_tensor, label
