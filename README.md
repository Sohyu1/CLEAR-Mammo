# CLEAR-Mammo

**Visually Audited LLM-Report Evidence for Trustworthy Mammography Screening**

Shilong Yang · Jiansong Zhang · Weicheng Xie · Juan Yu · Shuo Li · Linlin Shen

[Method](#method) · [Quick start](#quick-start) · [Data](#data) · [Training](#training) · [Evaluation](#evaluation) · [License](#license)

CLEAR-Mammo is a PyTorch framework for classifying a four-view mammography examination as **benign** or **suspicious or malignant**. It checks the findings in an LLM-generated report against the mammograms before combining image and text features.

For example, a report may describe a mass in the correct breast but assign it an unsupported margin. CLEAR-Mammo can adjust the representation of that attribute while retaining evidence for the mass and its location. The model updates internal features. The input report remains unchanged.

## Method

Each examination supplies four mammograms and one structured report. A visual encoder extracts patch features from each view. The report enters the model twice, as a graph of clinical concepts and as a sequence of text tokens.

| Stage | What it does | Implementation |
| --- | --- | --- |
| **TCR** · Traceable Concept Rectification | Links findings to their locations and attributes. Each graph node attends to image patches from the same view to estimate visual support and correct conflicting features. | [TCR.py](src/models/TCR.py) |
| **ASI** · Adaptive Subspace Intervention | Projects the remaining disagreement between text tokens and image features onto a learned low-rank subspace. A patient-specific gate controls how much to remove. | [ASI.py](src/models/ASI.py) |
| **DCF** · Decoupled Conflict Fusion | Retrieves report context for each visual patch. It preserves the component parallel to the visual feature and attenuates the orthogonal component according to the estimated conflict. | [DCF.py](src/models/DCF.py) |

[The main model](src/models/CLEAR_Mammo.py) connects the three stages. During training, the same [fusion classifier](src/models/standard_fusion.py) processes the report features before and after ASI. The [paired evidential loss](src/function/losses.py) supervises both predictions. At inference, the model uses the post-intervention prediction.

### Results reported in the manuscript

| Dataset | Patient-level AUROC |
| --- | ---: |
| INBreast | 0.8947 |
| VinDr-Mammo | 0.9630 |

These are point estimates reported separately for each dataset. The examples below use patient assignments supplied in a local CSV. The original split manifests, initialization files and patient-level predictions are not included in this repository.

## Quick start

Run all commands from the repository root in a fresh Python 3.11 environment. Choose a matching PyTorch and torchvision build for your hardware. The example below uses PyTorch 2.6. Full-resolution training is intended for a CUDA GPU.

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m src.train_files.train_unified --help
```

### Prepare model weights

| Asset | How to prepare it |
| --- | --- |
| [CLIP text encoder and tokenizer](https://huggingface.co/openai/clip-vit-base-patch32) | Run `python scripts/prepare_clip_assets.py` with internet access. It exports the text model and tokenizer to `weights/clip-vit-base-patch32/`. For an existing export, pass `--clip_path` to the trainer. |
| [CoC-Tiny visual backbone](https://github.com/ma-xu/Context-Cluster) | Obtain the CoC-Tiny classification checkpoint and place it at `dataloader/model_best.pth.tar`, or set `CLEAR_MAMMO_COC_WEIGHTS` to the checkpoint path. |
| Additional GMIC initialization | Optional. Pass a compatible checkpoint with `--gmic_weights`. The visual encoder still requires CoC-Tiny. |

The trainer loads these assets locally. Use trusted checkpoints and check that any task-specific pretraining data exclude the evaluation patients.

## Data

Prepare a UTF-8 CSV for each dataset, with one row per patient and a unique pseudonymous identifier. Use `0` for benign and `1` for suspicious or malignant. Paths can be absolute or relative to the directory where you run the command.

For the commands below, assign each patient to exactly one split in the `split` column. Use `train` for optimization, `val` for checkpoint selection and `test` for final evaluation. Keep all views and the report for each patient together. Ensure that validation and test sets each contain both classes so AUROC is defined.

The example shows one fictional examination. A complete input CSV must include patients in all three splits.

```text
private/
├── inbreast.csv
├── vindr.csv
└── demo-001/
    ├── LCC.png
    ├── LMLO.png
    ├── RCC.png
    ├── RMLO.png
    └── report.json
```

```csv
patient_id,path,json_path,label,split
demo-001,private/demo-001,private/demo-001/report.json,0,train
```

**Images.** Supply preprocessed 8-bit grayscale images for the left and right craniocaudal (CC) and mediolateral oblique (MLO) views. The [data loader](dataloader/dataloader.py) center-crops or pads each view to 2688 × 896 pixels (height × width). The visual backbone expects this geometry.

**Report.** Supply one generated JSON report for all four views. Include `Report_Section_2_Main_Findings` as a list, using `[]` when there are no findings. DICOM conversion and report generation are outside the training pipeline.

```json
{
  "Report_Section_1_Background": {"breast_composition": "b_Scattered"},
  "Report_Section_2_Main_Findings": [
    {
      "finding_type": "Mass",
      "localization": {"laterality": "Left", "quadrant": "UOQ"},
      "mass_descriptors": {"shape": "Oval", "margin": "Circumscribed"}
    }
  ],
  "Report_Section_3_Associated_Features": {},
  "Report_Section_4_Conclusion": {}
}
```

> **Prevent label leakage.** Generate reports from the images and reporting instructions alone. The [text serializer](src/utilities/report_perturbation.py) reads `final_birads_category` when present. Exclude any field copied from the reference assessment, pathology outcome or target label.

Obtain each dataset under its own access terms. Keep images, reports, patient identifiers, split manifests and predictions out of version control.

## Training

### Model names and training presets

The full model is `CLEARMammo` in [CLEAR_Mammo.py](src/models/CLEAR_Mammo.py). Its three building blocks are [TCR](src/models/TCR.py), [ASI](src/models/ASI.py) and [DCF](src/models/DCF.py). Use the following names with `--config`.

| Method in the paper | INBreast | VinDr-Mammo |
| --- | --- | --- |
| **CLEAR-Mammo** (TCR + ASI + DCF) | `clear_mammo_inbreast` | `clear_mammo_vindr` |
| DCF | `dcf_inbreast` | `dcf_vindr` |
| DCF + TCR | `dcf_tcr_inbreast` | `dcf_tcr_vindr` |
| DCF + ASI | `dcf_asi_inbreast` | `dcf_asi_vindr` |

The trainer sets `asi_mode=True` for CLEAR-Mammo. If you call `CLEARMammo.forward` directly, pass `asi_mode=True` to run all three stages. The default `False` runs the DCF + TCR ablation.

The RCML and RCA baselines use the same module suffixes. For example, `rcml_tcr_asi_inbreast` selects RCML + TCR + ASI. Run `python -m src.train_files.train_unified --help` for the full list.

**Updating existing runs.** Use the current preset names in scripts. Module options include `--tcr_gate_init`, `--asi_rank` and `--dcf_dropout`. The trainer translates parameter names from earlier full checkpoints for evaluation and warm starts. For direct PyTorch loading, apply [`normalize_checkpoint_keys`](src/utilities/checkpoint_names.py) to the model state dictionary before calling `model.load_state_dict`.

### Train CLEAR-Mammo

Choose the command for your dataset. Both presets enable TCR, ASI and DCF. The [trainer](src/train_files/train_unified.py) reads the patient assignments from the CSV with `--split_mode csv`. For comparisons across methods, reuse the same CSV and use a separate output directory for each run.

**INBreast**

```bash
python -m src.train_files.train_unified --config clear_mammo_inbreast --csv_path private/inbreast.csv --save_dir runs/inbreast --split_mode csv --epochs 50 --early_stopping_patience 5 --num_workers 0
```

**VinDr-Mammo**

```bash
python -m src.train_files.train_unified --config clear_mammo_vindr --csv_path private/vindr.csv --save_dir runs/vindr --split_mode csv --epochs 50 --early_stopping_patience 5 --num_workers 0
```

**Report perturbation.** Both presets perturb a training report with probability 0.2, changing up to two eligible fields. The text and graph branches receive the same modified report. Validation and test reports remain unchanged. Use `--report_corruption_prob 0` to disable this augmentation.

**Checkpoint selection.** Training runs for up to 50 epochs and stops after five consecutive epochs without an improvement in validation AUROC. The trainer reloads the checkpoint with the highest validation AUROC and evaluates it on the test set.

## Evaluation

The commands above write results to `runs/inbreast/` and `runs/vindr/`, respectively.

| File | Contents |
| --- | --- |
| `split_manifest.json`, `run_manifest.json` | Row indices, settings and file fingerprints |
| `best_model.pth` | Checkpoint selected by validation AUROC |
| `best_val_predictions.csv`, `test_predictions.csv` | Patient-level predictions with zero-based row indices into the input CSV |
| `final_metrics.json` | Best validation AUROC and held-out test metrics, including AUROC, average precision, accuracy and F1 |

To evaluate a saved model without updating its parameters, pair the checkpoint with the same input CSV used for training, preserving its row order and split assignments. The following command writes `evaluation_metrics.json` and prediction files to a separate directory.

```bash
python -m src.train_files.train_unified --config clear_mammo_inbreast --csv_path private/inbreast.csv --split_mode csv --evaluation_checkpoint runs/inbreast/best_model.pth --save_dir runs/eval/inbreast --num_workers 0
```

In the prediction CSVs, `probability` is the post-intervention probability of class 1. When present, `factual_probability` is the corresponding probability before ASI.

## License

CLEAR-Mammo is distributed under the [GNU Affero General Public License v3.0 or later](LICENSE) (AGPL-3.0-or-later). See [third-party notices](THIRD_PARTY_NOTICES.md) for GMIC and Context Cluster. Datasets and pretrained weights remain subject to their providers’ terms.

This code is intended for research. It has not been validated for clinical use.
