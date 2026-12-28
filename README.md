# CLEAR-Mammo

**Visually Audited LLM-Report Evidence for Trustworthy Mammography Screening**

Shilong Yang · Jiansong Zhang · Juan Yu · Shuo Li · Linlin Shen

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

[The main model](src/models/CLEAR_Mammo.py) connects the three stages. During training, the same [fusion classifier](src/models/standard_fusion.py) processes the report features before and after ASI. The [paired evidential loss](src/function/rcml_loss.py) supervises both predictions. At inference, the model uses the post-intervention prediction.

### Results reported in the manuscript

| Dataset | Eligible examinations | Patient-level AUROC |
| --- | ---: | ---: |
| INBreast | 75 | 0.8947 |
| VinDr-Mammo | 4,999 | 0.9630 |

The manuscript reports five-fold cross-validation within each dataset. This repository provides reference training code. The original fold assignments, initialization files and per-fold predictions are unavailable here. The commands below generate new partitions, so individual runs may differ from the reported results.

## Quick start

Run the commands from the repository root. The partition tests use only the Python standard library and synthetic records. They require no mammograms, checkpoints or GPU.

```bash
python -m unittest discover -s tests -p test_patient_folds.py -v
```

For the full test suite and training, use a fresh Python 3.11 environment. Choose a matching PyTorch and torchvision build for your hardware. The example below uses PyTorch 2.6. Full-resolution training is intended for a CUDA GPU.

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

Prepare one UTF-8 CSV per dataset, with one row per patient and a unique pseudonymous identifier. Use `0` for benign and `1` for suspicious or malignant. Paths can be absolute or relative to the directory where you run the command.

The following example illustrates the format for one fictional examination. Five-fold training requires a complete cohort.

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
patient_id,path,json_path,label
demo-001,private/demo-001,private/demo-001/report.json,0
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

### Run five-fold cross-validation

Choose the command for your dataset. Use a fresh output directory for each run. The preset names retain the original training identifiers. Both commands enable TCR, ASI and DCF.

**INBreast**

```bash
python -m src.train_files.train_unified --config ogcf_causal_graph_inbreast --csv_path private/inbreast.csv --save_dir runs/inbreast --kfold 5 --seed 42 --validation_ratio 0.15 --epochs 50 --early_stopping_patience 5 --num_workers 0
```

**VinDr-Mammo**

```bash
python -m src.train_files.train_unified --config ogcf_causal_graph_vindr --csv_path private/vindr.csv --save_dir runs/vindr --kfold 5 --seed 42 --validation_ratio 0.15 --epochs 50 --early_stopping_patience 5 --num_workers 0
```

- **Splits.** The [patient splitter](src/train_files/patient_folds.py) shuffles patient IDs without label stratification. Each patient enters the outer test set once. A second shuffle reserves 15% of the remaining patients for validation. Seed 42 and the validation fraction are reference settings.
- **Input checks.** The splitter rejects duplicate patient IDs, reused input paths, missing views, malformed reports and single-class partitions. It stops if AUROC would be undefined. Check independently for duplicate examinations stored under different IDs or paths.
- **Report perturbation.** Both presets perturb a training report with probability 0.2, changing up to two eligible fields. The text and graph branches receive the same modified report. Validation and test reports remain unchanged. Use `--report_corruption_prob 0` to disable this augmentation.
- **Checkpoint selection.** Training runs for up to 50 epochs and stops after five consecutive epochs without a validation AUROC improvement. The trainer reloads the best validation checkpoint for the held-out test fold.

### Reuse a split across methods

To compare methods on the same patients, create the partitions once. This step checks the local inputs and writes five CSV files without training a model.

```bash
python -m src.train_files.patient_folds private/inbreast.csv runs/splits --folds 5 --seed 42 --validation-ratio 0.15
```

Train one fold using its explicit `train`, `val` and `test` assignments. Omit `--kfold` when using an existing partition. Repeat for folds 2–5 with the corresponding paths and separate output directories.

```bash
python -m src.train_files.train_unified --config ogcf_causal_graph_inbreast --csv_path runs/splits/fold_1/partition.csv --split_mode csv --save_dir runs/replay/fold_1 --epochs 50 --early_stopping_patience 5 --num_workers 0
```

## Evaluation

After the five-fold INBreast command, the first fold is in `runs/inbreast/fold_1/`. Each fold has its own outputs.

| File | Contents |
| --- | --- |
| `partition.csv` | Patient-level assignments generated by the splitter |
| `split_manifest.json`, `run_manifest.json` | Row indices, settings and file fingerprints |
| `best_model.pth` | Checkpoint selected by validation AUROC |
| `best_val_predictions.csv`, `test_predictions.csv` | Patient-level predictions with zero-based row indices into the partition CSV |
| `final_metrics.json` | Best validation AUROC and held-out test metrics, including AUROC, average precision, accuracy and F1 |

To evaluate a saved model without updating its parameters, pair the checkpoint with the exact partition used to train it. The following command writes `evaluation_metrics.json` and prediction files to a separate directory.

```bash
python -m src.train_files.train_unified --config ogcf_causal_graph_inbreast --csv_path runs/inbreast/fold_1/partition.csv --split_mode csv --evaluation_checkpoint runs/inbreast/fold_1/best_model.pth --save_dir runs/eval/fold_1 --num_workers 0
```

In the prediction CSVs, `probability` is the post-intervention probability of class 1. When present, `factual_probability` is the corresponding probability before ASI.

## License

CLEAR-Mammo is distributed under the [GNU Affero General Public License v3.0 or later](LICENSE) (AGPL-3.0-or-later). See [third-party notices](THIRD_PARTY_NOTICES.md) for GMIC and Context Cluster. Datasets and pretrained weights remain subject to their providers’ terms.

This code is intended for research. It has not been validated for clinical use.
