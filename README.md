# CLEAR-Mammo

**Visually Audited LLM-Report Evidence for Trustworthy Mammography Screening**

Shilong Yang · Jiansong Zhang · Weicheng Xie · Juan Yu · Shuo Li · Linlin Shen

[Method](#method) · [Quick start](#quick-start) · [Data](#data) · [Training](#training) · [Evaluation](#evaluation) · [License](#license)

CLEAR-Mammo is a PyTorch framework for classifying a four-view mammography examination as **benign** or **suspicious or malignant**. It checks the findings in an LLM-generated report against the mammograms before combining image and text features.

This repository provides the model and a patient-level five-fold cross-validation framework. It takes four mammograms and precomputed report inputs per patient. Report generation, text preprocessing and graph construction are outside this release.

## Method

The visual encoder extracts patch features from each view. The report enters the model as a graph of clinical concepts and a sequence of text tokens.

| Stage | What it does | Implementation |
| --- | --- | --- |
| **TCR** · Traceable Concept Rectification | Links findings to their locations and attributes. Each graph node attends to image patches from the same view to estimate visual support and correct conflicting features. | [TCR.py](src/models/TCR.py) |
| **ASI** · Adaptive Subspace Intervention | Projects the remaining disagreement between text tokens and image features onto a learned low-rank subspace. A patient-specific gate controls how much to remove. | [ASI.py](src/models/ASI.py) |
| **DCF** · Decoupled Conflict Fusion | Retrieves report context for each visual patch. It preserves the component parallel to the visual feature and attenuates the orthogonal component according to the estimated conflict. | [DCF.py](src/models/DCF.py) |

[The main model](src/models/CLEAR_Mammo.py) connects the three stages. During training, the same [fusion classifier](src/models/standard_fusion.py) processes the report features before and after ASI. The [paired evidential loss](src/function/losses.py) supervises both predictions. At inference, the model uses the post-intervention prediction.

### Results reported in the manuscript

The manuscript reports the unweighted mean of the five held-out AUROCs for each dataset.

| Dataset | Mean AUROC |
| --- | ---: |
| INBreast | 0.8947 |
| VinDr-Mammo | 0.9630 |

The examples below generate new stratified partitions for a user-supplied cohort. The tests use synthetic inputs.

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
| [CLIP text encoder](https://huggingface.co/openai/clip-vit-base-patch32) | Run `python scripts/prepare_clip_assets.py` with internet access. It exports the text encoder to `weights/clip-vit-base-patch32/`. For an existing export, pass `--clip_path` to the trainer. |
| [CoC-Tiny visual backbone](https://github.com/ma-xu/Context-Cluster) | Obtain the CoC-Tiny classification checkpoint and place it at `dataloader/model_best.pth.tar`, or set `CLEAR_MAMMO_COC_WEIGHTS` to the checkpoint path. |
| Additional GMIC initialization | Optional. Pass a compatible checkpoint with `--gmic_weights`. The visual encoder still requires CoC-Tiny. |

The trainer loads these assets locally. Use trusted checkpoints and check that any task-specific pretraining data exclude the evaluation patients.

## Data

**Data availability.** This is a code-only release. The study data, cohort selection records, generated reports, precomputed features, original fold assignments and individual predictions are not publicly shared by the authors. Access to the underlying datasets is governed by their respective providers. The repository contains no trained study weights.

### Input format

Prepare one UTF-8 CSV per dataset with one row per patient. Use a unique pseudonymous identifier and label benign cases `0` and suspicious or malignant cases `1`. Paths may be absolute or relative to the repository root.

```csv
patient_id,path,inputs_path,label
```

Each image directory contains `LCC.png`, `LMLO.png`, `RCC.png` and `RMLO.png`. The [loader](dataloader/dataloader.py) crops or pads grayscale views to 2688 × 896 pixels. Each patient supplies one NumPy archive with the following arrays.

| Array | Shape | Contents |
| --- | --- | --- |
| `input_ids`, `attention_mask` | Each `[4, 77]` | CLIP token IDs and binary masks in the view order above |
| `node_embeddings` | `[N, 512]` | Precomputed concept vectors shared across views |
| `adjacency` | `[N, N]` | Normalized graph adjacency with self-loops in the same node order |

Use at least one node per graph. Keep the target label out of the model inputs. Store all patient data and precomputed inputs locally under `private/` or outside the repository. Do not publish the images, reports, features, patient identifiers, split files or predictions.

## Training

### Model names and training presets

The full model is `CLEARMammo` in [CLEAR_Mammo.py](src/models/CLEAR_Mammo.py). Its three building blocks are [TCR](src/models/TCR.py), [ASI](src/models/ASI.py) and [DCF](src/models/DCF.py). Use the following names with `--config`.

| Method in the paper | INBreast | VinDr-Mammo |
| --- | --- | --- |
| **CLEAR-Mammo** (TCR + ASI + DCF) | `clear_mammo_inbreast` | `clear_mammo_vindr` |
| DCF | `dcf_inbreast` | `dcf_vindr` |
| DCF + TCR | `dcf_tcr_inbreast` | `dcf_tcr_vindr` |
| DCF + ASI | `dcf_asi_inbreast` | `dcf_asi_vindr` |

### Five-fold cross-validation

Run one command per dataset from the repository root. Use a fresh output directory for each method.

```bash
python -m src.train_files.train_unified --config clear_mammo_inbreast --csv_path private/inbreast.csv --save_dir runs/inbreast --kfold 5
python -m src.train_files.train_unified --config clear_mammo_vindr --csv_path private/vindr.csv --save_dir runs/vindr --kfold 5
```

The [fold generator](src/train_files/patient_folds.py) groups patients by class, orders them by patient ID and distributes them across folds in turn. Reuse the same cohort, patient IDs and labels across methods. Each patient enters the test set exactly once, with all four views and the associated report inputs kept together.

For each run, the [trainer](src/train_files/train_unified.py) reserves one fold for testing. It uses the other four folds for training and validation, selects the checkpoint with the highest validation AUROC and evaluates it on the held-out fold.

## Evaluation

Each `fold_1/` through `fold_5/` directory contains the partition, training manifests, selected checkpoint, predictions and test metrics. The top-level `cv_summary.json` contains the five test AUROCs and their unweighted arithmetic mean. The calculation uses full precision before display rounding.

## License

CLEAR-Mammo is distributed under the [GNU Affero General Public License v3.0 or later](LICENSE) (AGPL-3.0-or-later). See [third-party notices](THIRD_PARTY_NOTICES.md) for GMIC and Context Cluster. Datasets and pretrained weights remain subject to their providers’ terms.

This code is intended for research. It has not been validated for clinical use.
