# Do variational quantum layers and KAN heads help brain-tumour MRI classification?

Code and results for the paper:

> Yogesh Muralidharan, S. Pavithra, Vinurajkumar S, Arulananth T S. **Do Variational Quantum Layers and Kolmogorov–Arnold Heads Help Brain-Tumour MRI Classification? A Controlled Data-Efficiency Study on BRISC 2025.** *[Journal, year — to be added]*

The study compares an EfficientNet-B0 backbone with six classification heads that differ in one component at a time (a 4-qubit variational quantum circuit, a Radial Zernike KAN head, a B-spline KAN head, an MLP head, a linear head), plus three independently retrained baselines (ResNet-50, ConvNeXt-T, Swin-T), at 10/25/50/100% of the training data with three seeds each (108 runs), and with full-data five-fold ensembles. All differences are tested with paired McNemar tests and Holm correction.

## What reproduces what

| Paper | Notebook | Saved results |
|---|---|---|
| Tables 1–5, Figure 2 | `notebooks/01_data_efficiency_study.ipynb` | `results/data_efficiency/` |
| Table 6 — B-spline KAN, VQC + MLP, RZ-KAN ensembles | `notebooks/02_ablation_ensembles_5fold.ipynb` | `results/ensembles/` |
| Table 6 — full hybrid ensemble | `notebooks/03_full_model_5fold.ipynb`, then `notebooks/04_retrain_full_model_fold5.ipynb` | `results/ensembles/table6_ensembles.csv` |
| Table 6 — p-values | `notebooks/05_ensemble_significance_test.ipynb` | `results/ensembles/mcnemar_ensembles.csv` |

Notebooks 01, 02 and 03 contain the saved outputs of the runs that produced the paper's numbers. Notebooks 04 and 05 are the exact code that was run; their complete console output is in `logs/`.

## Data

BRISC 2025 (classification task), official split: 5,000 training images and a 1,000-image held-out test set in four classes (glioma, meningioma, no tumour, pituitary). The dataset is **not** redistributed here.

- Paper: Fateh et al., *Scientific Data* 13, 361 (2026), https://doi.org/10.1038/s41597-026-06753-y
- Dataset: https://doi.org/10.34740/kaggle/ds/7632487

The notebooks expect the Kaggle layout, `.../classification_task/train/<class>/` and `.../classification_task/test/<class>/`. Edit `TRAIN_DATA_ROOT` and `TEST_DATA_ROOT` in each Config cell to run elsewhere. Class indices follow torchvision `ImageFolder` (alphabetical): 0 glioma, 1 meningioma, 2 no_tumor, 3 pituitary.

## Environment

All experiments ran as Kaggle notebooks on a single NVIDIA T4 GPU (Python 3.12), in September 2026. The variational circuit is simulated exactly on the CPU with PennyLane's `default.qubit` device. Each notebook installs PennyLane in its first cell (`pip install pennylane`) and downloads ImageNet weights from torchvision, so internet access is required.

`requirements.txt` lists the package versions of Kaggle's GPU image, read with `pip freeze` in November 2026. The runs did not record their exact versions; the Kaggle image may have been updated in between, so these are the versions the code is known to run with, not a guaranteed record of the September runs. In particular, PennyLane 0.45.1 is the version `pip install pennylane` installed in November 2026; the runs used the release current in September 2026.

Approximate run times on one T4: notebook 01, about 11.6 GPU-hours of training plus evaluation overhead (split across two Kaggle sessions; the notebook resumes automatically); notebooks 02 and 03, several hours each; notebook 04, about 15 minutes; notebook 05, a few minutes.

## Running the notebooks

1. **01 — data-efficiency study.** Attach BRISC 2025 and run. If the 12-hour session limit stops it, attach the previous version's output as an input and run again; finished runs are skipped.
2. **02 — ablation ensembles.** Attach BRISC 2025 and run. Saves 15 checkpoints (`<config>_fold_<k>.pth`).
3. **03 — full hybrid ensemble.** Attach BRISC 2025 and run. Saves 5 checkpoints (`full_model_fold_<k>.pth`). Uses the same five folds as 02 (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`).
4. **04 — retrain fold 5.** Attach BRISC 2025 and the checkpoints from 03. See the note below.
5. **05 — ensemble significance tests.** Attach the checkpoints from 02 and 04; they are found automatically anywhere under `/kaggle/input`.

### Note on the fold-5 retrain (disclosed in the paper, Section 3.5)

In notebook 03, fold 5 of the full hybrid reached a validation macro-F1 of 0.9734, an outlier against folds 1–4 (0.9862–0.9941); the ensemble scored 98.90% on the test set. Fold 5 was retrained once on the identical split (notebook 04; new validation macro-F1 0.9897), giving the 99.00% reported in Table 6. This re-selection could only favour the hybrid model, and it remains the least accurate of the four ensembles.

## Results files

### `results/data_efficiency/`

| File | Contents |
|---|---|
| `data_efficiency_results.csv` | One row per run (108): `config`, `fraction`, `seed`, `n_train`, `n_val`, `lr`, `best_epoch`, `best_val_macro_f1`, `test_acc`, `test_macro_f1`, `test_weighted_f1`, `test_auc_ovr`, `n_errors`, `n_test`, `train_seconds`, `total_params`, `trainable_params`, `gpu` |
| `preds/<config>__f<fraction%>__s<seed>.csv` | Per-image test predictions for each run: `idx` (position in the `ImageFolder` test set), `true`, `pred`, `p0`–`p3` (softmax probabilities) |
| `paper_table_accuracy.csv` | Tables 2 and 3 (mean ± SD over seeds) |
| `mcnemar_by_seed.csv` | Every pre-specified McNemar test: discordant counts, raw and Holm-adjusted p-values |
| `mcnemar_summary.csv` | Table 4 |
| `cost_table.csv` | Table 5 (parameters and mean training minutes at 100% data) |
| `summary_by_config_fraction.csv` | Means and SDs per model and fraction |
| `accuracy_vs_training_fraction.png` | Figure 2 |

Config names: `full_model` (VQC + RZ-KAN), `vqc_mlp`, `rzkan_no_vqc` (RZ-KAN), `spline_kan` (B-spline KAN), `mlp_no_vqc` (MLP), `effnet_b0` (linear head), `resnet50`, `convnext_tiny`, `swin_t`.

The 108 data-efficiency runs saved predictions, not model weights.

### `results/ensembles/`

| File | Contents |
|---|---|
| `table6_ensembles.csv` | Test accuracy, macro-F1 and errors of the four five-fold ensembles (Table 6) |
| `mcnemar_ensembles.csv` | All six pairwise exact McNemar tests; Holm adjustment over the three pre-specified comparisons against the full hybrid |
| `ablation_ensembles_per_image_predictions.csv` | Per-image ensemble predictions of the B-spline KAN, VQC + MLP and RZ-KAN ensembles |
| `ablation_ensembles_metrics.csv` | Full metrics of those three ensembles from notebook 02 |

## Model weights

The 20 five-fold checkpoints (about 16 MB each) are not stored in this repository. *[TODO: link to the Zenodo record or Kaggle dataset/model holding them, or remove this section.]*

## Licence and citation

Code: MIT licence (see `LICENSE`). If you use this code or these results, please cite the paper above (see `CITATION.cff`). BRISC 2025 is subject to its own licence.
