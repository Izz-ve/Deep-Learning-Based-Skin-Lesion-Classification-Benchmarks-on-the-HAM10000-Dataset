# Deep-Learning-Based-Skin-Lesion-Classification-Benchmarks-on-the-HAM10000-Dataset

Unified cross-validation benchmarking notebooks for skin lesion classification (**HAM10000** and **ISIC-2017**), comparing classical CNNs, Soft-Attention VGG16, and a Hybrid Quantum-Classical CNN (**HQCNN-P**).

> **Experiment Scope:**
> - All reported experiments were run **only on the HAM10000 and ISIC-2017 datasets**.
> - [MEDMNIST_classifier.ipynb](MEDMNIST_classifier.ipynb) (PneumoniaMNIST) is implemented and ready for future use, **but has not been run yet**.
> - `vit_b_16` (Vision Transformer) is included in the model registry and can be opted into in **Cell 4**, **but was not run** in the experiments.

---

## Classifier Notebooks

| Notebook | Dataset | Classes | Split Protocol | Balancing | Output Directory |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [HAM10000_classifier.ipynb](HAM10000_classifier.ipynb) | HAM10000 | 7 (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) | `StratifiedGroupKFold` (`lesion_id`, 10 folds, **7:1:2** train/val/test) | Training-only (`N_PER_CLASS = 2000`, leak-free) | `outputs_ham10000/` |
| [HAM10000_classifier_before_split.ipynb](HAM10000_classifier_before_split.ipynb) | HAM10000 | 7 (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) | `StratifiedKFold` (10 folds, **7:1:2** train/val/test) | Before-split (`N_PER_CLASS = 2000`) | `outputs_ham10000_before_split/` |
| [ISIC_classifier.ipynb](ISIC_classifier.ipynb) | ISIC-2017 | 3 (`bkl`, `mel`, `nv`) | `StratifiedKFold` (10 folds, **7:1:2** train/val/test) | Training-only (`N_PER_CLASS = 960`) | `outputs_isic/` |
| [MEDMNIST_classifier.ipynb](MEDMNIST_classifier.ipynb) | PneumoniaMNIST *(not run; for future use)* | 2 (`NL`, `PNA`) | `StratifiedKFold` (10 folds, **8:1:1** train/val/test) | None | `outputs_medmnist/` |

---

## Supported Models

All unified classifier notebooks share the same model registry (configured via `MODEL_NAME` in **Cell 4**):

- **`resnet18`** — ImageNet-pretrained ResNet-18
- **`resnet34`** — ImageNet-pretrained ResNet-34
- **`densenet121`** — ImageNet-pretrained DenseNet-121
- **`vit_b_16`** — ImageNet-pretrained Vision Transformer (`ViT-B/16`) *(not run in experiments; available by setting `MODEL_NAME = "vit_b_16"` in Cell 4)*
- **`sa_vgg16`** — Soft-Attention VGG-16 (`SAVGG16` with 16 spatial soft-attention maps, trained from scratch)
- **`HQCNN-P`** — Hybrid Quantum-Classical CNN (`HQNNParallel` using PennyLane `default.qubit`, `Q=5` qubits, `C=23` parallel circuits, `I=2` variational layers)

**Shared Training Setup:**
- Input resolution: `224 x 224` RGB (ImageNet mean/std normalization)
- Augmentation (training only): `RandomHorizontalFlip(0.5)`, `ColorJitter(brightness=(0.8, 1.2), contrast=(0.8, 1.2))`
- Optimizer & Loss: `Adadelta(lr=0.05)`, `CrossEntropyLoss`, batch size `16`, early stopping on validation Macro-F1

---

## Dataset Setup

Place the datasets in the repository root before running the notebooks:

1. **HAM10000** (`HAM10000_classifier.ipynb` / `HAM10000_classifier_before_split.ipynb`):
   ```text
   ham10000/
   ├── HAM10000_metadata.csv
   └── *.jpg   (images in ham10000/ or subfolders)
   ```
2. **ISIC-2017** (`ISIC_classifier.ipynb`):
   ```text
   ISIC-2017_Training_Part3_GroundTruth.csv
   ISIC-2017_Training_Data/
   └── *.jpg
   ```
   On first run, Cell 6 caches the resized `224 x 224` arrays to `isic_x_224.npy` and `isic_y.npy`.
3. **PneumoniaMNIST** (`MEDMNIST_classifier.ipynb`):
   Automatically downloaded via the `medmnist` package.

---

## How to Run the Classifier Notebooks

1. **Create/activate your Python environment and install dependencies:**
   ```powershell
   pip install -r requirements.txt
   pip install pennylane torchinfo openpyxl
   ```
   *(For GPU training, install the CUDA build of PyTorch matching your driver.)*

2. **Open the target notebook** (`HAM10000_classifier.ipynb`, `ISIC_classifier.ipynb`, etc.) in Jupyter or VS Code and select your environment kernel.

3. **Configure the experiment in Cell 4:**
   - Set `MODEL_NAME` to one of `"resnet18"`, `"resnet34"`, `"densenet121"`, `"vit_b_16"`, `"sa_vgg16"`, or `"HQCNN-P"`.
   - Adjust `N_CV_RUNS` (number of CV split instances) and, in `ISIC_classifier.ipynb`, `N_PER_CLASS` (default `960`).

4. **Run Cells 2 through 16 in order** *(skip Cell 1 `!pip install` if packages are already installed; if you do run `!pip install`, restart the kernel before Cell 2)*:
   - **Cells 2–5:** Imports, seed/device setup, configuration, and output paths.
   - **Cells 6–8:** Dataset loading, stratified splitting, and fold `DataLoader` creation.
   - **Cells 9–11:** Model definitions, hyperparameter setup, and cross-validation training/testing.
   - **Cells 12–16:** Plots (`*_cv_curves.png`, `*_cv_confusion_matrix.png`, `*_sample_predictions.png`), per-fold/per-class CSVs, JSON summary, and updating `results_tracker.csv` / `results_tracker.xlsx`.

---

## Saved Outputs

Each run saves per-model artifacts under `outputs_<dataset>/<DATASET>/<MODEL_NAME>_Classifier_CV/`:
- `run<k>_..._best.pth` — Best model checkpoint per CV run (based on validation Macro-F1)
- `run<k>_..._predictions.npz` — Test labels, predictions, and class probabilities
- `*_cv_history.csv`, `*_cv_folds.csv`, `*_cv_per_class.csv`, `*_cv_results.csv`, `*_cv_results.json`, `*_cv_report.txt`
- `*_cv_curves.png`, `*_cv_confusion_matrix.png`, `*_sample_predictions.png`
- Shared cross-model summary at `outputs_<dataset>/results_tracker.csv` and `results_tracker.xlsx`

Unified cross-validation benchmarking notebooks for skin lesion classification (**HAM10000** and **ISIC-2017**), comparing classical CNNs, Soft-Attention VGG16, and a Hybrid Quantum-Classical CNN (**HQCNN-P**).

> **Experiment Scope:**
> - All reported experiments were run **only on the HAM10000 and ISIC-2017 datasets**.
> - [MEDMNIST_classifier.ipynb](MEDMNIST_classifier.ipynb) (PneumoniaMNIST) is implemented and ready for future use, **but has not been run yet**.
> - `vit_b_16` (Vision Transformer) is included in the model registry and can be opted into in **Cell 4**, **but was not run** in the experiments.

---

## Classifier Notebooks

| Notebook | Dataset | Classes | Split Protocol | Balancing | Output Directory |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [HAM10000_classifier.ipynb](HAM10000_classifier.ipynb) | HAM10000 | 7 (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) | `StratifiedGroupKFold` (`lesion_id`, 10 folds, **7:1:2** train/val/test) | Training-only (`N_PER_CLASS = 2000`, leak-free) | `outputs_ham10000/` |
| [HAM10000_classifier_before_split.ipynb](HAM10000_classifier_before_split.ipynb) | HAM10000 | 7 (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`) | `StratifiedKFold` (10 folds, **7:1:2** train/val/test) | Before-split (`N_PER_CLASS = 2000`) | `outputs_ham10000_before_split/` |
| [ISIC_classifier.ipynb](ISIC_classifier.ipynb) | ISIC-2017 | 3 (`bkl`, `mel`, `nv`) | `StratifiedKFold` (10 folds, **7:1:2** train/val/test) | Training-only (`N_PER_CLASS = 960`) | `outputs_isic/` |
| [MEDMNIST_classifier.ipynb](MEDMNIST_classifier.ipynb) | PneumoniaMNIST *(not run; for future use)* | 2 (`NL`, `PNA`) | `StratifiedKFold` (10 folds, **8:1:1** train/val/test) | None | `outputs_medmnist/` |

---

## Supported Models

All unified classifier notebooks share the same model registry (configured via `MODEL_NAME` in **Cell 4**):

- **`resnet18`** — ImageNet-pretrained ResNet-18
- **`resnet34`** — ImageNet-pretrained ResNet-34
- **`densenet121`** — ImageNet-pretrained DenseNet-121
- **`vit_b_16`** — ImageNet-pretrained Vision Transformer (`ViT-B/16`) *(not run in experiments; available by setting `MODEL_NAME = "vit_b_16"` in Cell 4)*
- **`sa_vgg16`** — Soft-Attention VGG-16 (`SAVGG16` with 16 spatial soft-attention maps, trained from scratch)
- **`HQCNN-P`** — Hybrid Quantum-Classical CNN (`HQNNParallel` using PennyLane `default.qubit`, `Q=5` qubits, `C=23` parallel circuits, `I=2` variational layers)

**Shared Training Setup:**
- Input resolution: `224 x 224` RGB (ImageNet mean/std normalization)
- Augmentation (training only): `RandomHorizontalFlip(0.5)`, `ColorJitter(brightness=(0.8, 1.2), contrast=(0.8, 1.2))`
- Optimizer & Loss: `Adadelta(lr=0.05)`, `CrossEntropyLoss`, batch size `16`, early stopping on validation Macro-F1

---

## Dataset Setup

Place the datasets in the repository root before running the notebooks:

1. **HAM10000** (`HAM10000_classifier.ipynb` / `HAM10000_classifier_before_split.ipynb`):
   ```text
   ham10000/
   ├── HAM10000_metadata.csv
   └── *.jpg   (images in ham10000/ or subfolders)
   ```
2. **ISIC-2017** (`ISIC_classifier.ipynb`):
   ```text
   ISIC-2017_Training_Part3_GroundTruth.csv
   ISIC-2017_Training_Data/
   └── *.jpg
   ```
   On first run, Cell 6 caches the resized `224 x 224` arrays to `isic_x_224.npy` and `isic_y.npy`.
3. **PneumoniaMNIST** (`MEDMNIST_classifier.ipynb`):
   Automatically downloaded via the `medmnist` package.

---

## How to Run the Classifier Notebooks

1. **Create/activate your Python environment and install dependencies:**
   ```powershell
   pip install -r requirements.txt
   pip install pennylane torchinfo openpyxl
   ```
   *(For GPU training, install the CUDA build of PyTorch matching your driver.)*

2. **Open the target notebook** (`HAM10000_classifier.ipynb`, `ISIC_classifier.ipynb`, etc.) in Jupyter or VS Code and select your environment kernel.

3. **Configure the experiment in Cell 4:**
   - Set `MODEL_NAME` to one of `"resnet18"`, `"resnet34"`, `"densenet121"`, `"vit_b_16"`, `"sa_vgg16"`, or `"HQCNN-P"`.
   - Adjust `N_CV_RUNS` (number of CV split instances) and, in `ISIC_classifier.ipynb`, `N_PER_CLASS` (default `960`).

4. **Run Cells 2 through 16 in order** *(skip Cell 1 `!pip install` if packages are already installed; if you do run `!pip install`, restart the kernel before Cell 2)*:
   - **Cells 2–5:** Imports, seed/device setup, configuration, and output paths.
   - **Cells 6–8:** Dataset loading, stratified splitting, and fold `DataLoader` creation.
   - **Cells 9–11:** Model definitions, hyperparameter setup, and cross-validation training/testing.
   - **Cells 12–16:** Plots (`*_cv_curves.png`, `*_cv_confusion_matrix.png`, `*_sample_predictions.png`), per-fold/per-class CSVs, JSON summary, and updating `results_tracker.csv` / `results_tracker.xlsx`.

---

## Saved Outputs

Each run saves per-model artifacts under `outputs_<dataset>/<DATASET>/<MODEL_NAME>_Classifier_CV/`:
- `run<k>_..._best.pth` — Best model checkpoint per CV run (based on validation Macro-F1)
- `run<k>_..._predictions.npz` — Test labels, predictions, and class probabilities
- `*_cv_history.csv`, `*_cv_folds.csv`, `*_cv_per_class.csv`, `*_cv_results.csv`, `*_cv_results.json`, `*_cv_report.txt`
- `*_cv_curves.png`, `*_cv_confusion_matrix.png`, `*_sample_predictions.png`
- Shared cross-model summary at `outputs_<dataset>/results_tracker.csv` and `results_tracker.xlsx`
