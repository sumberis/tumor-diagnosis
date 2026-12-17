# Group 3 - Breast Cancer Tumor Diagnosis

**University:** Istanbul Medipol University  
**Course:** Deep Learning Applications (Fall 2026–2027)  
**Members:** Sümeyye Beriş, Berra Demiralay  
**Task:** Binary Classification (`0 = Malignant`, `1 = Benign`)  
**Dataset:** Breast Cancer Wisconsin (Diagnostic) — 569 patients, 30 numeric cell-nuclei features (212 malignant, 357 benign, 0 missing values)

## Methodology
- **Split:** Stratified 60% training (341), 20% validation (114), and 20% test (114). The test set is held out and evaluated strictly once at the end.
- **Preprocessing:** Features are standardized using `StandardScaler` fit exclusively on the training split to prevent data leakage, then loaded with PyTorch `TensorDataset` and `DataLoader` (`batch_size=32`).
- **Priority Metric:** Alongside overall accuracy, we track **Malignant Recall (Class 0)** because missing a malignant tumor (False Negative) is the most severe clinical error.

## Model Comparison (Validation Set)
| Model | Architecture | Learning Rate | Epochs | Parameters | Val Loss | Val Accuracy | Val Malignant Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline MLP** | `30 → 16 → 2` (ReLU) | 0.005 | 30 | 530 | 0.0613 | 97.37% | 95.35% |
| **Improved MLP** | `30 → 32 → 16 → 2` (ReLU + Dropout 0.3) | 0.001 | 30 | 1,554 | 0.0567 | 99.12% | 97.67% |

## Final Test Set Results (Improved Model)
- **Test Loss:** 0.0946
- **Test Accuracy:** 96.49% (110 / 114)
- **Malignant Recall (Class 0):** 97.62% (41 / 42 caught)
- **Missed Malignant Cases (False Negatives):** 1 / 42
- **False Alarms (Benign Predicted Malignant):** 3 / 72

## Repository Contents
- `TumorDiagnosis.ipynb` — Complete Google Colab notebook (Steps 1–9, runs top-to-bottom)
- `Breast Cancer Tumor Diagnosis.pdf` — presentation slides
- `tumor_net.pt` — Saved PyTorch model weights (`state_dict`)

## How to Run
Open `TumorDiagnosis.ipynb` in Google Colab (using the **Open in Colab** badge at the top of the notebook) and run **Runtime → Restart and run all**. All required packages are pre-installed in Colab.
