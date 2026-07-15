# CardioAI: Explainable Heart Risk Prediction Using a CNN-LSTM-Attention Network with Triple XAI

[![GitHub](https://img.shields.io/badge/GitHub-dsingla3be24-blue?style=flat&logo=github)](https://github.com/dsingla3be24)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-Academic-green)](#license)

## Overview

**CardioAI** is an advanced, end-to-end explainable deep learning framework designed to predict cardiovascular disease (CVD) risks with high accuracy while addressing the critical "black box" dilemma in clinical decision support systems. 

Standard patient records (like the UCI Cleveland dataset) consist of flat, 1D tabular records that fail to exploit the spatial and temporal representation capabilities of modern deep neural networks. CardioAI overcomes this mismatch by:
1. **Mathematical Spatial Mapping**: Transforming 1D clinical patient records into structured **2D Gramian Angular Summation Field (GASF)** images.
2. **Hybrid Deep Modeling**: Utilizing a custom, high-performance **CNN-LSTM-Attention** architecture.
3. **Triple Explainability (XAI)**: Simultaneously auditing the predictions post-hoc through **SHAP** (global feature attribution), **Self-Attention** (sequence focus), and **Grad-CAM** (visual localization) to ensure clinical validation, trust, and transparency.

---

## Core Contributions & Research Gaps Addressed

### 1. The Tri-Level Explainability Gap
Traditional healthcare AI typically applies a single XAI method (like SHAP or LIME) in isolation. CardioAI introduces a cohesive framework integrating **SHAP**, **Grad-CAM**, and **Attention** simultaneously for structured clinical data.

### 2. Grad-CAM on Tabular Data
Visual localization techniques like Grad-CAM are traditionally restricted to image models. By transforming patient tables into 2D GASF correlation matrices, we apply Grad-CAM directly to identify high-risk visual co-activation zones on clinical tabular inputs.

### 3. Deep Learning Tabular Mapping Gap
Though CNN-LSTM models excel in time-series (e.g., ECG, PCG), their use on hospital spreadsheets is limited. Our robust GASF mathematical mapping generates $22 \times 22 \times 1$ topological matrices preserving non-linear cross-feature relationships.

### 4. Physiological Consistency
Instead of statistical normalizations (Z-score, Min-Max) that distort values based on the cohort distribution, CardioAI uses a **ClinicalRangeScaler** mapping numerical features based on medically established physiological boundaries (e.g., Blood Pressure between 80–200 mmHg), assuring dataset-agnostic generalizability.

---

## Methodology & System Architecture

```mermaid
graph TD
    A[Raw UCI Dataset] --> B[ClinicalRangeScaler & One-Hot Encoding]
    B --> C[SMOTE Balancing & stratified split]
    C --> D[GASF Transformation 1D -> 2D Image]
    D --> E[CNN-LSTM-Attention Network]
    E --> F[CVD Risk Prediction]
    E --> G[Triple XAI Engine]
    G --> H[SHAP Global Attribution]
    G --> I[Attention Weight Heatmaps]
    G --> J[Grad-CAM Visual Localization]
```

### A. Preprocessing & Scaler
* **ClinicalRangeScaler**: Numerical features are scaled to $[0, 1]$ using fixed clinical boundaries. Categorical features are one-hot encoded (expanding the feature vector from 13 to 22 dimensions).
* **SMOTE**: Handled class imbalance by applying Synthetic Minority Over-sampling strictly to the training fold.

### B. Gramian Angular Summation Fields (GASF)
To transform the 22-dimensional patient vector $X = [x_1, x_2, \dots, x_n]$ into a 2D image, we perform polar coordinate encoding:
$$\phi_i = \arccos(x_i), \quad x_i \in [0, 1]$$
The spatial correlation matrix is computed via the trigonometric sum:
$$GASF_{i,j} = \cos(\phi_i + \phi_j) = x_i \cdot x_j - \sqrt{1 - x_i^2}\cdot\sqrt{1 - x_j^2}$$
This results in a $22 \times 22 \times 1$ spatial correlation matrix where diagonal elements retain the scaled patient features and off-diagonals represent non-linear cross-correlations.

### C. Neural Network Architecture
* **CNN Block**: Two sequential 2D convolutional blocks ($3\times3$ kernels, Batch Normalization, ReLU activation, and MaxPooling2D) extracting spatial patterns.
* **LSTM Block**: 64 LSTM units capturing sequential latent dependencies across the flattened feature map sequences.
* **Self-Attention**: A custom attention layer that calculates a probability distribution ($\alpha_t$) over the hidden states to focus on high-risk diagnostic signals.
* **Classification Head**: Dense layer with Dropout (0.3) followed by a Sigmoid activation outputting probability $P(CVD) \in [0, 1]$.

---

## Performance & Results

### Holdout Test Set Evaluation (Ablation Study)
Evaluating the performance contribution of the sequential and attention modules against the baseline models on a 20% holdout test set:

| Architecture | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CNN Baseline** | 86.88% | 88.46% | 82.14% | 85.18% | 0.879 |
| **CNN-LSTM** | 85.24% | 88.00% | 78.57% | 83.01% | 0.962 |
| **CNN-LSTM-Attention (Proposed)** | **90.16%** | **95.83%** | **82.14%** | **88.46%** | **0.955** |

### Robustness & 5-Fold Cross-Validation
To guarantee generalizability on the UCI Cleveland dataset (303 records), a stratified 5-fold cross-validation was performed:

| Architecture | CV Accuracy (%) | CV Precision (%) | CV Recall (%) | CV F1 (%) | CV AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| CNN Baseline | 77.55% | 76.24% | 75.55% | 75.46% | 0.8028 |
| CNN-LSTM | 79.21% | 79.20% | 75.55% | 76.91% | 0.8868 |
| **CNN-LSTM-Attention** | **90.09%** | **89.53%** | **89.23%** | **89.18%** | **0.9333** |

### Comparison with State-of-the-Art (SOTA)

| Method | Dataset | Accuracy | XAI Capabilities |
| :--- | :---: | :---: | :--- |
| **AIW-GTO Ensemble** (LightGBM + XGBoost) | UCI | 94.02% | Yes (SHAP & LIME) |
| **Residual GRU+MHSA** | UCI | 86.10% | Yes (Attention only) |
| **Hybrid CNN-GRU** | Cleveland | 97.10% | No |
| **Random Forest** | Kaggle | 98.53% | No |
| **CardioAI (CNN-LSTM-Attention)** | **UCI** | **90.16%** | **Yes (Triple XAI: SHAP, Attention, Grad-CAM)** |

---

## Clinical Impact & Discussion

* **Reduced False Positives**: CardioAI achieves an exceptional precision of **95.83%**, minimizing false alarms. In clinical practice, this prevents patient anxiety and reduces unnecessary, costly, and invasive procedures such as cardiac catheterization.
* **Physiological Plausibility**:
  1. **Grad-CAM Localization**: Automatically highlights key clinical biomarker intersections, such as $thalach$ (maximum heart rate) and $oldpeak$ (ST depression).
  2. **SHAP Attribution**: Pinpoints Chest Pain Type, Exercise-Induced Angina, and Number of Major Vessels as the primary systemic drivers of cardiovascular risk, matching ACC/AHA clinical guidelines.
  3. **Attention Heatmaps**: Exposes per-patient sequential diagnostic focus points directly relatable to individual clinical metrics.

---

## Project Structure

```
├── app.py                      # Flask web application & endpoint logic
├── main.py                     # CLI for training, evaluation, and logging
├── heart_disease_cleveland.csv  # Raw UCI Cleveland Dataset
├── clinical_guidelines.json    # Reference boundaries for expert feedback
├── requirements.txt            # Python dependencies
├── src/
│   ├── preprocessing.py        # ClinicalRangeScaler, GASF, SMOTE pipeline
│   ├── models.py               # CNN-LSTM-Attention model & database schema
│   ├── train.py                # Stratified training & 5-Fold Cross Validation
│   ├── explainability.py       # Grad-CAM, SHAP, & Self-Attention computations
│   ├── fallback_model.py       # Model wrapper performing inference & auditing
│   └── pdf_generator.py        # Automated PDF clinical report engine
├── templates/
│   └── index.html              # Frontend user interface
└── static/
    ├── css/                    # Dark/Glassmorphic stylesheet
    └── js/                     # Plotly.js, Bootstrap, & visualization scripts
```

---

## Getting Started

### Installation
1. Clone this repository:
   ```bash
   git clone https://github.com/dsingla3be24/Explainable-Heart-Risk-Prediction-Using-a-CNN-LSTM-Attention-Network-with-Triple-XAI.git
   cd Explainable-Heart-Risk-Prediction-Using-a-CNN-LSTM-Attention-Network-with-Triple-XAI
   ```
2. Set up virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

### Run Web App
```bash
python app.py
```
Open your browser at `http://localhost:5000` to interact with the clinical application.

---

## License

This project is licensed under academic and research guidelines. See individual source files for additional copyright details.
