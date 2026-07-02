# CardioAI — Explainable Heart Disease Prediction using Deep Learning & XAI

> **Team TechNova** | Summer of CodesFest 2.0

## Problem Statement

Heart disease is the leading cause of death globally, claiming 17.9 million lives annually (WHO). Existing AI diagnostic tools operate as black boxes that doctors cannot trust. **CardioAI** is an explainable deep learning system that predicts heart disease risk AND transparently explains which clinical features drive each prediction — deployed as a real-time web application with automated PDF clinical reports.

## Key Features

- **CNN-LSTM-Attention Model** — Converts 13 clinical parameters into 2D Gramian Angular Field (GAF) images for spatial pattern recognition
- **Triple XAI Engine** — Grad-CAM heatmaps, Self-Attention weights, and SHAP values provide three independent explanations per prediction
- **Real-Time Flask Web App** — Glassmorphic dark-themed UI with interactive Plotly.js charts
- **Auto PDF Reports** — One-click clinical-grade PDF reports with risk summaries and guideline-based recommendations
- **Patient Database** — MySQL storage for longitudinal patient records and risk trend tracking

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| Deep Learning | TensorFlow / Keras |
| Backend | Flask, Jinja2 |
| Frontend | HTML5, CSS3, JavaScript, Plotly.js, Bootstrap 5 |
| XAI | SHAP, Grad-CAM, Self-Attention |
| Database | MySQL (PyMySQL) |
| Data | Pandas, NumPy, scikit-learn |
| Balancing | SMOTE (imbalanced-learn) |

## Dataset

Cleveland Heart Disease Dataset — UCI Machine Learning Repository  
303 patients × 13 clinical features

## Project Structure

```
├── app.py                  # Flask web application (main entry point)
├── main.py                 # CLI training & evaluation pipeline
├── heart_disease_cleveland.csv  # Dataset
├── clinical_guidelines.json    # Clinical reference data
├── requirements.txt        # Python dependencies
├── src/
│   ├── preprocessing.py    # Data cleaning, GAF transformation, SMOTE
│   ├── models.py           # CNN-LSTM-Attention architecture + DB functions
│   ├── train.py            # Training, evaluation, cross-validation
│   ├── explainability.py   # Grad-CAM, Attention, SHAP computations
│   ├── fallback_model.py   # ClinicalModelWrapper (inference + XAI)
│   ├── pdf_generator.py    # Auto PDF clinical report generation
│   └── numpy_model.py      # NumPy-based model utilities
├── templates/
│   └── index.html          # Main web UI template
└── static/
    ├── css/                # Stylesheets
    └── js/                 # JavaScript libraries
```

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the web application
python app.py

# Open browser at http://localhost:5000
```

## Methodology

1. **Data Cleaning** — Handle missing values via median imputation
2. **Feature Scaling** — ClinicalRangeScaler with fixed physiological bounds
3. **One-Hot Encoding** — Categorical features (13 → 22 features)
4. **GAF Transformation** — 1D vectors → 2D Gramian Angular Field images
5. **SMOTE Balancing** — Synthetic minority oversampling on training set
6. **Stratified Split** — 70% Train / 10% Val / 20% Test
7. **Ablation Study** — CNN vs CNN-LSTM vs CNN-LSTM-Attention

## License

This project is developed for academic purposes as part of Summer of CodesFest 2.0.
