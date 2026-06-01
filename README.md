# CassaCare – Cassava Disease Detection System
**Muni University · Faculty of Technoscience · Arua, Uganda**
Aber Daizy (2301201321) · Talemwa Puis (2301200463) · Supervisor: Mr. Azizi Wasike

---

## What this system does
- Detects **5 conditions**: CMD, CBSD, CBB, CGM, Healthy
- Models: **SVM**, **Decision Tree**, **Simple Linear Regression** (severity)
- Handles **class imbalance** (CMD+CBSD = 72%) via augmentation + `class_weight='balanced'`
- **GridSearchCV + 5-fold CV** for hyperparameter tuning
- **Confusion matrix heatmap PNGs** saved after training
- Web pages: Diagnose · Dashboard · History · Extension Officers · Offline Field Guide

---

## Quick start (one command)
```bash
bash setup.sh
```

## Manual steps
```bash
pip install -r requirements.txt

# Download dataset
kaggle datasets download visalakshiiyer/cassava-image-dataset
unzip cassava-image-dataset.zip -d data/cassava-image-dataset

# Train all models (augmentation + GridSearchCV + confusion matrix plots)
python ml/train.py --data data/cassava-image-dataset

# Skip augmentation for a faster test run
python ml/train.py --data data/cassava-image-dataset --no-augment

# View full evaluation report
python ml/evaluate.py

# Start web app
python app.py    →    http://localhost:5000
```

---

## All pages
| URL | Page |
|-----|------|
| `/` | Home + statistics |
| `/diagnose` | Upload leaf image → instant diagnosis |
| `/extension` | Extension officer contacts + report form |
| `/offline` | Printable field guide (works without internet) |
| `/history` | All past diagnoses table |
| `/dashboard` | Charts + analytics |
| `/about` | Project info |

---

## Project structure
```
cassacare/
├── setup.sh                     One-command setup
├── app.py                       Flask app (8 routes)
├── requirements.txt
├── ml/
│   ├── train.py                 Augmentation + features + SVM/DT/SLR + GridSearchCV + CM plots
│   └── evaluate.py              Full metrics report
├── models/                      Saved after training
│   ├── svm_model.pkl
│   ├── dt_model.pkl
│   ├── severity_model.pkl
│   ├── scaler.pkl
│   ├── model_meta.json
│   ├── svm_confusion_matrix.png
│   └── decision_tree_confusion_matrix.png
├── utils/
│   ├── predictor.py             Inference pipeline
│   └── db.py                    SQLite (diagnoses + reports + subscriptions)
└── templates/
    ├── base.html
    ├── index.html
    ├── diagnose.html
    ├── result.html              5-class result + probability bars + severity
    ├── history.html
    ├── dashboard.html
    ├── extension.html           Extension officer contacts + report form
    ├── offline.html             Printable field guide
    └── about.html
```
# cas
