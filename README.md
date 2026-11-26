# Breast Cancer Prediction System (Educational ML Demo)

A Flask application demonstrating binary classification with the Wisconsin Diagnostic Breast Cancer dataset. It includes model training, a 30-feature input form, a prediction output page, and local SQLite history.

> **Medical safety:** This is an educational machine-learning project, not a medical device or diagnostic service. It is not clinically validated and must not be used to diagnose, screen, rule out disease, estimate an individual's clinical risk, or guide treatment. Do not enter identifiable patient information.

## Dataset
Uses scikit-learn's copy of the Wisconsin Diagnostic Breast Cancer dataset: 569 samples and 30 numeric features. The features were computed from digitized fine-needle-aspirate images of breast masses. Target labels in scikit-learn are 0 = malignant and 1 = benign.
- Official dataset: https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
- Dataset documentation: https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html
- Dataset license: CC BY 4.0. Cite the original UCI dataset when reusing it.

## Stack
Python, Flask, scikit-learn, pandas, joblib, SQLite, HTML, CSS.

## Run on Windows
```bash
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python app.py
```
Open http://127.0.0.1:5000

## Run on macOS/Linux
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train_model.py
python app.py
```

Training creates `model.joblib` and `metrics.json`. The app creates `predictions.db` automatically.

## Project structure
```text
breast-cancer-prediction-system/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── predict.html
│   ├── result.html
│   └── history.html
└── static/
    └── style.css
```

## Push to GitHub
Create an empty GitHub repository, then:
```bash
git init
git add .
git commit -m "Build educational breast cancer ML demo"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/breast-cancer-prediction-system.git
git push -u origin main
```

## Important implementation notes
- The model uses a stratified train/test split and a StandardScaler + LogisticRegression pipeline.
- `metrics.json` reports held-out accuracy, ROC AUC, confusion matrix, and classification report. Metrics are dataset/test-split specific, not clinical performance claims.
- This demo accepts 30 dataset feature values. It does not extract measurements from medical images.
- Before any real-world research use, require appropriate ethics/privacy review, external validation, calibration, subgroup evaluation, clinical oversight, and secure data handling.
