from pathlib import Path
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import json

ROOT = Path(__file__).resolve().parent
data = load_breast_cancer(as_frame=True)
X = data.data
# sklearn target: 0 = malignant, 1 = benign
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=5000, class_weight="balanced"))
])
model.fit(X_train, y_train)
pred = model.predict(X_test)
prob_malignant = model.predict_proba(X_test)[:, list(model.classes_).index(0)]
metrics = {
    "accuracy": round(float(accuracy_score(y_test, pred)), 4),
    "roc_auc_malignant": round(float(roc_auc_score((y_test == 0).astype(int), prob_malignant)), 4),
    "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
    "classification_report": classification_report(y_test, pred, target_names=["malignant", "benign"], output_dict=True)
}
joblib.dump(model, ROOT / "model.joblib")
(ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
print("Model saved to model.joblib")
print(json.dumps({k:v for k,v in metrics.items() if k != "classification_report"}, indent=2))
