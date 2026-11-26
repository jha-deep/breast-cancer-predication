from pathlib import Path
import sqlite3
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, flash
import joblib
import pandas as pd

app = Flask(__name__)
app.secret_key = "replace-this-secret-before-deployment"
ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.joblib"
DB_PATH = ROOT / "predictions.db"

FEATURES = [
    "mean radius", "mean texture", "mean perimeter", "mean area",
    "mean smoothness", "mean compactness", "mean concavity",
    "mean concave points", "mean symmetry", "mean fractal dimension",
    "radius error", "texture error", "perimeter error", "area error",
    "smoothness error", "compactness error", "concavity error",
    "concave points error", "symmetry error", "fractal dimension error",
    "worst radius", "worst texture", "worst perimeter", "worst area",
    "worst smoothness", "worst compactness", "worst concavity",
    "worst concave points", "worst symmetry", "worst fractal dimension"
]

def connect_db():
    db = sqlite3.connect(DB_PATH)
    db.row_factory = sqlite3.Row
    return db

def init_db():
    with connect_db() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                prediction TEXT NOT NULL,
                probability REAL NOT NULL
            )
        """)

def load_model():
    if not MODEL_PATH.exists():
        raise RuntimeError("Model not found. Run: python train_model.py")
    return joblib.load(MODEL_PATH)

@app.route("/")
def index():
    with connect_db() as db:
        total = db.execute("SELECT COUNT(*) n FROM predictions").fetchone()["n"]
        recent = db.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 5").fetchall()
        malignant = db.execute("SELECT COUNT(*) n FROM predictions WHERE prediction='Malignant'").fetchone()["n"]
    return render_template("index.html", total=total, recent=recent, malignant=malignant)

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        try:
            values = [float(request.form[f"f{i}"]) for i in range(len(FEATURES))]
            if any(v < 0 for v in values):
                raise ValueError("Measurements must be zero or greater.")
            model = load_model()
            X = pd.DataFrame([values], columns=FEATURES)
            predicted_class = int(model.predict(X)[0])
            probabilities = model.predict_proba(X)[0]
            classes = list(model.classes_)
            malignant_probability = float(probabilities[classes.index(0)])
            label = "Malignant" if predicted_class == 0 else "Benign"
            with connect_db() as db:
                db.execute(
                    "INSERT INTO predictions(created_at,prediction,probability) VALUES(?,?,?)",
                    (datetime.now().strftime("%Y-%m-%d %H:%M"), label, malignant_probability)
                )
            return render_template("result.html", label=label,
                                   probability=round(malignant_probability*100, 2))
        except (ValueError, KeyError) as exc:
            flash(f"Please enter valid non-negative numeric values for all 30 fields. {exc}", "error")
        except Exception as exc:
            flash(f"Unable to make prediction: {exc}", "error")
    return render_template("predict.html", features=FEATURES)

@app.route("/history")
def history():
    with connect_db() as db:
        records = db.execute("SELECT * FROM predictions ORDER BY id DESC").fetchall()
    return render_template("history.html", records=records)

if __name__ == "__main__":
    init_db()
    app.run(debug=True)
