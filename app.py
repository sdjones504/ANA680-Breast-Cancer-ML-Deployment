"""Educational Flask application. Not intended for clinical decision-making."""
from pathlib import Path
import pickle

import pandas as pd
from flask import Flask, render_template, request, jsonify
from schema import FEATURES, LABELS

ROOT = Path(__file__).resolve().parent
# Load only the trusted, locally generated artifact bundled with this project.
with (ROOT / "models/breast_cancer_model.pkl").open("rb") as f:
    model = pickle.load(f)

app = Flask(__name__)


@app.get("/health")
def health():
    return jsonify(status="ok", model="XGBoost")


@app.route("/", methods=["GET", "POST"])
def index():
    values = {}
    result = None
    error = None
    status = 200
    if request.method == "POST":
        values = {feature: request.form.get(feature, "").strip()
                  for feature in FEATURES}
        try:
            numbers = [int(values[feature]) for feature in FEATURES]
            if any(not 1 <= value <= 10 for value in numbers):
                raise ValueError
        except (ValueError, TypeError):
            error = "Every feature requires a whole number from 1 to 10."
            status = 400
        else:
            row = pd.DataFrame([numbers], columns=FEATURES)
            result = LABELS[int(model.predict(row)[0])]
    return render_template("index.html", features=FEATURES, values=values,
                           result=result, error=error), status


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
