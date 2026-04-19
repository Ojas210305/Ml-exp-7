"""
app.py - Flask web application for Salary Prediction
Part 2A: Local deployment @ http://127.0.0.1:5000

Directory structure required:
    app.py
    models/
        model.pkl
    templates/
        index.html
"""

from flask import Flask, request, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

# ── Load the trained model ────────────────────────────────────────────────────
MODEL_PATH = os.path.join("models", "model.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

print(f"[INFO] Model loaded from '{MODEL_PATH}'.")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def home():
    """Render the home page with the prediction form."""
    return render_template("index.html", prediction=None, experience=None)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accept years of experience from the form,
    run it through the model, and return the predicted salary.
    """
    try:
        years = float(request.form["experience"])
        if years < 0:
            raise ValueError("Experience cannot be negative.")

        prediction = model.predict(np.array([[years]]))[0]
        prediction = round(prediction, 2)

        return render_template(
            "index.html",
            prediction=prediction,
            experience=years
        )

    except (KeyError, ValueError) as e:
        return render_template(
            "index.html",
            prediction=None,
            experience=None,
            error=str(e)
        )


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)