import os
import joblib
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request

app = Flask(__name__)
model = tf.keras.models.load_model("model.keras")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

# name: (label, min, max) for numbers, or (label, {value: text}) for choices
FIELDS = {
    "age": ("Age (years)", 1, 120),
    "sex": ("Sex", {0: "Female", 1: "Male"}),
    "cp": ("Chest pain type", {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"}),
    "trestbps": ("Resting blood pressure (mm Hg)", 70, 250),
    "chol": ("Cholesterol (mg/dl)", 100, 600),
    "fbs": ("Fasting blood sugar > 120 mg/dl", {0: "No", 1: "Yes"}),
    "restecg": ("Resting ECG", {0: "Normal", 1: "ST-T abnormality", 2: "LV hypertrophy"}),
    "thalach": ("Maximum heart rate", 60, 230),
    "exang": ("Exercise-induced angina", {0: "No", 1: "Yes"}),
    "oldpeak": ("ST depression (oldpeak)", 0, 7),
    "slope": ("Slope of peak ST segment", {1: "Upsloping", 2: "Flat", 3: "Downsloping"}),
    "ca": ("Major vessels coloured (0-3)", {0: "0", 1: "1", 2: "2", 3: "3"}),
    "thal": ("Thalassemia", {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}),
}

def validate(form):
    values, errors = {}, []
    for name, spec in FIELDS.items():
        try:
            v = float(form.get(name, "").strip())
        except ValueError:
            errors.append(f"{spec[0]}: enter a valid number.")
            continue
        if len(spec) == 2 and v not in spec[1]:
            errors.append(f"{spec[0]}: choose one of the options.")
        elif len(spec) == 3 and not spec[1] <= v <= spec[2]:
            errors.append(f"{spec[0]}: must be between {spec[1]} and {spec[2]}.")
        values[name] = v
    return values, errors

def preprocess(values):
    row = []
    for col in columns:  # same column order as training
        if col in values:
            row.append(values[col])
        else:  # one-hot column such as cp_4.0
            name, category = col.rsplit("_", 1)
            row.append(int(values[name] == float(category)))
    return scaler.transform(np.array([row], dtype=float))

@app.route("/")
def home():
    return render_template("index.html", fields=FIELDS, errors=[], form={})

@app.route("/predict", methods=["POST"])
def predict():
    values, errors = validate(request.form)
    if errors:
        return render_template("index.html", fields=FIELDS, errors=errors, form=request.form), 400
    p = float(model.predict(preprocess(values), verbose=0)[0][0])
    label = "Heart disease likely" if p > 0.5 else "Heart disease unlikely"
    return render_template("result.html", label=label, probability=round(p * 100, 1))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)))
