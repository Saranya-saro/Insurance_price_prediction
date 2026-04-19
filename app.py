from flask import Flask, request, render_template
import numpy as np
import pandas as pd
import pickle
import os
import math
import json
from datetime import datetime

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    bundle = pickle.load(f)

model         = bundle["model"]
scaler        = bundle["scaler"]
kmeans        = bundle["kmeans"]
MODEL_METRICS = bundle.get("metrics", {})
BEST_MODEL    = bundle.get("best", "Unknown")

# LabelEncoder alphabetical mappings (must match training)
MAPS = {
    "sex":          {"female": 0, "male": 1},
    "smoker":       {"no": 0, "yes": 1},
    "region":       {"northeast": 0, "northwest": 1, "southeast": 2, "southwest": 3},
    "exercise":     {"high": 0, "low": 1, "moderate": 2, "none": 3},
    "alcohol":      {"no": 0, "yes": 1},
    "diet":         {"balanced": 0, "unhealthy": 1, "vegetarian": 2},
    "pre_existing": {"asthma": 0, "diabetes": 1, "heart": 2, "none": 3},
    "education":    {"bachelor": 0, "highschool": 1, "master": 2},
    "policy_type":  {"basic": 0, "family": 1, "premium": 2},
    "urban_rural":  {"rural": 0, "urban": 1},
}

def safe_float(value, name):
    try:
        result = float(value)
    except (ValueError, TypeError):
        raise ValueError(f"'{name}' must be a valid number.")
    if math.isnan(result) or math.isinf(result):
        raise ValueError(f"'{name}' contains an invalid value (NaN or Inf).")
    return result

@app.route("/")
def home():
    return render_template("index.html")

PREDICTIONS_FILE = "predictions.json"

def load_predictions():
    if os.path.exists(PREDICTIONS_FILE):
        with open(PREDICTIONS_FILE, "r") as f:
            return json.load(f)
    return []

def save_prediction(record):
    data = load_predictions()
    data.append(record)
    with open(PREDICTIONS_FILE, "w") as f:
        json.dump(data, f, indent=2)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        f = request.form

        age               = safe_float(f["age"],               "age")
        sex               = f["sex"]
        bmi               = safe_float(f["bmi"],               "bmi")
        children          = safe_float(f["children"],          "children")
        smoker            = f["smoker"]
        region            = f["region"]
        exercise          = f["exercise"]
        alcohol           = f["alcohol"]
        diet              = f["diet"]
        cholesterol       = safe_float(f["cholesterol"],       "cholesterol")
        pre_existing      = f["pre_existing"]
        glucose_level     = safe_float(f["glucose_level"],     "glucose_level")
        income            = safe_float(f["income"],            "income")
        education         = f["education"]
        policy_type       = f["policy_type"]
        deductible        = safe_float(f["deductible"],        "deductible")
        urban_rural       = f["urban_rural"]
        healthcare_access = safe_float(f["healthcare_access"], "healthcare_access")
        bp_parts          = f["blood_pressure"].split("/")
        systolic          = safe_float(bp_parts[0].strip(),    "systolic")
        diastolic         = safe_float(bp_parts[1].strip(),    "diastolic")

        cluster = int(kmeans.predict([[age, bmi, 0]])[0])

        features = np.array([[
            age, MAPS["sex"][sex], bmi, children, MAPS["smoker"][smoker],
            MAPS["region"][region], MAPS["exercise"][exercise], MAPS["alcohol"][alcohol],
            MAPS["diet"][diet], cholesterol, MAPS["pre_existing"][pre_existing],
            glucose_level, income, MAPS["education"][education],
            MAPS["policy_type"][policy_type], deductible, MAPS["urban_rural"][urban_rural],
            healthcare_access, systolic, diastolic, cluster
        ]])

        features_scaled = scaler.transform(features)
        prediction_val  = model.predict(features_scaled)[0]

        # Save real user prediction
        save_prediction({
            "timestamp":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "age":              age,
            "sex":              sex,
            "bmi":              bmi,
            "children":         children,
            "smoker":           smoker,
            "region":           region,
            "exercise":         exercise,
            "alcohol":          alcohol,
            "diet":             diet,
            "cholesterol":      cholesterol,
            "pre_existing":     pre_existing,
            "glucose_level":    glucose_level,
            "income":           income,
            "education":        education,
            "policy_type":      policy_type,
            "deductible":       deductible,
            "urban_rural":      urban_rural,
            "healthcare_access":healthcare_access,
            "blood_pressure":   f["blood_pressure"],
            "predicted_charge": round(prediction_val, 2),
        })

        return render_template("index.html", prediction=f"${prediction_val:,.2f}")
    except Exception as e:
        return render_template("index.html", prediction=f"Error: {e}")

@app.route("/model-performance")
def model_performance():
    return render_template("model_performance.html", metrics=MODEL_METRICS, best=BEST_MODEL)

@app.route("/data-analytics")
def data_analytics():
    records = load_predictions()
    no_data = len(records) == 0

    if no_data:
        return render_template("data_analytics.html", no_data=True)

    df = pd.DataFrame(records)
    df["age"]              = df["age"].astype(float)
    df["bmi"]              = df["bmi"].astype(float)
    df["predicted_charge"] = df["predicted_charge"].astype(float)
    df["cholesterol"]      = df["cholesterol"].astype(float)
    df["income"]           = df["income"].astype(float)

    stats = {
        "total_records":    len(df),
        "avg_age":          round(df["age"].mean(), 1),
        "avg_bmi":          round(df["bmi"].mean(), 1),
        "avg_charges":      round(df["predicted_charge"].mean(), 2),
        "smoker_yes":       int((df["smoker"] == "yes").sum()),
        "smoker_no":        int((df["smoker"] == "no").sum()),
        "region_counts":    df["region"].value_counts().to_dict(),
        "sex_counts":       df["sex"].value_counts().to_dict(),
        "exercise_counts":  df["exercise"].value_counts().to_dict(),
        "diet_counts":      df["diet"].value_counts().to_dict(),
        "pre_existing_counts": df["pre_existing"].value_counts().to_dict(),
    }

    df["age_group"] = pd.cut(df["age"], bins=[18,25,35,45,55,65],
                             labels=["18-25","26-35","36-45","46-55","56-65"])
    age_charges    = df.groupby("age_group", observed=True)["predicted_charge"].mean().round(2).to_dict()
    smoker_charges = df.groupby("smoker")["predicted_charge"].mean().round(2).to_dict()
    region_charges = df.groupby("region")["predicted_charge"].mean().round(2).to_dict()

    # Recent 10 predictions for live table
    recent = df[["timestamp","age","sex","bmi","smoker","region","predicted_charge"]]\
               .tail(10).iloc[::-1].to_dict(orient="records")

    return render_template("data_analytics.html",
                           no_data=False,
                           stats=stats,
                           age_charges=age_charges,
                           smoker_charges=smoker_charges,
                           region_charges=region_charges,
                           recent=recent)

if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    app.run(debug=debug_mode)
