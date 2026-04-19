import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import r2_score

# ── 1. Load & Preprocess ──────────────────────────────────────────────────────
df = pd.read_csv("dataset.csv")
df.dropna(inplace=True)

df[["systolic", "diastolic"]] = df["blood_pressure"].str.split("/", expand=True).astype(int)
df.drop("blood_pressure", axis=1, inplace=True)

le = LabelEncoder()
for col in ["sex", "smoker", "region", "exercise", "alcohol", "diet",
            "pre_existing", "education", "policy_type", "urban_rural"]:
    df[col] = le.fit_transform(df[col])

# ── 2. K-Means Clustering ─────────────────────────────────────────────────────
# K-Means groups similar patients (by age, bmi, charges) into 3 clusters.
# The cluster label is added as an extra feature to help other models learn
# patient risk groups.
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["cluster"] = kmeans.fit_predict(df[["age", "bmi", "charges"]].values)

X = df.drop("charges", axis=1).values
y = df["charges"].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

X_raw = df.drop("charges", axis=1)
_, X_test_raw, _, _ = train_test_split(X_raw, y, test_size=0.2, random_state=42)
X_test_raw = X_test_raw.reset_index(drop=True)

accuracies    = {}
trained_models = {}

print("\nModel Accuracy Results:")
print("-" * 42)

# ── 3. Decision Tree ──────────────────────────────────────────────────────────
# Decision Tree splits data on feature thresholds (age, bmi, smoker, etc.)
# recursively to build a tree of if-else rules. Each leaf node gives a
# predicted charge value. Trained by minimising squared error at each split.
from sklearn.tree import DecisionTreeRegressor

dt = DecisionTreeRegressor(random_state=42)
dt.fit(X_train, y_train)
dt_preds = dt.predict(X_test)
dt_acc   = r2_score(y_test, dt_preds) * 100
trained_models["Decision Tree"] = dt
accuracies["Decision Tree"]     = dt_acc
print(f"{'Decision Tree':<20}  Accuracy: {dt_acc:.2f}%")

# ── 4. SVR (Support Vector Regression) ───────────────────────────────────────
# SVR finds a hyperplane in high-dimensional space (via RBF kernel) that fits
# the training data within an epsilon margin. Points outside the margin
# (support vectors) define the boundary. C controls penalty for violations,
# epsilon controls the margin width.
from sklearn.svm import SVR

svr = SVR(kernel="rbf", C=100, epsilon=0.1)
svr.fit(X_train, y_train)
svr_preds = svr.predict(X_test)
svr_acc   = r2_score(y_test, svr_preds) * 100
trained_models["SVR"] = svr
accuracies["SVR"]     = svr_acc
print(f"{'SVR':<20}  Accuracy: {svr_acc:.2f}%")

# ── 5. Locally Weighted Regression (LWR) ─────────────────────────────────────
# LWR predicts each test point by fitting a local linear model using only
# nearby training points. Nearby points get higher weights via a Gaussian
# kernel (controlled by tau). No global model is stored — prediction is
# computed fresh for every test sample.
def lwr_predict(X_train, y_train, X_test, tau=1.0):
    predictions = []
    for x in X_test:
        diff    = X_train - x
        weights = np.exp(-np.sum(diff ** 2, axis=1) / (2 * tau ** 2))
        W       = np.diag(weights)
        X_b     = np.c_[np.ones(len(X_train)), X_train]
        x_b     = np.r_[1, x]
        try:
            theta = np.linalg.pinv(X_b.T @ W @ X_b) @ (X_b.T @ W @ y_train)
            predictions.append(x_b @ theta)
        except Exception:
            predictions.append(np.mean(y_train))
    return np.array(predictions)

lwr_preds = lwr_predict(X_train, y_train, X_test, tau=1.0)
lwr_acc   = r2_score(y_test, lwr_preds) * 100
accuracies["LWR"] = lwr_acc
print(f"{'LWR':<20}  Accuracy: {lwr_acc:.2f}%")

# ── 6. Rule-Based Classifier ──────────────────────────────────────────────────
# Rule-Based uses hand-crafted domain rules (no training) to estimate charges.
# Rules are derived from insurance domain knowledge:
#   smoker + high BMI + old age  → very high charges
#   smoker alone                 → high charges
#   pre-existing conditions      → add penalty
#   high cholesterol / glucose   → add penalty
#   no exercise                  → add penalty
def rule_based_predict(X_raw_df):
    preds = []
    for _, row in X_raw_df.iterrows():
        age, bmi, smoker   = row["age"], row["bmi"], row["smoker"]
        cholesterol        = row["cholesterol"]
        glucose            = row["glucose_level"]
        pre                = row["pre_existing"]   # 3=none,1=diabetes,2=heart,0=asthma
        exercise           = row["exercise"]       # 3=none,1=low,2=moderate,0=high
        children           = row["children"]
        deductible         = row["deductible"]

        if smoker == 1 and bmi >= 30 and age >= 45:
            base = 42000 + (age - 45) * 300 + (bmi - 30) * 200
        elif smoker == 1 and bmi >= 30:
            base = 29000 + (bmi - 30) * 200 + age * 100
        elif smoker == 1:
            base = 21000 + age * 150
        elif age >= 50 and bmi >= 30:
            base = 13000 + (age - 50) * 200 + (bmi - 30) * 150
        elif age >= 40:
            base = 8000 + (age - 40) * 150
        else:
            base = 3000 + age * 80 + bmi * 50

        if pre in [1, 2]:      base += 5000
        if cholesterol > 240:  base += 2000
        if glucose > 140:      base += 1500
        if exercise == 3:      base += 1000
        base += children * 400
        base -= deductible * 0.3
        preds.append(max(base, 1000))
    return np.array(preds)

rule_preds = rule_based_predict(X_test_raw)
rule_acc   = r2_score(y_test, rule_preds) * 100
accuracies["Rule-Based"] = rule_acc
print(f"{'Rule-Based':<20}  Accuracy: {rule_acc:.2f}%")

# ── 7. Best Model & Save ──────────────────────────────────────────────────────
best_name = max(trained_models, key=lambda n: accuracies[n])
print("-" * 42)
print(f"\nBest Model: {best_name}  (Accuracy: {accuracies[best_name]:.2f}%)")

with open("model.pkl", "wb") as f:
    pickle.dump({"model": trained_models[best_name], "scaler": scaler, "kmeans": kmeans}, f)
print("Saved model.pkl")
