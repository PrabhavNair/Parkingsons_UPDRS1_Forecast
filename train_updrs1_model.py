import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from math import sqrt
import joblib

# ----------------------------
# Load data
# ----------------------------
df = pd.read_csv("train_clinical_data.csv")

# keep only rows with target
df = df[df["updrs_1"].notna()].copy()
# light imputation, within each patient only
df = df.sort_values(["patient_id", "visit_month"]).reset_index(drop=True)
fill_cols = ["updrs_2", "updrs_3", "updrs_4"]
df[fill_cols] = df.groupby("patient_id")[fill_cols].ffill()
df[fill_cols] = df.groupby("patient_id")[fill_cols].bfill()
# values a patient never had recorded stay NaN (XGBoost handles them natively)

# ----------------------------
# Feature engineering
# ----------------------------
def fe(d):
    d = d.copy()
    d["visit_squared"]   = d["visit_month"] ** 2
    d["log_updrs3"]      = np.log1p(d["updrs_3"].clip(lower=0))
    d["updrs_4_squared"] = d["updrs_4"] ** 2
    d["interaction_234"] = d["updrs_2"] * d["updrs_3"] * d["updrs_4"]
    d["updrs3_x_updrs4"] = d["updrs_3"] * d["updrs_4"]
    d["updrs2_x_updrs3"] = d["updrs_2"] * d["updrs_3"]
    d["updrs2_x_updrs4"] = d["updrs_2"] * d["updrs_4"]
    d["visit_x_updrs2"]  = d["visit_month"] * d["updrs_2"]
    d["visit_x_updrs3"]  = d["visit_month"] * d["updrs_3"]
    d["visit_x_updrs4"]  = d["visit_month"] * d["updrs_4"]

    # per-patient rolling features (rows must be sorted by patient_id, visit_month)
    by_patient = d.groupby("patient_id")
    # previous visits only, so the target never leaks in; 0 for a first visit
    d["updrs_1_prev_roll3"] = by_patient["updrs_1"].transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
    ).fillna(0)
    for col in ["updrs_2", "updrs_3"]:
        d[f"{col}_roll3"] = by_patient[col].transform(
            lambda s: s.rolling(window=3, min_periods=1).mean()
        )
    return d

df = fe(df)

feature_cols = [
    "visit_month", "updrs_2", "updrs_3", "updrs_4",
    "updrs3_x_updrs4", "updrs2_x_updrs3", "updrs2_x_updrs4",
    "visit_x_updrs2", "visit_x_updrs3", "visit_x_updrs4",
    "visit_squared", "log_updrs3", "updrs_4_squared",
    "interaction_234", "updrs_1_prev_roll3", "updrs_2_roll3", "updrs_3_roll3"
]

X_real = df[feature_cols].copy()
y_real = df["updrs_1"].values

# ----------------------------
# Add a small "healthy baseline" cohort (all 0s)
# ----------------------------
months = np.arange(0, 25)  # 0..24 months
healthy = pd.DataFrame({
    "patient_id": -1,  # synthetic cohort, not a real patient
    "visit_month": months,
    "updrs_1": np.zeros_like(months, dtype=float),
    "updrs_2": 0.0,
    "updrs_3": 0.0,
    "updrs_4": 0.0,
})
healthy = fe(healthy)

X_healthy = healthy[feature_cols].copy()
y_healthy = healthy["updrs_1"].values

# ----------------------------
# Train/test split (by patient; healthy rows go to training only)
# ----------------------------
groups = df["patient_id"].values
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X_real, y_real, groups=groups))

X_test, y_test = X_real.iloc[test_idx], y_real[test_idx]
X_train = pd.concat([X_real.iloc[train_idx], X_healthy], axis=0).reset_index(drop=True)
y_train = np.concatenate([y_real[train_idx], y_healthy], axis=0)
w_train = np.concatenate([
    np.ones(len(train_idx)),       # real rows weight = 1
    np.ones_like(y_healthy) * 3.0  # healthy-constraint rows weight = 3
])

# CV folds are grouped by patient; healthy rows are in every training fold
# and in no validation fold
healthy_idx = np.arange(len(train_idx), len(X_train))
cv_splits = [
    (np.concatenate([fit_idx, healthy_idx]), val_idx)
    for fit_idx, val_idx in GroupKFold(n_splits=5).split(
        X_real.iloc[train_idx], y_real[train_idx], groups=groups[train_idx]
    )
]

# ----------------------------
# Monotonic constraints:
# +1 where increasing symptom should not decrease predicted UPDRS_1
#  0 for neutral/derived features where sign is unclear
# Order must match feature_cols
# ----------------------------
mono = [
    0,   # visit_month (let data learn; healthy cohort keeps baseline flat)
    +1,  # updrs_2
    +1,  # updrs_3
    +1,  # updrs_4
    +1,  # updrs3_x_updrs4
    +1,  # updrs2_x_updrs3
    +1,  # updrs2_x_updrs4
    +1,  # visit_x_updrs2
    +1,  # visit_x_updrs3
    +1,  # visit_x_updrs4
    0,   # visit_squared
    +1,  # log_updrs3
    +1,  # updrs_4_squared
    +1,  # interaction_234
    +1,  # updrs_1_prev_roll3
    +1,  # updrs_2_roll3
    +1,  # updrs_3_roll3
]
mono_str = "(" + ",".join(str(int(m)) for m in mono) + ")"

# ----------------------------
# Model + hyperparameter search
# ----------------------------
xgb_base = xgb.XGBRegressor(
    objective="reg:squarederror",
    tree_method="hist",
    monotone_constraints=mono_str,
    random_state=42
)

param_grid = {
    "max_depth": [3, 4, 5],
    "learning_rate": [0.03, 0.05, 0.1],
    "n_estimators": [200, 300],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}

grid = GridSearchCV(
    xgb_base,
    param_grid,
    scoring="r2",
    cv=cv_splits,
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train, y_train, sample_weight=w_train)

best = grid.best_estimator_
pred = np.clip(best.predict(X_test), 0, None)
rmse = sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

print(f"[UPDRS_1 Model w/ healthy-constraint] RMSE: {rmse:.2f}")
print(f"[UPDRS_1 Model w/ healthy-constraint] R²: {r2:.4f}")
print("Best Parameters:", grid.best_params_)

# ----------------------------
# Save
# ----------------------------
os.makedirs("models", exist_ok=True)
# Save booster for Streamlit booster loader OR use joblib for sklearn API
best.get_booster().save_model("models/xgboost_updrs1_model.json")
joblib.dump(feature_cols, "models/updrs1_feature_columns.pkl")
print("Saved model to models/xgboost_updrs1_model.json")

results = {
    "rmse": float(rmse),
    "r2": float(r2),
    "best_params": grid.best_params_,
    "test_set_rows": int(len(test_idx)),
    "test_set_patients": int(len(np.unique(groups[test_idx]))),
}
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

os.makedirs("images", exist_ok=True)
lim = max(y_test.max(), pred.max()) * 1.05
fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
ax.scatter(y_test, pred, s=20, color="#2a78d6", alpha=0.5, linewidths=0)
ax.plot([0, lim], [0, lim], "--", color="#8a8984", linewidth=1, label="Perfect prediction")
ax.set(xlim=(-0.5, lim), ylim=(-0.5, lim), aspect="equal",
       xlabel="Actual UPDRS-1", ylabel="Predicted UPDRS-1",
       title=f"Held-out patients (RMSE {rmse:.2f}, R² {r2:.3f})")
ax.grid(True, alpha=0.2)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left")
fig.savefig("images/pred_vs_actual.png", bbox_inches="tight")
plt.close(fig)
print("Saved results.json and images/pred_vs_actual.png")
