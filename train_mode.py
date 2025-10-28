# -*- coding: utf-8 -*-
"""
train_model.py
يدرب نموذجين (Random Forest + XGBoost) مع ضبط Hyperparameters
ويحسب R² و MAE ويحفظ النموذج الأفضل.
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import randint, uniform
from xgboost import XGBRegressor
import warnings

warnings.filterwarnings("ignore")

# ---------------------------
# تحميل البيانات
# ---------------------------
df = pd.read_csv("synthetic_health_data.csv")
print("✅ تم تحميل البيانات:", df.shape)

# تحديد العمود الهدف (إن لم يوجد Health_Score ننشئه)
if "Health_Score" not in df.columns:
    print("⚙️ إنشاء عمود Health_Score تلقائياً...")
    weights = {
        "Sleep_Hours": 0.25,
        "Diet_Quality": 0.25,
        "Activity_Level": 0.25,
        "Stress_Level": -0.15,
        "Blood_Pressure": -0.05,
        "Age": -0.05
    }
    for k in weights.keys():
        if k not in df.columns:
            raise KeyError(f"العمود '{k}' غير موجود في البيانات.")
    df["Health_Score"] = (
        df["Sleep_Hours"] * weights["Sleep_Hours"]
        + df["Diet_Quality"] * weights["Diet_Quality"]
        + df["Activity_Level"] * weights["Activity_Level"]
        + df["Stress_Level"] * weights["Stress_Level"]
        + df["Blood_Pressure"] * weights["Blood_Pressure"]
        + df["Age"] * weights["Age"]
    )
    df["Health_Score"] = 100 * (df["Health_Score"] - df["Health_Score"].min()) / (
        df["Health_Score"].max() - df["Health_Score"].min()
    )

TARGET = "Health_Score"

# ---------------------------
# تجهيز البيانات
# ---------------------------
X = df.drop(columns=[TARGET])
y = df[TARGET].astype(float)

encoders = {}
for col in X.columns:
    if X[col].dtype == "object":
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# ---------------------------
# تعريف النماذج ومعاملاتها
# ---------------------------

# Random Forest
rf = RandomForestRegressor(random_state=42)
rf_params = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [4, 8, 12, None],
    "min_samples_split": randint(2, 10),
    "min_samples_leaf": randint(1, 5)
}

rf_search = RandomizedSearchCV(
    rf, rf_params, n_iter=20, cv=3, scoring="r2", n_jobs=-1, random_state=42
)
rf_search.fit(X_train_s, y_train)
rf_best = rf_search.best_estimator_

y_pred_rf = rf_best.predict(X_test_s)
rf_r2 = r2_score(y_test, y_pred_rf)
rf_mae = mean_absolute_error(y_test, y_pred_rf)

print(f"🌳 Random Forest → R²: {rf_r2:.3f}, MAE: {rf_mae:.3f}")
print("أفضل المعاملات:", rf_search.best_params_)

# XGBoost
xgb = XGBRegressor(random_state=42, eval_metric="rmse")
xgb_params = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.05, 0.1],
    "subsample": [0.7, 0.9, 1.0],
    "colsample_bytree": [0.7, 0.9, 1.0]
}

xgb_search = RandomizedSearchCV(
    xgb, xgb_params, n_iter=20, cv=3, scoring="r2", n_jobs=-1, random_state=42
)
xgb_search.fit(X_train_s, y_train)
xgb_best = xgb_search.best_estimator_

y_pred_xgb = xgb_best.predict(X_test_s)
xgb_r2 = r2_score(y_test, y_pred_xgb)
xgb_mae = mean_absolute_error(y_test, y_pred_xgb)

print(f"⚡ XGBoost → R²: {xgb_r2:.3f}, MAE: {xgb_mae:.3f}")
print("أفضل المعاملات:", xgb_search.best_params_)

# ---------------------------
# اختيار النموذج الأفضل وحفظ النتائج
# ---------------------------
best_model = rf_best if rf_r2 >= xgb_r2 else xgb_best
best_name = "Random Forest" if rf_r2 >= xgb_r2 else "XGBoost"
best_r2 = max(rf_r2, xgb_r2)
best_mae = min(rf_mae, xgb_mae)

print(f"\n🏆 النموذج الأفضل: {best_name}")
print(f"R² = {best_r2:.3f}, MAE = {best_mae:.3f}")

# حفظ النماذج والمحول والترميزات
joblib.dump(best_model, "best_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(encoders, "encoders.pkl")

print("\n✅ تم حفظ النموذج والمحولات بنجاح.")
