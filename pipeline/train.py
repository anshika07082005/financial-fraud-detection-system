import pandas as pd
import joblib
import os

from pymongo import MongoClient

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from imblearn.over_sampling import SMOTE

# =========================
# LOAD DATA FROM MONGODB
# =========================

print("📥 Loading data from MongoDB...")

client = MongoClient("mongodb://localhost:27017/")

db = client["finance_db"]

collection = db["transactions"]

data = list(collection.find({}, {"_id": 0}))

df = pd.DataFrame(data)

print("✅ Data shape:", df.shape)

# =========================
# CHECK DATA
# =========================

if df.empty:
    raise Exception("MongoDB collection is empty!")

if "Class" not in df.columns:
    raise Exception("'Class' column missing!")

# =========================
# FEATURES & TARGET
# =========================

X = df.drop("Class", axis=1)

y = df["Class"]

# =========================
# SCALING
# =========================

print("⚙️ Scaling features...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

os.makedirs("models", exist_ok=True)

joblib.dump(scaler, "models/scaler.pkl")

print("✅ Scaler saved")

# =========================
# SMOTE
# =========================

print("⚖️ Applying SMOTE...")

smote = SMOTE(random_state=42)

X_resampled, y_resampled = smote.fit_resample(
    X_scaled,
    y
)

print("✅ Resampled shape:", X_resampled.shape)

# =========================
# TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X_resampled,
    y_resampled,
    test_size=0.2,
    random_state=42
)

# =========================
# MODELS
# =========================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ),

    "XGBoost": XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42
    )
}

results = []

best_model = None
best_auc = 0

# =========================
# TRAIN & EVALUATE
# =========================

for name, model in models.items():

    print(f"\n🤖 Training {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(y_test, y_pred)

    recall = recall_score(y_test, y_pred)

    f1 = f1_score(y_test, y_pred)

    roc_auc = roc_auc_score(y_test, y_prob)

    results.append({
        "Model": name,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1 Score": round(f1, 4),
        "ROC AUC": round(roc_auc, 4)
    })

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC AUC   : {roc_auc:.4f}")

    if roc_auc > best_auc:

        best_auc = roc_auc

        best_model = model

# =========================
# RESULTS TABLE
# =========================

results_df = pd.DataFrame(results)

print("\n📊 MODEL COMPARISON")
print(results_df)

# =========================
# SAVE RESULTS
# =========================

results_df.to_csv(
    "models/model_comparison.csv",
    index=False
)

print("\n✅ Comparison saved")

# =========================
# SAVE BEST MODEL
# =========================

joblib.dump(best_model, "models/model.pkl")

print("\n✅ Best model saved")