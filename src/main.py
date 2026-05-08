import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import classification_report, roc_auc_score
import lightgbm as lgb

BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(BASE_DIR, "data")
os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)

# Load data
train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), index_col=0)
test  = pd.read_csv(os.path.join(DATA_DIR, "test.csv"),  index_col=0)

cat_cols = ["Driver", "Compound", "Race"]
num_cols = [
    "Year", "PitStop", "LapNumber", "Stint", "TyreLife",
    "Position", "LapTime (s)", "LapTime_Delta",
    "Cumulative_Degradation", "RaceProgress", "Position_Change"
]
target = "PitNextLap"

X = train[cat_cols + num_cols]
y = train[target]
X_test = test[cat_cols + num_cols]

# Train / validation split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

# Pipeline
pipeline = Pipeline([
    ("pre", ColumnTransformer([
        ("num", StandardScaler(),               num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])),
    ("clf", lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )),
])

# Train
print("Training ...")
pipeline.fit(X_train, y_train)

# Evaluate
y_pred = pipeline.predict(X_val)
y_prob = pipeline.predict_proba(X_val)[:, 1]
print(classification_report(y_val, y_pred))
print(f"ROC-AUC: {roc_auc_score(y_val, y_prob):.4f}")

# Submission
submission = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
submission[target] = pipeline.predict(X_test)
submission.to_csv(os.path.join(BASE_DIR, "submission.csv"), index=False)
print("submission.csv saved.")

# Save model
joblib.dump(pipeline, os.path.join(BASE_DIR, "models", "f1_pitstop_model.pkl"))
print("Model saved.")
