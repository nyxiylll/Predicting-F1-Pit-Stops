# 🏎️ Predicting F1 Pit Stops

A machine learning project that predicts whether an F1 driver will pit on the **next lap**, using race telemetry data and a LightGBM classifier.

---

## 📁 Project Structure

```
Predicting F1 Pit Stops/
│
├── data/
│   ├── train.csv             # Training data (439,139 rows)
│   ├── test.csv              # Test data for final predictions
│   └── sample_submission.csv # Submission format template
│
├── models/                   # Saved model files (auto-created)
│
├── src/
│   └── main.py               # Main training & prediction script
│
├── submission.csv            # Generated after running main.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Setup

```bash
pip install -r requirements.txt
```

---

## 🚀 Run

```bash
cd src
python main.py
```

This will:
1. Load the training and test data
2. Preprocess features (scale numbers, encode categories)
3. Train a LightGBM classifier
4. Print validation metrics (Classification Report + ROC-AUC)
5. Generate `submission.csv` for the test set
6. Save the trained model to `models/f1_pitstop_model.pkl`

---

## 🧠 Features Used

| Type        | Features |
|-------------|----------|
| Categorical | Driver, Compound, Race |
| Numerical   | Year, PitStop, LapNumber, Stint, TyreLife, Position, LapTime (s), LapTime_Delta, Cumulative_Degradation, RaceProgress, Position_Change |

**Target:** `PitNextLap` — 1 if the driver pits next lap, 0 otherwise.

---

## 📊 Model

- **Algorithm:** LightGBM (Gradient Boosted Trees)
- **Preprocessing:** StandardScaler for numbers, OneHotEncoder for categories
- **Handles class imbalance** via `class_weight="balanced"`
- Trained on an 85/15 train-validation split — no retraining, same model used for submission.
