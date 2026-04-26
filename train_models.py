"""
═══════════════════════════════════════════════════════════
MODULE 2 — ML PIPELINE (WORM GEAR EDITION)
GearMind AI · Elecon Engineering Works Pvt. Ltd.
═══════════════════════════════════════════════════════════

WHAT THIS FILE DOES:
  1. Loads the physics-informed Worm Gear dataset.
  2. Handles class imbalance (Minor/Major faults) using SMOTE.
  3. Trains and compares 5 ML models (LogReg, RF, GBM, XGBoost, SVM).
  4. Automatically selects the best model based on ROC-AUC.
  5. Trains a Random Forest Regressor for RUL (Remaining Useful Life).
  6. Saves all artifacts (models, scalers, encoders) and a comparison JSON.

OUTPUT:
  models/best_classifier.pkl   → best fault classification model
  models/rul_regressor.pkl     → RUL prediction model
  models/scaler.pkl            → feature scaler for classification
  models/scaler_rul.pkl        → feature scaler for regression
  models/label_encoder.pkl     → label encoder for fault labels
  models/model_comparison.json → detailed metrics for all compared models
"""

import pandas as pd
import numpy as np
import joblib
import os
import json
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score,
                              classification_report, mean_absolute_error, r2_score)
from imblearn.over_sampling import SMOTE
import xgboost as xgb

print("🤖 GearMind ML Pipeline Starting (Worm Gear System)...")

# ════════════════════════════════════════════════════════
# STEP 1: Load Data
# ════════════════════════════════════════════════════════

if not os.path.exists('data/worm_gear_dataset.csv'):
    print("❌ Error: data/worm_gear_dataset.csv not found. Please run generate_data.py first.")
    exit()

df = pd.read_csv('data/worm_gear_dataset.csv')
print(f"   ✅ Loaded {len(df):,} samples")

# Feature columns specific to Worm Gear Physics
FEATURE_COLS = [
    'Worm_RPM', 'Input_Torque', 'Output_Torque', 'Motor_Current', 
    'Oil_Temp', 'Ambient_Temp', 'Axial_Vib', 'Radial_Vib', 
    'Cu_PPM', 'Fe_PPM', 'Efficiency_Calc', 'Friction_Coeff', 'Backlash'
]
TARGET_COL = 'Failure_Label'
RUL_COL = 'RUL_Cycles'

X = df[FEATURE_COLS].values
y_raw = df[TARGET_COL].values

# ════════════════════════════════════════════════════════
# STEP 2: Encode Labels
# ════════════════════════════════════════════════════════

le = LabelEncoder()
y = le.fit_transform(y_raw)
print(f"   ✅ Target Classes: {list(le.classes_)}")

# ════════════════════════════════════════════════════════
# STEP 3: Train/Test Split & Scaling
# ════════════════════════════════════════════════════════

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ════════════════════════════════════════════════════════
# STEP 4: Handle Class Imbalance with SMOTE
# ════════════════════════════════════════════════════════

print("   ⚖️  Applying SMOTE for class imbalance...")
smote = SMOTE(random_state=42)
X_train_bal, y_train_bal = smote.fit_resample(X_train_sc, y_train)
print(f"   ✅ Balanced Samples: {len(X_train_bal):,}")

# ════════════════════════════════════════════════════════
# STEP 5: Define 5 Models to Compare
# ════════════════════════════════════════════════════════

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
    'XGBoost': xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, eval_metric='mlogloss', random_state=42),
    'SVM': SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
}

# ════════════════════════════════════════════════════════
# STEP 6: Train and Evaluate
# ════════════════════════════════════════════════════════

results = {}
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n" + "═"*60)
print("🏋️  TRAINING 5 MODELS — CROSS VALIDATION")
print("═"*60)

for name, model in models.items():
    print(f"   Training [{name}]...")
    
    # 5-Fold Cross Validation
    cv_scores = cross_val_score(model, X_train_bal, y_train_bal, cv=kfold, scoring='accuracy', n_jobs=-1)
    
    # Full Fit
    model.fit(X_train_bal, y_train_bal)
    
    # Predictions
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average='weighted')
    auc = roc_auc_score(y_test, y_prob, multi_class='ovr')
    
    results[name] = {
        'model': model,
        'cv_mean': float(cv_scores.mean()),
        'cv_std': float(cv_scores.std()),
        'test_accuracy': float(acc),
        'f1_score': float(f1),
        'auc': float(auc)
    }

# ════════════════════════════════════════════════════════
# STEP 7: Compare Results & Select Best
# ════════════════════════════════════════════════════════

print("\n" + "═"*75)
print(f"{'Model Name':<22} {'CV Acc':>8} {'Test Acc':>10} {'F1':>8} {'AUC':>8}")
print("─"*75)

best_model_name = ""
best_auc = 0

for name, r in results.items():
    print(f"{name:<22} {r['cv_mean']:>8.4f} {r['test_accuracy']:>10.4f} {r['f1_score']:>8.4f} {r['auc']:>8.4f}")
    if r['auc'] > best_auc:
        best_auc = r['auc']
        best_model_name = name

print("─"*75)
print(f"🏆 Best Classifier Selected: {best_model_name}")

best_model = results[best_model_name]['model']

# ════════════════════════════════════════════════════════
# STEP 8: Train RUL Regression Model
# ════════════════════════════════════════════════════════

print("\n" + "═"*60)
print("⏱  TRAINING RUL REGRESSION MODEL")
print("═"*60)

y_rul = df[RUL_COL].values
X_rul_train, X_rul_test, y_rul_train, y_rul_test = train_test_split(X, y_rul, test_size=0.2, random_state=42)

scaler_rul = StandardScaler()
X_rul_train_sc = scaler_rul.fit_transform(X_rul_train)
X_rul_test_sc  = scaler_rul.transform(X_rul_test)

# Random Forest Regressor for RUL
rul_model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1)
rul_model.fit(X_rul_train_sc, y_rul_train)

y_rul_pred = rul_model.predict(X_rul_test_sc)
mae = mean_absolute_error(y_rul_test, y_rul_pred)
r2  = r2_score(y_rul_test, y_rul_pred)

print(f"   ✅ RUL Model — Mean Absolute Error: {mae:,.0f} cycles")
print(f"   ✅ RUL Model — R-Squared Score: {r2:.4f}")

# ════════════════════════════════════════════════════════
# STEP 9: Save All Artifacts
# ════════════════════════════════════════════════════════

os.makedirs('models', exist_ok=True)

# Save Comparison results (removing the 'model' object for JSON serialization)
comparison_json = {name: {k: v for k, v in r.items() if k != 'model'} for name, r in results.items()}
with open('models/model_comparison.json', 'w') as f:
    json.dump(comparison_json, f, indent=4)

# Save Pickles
joblib.dump(best_model,  'models/best_classifier.pkl')
joblib.dump(rul_model,   'models/rul_regressor.pkl')
joblib.dump(scaler,      'models/scaler.pkl')
joblib.dump(scaler_rul,  'models/scaler_rul.pkl')
joblib.dump(le,          'models/label_encoder.pkl')

print("\n📦 All project artifacts saved successfully in /models/")
print("   - models/best_classifier.pkl")
print("   - models/rul_regressor.pkl")
print("   - models/model_comparison.json")
print("\n🚀 Next Level: Level 3 — XAI Engine")