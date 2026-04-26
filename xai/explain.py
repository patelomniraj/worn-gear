"""
═══════════════════════════════════════════════════════════
MODULE 3 — EXPLAINABILITY LAYER (XAI) - FIXED
GearMind AI · Elecon Engineering Works Pvt. Ltd.
═══════════════════════════════════════════════════════════
"""

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt
import os

# Set professional dark theme for industrial look
plt.style.use('dark_background')

# Load Artifacts
model = joblib.load('models/best_classifier.pkl')
scaler = joblib.load('models/scaler.pkl')
le = joblib.load('models/label_encoder.pkl')
df = pd.read_csv('data/worm_gear_dataset.csv')

FEATURE_COLS = ['Worm_RPM', 'Input_Torque', 'Output_Torque', 'Motor_Current', 
                'Oil_Temp', 'Ambient_Temp', 'Axial_Vib', 'Radial_Vib', 
                'Cu_PPM', 'Fe_PPM', 'Efficiency_Calc', 'Friction_Coeff', 'Backlash']

X = df[FEATURE_COLS].values
X_scaled = scaler.transform(X)

os.makedirs('xai', exist_ok=True)

# ════════════════════════════════════════════════════════
# 1. FIXED SHAP GENERATION
# ════════════════════════════════════════════════════════
print("📊 Generating Multiclass SHAP Summary...")

# We use the TreeExplainer but pass the model directly. 
# For GradientBoosting multiclass, we use a smaller sample for the summary plot.
explainer = shap.TreeExplainer(model)
X_sample = X_scaled[:200]
shap_values = explainer.shap_values(X_sample)

# shap_values will be a list [array_class_0, array_class_1, array_class_2]
plt.figure(figsize=(12, 8))

# We plot the summary for all classes to show "Global" importance
shap.summary_plot(shap_values, X_sample, feature_names=FEATURE_COLS, 
                  class_names=le.classes_, show=False)

plt.title("Global Diagnostic Drivers (SHAP)", color='white', fontsize=15)
plt.savefig('xai/shap_summary.png', bbox_inches='tight', transparent=True, dpi=150)
plt.close()
print("   ✅ SHAP Plot saved successfully.")

# ════════════════════════════════════════════════════════
# 2. PERMUTATION IMPORTANCE (Model 3)
# ════════════════════════════════════════════════════════
print("⚖️  Generating Permutation Importance...")
from sklearn.inspection import permutation_importance

perm = permutation_importance(model, X_scaled[:500], le.transform(df['Failure_Label'][:500]), n_repeats=5)
perm_df = pd.DataFrame({'Feature': FEATURE_COLS, 'Importance': perm.importances_mean}).sort_values('Importance')

fig, ax = plt.subplots(figsize=(10, 6))
perm_df.plot(kind='barh', x='Feature', y='Importance', ax=ax, color='#3b82f6')
plt.title("Model Sensitivity (Permutation)", color='white')
plt.savefig('xai/perm_importance.png', bbox_inches='tight', transparent=True)
plt.close()