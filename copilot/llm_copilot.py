"""
═══════════════════════════════════════════════════════════
MODULE 4 — LLM DIAGNOSTIC COPILOT
GearMind AI · Elecon Engineering Works Pvt. Ltd.
═══════════════════════════════════════════════════════════

WHAT THIS FILE DOES:
  1. Integrates ML predictions with Engineering Physics.
  2. Provides detailed "Why" and "How-to-Fix" reasoning.
  3. Manages the Groq LLM connection for interactive chat.
"""

import os
import joblib
import numpy as np
import pandas as pd
from groq import Groq
from dotenv import load_dotenv

# Load key from api.env
load_dotenv(dotenv_path="api.env")

# --- LOAD ARTIFACTS ---
try:
    model  = joblib.load('models/best_classifier.pkl')
    scaler = joblib.load('models/scaler.pkl')
    le     = joblib.load('models/label_encoder.pkl')
    rul_m  = joblib.load('models/rul_regressor.pkl')
except:
    pass

# Feature Order (MUST match Level 1 & 2)
FEATURE_COLS = [
    'Worm_RPM', 'Input_Torque', 'Output_Torque', 'Motor_Current', 
    'Oil_Temp', 'Ambient_Temp', 'Axial_Vib', 'Radial_Vib', 
    'Cu_PPM', 'Fe_PPM', 'Efficiency_Calc', 'Friction_Coeff', 'Backlash'
]

# --- 1. PREDICTION ENGINE ---

def predict_gear_health(sensors):
    """Generates a complete diagnostic snapshot from sensors."""
    raw = [sensors.get(col, 0) for col in FEATURE_COLS]
    X_sc = scaler.transform([raw])
    
    # Fault and Confidence
    fault_idx = model.predict(X_sc)[0]
    fault_label = le.inverse_transform([fault_idx])[0]
    probs = model.predict_proba(X_sc)[0]
    conf = np.max(probs)
    
    # RUL Prediction
    rul = rul_m.predict(X_sc)[0]
    
    # Violation Logic (Engineering Limits)
    violations = {}
    if sensors.get('Oil_Temp', 0) > 95: violations['Oil_Temp'] = {"value": sensors['Oil_Temp'], "limit": 95}
    if sensors.get('Efficiency_Calc', 1) < 0.75: violations['Efficiency'] = {"value": sensors['Efficiency_Calc'], "limit": 0.75}
    if sensors.get('Cu_PPM', 0) > 120: violations['Copper_Wear'] = {"value": sensors['Cu_PPM'], "limit": 120}

    return {
        "fault_label": fault_label,
        "confidence": conf,
        "rul_cycles": int(rul),
        "violations": violations,
        "sensor_data": sensors
    }

# --- 2. THE REASONING BRAIN ---

def ask_gearmind(query, health, asset_id="WORM-40"):
    """Senior Engineer Logic - Explains root causes and solutions."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "❌ Error: Please provide a valid GROQ_API_KEY in your api.env file."

    client = Groq(api_key=api_key)
    
    # System Context: Deep Worm Gear Physics
    context = f"""
    You are GearMind AI, a Senior Failure Analyst at Elecon Engineering.
    Monitoring: {asset_id}. Current Diagnosis: {health['fault_label']}.
    
    SITUATION:
    - Sensors: {health['sensor_data']}
    - Violations: {health['violations']}
    - Confidence: {health['confidence']:.1%}
    
    PHYSICS KNOWLEDGE:
    1. Worm gears have high sliding friction. 
    2. Copper (Cu) rise = Bronze Wheel wear. It is sacrificial but dangerous if excessive.
    3. Iron (Fe) rise = Steel Worm thread scoring. This is CATASTROPHIC.
    4. Efficiency drops are the #1 predictor of lubricant film failure.
    
    INSTRUCTIONS:
    - If a fault is present, explain the specific PHYSICS causing it (e.g. thermal delta, sliding friction).
    - Provide 3 ACTIONABLE maintenance steps.
    - Be professional, industrial, and concise.
    """
    
    try:
        chat = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "system", "content": context}, {"role": "user", "content": query}],
            temperature=0.3
        )
        return chat.choices[0].message.content
    except Exception as e:
        return f"AI Connection Failure: {str(e)}"

# --- 3. SCENARIO SIMULATION ---

def simulate_what_if(current_sensors, feature, value, asset_id):
    """Predicts future state based on manual input changes."""
    sim_sensors = current_sensors.copy()
    sim_sensors[feature] = value
    new_health = predict_gear_health(sim_sensors)
    
    explanation = ask_gearmind(
        f"Simulating {feature} at {value}. The state is {new_health['fault_label']}. Explain why.",
        new_health, asset_id
    )
    return {"health": new_health, "explanation": explanation}