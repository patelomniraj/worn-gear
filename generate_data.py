"""
═══════════════════════════════════════════════════════════
MODULE 1 — WORM GEAR DATA ENGINE
GearMind AI · Elecon Engineering Works Pvt. Ltd.
═══════════════════════════════════════════════════════════

WHAT THIS FILE DOES:
  Generates synthetic data specifically for WORM GEARBOXES.
  Features include sliding friction physics, thermal delta, 
  and bronze-vs-steel wear particle analysis (Cu vs Fe).

OUTPUT:
  data/worm_gear_dataset.csv  → main dataset
  data/worm_rul_dataset.csv   → for RUL regression model
"""

import numpy as np
import pandas as pd
import os

# ── Reproducibility ──────────────────────────────────────
np.random.seed(42)
N = 50_000   

print("⚙️ GearMind Worm Gear Data Engine Starting...")
print(f"   Generating {N:,} physics-informed samples...\n")

# ════════════════════════════════════════════════════════
# STEP 1: Generate Base Features with Worm Gear Physics
# ════════════════════════════════════════════════════════

# 1. Input Mechanics
worm_rpm = np.random.uniform(900, 3600, N)  # Nw
gear_ratio = 40.0
wheel_rpm = worm_rpm / gear_ratio           # Ng
input_torque = np.random.normal(loc=60, scale=15, size=N).clip(10, 120) # Tin

# 2. Friction & Efficiency (The "Screw" Physics)
# Worm gears rely on sliding. Efficiency drops as friction (mu) rises.
friction_coeff = np.random.normal(0.04, 0.01, N).clip(0.02, 0.12) # mu
# Simplified Efficiency formula: η ≈ tan(lead_angle) / tan(lead_angle + friction_angle)
efficiency = (0.94 - (friction_coeff * 3.5) + np.random.normal(0, 0.01, N)).clip(0.5, 0.95)

# Output Torque (Tout)
output_torque = input_torque * gear_ratio * efficiency

# Motor Current (I) - increases with friction and load
motor_current = (input_torque * 0.25) + (friction_coeff * 150) + np.random.normal(0, 0.5, N)

# 3. Thermal & Lubrication (Heat Engine Behavior)
ambient_temp = np.random.normal(25, 5, N)
# Power loss converted to heat: Ploss = Pin * (1 - eff)
power_in = (input_torque * worm_rpm) / 9550
power_loss = power_in * (1 - efficiency)
# Oil temperature rises based on power loss
oil_temp = ambient_temp + (power_loss * 18) + np.random.normal(0, 2, N)
case_temp = oil_temp * 0.85 + np.random.normal(0, 1, N)
thermal_delta = oil_temp - ambient_temp

# 4. Dynamics & Vibration (Axial Thrust)
# Axial thrust increases as the worm threads "bite" or "score"
axial_vib = 1.2 + (friction_coeff * 40) + (input_torque / 40) + np.random.normal(0, 0.5, N)
radial_vib = 0.8 + (input_torque / 60) + np.random.normal(0, 0.3, N)
# Backlash grows with wear
backlash = 0.05 + (friction_coeff * 2.0) + np.random.normal(0, 0.01, N)

# 5. Material Health (Particle Counts)
# Bronze Gear (Cu) wears faster than Steel Worm (Fe)
cu_ppm = (friction_coeff * 800) + np.random.exponential(20, N)
fe_ppm = (friction_coeff * 200) + np.random.exponential(5, N)

# ════════════════════════════════════════════════════════
# STEP 2: Fault Labeling (Worm Gear Specific)
# ════════════════════════════════════════════════════════

def assign_fault(row):
    # CRITICAL: Thermal Runaway or Steel Scoring (Fe)
    if row['Oil_Temp'] > 98 or row['Fe_PPM'] > 45 or row['Efficiency_Calc'] < 0.70:
        return 'Major Fault'
    # WARNING: Accelerated Bronze Wear (Cu) or High Delta T
    elif row['Oil_Temp'] > 85 or row['Cu_PPM'] > 120 or row['Efficiency_Calc'] < 0.82:
        return 'Minor Fault'
    else:
        return 'No Fault'

def assign_type(row):
    if row['Failure_Label'] == 'No Fault': return 'Healthy'
    if row['Oil_Temp'] > 95: return 'Thermal Breakdown'
    if row['Cu_PPM'] > 150 and row['Fe_PPM'] < 20: return 'Bronze Flaking'
    if row['Fe_PPM'] > 40: return 'Worm Scoring'
    if row['Axial_Vib'] > 6: return 'Bearing Instability'
    return 'General Degredation'

# ════════════════════════════════════════════════════════
# STEP 3: Build & Save
# ════════════════════════════════════════════════════════

df = pd.DataFrame({
    'Worm_RPM': np.round(worm_rpm, 1),
    'Input_Torque': np.round(input_torque, 2),
    'Output_Torque': np.round(output_torque, 2),
    'Motor_Current': np.round(motor_current, 2),
    'Oil_Temp': np.round(oil_temp, 2),
    'Ambient_Temp': np.round(ambient_temp, 2),
    'Axial_Vib': np.round(axial_vib, 3),
    'Radial_Vib': np.round(radial_vib, 3),
    'Cu_PPM': np.round(cu_ppm, 2),
    'Fe_PPM': np.round(fe_ppm, 2),
    'Efficiency_Calc': np.round(efficiency, 4),
    'Friction_Coeff': np.round(friction_coeff, 4),
    'Backlash': np.round(backlash, 4)
})

df['Failure_Label'] = df.apply(assign_fault, axis=1)
df['Fault_Type'] = df.apply(assign_type, axis=1)

# Generate RUL (Remaining Useful Life)
# RUL is heavily dependent on Efficiency and Thermal Delta in worms
def calc_rul(row):
    max_life = 80_000
    degradation = (row['Friction_Coeff'] / 0.04) * (row['Oil_Temp'] / 60)
    rul = max(0, max_life / (degradation ** 2))
    return int(rul + np.random.normal(0, 100))

df['RUL_Cycles'] = df.apply(calc_rul, axis=1)

os.makedirs('data', exist_ok=True)
df.to_csv('data/worm_gear_dataset.csv', index=False)

print("   ✅ Data generated with Bronze/Steel wear physics.")
print("   ✅ File saved: data/worm_gear_dataset.csv")