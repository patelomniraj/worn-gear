import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
import os
from datetime import datetime

# Graceful imports to prevent crashes if submodules aren't built yet
try:
    from xai.gear_3d_engine import generate_3d_gear_twin
    from copilot.llm_copilot import predict_gear_health, ask_gearmind
except ImportError:
    st.error("Missing submodules! Please ensure 'xai' and 'copilot' directories exist.")
    st.stop()

# --- PAGE CONFIG ---
st.set_page_config(page_title="Elecon WormGear Intelligence", layout="wide", page_icon="⚙️")

# --- CUSTOM CSS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&display=swap');
    .stApp { background: #05080f; color: #e2e8f0; }
    [data-testid="stSidebar"] { background-color: #0b1221 !important; border-right: 2px solid #1e3a8a; }
    .stSlider { margin-bottom: 30px !important; }
    .terminal-box { font-family: 'JetBrains Mono'; background: #000; color: #10b981; padding: 20px; border: 1px solid #1e3a8a; border-radius: 5px; }
    .diag-card { background: #0d1b35; border-left: 8px solid #ef4444; padding: 20px; margin-bottom: 20px; border-radius: 4px;}
</style>
""", unsafe_allow_html=True)

# --- LOAD ASSETS WITH FAULT TOLERANCE ---
@st.cache_resource
def load_all():
    assets = {}
    try:
        assets['scaler'] = joblib.load('models/scaler.pkl')
        assets['clf'] = joblib.load('models/best_classifier.pkl')
        assets['le'] = joblib.load('models/label_encoder.pkl')
    except Exception as e:
        assets['error'] = True
    
    # Mock data if CSV is missing
    try:
        assets['prog'] = pd.read_csv('xai/fault_progression.csv')
    except:
        assets['prog'] = pd.DataFrame({'Step': range(100), 'Oil_Temp': np.linspace(40, 90, 100), 'Cu_PPM': np.linspace(5, 80, 100), 'Fault_Label': ['Normal']*50 + ['Wear']*50})
    return assets

arts = load_all()

# --- STATE MANAGEMENT ---
if 'audit_log' not in st.session_state:
    st.session_state.audit_log = []

# --- SIDEBAR CONTROL CENTER ---
with st.sidebar:
    st.title("⚙️ TELEMETRY FEED")
    st.caption("Live Sensor Data Simulation")
    st.divider()
    nw = st.slider("Worm RPM (Nw)", 900, 3600, 1800)
    tin = st.slider("Input Torque (Nm)", 10, 150, 50)
    toil = st.slider("Oil Temp (°C)", 30, 120, 65)
    vib = st.slider("Axial Vibration (mm/s)", 0.5, 30.0, 4.2)
    cu = st.number_input("Copper PPM (Oil Analysis)", 0, 500, 25)
    fric = st.slider("Friction Index (μ)", 0.02, 0.15, 0.04)

# --- DIGITAL PHYSICS ENGINE ---
# Efficiency logic
eff = np.clip((0.95 - (fric * 3.5) - ((toil-25)/230)), 0.6, 0.98)
sensor_data = {'Worm_RPM': nw, 'Input_Torque': tin, 'Oil_Temp': toil, 'Axial_Vib': vib, 'Cu_PPM': cu, 'Friction_Coeff': fric}

# Get Prediction
prediction = predict_gear_health(sensor_data, arts)
fault = prediction['fault_label']

# Log Faults dynamically
if fault != "No Fault" and (not st.session_state.audit_log or st.session_state.audit_log[0]["Status"] != fault):
    st.session_state.audit_log.insert(0, {"Timestamp": datetime.now().strftime("%H:%M:%S"), "Status": fault, "Temp": toil, "Cu": cu, "Vib": vib})

# --- HEADER KPIs ---
st.title("WormGearMind Digital Twin — Elecon Engineering")
st.caption("Real-time AI diagnostics and predictive maintenance for heavy-duty worm gearboxes.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("DIAGNOSIS", fault, delta="Attention Required" if fault != "No Fault" else "Optimal", delta_color="inverse" if fault != "No Fault" else "normal")
c2.metric("THERMAL DELTA", f"{toil-25:.1f} °C", delta=f"{toil-60:.1f} from nominal", delta_color="inverse")
c3.metric("EFFICIENCY", f"{eff:.1%}")
c4.metric("RUL (Est. Cycles)", f"{int(prediction['rul_cycles']):,}")

st.divider()

# --- TABS ---
t_twin, t_copilot, t_xai, t_perf, t_audit = st.tabs(["🌀 3D TWIN", "🤖 AI COPILOT", "🔍 XAI", "📊 PERFORMANCE", "📄 RISK AUDIT"])

with t_twin:
    col_viz, col_quick = st.columns([2, 1])
    with col_viz:
        st.plotly_chart(generate_3d_gear_twin(toil, nw, vib, fault), use_container_width=True)
    with col_quick:
        st.markdown("### Status Snapshot")
        st.info(f"**Current State:** {fault}")
        
        # Plotly Gauge Chart for Vibration
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = vib,
            title = {'text': "Vibration (mm/s)"},
            gauge = {'axis': {'range': [None, 30]},
                     'bar': {'color': "darkblue"},
                     'steps': [
                         {'range': [0, 8], 'color': "lightgreen"},
                         {'range': [8, 15], 'color': "yellow"},
                         {'range': [15, 30], 'color': "red"}]}
        ))
        fig_gauge.update_layout(height=250, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"})
        st.plotly_chart(fig_gauge, use_container_width=True)

with t_copilot:
    st.markdown("### 🤖 Senior Reliability Engineer Analysis")
    if fault != "No Fault":
        st.markdown(f"<div class='diag-card'>", unsafe_allow_html=True)
        st.error(f"**Fault Detected: {fault}**")
        st.markdown(f"""
        1. **Thermal Physics:** Sump Temperature at **{toil}°C**. Heat rise indicates lubricant shear stress exceeding the boundary layer.
        2. **Material Degradation:** Copper at **{cu} PPM**. The Bronze wheel is undergoing accelerated sacrificial wear.
        3. **Dynamic Response:** Vibration of **{vib} mm/s** suggests gear tooth mesh frequency harmonics consistent with pitting.
        
        **RECOMMENDED ENGINEERING SOLUTION:**
        * Stop operations immediately to prevent scuffing.
        * Flush gearbox with ISO VG 460 synthetic lubricant.
        * Verify axial thrust bearing alignment.
        """)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.success("The gearbox is operating within normal design parameters. Boundary lubrication is stable.")
    
    query = st.chat_input("Ask GearMind about maintenance procedures or historical faults...")
    if query: 
        st.chat_message("user").write(query)
        st.chat_message("assistant").write(ask_gearmind(query, prediction))

with t_xai:
    st.markdown("### 🧬 Root Cause & Mathematics")
    st.markdown("Efficiency ($\eta$) is calculated dynamically based on the friction coefficient ($\mu$) and oil temperature ($T_{oil}$):")
    st.latex(r"$$ \eta = \max \left(0.6, \min \left( 0.98, 0.95 - 3.5\mu - \frac{T_{oil} - 25}{230} \right) \right) $$")
    
    fig_x = px.scatter(arts['prog'], x='Oil_Temp', y='Cu_PPM', color='Fault_Label', title="Heat vs. Wear Correlation", template="plotly_dark")
    st.plotly_chart(fig_x, use_container_width=True)

with t_perf:
    st.markdown("### 📟 In-Depth Diagnostic Report")
    report = f"ASSET: WORM-40 | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n---------------------------------\nEFFICIENCY: {eff:.2%}\nLOAD: {tin} Nm | TEMP: {toil}C\nDIAGNOSIS: {fault.upper()}"
    st.markdown(f"<div class='terminal-box'>{report}</div>", unsafe_allow_html=True)
    
    # Live Thermal Trace
    fig_trace = px.line(arts['prog'], x='Step', y='Oil_Temp', color='Fault_Label', title="Historical Thermal Trace", template="plotly_dark")
    st.plotly_chart(fig_trace, use_container_width=True)

with t_audit:
    st.markdown("### 📄 Risk Audit Log")
    df_audit = pd.DataFrame(st.session_state.audit_log)
    if not df_audit.empty:
        st.dataframe(df_audit, use_container_width=True)
        st.download_button("📥 Download Official CSV Report", df_audit.to_csv(index=False).encode('utf-8'), f"elecon_report_{datetime.now().strftime('%Y%m%d')}.csv", "text/csv")
    else:
        st.info("No faults detected yet. The audit log is clean.")

st.markdown("---")
st.markdown("<p style='text-align: center; color: #475569;'>Elecon Engineering Works Pvt. Ltd. | GearMind Terminal v6.0</p>", unsafe_allow_html=True)