"""
═══════════════════════════════════════════════════════════
MODULE 6 — 3D DIGITAL TWIN ENGINE
Elecon Engineering Works Pvt. Ltd. · Anand, Gujarat
═══════════════════════════════════════════════════════════
"""

import numpy as np
import plotly.graph_objects as go

def generate_3d_gear_twin(temp, rpm, vib, fault_status):
    """
    Creates a dynamic 3D model of a Worm Gear assembly.
    - temp: Dictates the 'Thermal Glow' (Blue -> Red)
    - rpm: Dictates the rotation speed of the mesh
    - vib: Dictates the 'Dynamic Jitter' (Vertex Shaking)
    """
    
    # 1. THERMAL COLOR MAPPING (Safe: 30°C -> Blue | Critical: 120°C -> Red)
    intensity = np.clip((temp - 30) / (120 - 30), 0, 1)
    # Interpolating RGB: Blue (59, 130, 246) to Red (239, 68, 68)
    r = int(59 + (239 - 59) * intensity)
    g = int(130 + (68 - 130) * intensity)
    b = int(246 + (68 - 246) * intensity)
    glow_color = f'rgb({r}, {g}, {b})'

    # 2. GENERATE WORM SHAFT (HELLICAL MESH)
    z_worm = np.linspace(0, 12, 200)
    theta_worm = np.linspace(0, 12 * np.pi, 200)
    
    # Dynamic Physics: RPM Rotation & Vibration Jitter
    rotation_offset = (rpm / 100) % (2 * np.pi)
    jitter_amt = (vib / 30) * 0.2  # Max 30mm/s vibration scale
    
    # Vertex displacement for vibration effect
    x_worm = (2 + np.random.uniform(-jitter_amt, jitter_amt, 200)) * np.cos(theta_worm + rotation_offset)
    y_worm = (2 + np.random.uniform(-jitter_amt, jitter_amt, 200)) * np.sin(theta_worm + rotation_offset)

    fig = go.Figure()

    # --- THE WORM SHAFT ---
    fig.add_trace(go.Scatter3d(
        x=x_worm, y=y_worm, z=z_worm,
        mode='lines',
        line=dict(color=glow_color, width=18),
        name="Worm Shaft (Steel)"
    ))

    # --- THE BRONZE WHEEL (Represented as a High-Res Disc) ---
    phi = np.linspace(0, 2 * np.pi, 100)
    # Slow rotation for wheel (Gear Ratio 1:40)
    wheel_rot = rotation_offset / 40
    x_wheel = 6 * np.cos(phi + wheel_rot) + 5  # Offset to side of worm
    z_wheel = 6 * np.sin(phi + wheel_rot) + 6
    y_wheel = np.full_like(x_wheel, 0)

    fig.add_trace(go.Scatter3d(
        x=x_wheel, y=y_wheel, z=z_wheel,
        mode='lines',
        line=dict(color='orange', width=12),
        name="Bronze Wheel"
    ))

    # --- INDUSTRIAL GEARBOX CASING (Transparent Shell) ---
    fig.add_trace(go.Mesh3d(
        x=[-5, 12, 12, -5, -5, 12, 12, -5],
        y=[-5, -5, 5, 5, -5, -5, 5, 5],
        z=[0, 0, 0, 0, 12, 12, 12, 12],
        opacity=0.05,
        color='cyan',
        name="Cast Iron Housing"
    ))

    # --- SCENE CONFIGURATION ---
    fig.update_layout(
        scene=dict(
            xaxis_visible=False, 
            yaxis_visible=False, 
            zaxis_visible=False,
            bgcolor="#05080f",
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.0))
        ),
        margin=dict(l=0, r=0, b=0, t=0),
        height=700,
        showlegend=True
    )
    
    return fig