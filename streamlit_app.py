"""
Field Displace — Streamlit Web App
Textile Pattern Generator
"""

import streamlit as st
import numpy as np
from scipy.interpolate import splprep, splev
import ezdxf
import io
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Field Displace",
    page_icon="🧵",
    layout="wide",
)

st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    h1 { font-size: 1.4rem !important; }
</style>
""", unsafe_allow_html=True)


# ── Noise ────────────────────────────────────────────────────────────────

def perlin_fade(t):
    return t * t * t * (t * (t * 6 - 15) + 10)

def noise_2d(x, y, seed=0):
    def hash2d(ix, iy):
        h = seed
        h ^= int(ix * 374761393)
        h ^= int(iy * 668265263)
        h = (h * 1274126177 + 1234567) & 0x7FFFFFFF
        return h
    ix = int(np.floor(x)); iy = int(np.floor(y))
    fx = x - ix; fy = y - iy
    u = perlin_fade(fx); v = perlin_fade(fy)
    def grad(h, dx, dy):
        g = h & 3
        if g == 0: return dx + dy
        elif g == 1: return -dx + dy
        elif g == 2: return dx - dy
        else: return -dx - dy
    n00 = grad(hash2d(ix, iy), fx, fy)
    n10 = grad(hash2d(ix+1, iy), fx-1, fy)
    n01 = grad(hash2d(ix, iy+1), fx, fy-1)
    n11 = grad(hash2d(ix+1, iy+1), fx-1, fy-1)
    nx0 = n00*(1-u) + n10*u
    nx1 = n01*(1-u) + n11*u
    return nx0*(1-v) + nx1*v

def fbm_noise(x, y, seed=0, octaves=4, lacunarity=2.0, gain=0.5, frequency=1.0):
    value = 0.0; amplitude = 1.0; freq = frequency; max_amp = 0.0
    for _ in range(octaves):
        value += amplitude * noise_2d(x*freq, y*freq, seed)
        max_amp += amplitude; amplitude *= gain; freq *= lacunarity
    return value / max_amp

def domain_warp_2d(x, y, seed=0, warp_amplitude=30.0, warp_frequency=0.01,
                   warp_octaves=3, warp_lacunarity=2.0, warp_gain=0.5):
    wx = fbm_noise(x, y, seed=seed, octaves=warp_octaves, lacunarity=warp_lacunarity,
                   gain=warp_gain, frequency=warp_frequency)
    wy = fbm_noise(x, y, seed=seed+31, octaves=warp_octaves, lacunarity=warp_lacunarity,
                   gain=warp_gain, frequency=warp_frequency)
    return x + wx*warp_amplitude, y + wy*warp_amplitude

def warped_fbm_noise(x, y, seed=0, octaves=4, lacunarity=2.0, gain=0.5,
                     frequency=1.0, scale=1.0, warp_amplitude=30.0, warp_frequency=0.01,
                     warp_octaves=3, warp_lacunarity=2.0, warp_gain=0.5):
    sx = x/scale if scale > 0 else x
    sy = y/scale if scale > 0 else y
    wx, wy = domain_warp_2d(sx, sy, seed=seed, warp_amplitude=warp_amplitude,
                             warp_frequency=warp_frequency, warp_octaves=warp_octaves,
                             warp_lacunarity=warp_lacunarity, warp_gain=warp_gain)
    return fbm_noise(wx, wy, seed=seed, octaves=octaves, lacunarity=lacunarity,
                     gain=gain, frequency=frequency)

def generate_noise_grid(width_count, height_count, spacing_x, spacing_y, **kw):
    noise = np.zeros((height_count+1, width_count+1))
    for j in range(height_count+1):
        for i in range(width_count+1):
            noise[j,i] = warped_fbm_noise(i*spacing_x, j*spacing_y, **kw)
    return noise

def interpolate_curve(points, num_samples=200, smooth_factor=0.0):
    if len(points) < 3: return points
    pts = np.array(points)
    try:
        tck, u = splprep([pts[:,0], pts[:,1]], s=smooth_factor, k=min(3, len(pts)-1))
        u_new = np.linspace(0, 1, num_samples)
        x_new, y_new = splev(u_new, tck)
        return np.column_stack([x_new, y_new])
    except Exception:
        return pts

@st.cache_data(show_spinner=False)
def generate_textile(rect_width, rect_height, spacing, noise_seed, noise_octaves,
                     noise_lacunarity, noise_gain, noise_frequency, noise_scale,
                     warp_amplitude, warp_frequency, displacement_x, displacement_y, smooth_factor):
    width_count = max(2, int(rect_width/spacing))
    height_count = max(2, int(rect_height/spacing))
    dx = rect_width/width_count; dy = rect_height/height_count
    grid_x = np.linspace(0, rect_width, width_count+1)
    grid_y = np.linspace(0, rect_height, height_count+1)
    noise = generate_noise_grid(
        width_count, height_count, dx, dy,
        seed=noise_seed, octaves=noise_octaves, lacunarity=noise_lacunarity,
        gain=noise_gain, frequency=noise_frequency, scale=noise_scale,
        warp_amplitude=warp_amplitude, warp_frequency=warp_frequency
    )
    n_min, n_max = noise.min(), noise.max()
    noise_r = 2.0*(noise-n_min)/(n_max-n_min)-1.0 if n_max-n_min > 1e-10 else np.zeros_like(noise)
    displaced = np.zeros((height_count+1, width_count+1, 2))
    for j in range(height_count+1):
        for i in range(width_count+1):
            w = noise_r[j,i]
            displaced[j,i,0] = grid_x[i] + w*displacement_x
            displaced[j,i,1] = grid_y[j] + w*displacement_y
    u_curves = [interpolate_curve(displaced[j,:,:], num_samples=100, smooth_factor=smooth_factor)
                for j in range(height_count+1)]
    v_curves = [interpolate_curve(displaced[:,i,:], num_samples=100, smooth_factor=smooth_factor)
                for i in range(width_count+1)]
    return u_curves, v_curves

def make_dxf(u_curves, v_curves, rect_width, rect_height):
    doc = ezdxf.new('R2010')
    msp = doc.modelspace()
    doc.layers.add("U_CURVES", color=1)
    doc.layers.add("V_CURVES", color=5)
    doc.layers.add("BOUNDARY", color=7)
    msp.add_lwpolyline(
        [(0,0),(rect_width,0),(rect_width,rect_height),(0,rect_height),(0,0)],
        dxfattribs={"layer":"BOUNDARY"}
    )
    for curve in u_curves:
        if len(curve) > 1:
            msp.add_spline([(p[0],p[1]) for p in curve], dxfattribs={"layer":"U_CURVES"})
    for curve in v_curves:
        if len(curve) > 1:
            msp.add_spline([(p[0],p[1]) for p in curve], dxfattribs={"layer":"V_CURVES"})
    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")

def make_preview(u_curves, v_curves, rect_width, rect_height):
    fig, ax = plt.subplots(figsize=(7, 7))
    fig.patch.set_facecolor('#111111')
    ax.set_facecolor('#111111')
    for curve in u_curves:
        ax.plot(curve[:,0], curve[:,1], color='#e05a5a', linewidth=0.5, alpha=0.85)
    for curve in v_curves:
        ax.plot(curve[:,0], curve[:,1], color='#4a9edd', linewidth=0.5, alpha=0.85)
    ax.plot([0, rect_width, rect_width, 0, 0],
            [0, 0, rect_height, rect_height, 0],
            color='white', linewidth=0.5, alpha=0.2)
    ax.set_xlim(-10, rect_width+10)
    ax.set_ylim(-10, rect_height+10)
    ax.set_aspect('equal')
    ax.axis('off')
    fig.tight_layout(pad=0.5)
    return fig


# ── UI ───────────────────────────────────────────────────────────────────

st.title("🧵 Field Displace — Textile Pattern Generator")

col_controls, col_preview = st.columns([1, 2], gap="large")

with col_controls:
    st.subheader("Canvas")
    rect_width = st.slider("Width (mm)", 10, 1000, 300, step=10)
    rect_height = st.slider("Height (mm)", 10, 1000, 300, step=10)
    spacing = st.slider("Line Spacing (mm)", 1.0, 50.0, 5.0, step=0.5)

    st.subheader("Noise")
    noise_seed = st.slider("Seed", 0, 999, 42)
    noise_scale = st.slider("Scale", 5, 500, 50, step=5)
    noise_frequency = st.slider("Frequency", 0.001, 0.5, 0.05, step=0.001, format="%.3f")
    noise_octaves = st.slider("Octaves", 1, 8, 4)
    noise_lacunarity = st.slider("Lacunarity", 1.0, 4.0, 2.0, step=0.1)
    noise_gain = st.slider("Gain", 0.1, 1.0, 0.5, step=0.05)

    st.subheader("Domain Warp")
    warp_amplitude = st.slider("Warp Amplitude", 0, 100, 30)
    warp_frequency = st.slider("Warp Frequency", 0.001, 0.1, 0.01, step=0.001, format="%.3f")

    st.subheader("Displacement")
    displacement_x = st.slider("X Amount (mm)", 0.0, 20.0, 3.0, step=0.5)
    displacement_y = st.slider("Y Amount (mm)", 0.0, 20.0, 3.0, step=0.5)

    st.subheader("Curve")
    smooth_factor = st.slider("Smoothing", 0.0, 50.0, 0.0, step=0.5)

with col_preview:
    with st.spinner("Generating pattern…"):
        u_curves, v_curves = generate_textile(
            rect_width, rect_height, spacing,
            noise_seed, noise_octaves, noise_lacunarity, noise_gain,
            noise_frequency, noise_scale,
            warp_amplitude, warp_frequency,
            displacement_x, displacement_y, smooth_factor
        )

    n_total = len(u_curves) + len(v_curves)
    st.caption(f"✓ {n_total} curves — {len(u_curves)}U + {len(v_curves)}V · {rect_width}×{rect_height} mm")

    fig = make_preview(u_curves, v_curves, rect_width, rect_height)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    dxf_bytes = make_dxf(u_curves, v_curves, rect_width, rect_height)
    st.download_button(
        label="⬇ Download DXF",
        data=dxf_bytes,
        file_name=f"field_displace_{rect_width}x{rect_height}.dxf",
        mime="application/dxf",
        use_container_width=True,
    )
