#Nama: Abraham Gomes Samosir
#NPM: 140810240044
#Kelas: B

import streamlit as st
import numpy as np
from PIL import Image
import io

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Palette Extractor",
    page_icon="🎨",
    layout="centered",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #F7F4EF;
    color: #1a1a1a;
}

.block-container {
    padding-top: 2.5rem;
    padding-bottom: 3rem;
    max-width: 720px;
}

h1 {
    font-family: 'DM Serif Display', serif;
    font-size: 2.6rem !important;
    letter-spacing: -0.5px;
    color: #1a1a1a;
    margin-bottom: 0 !important;
}

.subtitle {
    font-size: 1rem;
    color: #6b6b6b;
    margin-top: 0.25rem;
    margin-bottom: 2rem;
    font-weight: 300;
}

/* Upload box */
[data-testid="stFileUploader"] {
    background: #fff;
    border: 1.5px dashed #d4cfc8;
    border-radius: 14px;
    padding: 1.5rem;
    transition: border-color 0.2s;
}
[data-testid="stFileUploader"]:hover {
    border-color: #a09080;
}

/* Swatch container */
.palette-row {
    display: flex;
    gap: 10px;
    margin: 1.5rem 0 0.5rem;
    border-radius: 12px;
    overflow: hidden;
}

.swatch {
    flex: 1;
    height: 80px;
    border-radius: 10px;
    transition: transform 0.15s ease;
    cursor: default;
}
.swatch:hover { transform: scaleY(1.06); }

.hex-row {
    display: flex;
    gap: 10px;
    margin-bottom: 1.5rem;
}

.hex-label {
    flex: 1;
    text-align: center;
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 0.5px;
    color: #555;
    background: #fff;
    border-radius: 6px;
    padding: 5px 0;
    border: 1px solid #e8e4de;
}

/* Section label */
.section-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #999;
    margin-bottom: 0.5rem;
    margin-top: 2rem;
}

/* Divider */
hr { border-color: #e8e4de; margin: 2rem 0; }

/* Slider label */
[data-testid="stSlider"] label {
    font-size: 0.85rem;
    color: #555;
}

/* Image display */
[data-testid="stImage"] img {
    border-radius: 14px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
}

/* Button */
[data-testid="stButton"] button {
    background-color: #1a1a1a;
    color: #fff;
    border: none;
    border-radius: 8px;
    padding: 0.55rem 1.6rem;
    font-family: 'DM Sans', sans-serif;
    font-size: 0.9rem;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.2s;
    width: 100%;
}
[data-testid="stButton"] button:hover {
    background-color: #333;
}
</style>
""", unsafe_allow_html=True)


# ── K-Means implementation (pure numpy) ───────────────────────────────────────
def kmeans(pixels: np.ndarray, k: int, max_iter: int = 50, n_init: int = 5) -> np.ndarray:
    """Simple K-Means — runs n_init times, returns best centroids."""
    best_centroids = None
    best_inertia = float("inf")

    for _ in range(n_init):
        # Random init
        idx = np.random.choice(len(pixels), k, replace=False)
        centroids = pixels[idx].astype(float)

        for _ in range(max_iter):
            # Assignment
            diffs = pixels[:, None, :] - centroids[None, :, :]      # (N, k, 3)
            dists = np.sum(diffs ** 2, axis=2)                       # (N, k)
            labels = np.argmin(dists, axis=1)                        # (N,)

            # Update
            new_centroids = np.array([
                pixels[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
                for j in range(k)
            ])

            if np.allclose(centroids, new_centroids, atol=0.5):
                break
            centroids = new_centroids

        # Inertia
        diffs = pixels[:, None, :] - centroids[None, :, :]
        dists = np.sum(diffs ** 2, axis=2)
        inertia = dists[np.arange(len(pixels)), labels].sum()

        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centroids.copy()

    return best_centroids.astype(int)


def rgb_to_hex(rgb) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def extract_palette(image: Image.Image, k: int = 5, sample: int = 3000) -> list[str]:
    img = image.convert("RGB").resize((200, 200), Image.LANCZOS)
    pixels = np.array(img).reshape(-1, 3)

    # Sample for speed
    if len(pixels) > sample:
        idx = np.random.choice(len(pixels), sample, replace=False)
        pixels = pixels[idx]

    centroids = kmeans(pixels, k)

    # Sort by luminance (dark → light)
    luminance = 0.299 * centroids[:, 0] + 0.587 * centroids[:, 1] + 0.114 * centroids[:, 2]
    order = np.argsort(luminance)
    centroids = centroids[order]

    return [rgb_to_hex(c) for c in centroids]


# ── UI ─────────────────────────────────────────────────────────────────────────
st.markdown("<h1>Palette Extractor</h1>", unsafe_allow_html=True)
st.markdown('<p class="subtitle">Upload an image — K-Means will find its dominant colors.</p>', unsafe_allow_html=True)

uploaded = st.file_uploader("", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")

st.markdown('<p class="section-label">Number of Colors</p>', unsafe_allow_html=True)
k = st.slider("", min_value=3, max_value=8, value=5, label_visibility="collapsed")

if uploaded:
    image = Image.open(uploaded)

    st.markdown('<p class="section-label">Your Image</p>', unsafe_allow_html=True)
    st.image(image, use_container_width=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    with st.spinner("Analysing colors…"):
        palette = extract_palette(image, k=k)

    # Swatches
    swatch_html = '<div class="palette-row">'
    hex_html = '<div class="hex-row">'
    for color in palette:
        swatch_html += f'<div class="swatch" style="background:{color};"></div>'
        hex_html += f'<div class="hex-label">{color}</div>'
    swatch_html += "</div>"
    hex_html += "</div>"

    st.markdown('<p class="section-label">Dominant Palette</p>', unsafe_allow_html=True)
    st.markdown(swatch_html, unsafe_allow_html=True)
    st.markdown(hex_html, unsafe_allow_html=True)

    # Download palette as text
    palette_text = "\n".join(palette)
    st.download_button(
        label="Download Palette (.txt)",
        data=palette_text,
        file_name="palette.txt",
        mime="text/plain",
    )
else:
    st.markdown("""
    <div style="text-align:center; padding: 3rem 0; color:#aaa; font-size:0.9rem;">
        Drop an image above to get started ✦
    </div>
    """, unsafe_allow_html=True)