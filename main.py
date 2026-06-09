import streamlit as st
import rasterio
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw, ImageFont
import warnings, os, io

warnings.filterwarnings("ignore", category=UserWarning)

# === PARAMETERS ===
MIN_STAGE_AREA_PIXELS = 100
PSEUDOCOLOR_RED = np.array((215, 48, 39), dtype="float32")
PSEUDOCOLOR_YELLOW = np.array((255, 255, 0), dtype="float32")
PSEUDOCOLOR_GREEN = np.array((26, 152, 80), dtype="float32")

LIFE_CYCLE_STAGES = [
    ("Early rice", 0.9, 1.0, (26, 152, 80)),
    ("Tillering", 0.7, 0.9, (102, 189, 99)),
    ("Panicle initiation", 0.5, 0.7, (166, 217, 106)),
    ("Flowering", 0.3, 0.5, (254, 224, 139)),
    ("Grain filling", 0.1, 0.3, (253, 174, 97)),
    ("Ready to harvest", 0.0, 0.1, (215, 48, 39)),
]

# === helper functions ===
def compute_vndvi(r, g):
    r = r.astype("float32"); g = g.astype("float32")
    num = g - r; den = g + r
    with np.errstate(divide='ignore', invalid='ignore'):
        vndvi = np.divide(num, den)
        vndvi[den == 0] = np.nan
    return vndvi

def stretch(array, lowp=2, highp=98):
    low = np.percentile(array, lowp)
    high = np.percentile(array, highp)
    if high == low:
        return np.zeros_like(array)
    return np.clip((array - low)/(high - low), 0, 1)

def get_centroids(binary_mask, min_size):
    labeled, num = ndimage.label(binary_mask)
    objects = ndimage.find_objects(labeled)
    centroids = []
    for i, slc in enumerate(objects, start=1):
        region = (labeled[slc] == i)
        area = region.sum()
        if area < min_size:
            continue
        coords = np.argwhere(labeled == i)
        if coords.size == 0:
            continue
        centroid = coords.mean(axis=0)
        centroids.append((int(centroid[0]), int(centroid[1]), area))
    return centroids


def classify_stage(value):
    for idx, (label, minimum, maximum, color) in enumerate(LIFE_CYCLE_STAGES):
        in_range = minimum <= value <= maximum if idx == 0 else minimum <= value < maximum
        if in_range:
            return label, color
    return "Ready to harvest", LIFE_CYCLE_STAGES[-1][3]


def colorize_life_cycle(vndvi):
    rgb = np.zeros((*vndvi.shape, 3), dtype="uint8")
    valid = np.isfinite(vndvi)
    display = np.clip(vndvi, 0, 1)

    lower = valid & (display <= 0.5)
    if np.any(lower):
        t = (display[lower] / 0.5)[:, None]
        rgb[lower] = (PSEUDOCOLOR_RED * (1 - t) + PSEUDOCOLOR_YELLOW * t).astype("uint8")

    upper = valid & (display > 0.5)
    if np.any(upper):
        t = ((display[upper] - 0.5) / 0.5)[:, None]
        rgb[upper] = (PSEUDOCOLOR_YELLOW * (1 - t) + PSEUDOCOLOR_GREEN * t).astype("uint8")

    return rgb

# === Streamlit UI ===
st.set_page_config(page_title="vNDVI Life-Cycle GeoTIFF Analyzer", layout="centered")
st.title("vNDVI GeoTIFF Life-Cycle Analyzer")
st.markdown("Upload a **GeoTIFF** with red and green bands to compute vNDVI.")

uploaded_file = st.file_uploader("Upload GeoTIFF (.tif)", type=["tif", "tiff"])

if uploaded_file:
    with rasterio.open(uploaded_file) as src:
        if src.count < 2:
            st.error("GeoTIFF must have at least red and green bands.")
            st.stop()
        red = src.read(1)
        green = src.read(2)
        profile = src.profile.copy()

    # === compute vNDVI ===
    vndvi = compute_vndvi(red, green)
    vndvi_stretched = np.clip(np.nan_to_num(vndvi, nan=0.0), 0, 1)
    early_rice_mask = vndvi_stretched >= 0.9
    centroids = get_centroids(early_rice_mask, MIN_STAGE_AREA_PIXELS)

    # === color map ===
    rgb_base = colorize_life_cycle(vndvi_stretched)

    alpha_mask = (early_rice_mask.astype(float) * 0.35)[..., None]
    overlay_green = np.zeros_like(rgb_base)
    overlay_green[..., 1] = 255
    composite_arr = (rgb_base * (1 - alpha_mask) + overlay_green * alpha_mask).astype("uint8")

    pil_img = Image.fromarray(composite_arr)
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 14)
    except IOError:
        font = ImageFont.load_default()

    for (row, col, area) in centroids:
        text = "Early rice"
        bbox = draw.textbbox((col, row), text, font=font, anchor="mm")
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        rect = [(col - w//2 - 3, row - h//2 - 3), (col + w//2 + 3, row + h//2 + 3)]
        draw.rectangle(rect, fill=(0, 120, 0, 200))
        draw.text((col, row), text, fill="white", font=font, anchor="mm")

    # === show image result ===
    st.image(pil_img, caption="vNDVI Pseudocolor Composite", use_container_width=True)

    # === save to GeoTIFF in memory ===
    labeled_tif = io.BytesIO()
    profile.update({
        "count": 3,
        "dtype": "uint8",
        "compress": "lzw"
    })
    with rasterio.open(labeled_tif, "w", **profile) as dst:
        arr = np.array(pil_img)
        dst.write(arr[:, :, 0], 1)
        dst.write(arr[:, :, 1], 2)
        dst.write(arr[:, :, 2], 3)

    labeled_tif.seek(0)
    st.download_button(
        label="⬇️ Download Labeled GeoTIFF",
        data=labeled_tif,
        file_name="vndvi_labeled_georef.tif",
        mime="image/tiff"
    )

else:
    st.info("Please upload a GeoTIFF file to start processing.")
