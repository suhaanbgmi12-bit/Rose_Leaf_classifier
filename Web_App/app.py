"""Streamlit web application for Rose Leaf Health Classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "Models" / "rose_leaf_model.keras"
IMG_SIZE = (160, 160)

st.set_page_config(
    page_title="Rose Leaf Health Classifier (CNN)",
    page_icon="🌹",
    layout="centered",
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        font-family: "Avenir Next", "Segoe UI", sans-serif;
    }

    :root {
        --rose-green: #1f6b43;
        --rose-green-dark: #164e32;
        --rose-green-soft: #edf7f1;
        --rose-pink: #c96c84;
        --rose-cream: #fbfaf7;
        --rose-border: #dce7df;
        --rose-text: #26352d;
    }

    [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(circle at top right, rgba(201, 108, 132, 0.10), transparent 28rem),
            linear-gradient(180deg, #fbfdfb 0%, var(--rose-cream) 100%);
        color: var(--rose-text);
    }

    [data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 980px;
        padding-top: 3.25rem;
        padding-bottom: 4rem;
    }

    h1 {
        color: var(--rose-green-dark) !important;
        font-size: clamp(2rem, 4vw, 3.2rem) !important;
        font-weight: 800 !important;
        letter-spacing: -0.035em;
        text-align: center;
        margin-bottom: 0.35rem !important;
    }

    [data-testid="stCaptionContainer"] {
        text-align: center;
        color: #65766c !important;
        margin-bottom: 1.25rem;
    }

    [data-testid="stMarkdownContainer"] p {
        color: var(--rose-text);
        line-height: 1.65;
    }

    [data-testid="stMainBlockContainer"] > div {
        width: 100%;
    }

    [data-testid="stFileUploader"] {
        border: 1.5px dashed #a5b9ab;
        border-radius: 18px;
        background: rgba(255, 255, 255, 0.88);
        padding: 1.2rem;
        box-shadow: 0 10px 30px rgba(31, 107, 67, 0.06);
        transition: border-color 180ms ease, box-shadow 180ms ease;
    }

    [data-testid="stFileUploader"]:hover {
        border-color: var(--rose-green);
        box-shadow: 0 14px 36px rgba(31, 107, 67, 0.10);
    }

    [data-testid="stFileUploaderDropzone"] {
        border: 0;
        background: transparent;
    }

    [data-testid="stFileUploader"] button {
        border: 1px solid var(--rose-green);
        border-radius: 999px;
        color: var(--rose-green-dark);
        background: var(--rose-green-soft);
        font-weight: 700;
    }

    [data-testid="stImage"] {
        border-radius: 18px;
        overflow: hidden;
        box-shadow: 0 14px 34px rgba(38, 53, 45, 0.12);
        background: white;
    }

    [data-testid="stColumn"] {
        background: rgba(255, 255, 255, 0.82);
        border: 1px solid var(--rose-border);
        border-radius: 18px;
        padding: 1.15rem;
        box-shadow: 0 10px 28px rgba(38, 53, 45, 0.07);
    }

    [data-testid="stMetric"] {
        background: var(--rose-green-soft);
        border: 1px solid var(--rose-border);
        border-radius: 14px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.8rem;
    }

    [data-testid="stMetricLabel"] {
        color: #5c7164 !important;
        font-weight: 700;
    }

    [data-testid="stMetricValue"] {
        color: var(--rose-green-dark) !important;
        font-size: 2rem !important;
    }

    [data-testid="stProgress"] > div > div {
        background: var(--rose-green);
    }

    [data-testid="stAlert"] {
        border-radius: 14px;
        border: 1px solid var(--rose-border);
        box-shadow: 0 8px 22px rgba(38, 53, 45, 0.05);
    }

    [data-testid="stAlert"]:has([data-baseweb="notification"][kind="success"]),
    [data-testid="stAlert"]:has([data-testid="stMarkdownContainer"] .stSuccess) {
        border-left: 5px solid #2d8a57;
    }

    .disclaimer {
        padding: 1rem 1.2rem;
        border: 1px solid #d5e8da;
        border-left: 5px solid #84ad91;
        border-radius: 14px;
        background: #f0f7f1;
        color: #40574a;
        line-height: 1.65;
        box-shadow: 0 8px 22px rgba(38, 53, 45, 0.05);
    }

    .disclaimer strong {
        color: var(--rose-green-dark);
    }

    hr {
        margin: 2.2rem 0 1.5rem 0;
        border-color: var(--rose-border);
    }

    [data-testid="stSidebar"] {
        background: var(--rose-cream);
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    @media (max-width: 700px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.5rem 0.35rem 3rem 0.35rem;
        }

        [data-testid="stColumn"] {
            padding: 0.8rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_trained_model():
    """Load the saved Keras CNN model once and cache it."""
    from tensorflow import keras

    return keras.models.load_model(MODEL_PATH)


def preprocess_uploaded_image(img: Image.Image) -> np.ndarray:
    """Fix EXIF orientation, convert to RGB, resize, and normalize to [0, 1]."""
    img = ImageOps.exif_transpose(img).convert("RGB")
    img = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def main() -> None:
    st.title("Rose Leaf Health Classification Using CNN")
    st.caption("Assigned Plant: Rose (*Rosa* species) | Binary Visible Leaf Condition Classifier")

    st.markdown(
        "Upload a clear photograph of a **Rose leaf** to classify its visible condition "
        "as **Healthy** or **Unhealthy** using our trained Convolutional Neural Network (CNN)."
    )

    if not MODEL_PATH.exists():
        st.error(f"Trained model not found at `{MODEL_PATH}`. Please run `Source_Code/train_model.py` first.")
        return

    uploaded_file = st.file_uploader(
        "Upload a Rose leaf photograph (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        raw_img = Image.open(uploaded_file)
        display_img = ImageOps.exif_transpose(raw_img).convert("RGB")

        col1, col2 = st.columns([1.1, 1])
        with col1:
            st.image(display_img, caption="Uploaded Rose Leaf Photograph", use_container_width=True)

        with col2:
            with st.spinner("Loading CNN model and classifying leaf..."):
                model = load_trained_model()
                batch = preprocess_uploaded_image(raw_img)
                prob_unhealthy = float(model.predict(batch, verbose=0)[0][0])
            prob_healthy = 1.0 - prob_unhealthy

            if prob_unhealthy >= 0.5:
                label = "Unhealthy"
                confidence = prob_unhealthy
                st.error(f"**Prediction:** {label}")
            else:
                label = "Healthy"
                confidence = prob_healthy
                st.success(f"**Prediction:** {label}")

            st.metric("Model Confidence", f"{confidence * 100:.2f}%")
            st.write(f"- Healthy probability: **{prob_healthy * 100:.2f}%**")
            st.write(f"- Unhealthy probability: **{prob_unhealthy * 100:.2f}%**")
            st.progress(float(confidence))

    st.divider()
    st.markdown(
        """
        <div class="disclaimer">
            <strong>Disclaimer:</strong> Predictions indicate <strong>visible leaf condition</strong>
            (Healthy vs. Unhealthy) learned from leaf photographs and do <strong>not</strong> represent
            a confirmed plant disease diagnosis. Consult a qualified botanist or agricultural expert
            for clinical confirmation.
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
