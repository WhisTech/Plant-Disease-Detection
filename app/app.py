# Note: This file was generated with AI assistance based on the original notebook.
"""Streamlit web application for Plant Disease Detection inference."""

import sys
from pathlib import Path

import streamlit as st

# Ensure repository root is on sys.path when launched via `streamlit run app/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import PlantDiseasePredictor
from src.preprocessing import load_rgb_image


st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌱",
    layout="centered",
)


@st.cache_resource
def get_predictor() -> PlantDiseasePredictor:
    """Load and cache the EfficientNetV2-S predictor once per app session."""
    return PlantDiseasePredictor()


def main() -> None:
    st.title("Plant Disease Detection")
    st.write(
        "Upload a plant leaf image to classify it across 38 PlantVillage crop "
        "and disease classes using a fine-tuned EfficientNetV2-S model."
    )
    st.caption(
        "Note: This tool is for machine learning demonstration and educational use only. "
        "It does not guarantee diagnostic accuracy or provide agricultural treatment advice."
    )

    try:
        predictor = get_predictor()
    except FileNotFoundError as exc:
        st.error(f"Model checkpoint missing: {exc}")
        st.stop()
    except Exception as exc:
        st.error(f"Unable to load the model: {exc}")
        st.stop()

    uploaded_file = st.file_uploader(
        "Choose a plant leaf image",
        type=["jpg", "jpeg", "png", "webp"],
        help="Supported formats: JPG, JPEG, PNG, WEBP",
    )

    if uploaded_file is None:
        st.info("Please upload a leaf image to get started.")
        return

    try:
        preview_image = load_rgb_image(uploaded_file)
    except ValueError as exc:
        st.error(f"Invalid image file: {exc}")
        return
    except Exception as exc:
        st.error(f"Could not open the uploaded file: {exc}")
        return

    st.image(preview_image, caption="Uploaded Leaf Image", use_container_width=True)

    if st.button("Predict Disease", type="primary"):
        with st.spinner("Running inference..."):
            try:
                result = predictor.predict(preview_image, top_k=3)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return

        st.subheader("Prediction Result")
        col1, col2 = st.columns(2)
        col1.metric("Predicted Class", result["display_name"])
        col2.metric("Confidence", f"{result['confidence_percent']:.2f}%")

        st.write(f"**Confidence Tier:** `{result['status']}`")
        st.write(f"**Raw Label:** `{result['predicted_class']}`")

        st.subheader("Top-3 Predictions")
        for rank, item in enumerate(result["top_predictions"], start=1):
            st.write(
                f"{rank}. **{item['display_name']}** — {item['confidence_percent']:.2f}%"
            )
            st.progress(min(max(item["confidence"], 0.0), 1.0))


if __name__ == "__main__":
    main()
