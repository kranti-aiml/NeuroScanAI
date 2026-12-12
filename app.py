"""Web app:  streamlit run app.py"""
import os

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from gradcam import predict_with_cam
from model import CHECKPOINT, load_model
from report import DISCLAIMER, make_report

LABELS = {"glioma": "Glioma", "meningioma": "Meningioma",
          "notumor": "No Tumor", "pituitary": "Pituitary Tumor"}

st.set_page_config(page_title="NeuroScan AI", page_icon="🧠", layout="wide")
st.title("NeuroScan AI")
st.caption("Turning brain MRI images into AI-assisted insights.")
st.warning(DISCLAIMER)


@st.cache_resource
def get_model():
    return load_model()


if not os.path.exists(CHECKPOINT):
    st.error(f"No trained model found at {CHECKPOINT}. Run train.py first.")
    st.stop()

model, classes = get_model()
names = [LABELS.get(c, c) for c in classes]

file = st.file_uploader("Upload a brain MRI image", type=["jpg", "jpeg", "png"])
st.caption("The model always picks one of four classes, even for unrelated images.")

if file:
    try:
        image = Image.open(file).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This file could not be read. Upload a valid JPG or PNG image.")
        st.stop()

    with st.spinner("Analyzing..."):
        idx, probs, heatmap = predict_with_cam(model, image)

    a, b = st.columns(2)
    a.metric("Predicted category", names[idx])
    b.metric("Model confidence", f"{probs[idx]:.1%}")
    a.image(image, caption="Original MRI")
    b.image(heatmap, caption="Grad-CAM: regions that influenced the prediction")

    st.subheader("Confidence by category")
    st.bar_chart(pd.DataFrame({"Probability": probs}, index=names))

    st.download_button(
        "Download report",
        make_report(image, heatmap, names[idx], probs, names),
        file_name="neuroscan_report.pdf",
        mime="application/pdf",
    )
