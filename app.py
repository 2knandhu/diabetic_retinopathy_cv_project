import os
import streamlit as st
import cv2
import numpy as np
from PIL import Image
from src.image_processing import preprocess_image, detect_exudate_candidates
from src.features import extract_features
from src.model_utils import load_model, predict_image

st.set_page_config(page_title="Diabetic Retinopathy Screening", page_icon="👁️", layout="wide")
st.title("Diabetic Retinopathy – Retinal Image Analysis")
st.caption("Educational computer-vision prototype. Not a medical diagnostic device.")

st.warning(
    "This prototype is for learning and research only. It has not been clinically validated. "
    "Do not use its output to diagnose, treat, or rule out diabetic retinopathy. "
    "A qualified eye-care professional must interpret retinal images."
)

uploaded = st.file_uploader("Upload a retinal fundus image", type=["jpg", "jpeg", "png", "bmp"])
if uploaded:
    pil_image = Image.open(uploaded).convert("RGB")
    rgb = np.array(pil_image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    processed = preprocess_image(bgr)
    mask = detect_exudate_candidates(bgr)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Original image")
        st.image(rgb, use_container_width=True)
    with col2:
        st.subheader("Preprocessed green channel")
        st.image(processed, clamp=True, use_container_width=True)
    with col3:
        st.subheader("Candidate bright regions")
        st.image(mask, clamp=True, use_container_width=True)

    st.subheader("Image features")
    feats = extract_features(bgr)
    st.json({k: round(float(v), 5) for k, v in feats.items()})

    model_path = "models/dr_svm_pipeline.joblib"
    if os.path.exists(model_path):
        try:
            model = load_model(model_path)
            label, confidence = predict_image(model, bgr)
            st.subheader("Model result")
            st.metric("Predicted class", label)
            st.write(f"Model probability estimate: {confidence:.1%}" if confidence is not None
                     else "This model does not provide probability estimates.")
            st.caption("The score is a model output, not a clinical probability.")
        except Exception as exc:
            st.error(f"Could not run the saved model: {exc}")
    else:
        st.info(
            "No trained model was found yet. Add labelled images to data/dataset/<class_name>/ "
            "and run `python train.py` as described in README.md."
        )
else:
    st.info("Upload an image to inspect preprocessing, candidate regions, and features.")
