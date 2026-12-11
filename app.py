import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image

from src.image_processing import preprocess_image, detect_exudate_candidates
from src.features import extract_features

st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="wide"
)

st.title("Diabetic Retinopathy Detection")
st.caption("Educational Computer Vision Project")

st.warning(
    "This is an educational prototype, not a medical diagnostic device. "
    "Consult a qualified eye-care professional for medical decisions."
)

MODEL_PATH = "dr_mobilenetv2_model.onnx"

LABELS = [
    "No DR",
    "Mild DR",
    "Moderate DR",
    "Severe DR",
    "Proliferative DR"
]

@st.cache_resource
def load_onnx_model():
    return ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

uploaded = st.file_uploader(
    "Upload Retinal Fundus Image",
    type=["jpg", "jpeg", "png", "bmp"]
)

if uploaded:

    pil_image = Image.open(uploaded).convert("RGB")
    rgb = np.array(pil_image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    processed = preprocess_image(bgr)
    mask = detect_exudate_candidates(bgr)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Original Image")
        st.image(rgb, use_container_width=True)

    with col2:
        st.subheader("Preprocessed Green Channel")
        st.image(processed, clamp=True, use_container_width=True)

    with col3:
        st.subheader("Candidate Bright Regions")
        st.image(mask, clamp=True, use_container_width=True)

    st.subheader("Image Features")

    feats = extract_features(bgr)

    st.json({
        k: round(float(v), 5)
        for k, v in feats.items()
    })

    st.subheader("Prediction Result")

    try:
        model = load_onnx_model()

        img = pil_image.resize((224, 224))
        img_array = np.array(img).astype(np.float32) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        input_name = model.get_inputs()[0].name
        output_name = model.get_outputs()[0].name

        prediction = model.run(
            [output_name],
            {input_name: img_array}
        )[0]

        predicted_class = int(np.argmax(prediction[0]))
        confidence = float(np.max(prediction[0])) * 100

        if predicted_class >= len(LABELS):
            st.error("Unexpected model output class.")
        else:
            st.success(
                f"Predicted Grade: {predicted_class} - "
                f"{LABELS[predicted_class]}"
            )

            st.metric(
                "Model Confidence Score",
                f"{confidence:.2f}%"
            )

            st.caption(
                "Model output score only. Not a clinically validated probability."
            )

    except Exception as e:
        st.error(f"Prediction Error: {e}")

else:
    st.info("Upload a retinal image to start analysis.")

