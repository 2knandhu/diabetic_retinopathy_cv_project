
import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from PIL import Image
from datetime import datetime
from src.image_processing import preprocess_image, detect_exudate_candidates
from src.features import extract_features

st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="wide"
)

st.title("👁️ Diabetic Retinopathy Detection")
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

# Load ONNX model
@st.cache_resource
def load_onnx_model():
    return ort.InferenceSession(
        MODEL_PATH,
        providers=["CPUExecutionProvider"]
    )

# Store prediction history
if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_result" not in st.session_state:
    st.session_state.last_result = None

# Upload image
uploaded = st.file_uploader(
    "Upload Retinal Fundus Image",
    type=["jpg", "jpeg", "png", "bmp"]
)

if uploaded:

    try:
        pil_image = Image.open(uploaded).convert("RGB")
        rgb = np.array(pil_image)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        st.subheader("Uploaded Image")

        col1, col2, col3 = st.columns(3)

        processed = preprocess_image(bgr)
        mask = detect_exudate_candidates(bgr)

        with col1:
            st.write("Original Image")
            st.image(rgb, use_container_width=True)

        with col2:
            st.write("Preprocessed Green Channel")
            st.image(processed, clamp=True, use_container_width=True)

        with col3:
            st.write("Candidate Bright Regions")
            st.image(mask, clamp=True, use_container_width=True)

        # Extract features
        feats = extract_features(bgr)

        st.subheader("Image Features")

        feature_df = pd.DataFrame(
            [{"Feature": k, "Value": round(float(v), 5)}
             for k, v in feats.items()]
        )

        st.dataframe(feature_df, use_container_width=True)

        # Predict button
        if st.button("Predict", type="primary"):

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

                if prediction.ndim != 2 or prediction.shape[1] != 5:
                    raise ValueError(
                        f"Expected model output shape (1, 5), got {prediction.shape}"
                    )

                predicted_class = int(np.argmax(prediction[0]))
                output_score = float(np.max(prediction[0])) * 100

                result = {
                    "Date & Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Image Name": uploaded.name,
                    "Predicted Grade": predicted_class,
                    "DR Category": LABELS[predicted_class],
                    "Model Output Score (%)": round(output_score, 2)
                }

                for key, value in feats.items():
                    result[key] = round(float(value), 5)

                st.session_state.prediction_history.append(result)
                st.session_state.last_result = result

            except Exception as e:
                st.error(f"Prediction Error: {e}")

        # Show last prediction even after download/rerun
        if st.session_state.last_result is not None:
            result = st.session_state.last_result

            st.subheader("Prediction Result")

            st.success(
                f"Predicted Grade: {result['Predicted Grade']} - "
                f"{result['DR Category']}"
            )

            st.metric(
                "Model Output Score",
                f"{result['Model Output Score (%)']:.2f}%"
            )

            st.caption(
                "This is the model's output score, not a clinically validated probability."
            )

    except Exception as e:
        st.error(f"Image Processing Error: {e}")

else:
    st.info("Upload a retinal image to start analysis.")

# Prediction history
st.divider()
st.header("Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

    # Download CSV
    csv_data = history_df.to_csv(
        index=False,
        encoding="utf-8-sig"
    )

    st.download_button(
        label="Download Results as CSV",
        data=csv_data,
        file_name="dr_prediction_history.csv",
        mime="text/csv"
    )

    if st.button("Clear History"):
        st.session_state.prediction_history = []
        st.session_state.last_result = None
        st.rerun()

else:
    st.info("No prediction history available yet.")
