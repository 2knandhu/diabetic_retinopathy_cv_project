import streamlit as st
import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

from PIL import Image
from datetime import datetime

from src.image_processing import (
    preprocess_image,
    detect_exudate_candidates
)
from src.features import extract_features


# PAGE CONFIGURATION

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


# MODEL SETTINGS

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


# SESSION STATE

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_batch_results" not in st.session_state:
    st.session_state.last_batch_results = []


# MULTIPLE IMAGE UPLOAD

st.header("Upload Retinal Images")

uploaded_files = st.file_uploader(
    "Select one or more retinal images",
    type=["jpg", "jpeg", "png", "bmp"],
    accept_multiple_files=True
)


if uploaded_files:

    st.success(
        f"{len(uploaded_files)} image(s) uploaded successfully!"
    )

    st.write("Uploaded Image Names:")

    for file in uploaded_files:
        st.write("📷", file.name)

    if st.button("Predict All Images", type="primary"):

        st.session_state.last_batch_results = []

        try:
            model = load_onnx_model()

            input_name = model.get_inputs()[0].name
            output_name = model.get_outputs()[0].name

            progress = st.progress(0)
            status = st.empty()

            for index, uploaded in enumerate(uploaded_files):

                try:
                    status.write(
                        f"Processing: {uploaded.name}"
                    )

                    pil_image = Image.open(uploaded).convert("RGB")

                    rgb = np.array(pil_image)

                    bgr = cv2.cvtColor(
                        rgb,
                        cv2.COLOR_RGB2BGR
                    )

                    # IMAGE PREPROCESSING

                    processed = preprocess_image(bgr)

                    mask = detect_exudate_candidates(bgr)

                    # FEATURE EXTRACTION

                    feats = extract_features(bgr)

                    # MODEL PREDICTION

                    img = pil_image.resize((224, 224))

                    img_array = (
                        np.array(img).astype(np.float32) / 255.0
                    )

                    img_array = np.expand_dims(
                        img_array,
                        axis=0
                    )

                    prediction = model.run(
                        [output_name],
                        {input_name: img_array}
                    )[0]

                    if prediction.ndim != 2 or prediction.shape[1] != 5:
                        raise ValueError(
                            f"Unexpected model output shape: {prediction.shape}"
                        )

                    predicted_class = int(
                        np.argmax(prediction[0])
                    )

                    output_score = float(
                        np.max(prediction[0])
                    ) * 100

                    # RESULT ROW

                    result = {
                        "Date & Time": datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        ),
                        "Image Name": uploaded.name,
                        "Predicted Grade": predicted_class,
                        "DR Category": LABELS[predicted_class],
                        "Model Output Score (%)": round(
                            output_score, 2
                        )
                    }

                    for key, value in feats.items():
                        result[key] = round(
                            float(value), 5
                        )

                    st.session_state.prediction_history.append(
                        result
                    )

                    st.session_state.last_batch_results.append(
                        {
                            "result": result,
                            "image": rgb,
                            "processed": processed,
                            "mask": mask
                        }
                    )

                except Exception as e:
                    st.error(
                        f"Error processing {uploaded.name}: {e}"
                    )

                progress.progress(
                    (index + 1) / len(uploaded_files)
                )

            status.success("Image processing completed!")

        except Exception as e:
            st.error(f"Model Error: {e}")


# DISPLAY BATCH RESULTS

if st.session_state.last_batch_results:

    st.divider()
    st.header("Prediction Results")

    for item in st.session_state.last_batch_results:

        result = item["result"]

        with st.expander(
            f"{result['Image Name']} - {result['DR Category']}",
            expanded=True
        ):

            col1, col2, col3 = st.columns(3)

            with col1:
                st.write("Original Image")
                st.image(
                    item["image"],
                    use_container_width=True
                )

            with col2:
                st.write("Preprocessed Image")
                st.image(
                    item["processed"],
                    clamp=True,
                    use_container_width=True
                )

            with col3:
                st.write("Candidate Bright Regions")
                st.image(
                    item["mask"],
                    clamp=True,
                    use_container_width=True
                )

            st.success(
                f"Predicted Grade: "
                f"{result['Predicted Grade']} - "
                f"{result['DR Category']}"
            )

            st.metric(
                "Model Output Score",
                f"{result['Model Output Score (%)']:.2f}%"
            )

            st.caption(
                "Model output score only; not a clinically validated probability."
            )

            st.subheader("Image Features")

            feature_data = {
                key: value
                for key, value in result.items()
                if key.startswith("glcm_")
                or key in [
                    "candidate_region_fraction",
                    "green_mean",
                    "green_std"
                ]
            }

            st.dataframe(
                pd.DataFrame(
                    list(feature_data.items()),
                    columns=["Feature", "Value"]
                ),
                use_container_width=True
            )
            
# PREDICTION HISTORY

st.divider()
st.header("Prediction History")

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    display_columns = [
        "Image Name",
        "Predicted Grade",
        "Date & Time",
        "DR Category",
        "Model Output Score (%)"
    ]

    history_df = history_df[display_columns]

    st.dataframe(
        history_df,
        use_container_width=True
    )

    # CSV DOWNLOAD
    csv_data = history_df.to_csv(
        index=False,
        encoding="utf-8-sig"
    )

    # TXT DOWNLOAD
    txt_data = history_df.to_string(index=False)

    col1, col2 = st.columns(2)

    with col1:
        st.download_button(
            label="📊 Download CSV",
            data=csv_data,
            file_name="dr_prediction_history.csv",
            mime="text/csv",
            use_container_width=True
        )

    with col2:
        st.download_button(
            label="📄 Download TXT",
            data=txt_data,
            file_name="dr_prediction_history.txt",
            mime="text/plain",
            use_container_width=True
        )

    if st.button("Clear History"):
        st.session_state.prediction_history = []
        st.session_state.last_batch_results = []
        st.rerun()

else:
    st.info("No prediction history available yet.")
