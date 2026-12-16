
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


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Diabetic Retinopathy Detection",
    page_icon="👁️",
    layout="wide"
)


# --------------------------------
# BLUE AND WHITE DESIGN
# --------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #F4F8FF;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1200px;
}

h1, h2, h3 {
    color: #174EA6 !important;
}

p, label {
    color: #26364D;
}

.header-box {
    background: linear-gradient(120deg, #174EA6, #3679D9);
    padding: 30px;
    border-radius: 16px;
    margin-bottom: 20px;
}

.header-box h1 {
    color: white !important;
    margin-bottom: 5px;
}

.header-box p {
    color: #EAF2FF !important;
    margin-bottom: 0;
}

.section-box {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #DCE7F7;
    margin-top: 15px;
    margin-bottom: 15px;
}

.result-card {
    background: white;
    border: 1px solid #DCE7F7;
    border-radius: 14px;
    padding: 20px;
    text-align: center;
}

.result-card h2 {
    color: #174EA6;
}

div.stButton > button {
    background-color: #174EA6;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 20px;
    font-weight: 600;
}

div.stButton > button:hover {
    background-color: #0D367A;
    color: white;
    border: none;
}

div[data-testid="stDownloadButton"] button {
    background-color: #E8F1FF;
    color: #174EA6;
    border: 1px solid #B9D0F5;
    border-radius: 9px;
    font-weight: 600;
}

div[data-testid="stDownloadButton"] button:hover {
    background-color: #D6E6FF;
    color: #174EA6;
    border: 1px solid #174EA6;
}

div[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# HEADER
# --------------------------------

st.markdown("""
<div class="header-box">
    <h1>👁️ Diabetic Retinopathy Detection</h1>
    <p>AI-Based Retinal Image Analysis</p>
    <p>Educational Computer Vision Project</p>
</div>
""", unsafe_allow_html=True)


st.warning(
    "Educational prototype only. This application is not a "
    "medical diagnostic device. Consult a qualified eye-care "
    "professional for medical decisions."
)


# --------------------------------
# MODEL SETTINGS
# --------------------------------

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


# --------------------------------
# SESSION STATE
# --------------------------------

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "last_batch_results" not in st.session_state:
    st.session_state.last_batch_results = []


# --------------------------------
# IMAGE UPLOAD
# --------------------------------

st.markdown(
    '<div class="section-box"><h3>📤 Upload Retinal Images</h3></div>',
    unsafe_allow_html=True
)

uploaded_files = st.file_uploader(
    "Select one or more retinal images",
    type=["jpg", "jpeg", "png", "bmp"],
    accept_multiple_files=True
)


if uploaded_files:

    st.success(
        f"{len(uploaded_files)} image(s) uploaded successfully!"
    )

    with st.expander("View Uploaded Image Names"):
        for file in uploaded_files:
            st.write("📷", file.name)

    if st.button("🔍 Predict All Images", type="primary"):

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

                    pil_image = Image.open(
                        uploaded
                    ).convert("RGB")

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

                    if (
                        prediction.ndim != 2
                        or prediction.shape[1] != 5
                    ):
                        raise ValueError(
                            f"Unexpected model output shape: {prediction.shape}"
                        )

                    predicted_class = int(
                        np.argmax(prediction[0])
                    )

                    output_score = float(
                        np.max(prediction[0])
                    ) * 100

                    # RESULT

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

            status.success(
                "All image processing completed!"
            )

        except Exception as e:
            st.error(f"Model Error: {e}")


# --------------------------------
# PREDICTION RESULTS
# --------------------------------

if st.session_state.last_batch_results:

    st.divider()

    st.header("📊 Prediction Results")

    for item in st.session_state.last_batch_results:

        result = item["result"]

        with st.expander(
            f"📷 {result['Image Name']} - {result['DR Category']}",
            expanded=True
        ):

            col1, col2, col3 = st.columns(3)

            with col1:
                st.subheader("Original Image")
                st.image(
                    item["image"],
                    use_container_width=True
                )

            with col2:
                st.subheader("Preprocessed Image")
                st.image(
                    item["processed"],
                    clamp=True,
                    use_container_width=True
                )

            with col3:
                st.subheader("Candidate Regions")
                st.image(
                    item["mask"],
                    clamp=True,
                    use_container_width=True
                )

            st.markdown(
                '<div class="section-box">',
                unsafe_allow_html=True
            )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Grade",
                    f"{result['Predicted Grade']} - "
                    f"{result['DR Category']}"
                )

            with col2:
                st.metric(
                    "Model Output Score",
                    f"{result['Model Output Score (%)']:.2f}%"
                )

            st.markdown("</div>", unsafe_allow_html=True)

            st.caption(
                "Model output score only; not a clinically "
                "validated probability."
            )

            st.subheader("🔬 Image Features")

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

            feature_df = pd.DataFrame(
                list(feature_data.items()),
                columns=["Feature", "Value"]
            )

            st.dataframe(
                feature_df,
                use_container_width=True,
                hide_index=True
            )


# --------------------------------
# PREDICTION HISTORY
# --------------------------------

st.divider()

st.header("📋 Prediction History")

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
        use_container_width=True,
        hide_index=True
    )

    # CSV DOWNLOAD

    csv_data = history_df.to_csv(
        index=False,
        encoding="utf-8-sig"
    )

    # TXT DOWNLOAD

    txt_data = history_df.to_string(
        index=False
    )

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

    if st.button("🗑️ Clear History"):
        st.session_state.prediction_history = []
        st.session_state.last_batch_results = []
        st.rerun()

else:
    st.info("No prediction history available yet.")


# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748B; padding:15px;">
        <p><b>Diabetic Retinopathy Detection</b></p>
        <p>Developed using Python, OpenCV, MobileNetV2,
        ONNX Runtime and Streamlit</p>
        <p>Educational Computer Vision Project</p>
    </div>
    """,
    unsafe_allow_html=True
)
