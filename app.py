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
:root { --navy:#102A56; --blue:#1D5FC4; --sky:#EAF2FF; --line:#D8E5F7; --ink:#20324B; }
.stApp { background:linear-gradient(180deg,#F2F7FF 0%,#F8FAFE 42%,#F4F8FF 100%); color:var(--ink); }
.block-container { max-width:1180px; padding-top:1.35rem; padding-bottom:3rem; }
[data-testid="stSidebar"] { background:#102A56; border-right:1px solid #244675; }
[data-testid="stSidebar"] * { color:#F2F6FF !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#D9E7FF !important; }
h1,h2,h3 { color:var(--navy) !important; letter-spacing:-.35px; }
h2 { margin-top:.35rem; }
p,label,.stMarkdown,.stCaption { color:var(--ink); }
.header-box { background:linear-gradient(115deg,#102A56 0%,#1D5FC4 62%,#4A8DE8 100%); padding:38px 42px; border-radius:22px; margin:8px 0 22px; box-shadow:0 14px 34px rgba(16,42,86,.18); position:relative; overflow:hidden; }
.header-box:after { content:""; position:absolute; width:240px; height:240px; right:-55px; top:-95px; border:1px solid rgba(255,255,255,.18); border-radius:50%; box-shadow:0 0 0 28px rgba(255,255,255,.05),0 0 0 58px rgba(255,255,255,.04); }
.header-box h1 { color:#fff !important; margin:0 0 9px; font-size:2.25rem; line-height:1.2; }
.header-box p { color:#EAF2FF !important; margin:3px 0 0; }
.section-box { background:#fff; padding:22px; border-radius:18px; border:1px solid var(--line); box-shadow:0 7px 22px rgba(30,64,120,.06); margin:14px 0; }
.result-card { background:#fff; border:1px solid var(--line); border-radius:16px; padding:20px; text-align:center; }
div[data-testid="stMetric"] { background:#fff; border:1px solid var(--line); border-radius:15px; padding:16px 18px; box-shadow:0 5px 16px rgba(30,64,120,.05); }
div[data-testid="stMetricLabel"] p { color:#64748B !important; font-weight:650; }
div[data-testid="stMetricValue"] { color:var(--blue) !important; font-weight:800; }
div[data-testid="stFileUploader"] section { background:#fff !important; border:2px dashed #8FB4E8 !important; border-radius:16px !important; padding:18px !important; }
div[data-testid="stFileUploader"] section * { color:#17324F !important; }
div[data-testid="stFileUploader"] button { background:#E8F1FF !important; color:#174EA6 !important; border:1px solid #AFC9EF !important; border-radius:9px !important; }
div.stButton > button { background:linear-gradient(100deg,#123F8A,#1F60BD) !important; color:#FFFFFF !important; border-radius:11px; border:0; padding:11px 20px; min-height:46px; font-weight:750; box-shadow:0 5px 12px rgba(23,78,166,.16); transition:all .15s ease; }
div.stButton > button p, div.stButton > button span { color:#FFFFFF !important; }
div.stButton > button:hover { background:linear-gradient(100deg,#0D3476,#174F9F) !important; color:#FFFFFF !important; border:0; transform:translateY(-1px); }
div.stButton > button:disabled { background:#DCE7F5 !important; color:#173B70 !important; opacity:1 !important; box-shadow:none; border:1px solid #AFC4E0 !important; }
div.stButton > button:disabled p, div.stButton > button:disabled span { color:#173B70 !important; opacity:1 !important; }
div[data-testid="stDownloadButton"] button { background:#E8F1FF; color:#174EA6; border:1px solid #B9D0F5; border-radius:10px; font-weight:700; min-height:44px; }
div[data-testid="stDownloadButton"] button:hover { background:#D6E6FF; color:#174EA6; border-color:#174EA6; }
div[data-testid="stDataFrame"] { background:#fff !important; border:1px solid var(--line); border-radius:13px; overflow:hidden; }
hr { border-color:#D7E3F3; margin:1.5rem 0; }
.stAlert { border-radius:12px; }
@media (max-width: 700px) { .block-container { padding-left:1rem; padding-right:1rem; } .header-box { padding:26px 22px; border-radius:16px; } .header-box h1 { font-size:1.65rem; } }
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

with st.sidebar:
    st.markdown("# 👁️ DR Vision")
    st.caption("AI-assisted retinal image analysis")
    st.divider()
    st.markdown("### Project workflow")
    st.markdown("1. Upload fundus image(s)\n2. Click **Predict All Images**\n3. Review grade and image features\n4. Export prediction history")
    st.divider()
    st.markdown("### DR grade guide")
    st.markdown("**0** · No DR  \n**1** · Mild DR  \n**2** · Moderate DR  \n**3** · Severe DR  \n**4** · Proliferative DR")
    st.divider()
    st.caption("Model: MobileNetV2 · ONNX Runtime · CPU")

st.info("Upload retinal fundus images to view preprocessing, candidate regions, model predictions and image features in one place.")

st.warning(
    "Educational prototype only. This application is not a "
    "medical diagnostic device. Consult a qualified eye-care "
    "professional for medical decisions."
)


# --------------------------------
# MODEL PERFORMANCE DASHBOARD
# Test set: 103 images
# --------------------------------

with st.expander("📊 Model Performance Dashboard", expanded=False):
    st.caption("Recorded MobileNetV2 test-set evaluation (103 images). This dashboard does not change when new images are uploaded.")

    # Keep all evaluation metrics evenly aligned.
    metric_cols = st.columns(4)
    metric_cols[0].metric("Test Accuracy", "49.51%")
    metric_cols[1].metric("Macro Precision", "0.35")
    metric_cols[2].metric("Macro Recall", "0.36")
    metric_cols[3].metric("Macro F1 Score", "0.35")

    st.markdown("#### Additional Evaluation Metrics")
    extra_cols = st.columns(3)
    extra_cols[0].metric("Weighted Precision", "0.46")
    extra_cols[1].metric("Weighted Recall", "0.50")
    extra_cols[2].metric("Weighted F1 Score", "0.47")

    st.markdown("#### Confusion Matrix")
    confusion_matrix = pd.DataFrame(
        [
            [25, 0, 7, 1, 1],
            [1, 0, 4, 0, 0],
            [7, 0, 17, 7, 1],
            [3, 0, 6, 7, 3],
            [2, 0, 7, 2, 2]
        ],
        index=["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"],
        columns=["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"]
    )
    styled_matrix = (
        confusion_matrix.style
        .background_gradient(cmap="Blues", axis=None)
        .set_properties(**{"text-align": "center", "font-weight": "600"})
        .set_table_styles([
            {"selector": "th", "props": [
                ("background-color", "#E8F1FF"),
                ("color", "#174EA6"),
                ("font-weight", "700"),
                ("text-align", "center")
            ]},
            {"selector": "td", "props": [
                ("border", "1px solid #DCE7F7"),
                ("padding", "10px")
            ]}
        ])
    )
    st.dataframe(styled_matrix, width="stretch")

    st.caption(
        "Rows show actual grades; columns show predicted grades. "
        "These are held-out test-set results, not the score for an uploaded image."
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

st.markdown("### 📤 Upload Retinal Images")

st.caption("Choose one or more retinal fundus images. Predictions will start only after you press the button below.")
uploaded_files = st.file_uploader(
    "Select one or more retinal images",
    type=["jpg", "jpeg", "png", "bmp"],
    accept_multiple_files=True
)

if uploaded_files:
    st.success(f"{len(uploaded_files)} image(s) uploaded successfully!")
    with st.expander("View Uploaded Image Names", expanded=False):
        for file in uploaded_files:
            st.write("📷", file.name)

# The button is always visible; it becomes active after images are selected.
predict_clicked = st.button(
    "🔍 Predict All Images",
    type="primary",
    disabled=not bool(uploaded_files),
    width="stretch"
)

if predict_clicked and uploaded_files:
    st.session_state.last_batch_results = []

    try:
        model = load_onnx_model()
        input_name = model.get_inputs()[0].name
        output_name = model.get_outputs()[0].name

        progress = st.progress(0)
        status = st.empty()

        for index, uploaded in enumerate(uploaded_files):
            try:
                status.write(f"Processing: {uploaded.name}")

                uploaded.seek(0)
                pil_image = Image.open(uploaded).convert("RGB")
                rgb = np.array(pil_image)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

                # IMAGE PREPROCESSING
                processed = preprocess_image(bgr)
                mask = detect_exudate_candidates(bgr)

                # FEATURE EXTRACTION
                feats = extract_features(bgr)

                # MODEL PREDICTION
                img = pil_image.resize((224, 224))
                img_array = np.array(img).astype(np.float32) / 255.0
                img_array = np.expand_dims(img_array, axis=0)

                prediction = model.run(
                    [output_name],
                    {input_name: img_array}
                )[0]

                if prediction.ndim != 2 or prediction.shape[1] != 5:
                    raise ValueError(
                        f"Unexpected model output shape: {prediction.shape}"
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
                st.session_state.last_batch_results.append({
                    "result": result,
                    "image": rgb,
                    "processed": processed,
                    "mask": mask
                })

            except Exception as e:
                st.error(f"Error processing {uploaded.name}: {e}")

            progress.progress((index + 1) / len(uploaded_files))

        status.success("All image processing completed!")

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
                    width="stretch"
                )

            with col2:
                st.subheader("Preprocessed Image")
                st.image(
                    item["processed"],
                    clamp=True,
                    width="stretch"
                )

            with col3:
                st.subheader("Candidate Regions")
                st.image(
                    item["mask"],
                    clamp=True,
                    width="stretch"
                )

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Predicted Grade",
                    f"{result['Predicted Grade']} - {result['DR Category']}"
                )

            with col2:
                st.metric(
                    "Model Output Score",
                    f"{result['Model Output Score (%)']:.2f}%"
                )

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
                width="stretch",
                hide_index=True
            )


# --------------------------------
# PREDICTION HISTORY
# --------------------------------

st.divider()
st.header("📋 Prediction History")
st.caption("Your prediction records from this browser session. Download a copy before clearing the history.")

if st.session_state.prediction_history:
    history_df = pd.DataFrame(st.session_state.prediction_history)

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
        width="stretch",
        hide_index=True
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
            width="stretch"
        )

    with col2:
        st.download_button(
            label="📄 Download TXT",
            data=txt_data,
            file_name="dr_prediction_history.txt",
            mime="text/plain",
            width="stretch"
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
