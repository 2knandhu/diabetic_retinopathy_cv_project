import joblib
import numpy as np
from .features import feature_vector

def load_model(path="models/dr_svm_pipeline.joblib"):
    return joblib.load(path)

def predict_image(model, image):
    x = feature_vector(image).reshape(1, -1)
    label = str(model.predict(x)[0])
    confidence = None
    if hasattr(model, "predict_proba"):
        confidence = float(np.max(model.predict_proba(x)[0]))
    return label, confidence
