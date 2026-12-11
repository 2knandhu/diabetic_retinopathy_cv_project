from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from src.features import feature_vector

DATA_DIR = Path("data/dataset")
MODEL_PATH = Path("models/dr_svm_pipeline.joblib")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

def main():
    X, y = [], []
    if not DATA_DIR.exists():
        raise SystemExit(f"Dataset folder not found: {DATA_DIR}")
    class_dirs = sorted(p for p in DATA_DIR.iterdir() if p.is_dir())
    if len(class_dirs) < 2:
        raise SystemExit(
            "Create at least two class folders under data/dataset, e.g. "
            "normal, mild, moderate, severe."
        )

    for class_dir in class_dirs:
        images = [p for p in class_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
        print(f"{class_dir.name}: {len(images)} images")
        for path in images:
            image = cv2.imread(str(path))
            if image is None:
                print(f"Skipping unreadable file: {path}")
                continue
            X.append(feature_vector(image))
            y.append(class_dir.name)

    if len(X) < 10:
        raise SystemExit("Not enough readable images. Add at least 10 images overall.")
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    unique, counts = np.unique(y, return_counts=True)
    if len(unique) < 2 or counts.min() < 2:
        raise SystemExit("Each class must contain at least 2 images for a stratified split.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=2.0, gamma="scale", probability=True,
                    class_weight="balanced", random_state=42))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("\\nHold-out test accuracy:", round(accuracy_score(y_test, pred), 4))
    print("\\nClassification report:\\n", classification_report(y_test, pred, zero_division=0))
    print("Confusion matrix (class order:", list(model.classes_), "):\\n",
          confusion_matrix(y_test, pred, labels=model.classes_))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"\\nSaved model to {MODEL_PATH}")

if __name__ == "__main__":
    main()
