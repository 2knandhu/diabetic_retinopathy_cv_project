# Diabetic Retinopathy Computer Vision Project

A beginner-friendly Python project demonstrating retinal fundus image preprocessing,
candidate bright-region segmentation, GLCM texture feature extraction, SVM
classification, and a Streamlit interface.

> **Important medical limitation:** This is an educational prototype, not a medical
> device. The bright-region mask is a simple heuristic, not validated exudate
> segmentation. A model trained on a small or poorly labelled dataset is not suitable
> for clinical use. A qualified ophthalmologist must make all medical decisions.

## 1. Requirements

- Windows 10/11
- Python 3.10 or newer (Python 3.11 is a good choice)
- Internet connection for installing Python packages
- A labelled retinal fundus image dataset (not included)

## 2. Setup on Windows

Open Command Prompt in this project folder:

```bash
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `python` is not recognized, install Python from https://www.python.org/downloads/
and select **Add Python to PATH** during installation.

## 3. Prepare the dataset

Place retinal fundus images into folders named by their labels:

```text
data/
  dataset/
    normal/
      image001.jpg
      image002.jpg
    mild/
      image003.jpg
    moderate/
      image004.jpg
    severe/
      image005.jpg
```

Use only images whose labels are supplied by a trustworthy dataset/qualified annotator.
Keep the class names consistent. Each class needs at least two images for the code's
stratified split; substantially more balanced examples are needed for meaningful
evaluation.

The training script expects the four folders above, but can technically train on two
or more class folders. The class folder names become the model's output labels.

### Dataset label warning

Some public datasets use five grades: 0=No DR, 1=Mild, 2=Moderate, 3=Severe,
4=Proliferative DR. This project template uses four output folders. Do not merge grades
or relabel images casually. Define and document a medically appropriate mapping with
your supervisor/ophthalmology expert before training. The `severe` folder should only
contain images with the label definition agreed for your project.

## 4. Train the SVM model

With the virtual environment activated:

```bash
python train.py
```

The script:
- Reads images from `data/dataset/<class_name>/`
- Resizes images and enhances the green channel
- Calculates GLCM texture features and candidate-region statistics
- Splits data into training and hold-out test sets
- Trains a scaled RBF-kernel SVM
- Prints accuracy, classification report, and confusion matrix
- Saves the model to `models/dr_svm_pipeline.joblib`

Do not report the example project's performance as clinical accuracy. Record the
dataset name, number of images per class, split strategy, and metrics in your report.

## 5. Run the application

```bash
streamlit run app.py
```

Open the local URL printed in the terminal (usually http://localhost:8501), then upload
a JPG/PNG retinal image. The app displays the original image, enhanced green channel,
candidate bright-region mask, extracted features, and (after training) the SVM output.

## 6. Project structure

```text
diabetic_retinopathy_cv_project/
  app.py
  train.py
  requirements.txt
  README.md
  src/
    __init__.py
    image_processing.py
    features.py
    model_utils.py
  data/
    dataset/          # Add labelled images here
  models/             # Trained model is saved here
  outputs/            # For your experiment results
```

## 7. How the pipeline works

1. **Input:** Retinal fundus photograph.
2. **Preprocessing:** Resize, extract green channel, apply CLAHE contrast enhancement.
3. **Candidate segmentation:** Threshold bright yellow/white pixels and apply morphology.
4. **Feature extraction:** GLCM contrast, dissimilarity, homogeneity, energy,
   correlation, ASM; candidate-region fraction; green-channel mean and standard deviation.
5. **Classification:** StandardScaler + RBF SVM.
6. **Output:** Predicted dataset class label.

The candidate segmentation is intentionally a simple teaching baseline. It does not
perform reliable optic-disc localization/removal or blood-vessel segmentation, and
bright reflections can be incorrectly marked as candidates.

## 8. Suggested internship improvements

- Use a validated retinal dataset and patient-level train/validation/test separation.
- Avoid data leakage: images from the same patient must not appear across splits.
- Add optic disc localization and blood-vessel segmentation before exudate analysis.
- Compare SVM with other classifiers using the same split.
- Report per-class precision, recall, F1-score, confusion matrix, and sensitivity.
- Validate on an independent dataset and seek clinical expert review.
- If an Android app is required, build an Android client separately and connect it to
  a secured inference API; this package currently provides a Streamlit web interface,
  not a native Android APK.

## 9. Troubleshooting

- **`python` not recognized:** install Python and enable PATH, or try `py`.
- **Module not found:** activate `.venv`, then run `pip install -r requirements.txt`.
- **No trained model:** add labelled images and run `python train.py`.
- **Dataset too small:** collect more labelled images; do not use repeated copies to
  inflate the dataset.
- **Low accuracy:** inspect labels, class balance, image quality, split strategy, and
  feature quality. Accuracy alone is not enough for medical screening.
