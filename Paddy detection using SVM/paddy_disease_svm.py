# Paddy Disease Detection Using SVM (Beginner Project)
# Google Colab: run cells from top to bottom.

# CELL 1 — Install/import libraries
!pip -q install opencv-python-headless scikit-learn seaborn

import os, zipfile, glob, random
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay)

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# CELL 2 — Get dataset
# Option A (recommended): upload a ZIP downloaded from Kaggle.
# The ZIP should contain class folders, for example:
# dataset/
#   Bacterialblight/
#   Blast/
#   Brownspot/
#   Tungro/
#
# In Colab, uncomment the next two lines to upload your ZIP:
# from google.colab import files
# uploaded = files.upload()  # select paddy-disease dataset ZIP

# Set this to the uploaded ZIP filename:
ZIP_PATH = "/content/paddy_dataset.zip"

# If the ZIP is already in the Colab session, extract it:
if os.path.exists(ZIP_PATH):
    EXTRACT_DIR = "/content/paddy_dataset"
    os.makedirs(EXTRACT_DIR, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)
    print("Extracted dataset to:", EXTRACT_DIR)
else:
    print("Upload your dataset ZIP and set ZIP_PATH to its filename.")

# CELL 3 — Find image files and class labels
# Supports JPG, JPEG, PNG, BMP.
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
DATA_ROOT = "/content/paddy_dataset"

image_paths, labels = [], []
for root, dirs, files in os.walk(DATA_ROOT):
    for filename in files:
        if filename.lower().endswith(IMAGE_EXTS):
            image_paths.append(os.path.join(root, filename))
            labels.append(os.path.basename(root))

if len(image_paths) == 0:
    raise ValueError("No images found. Check ZIP_PATH and make sure images are inside class-named folders.")

print("Total images:", len(image_paths))
print("Classes:", sorted(set(labels)))
print(pd.Series(labels).value_counts())

# CELL 4 — Display sample images
classes = sorted(set(labels))
fig, axes = plt.subplots(1, min(4, len(image_paths)), figsize=(14, 4))
if len(image_paths) == 1:
    axes = [axes]
for ax, path in zip(np.array(axes).ravel(), image_paths[:4]):
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    ax.imshow(img)
    ax.set_title(os.path.basename(os.path.dirname(path)))
    ax.axis("off")
plt.tight_layout()
plt.show()

# CELL 5 — Preprocess images
# Beginner-friendly features: resize + convert to HSV + color histogram.
# This is intentionally simple; it is not guaranteed to capture every disease symptom.
IMG_SIZE = (64, 64)

def extract_features(path):
    image = cv2.imread(path)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    image = cv2.resize(image, IMG_SIZE)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 8],
                        [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

X, y = [], []
for path, label in zip(image_paths, labels):
    try:
        X.append(extract_features(path))
        y.append(label)
    except Exception as e:
        print("Skipping:", path, e)

X = np.array(X, dtype=np.float32)
y = np.array(y)
print("Feature matrix:", X.shape)

# CELL 6 — Split data (stratified where possible)
class_counts = pd.Series(y).value_counts()
if (class_counts < 2).any():
    raise ValueError("Each class needs at least 2 images for a stratified train/test split.")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=SEED, stratify=y
)
print("Training images:", len(X_train))
print("Testing images:", len(X_test))

# CELL 7 — Train SVM
model = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(kernel="rbf", C=10, gamma="scale"))
])
model.fit(X_train, y_train)
print("Training complete.")

# CELL 8 — Test and evaluate
y_pred = model.predict(X_test)
print("Test accuracy: {:.2f}%".format(accuracy_score(y_test, y_pred) * 100))
print("\nClassification report:\n")
print(classification_report(y_test, y_pred, zero_division=0))

# CELL 9 — Confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)
fig, ax = plt.subplots(figsize=(8, 6))
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
plt.title("Paddy Disease SVM — Confusion Matrix")
plt.tight_layout()
plt.show()

# CELL 10 — Predict a new leaf image
# Upload a single JPG/PNG in Colab, then set TEST_IMAGE to its path.
from google.colab import files
print("Upload one paddy leaf image to test:")
uploaded_test = files.upload()
TEST_IMAGE = next(iter(uploaded_test.keys()))

features = extract_features(TEST_IMAGE).reshape(1, -1)
prediction = model.predict(features)[0]

img = cv2.cvtColor(cv2.imread(TEST_IMAGE), cv2.COLOR_BGR2RGB)
plt.figure(figsize=(5, 5))
plt.imshow(img)
plt.title("Predicted class: " + prediction)
plt.axis("off")
plt.show()
print("Predicted class:", prediction)

# CELL 11 — Save trained model
import joblib
joblib.dump(model, "/content/paddy_svm_model.joblib")
print("Saved: /content/paddy_svm_model.joblib")

# Optional: download the model file
from google.colab import files
files.download("/content/paddy_svm_model.joblib")
