import os
import cv2
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

from feature_extraction import extract_features


# =====================================
# DATASET PATH
# =====================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset"
)

classes = {
    "normal": 0,
    "drowsy": 1
}


# =====================================
# DATA
# =====================================

X = []
y = []


# =====================================
# LOAD DATASET
# =====================================

for class_name, label in classes.items():

    folder = os.path.join(
        DATASET_PATH,
        class_name
    )

    print(f"\nMemproses folder : {folder}")

    for filename in os.listdir(folder):

        path = os.path.join(
            folder,
            filename
        )

        image = cv2.imread(path)

        if image is None:
            continue

        # =====================================
        # PREPROCESSING
        # =====================================

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(
            gray,
            (64, 64)
        )

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        equalized = cv2.equalizeHist(
            blur
        )

        # =====================================
        # FEATURE EXTRACTION
        # =====================================

        features = extract_features(
            equalized
        )

        X.append(
            features
        )

        y.append(
            label
        )

        # =====================================
        # AUGMENTATION (FLIP)
        # =====================================

        flipped = cv2.flip(
            equalized,
            1
        )

        features_flip = extract_features(
            flipped
        )

        X.append(
            features_flip
        )

        y.append(
            label
        )


# =====================================
# NUMPY
# =====================================

X = np.array(X)
y = np.array(y)

print("\nJumlah data :", len(X))


# =====================================
# SPLIT DATA
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =====================================
# RANDOM FOREST
# =====================================

print("\nMelatih model Random Forest...")

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=20,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train,
    y_train
)


# =====================================
# EVALUASI
# =====================================

y_pred = model.predict(
    X_test
)

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n===== HASIL EVALUASI =====")

print(
    "\nAccuracy :",
    round(
        accuracy * 100,
        2
    ),
    "%"
)

print(
    "\nClassification Report:\n"
)

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "normal",
            "drowsy"
        ]
    )
)

print(
    "\nConfusion Matrix:\n"
)

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)


# =====================================
# SAVE MODEL
# =====================================

os.makedirs(
    "model",
    exist_ok=True
)

joblib.dump(
    model,
    os.path.join(
        BASE_DIR,
        "model",
        "drowsiness_model.pkl"
    )
)

print("\nModel berhasil disimpan!")

print(
    "Lokasi model : model/drowsiness_model.pkl"
)