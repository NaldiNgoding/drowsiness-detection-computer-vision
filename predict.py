import os
import cv2
import dlib
import joblib
import numpy as np

from collections import deque
from feature_extraction import extract_features


# ==========================================
# PATH
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "drowsiness_model.pkl"
)

LANDMARK_PATH = os.path.join(
    BASE_DIR,
    "model",
    "shape_predictor_68_face_landmarks.dat"
)


# ==========================================
# LOAD MODEL
# ==========================================

print("Loading model...")
model = joblib.load(MODEL_PATH)

print("Loading landmark predictor...")
detector = dlib.get_frontal_face_detector()

predictor = dlib.shape_predictor(
    LANDMARK_PATH
)


# ==========================================
# EYE LANDMARK INDEX
# ==========================================

LEFT_EYE = list(range(42, 48))
RIGHT_EYE = list(range(36, 42))


# ==========================================
# TEMPORAL SMOOTHING
# ==========================================

history = deque(maxlen=15)

drowsy_counter = 0


# ==========================================
# EYE CROP
# ==========================================

def get_eye_region(gray, shape, eye_points):

    points = []

    for idx in eye_points:

        x = shape.part(idx).x
        y = shape.part(idx).y

        points.append((x, y))

    points = np.array(points)

    x_min = np.min(points[:, 0])
    y_min = np.min(points[:, 1])

    x_max = np.max(points[:, 0])
    y_max = np.max(points[:, 1])

    width = x_max - x_min
    height = y_max - y_min

    # ==================================================
    # Crop lebih besar agar alis masuk
    # menyesuaikan dataset Kaggle
    # ==================================================

    left_pad = int(width * 0.4)
    right_pad = int(width * 0.4)

    top_pad = int(height * 4.0)
    bottom_pad = int(height * 1.5)

    x_min = max(0, x_min - left_pad)
    y_min = max(0, y_min - top_pad)

    x_max = min(gray.shape[1], x_max + right_pad)
    y_max = min(gray.shape[0], y_max + bottom_pad)

    eye_region = gray[
        y_min:y_max,
        x_min:x_max
    ]

    return eye_region


# ==========================================
# PREPROCESSING
# ==========================================

def preprocess_eye(eye):

    if eye is None:
        return None

    if eye.size == 0:
        return None

    eye = cv2.resize(
        eye,
        (64, 64)
    )

    eye = cv2.GaussianBlur(
        eye,
        (5, 5),
        0
    )

    eye = cv2.equalizeHist(
        eye
    )

    return eye


# ==========================================
# CLASSIFICATION
# ==========================================

def classify_eye(eye):

    processed = preprocess_eye(
        eye
    )

    if processed is None:
        return None

    features = extract_features(
        processed
    )

    features = np.array(
        features
    ).reshape(
        1,
        -1
    )

    prediction = model.predict(
        features
    )[0]

    probability = model.predict_proba(
        features
    )[0]

    print(
        f"Normal={probability[0]:.3f} | "
        f"Drowsy={probability[1]:.3f}"
    )

    return prediction


# ==========================================
# REALTIME DETECTION
# ==========================================

def run_detection():

    global drowsy_counter

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():

        print("Webcam tidak dapat dibuka")
        return

    print("Tekan Q untuk keluar")

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        faces = detector(
            gray
        )

        for face in faces:

            shape = predictor(
                gray,
                face
            )

            left_eye = get_eye_region(
                gray,
                shape,
                LEFT_EYE
            )

            right_eye = get_eye_region(
                gray,
                shape,
                RIGHT_EYE
            )

            # ==================================
            # DEBUG WINDOW
            # ==================================

            if left_eye is not None and left_eye.size > 0:

                cv2.imshow(
                    "Left Eye",
                    cv2.resize(
                        left_eye,
                        (250, 150)
                    )
                )

            if right_eye is not None and right_eye.size > 0:

                cv2.imshow(
                    "Right Eye",
                    cv2.resize(
                        right_eye,
                        (250, 150)
                    )
                )

            pred_left = classify_eye(
                left_eye
            )

            pred_right = classify_eye(
                right_eye
            )

            predictions = []

            if pred_left is not None:
                predictions.append(
                    pred_left
                )

            if pred_right is not None:
                predictions.append(
                    pred_right
                )

            if len(predictions) == 0:
                continue

            vote = round(
                np.mean(
                    predictions
                )
            )

            # ==================================
            # TEMPORAL SMOOTHING
            # ==================================

            history.append(
                vote
            )

            avg_vote = np.mean(
                history
            )

            if avg_vote > 0.50:

                drowsy_counter += 1

            else:

                drowsy_counter = 0

            # ==================================
            # FINAL DECISION
            # ==================================

            if drowsy_counter > 5:

                status = "DROWSY"

                color = (
                    0,
                    0,
                    255
                )

            else:

                status = "NORMAL"

                color = (
                    0,
                    255,
                    0
                )

            x1 = face.left()
            y1 = face.top()

            x2 = face.right()
            y2 = face.bottom()

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                status,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

            cv2.putText(
                frame,
                f"Counter: {drowsy_counter}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

        cv2.imshow(
            "Driver Drowsiness Detection",
            frame
        )

        key = cv2.waitKey(1)

        if key & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()