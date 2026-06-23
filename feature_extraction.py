from skimage.feature import hog
import cv2
import numpy as np


def extract_features(image):

    # =========================
    # HOG FEATURE
    # =========================

    hog_features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        transform_sqrt=True,
        block_norm='L2-Hys'
    )

    # =========================
    # HISTOGRAM FEATURE
    # =========================

    hist = cv2.calcHist(
        [image],
        [0],
        None,
        [32],
        [0, 256]
    )

    hist = cv2.normalize(
        hist,
        hist
    ).flatten()

    # =========================
    # COMBINE FEATURE
    # =========================

    features = np.hstack(
        (
            hog_features,
            hist
        )
    )

    return features