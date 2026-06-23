# Driver Drowsiness Detection

A Computer Vision project for real-time driver drowsiness detection using image preprocessing, edge-based segmentation, HOG feature extraction, and Random Forest classification.

## Overview

This project aims to detect driver drowsiness in real-time using a webcam. The system extracts the driver's eye region using Dlib facial landmarks, performs image preprocessing and segmentation, extracts HOG (Histogram of Oriented Gradients) features, and classifies the eye state as **Normal** or **Drowsy** using a Random Forest model.

## Features

- Real-time webcam monitoring
- Face detection using Dlib
- 68-point facial landmark detection
- Eye region extraction
- Image preprocessing
- Gaussian Blur filtering
- Canny Edge segmentation
- HOG feature extraction
- Random Forest classification
- Normal / Drowsy prediction

## Technologies Used

- Python
- OpenCV
- Dlib
- Scikit-Learn
- Scikit-Image
- NumPy
- Joblib

## Project Workflow

```text
Dataset Images
      ↓
Pre-processing
(Grayscale + Gaussian Blur)
      ↓
Segmentation
(Canny Edge Detection)
      ↓
Feature Extraction
(HOG)
      ↓
Random Forest Training
      ↓
Real-Time Drowsiness Detection
```

## Project Structure

```text
drowsiness_detection/
│
├── dataset/
│   ├── normal/
│   └── drowsy/
│
├── model/
│   └── drowsiness_model.pkl
│
├── shape_predictor_68_face_landmarks.dat
│
├── feature_extraction.py
├── train_model.py
├── predict.py
├── main.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup Virtual Environment

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment:

### Windows

```bash
.venv\Scripts\activate
```

### Linux / macOS

```bash
source .venv/bin/activate
```

## Install Dependencies

Install all required libraries:

```bash
pip install -r requirements.txt
```

## Training the Model

Train the Random Forest model:

```bash
python train_model.py
```

After training, the model will be saved as:

```text
model/drowsiness_model.pkl
```

## Running Real-Time Detection

Start the webcam-based drowsiness detection:

```bash
python main.py
```

Press:

```text
Q
```

to quit the application.

## Dataset

The project uses an eye-state image dataset consisting of two classes:

- normal
- drowsy

Dataset source: Kaggle.

## Output

The system displays:

```text
NORMAL
```

when the driver's eyes are open.

and

```text
DROWSY
```

when signs of drowsiness are detected.

## Model Performance

- Algorithm: Random Forest
- Feature Extraction: HOG
- Accuracy: 95.02%

## Author

Reynaldi