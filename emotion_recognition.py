import os
import librosa
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

# ---------------------------
# Emotion labels from RAVDESS
# ---------------------------
emotions = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

# ---------------------------
# Extract MFCC Features
# ---------------------------
def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    return np.mean(mfcc.T, axis=0)

# ---------------------------
# Load Dataset
# ---------------------------
dataset_path = "RAVDESS"

X, y = [], []

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith(".wav"):
            file_path = os.path.join(root, file)

            # emotion code from filename
            emotion_code = file.split("-")[2]
            emotion = emotions[emotion_code]

            feature = extract_features(file_path)

            X.append(feature)
            y.append(emotion)

print("Dataset Loaded!")
print("Total samples:", len(X))

# ---------------------------
# Train-Test Split
# ---------------------------
X = np.array(X)
y = np.array(y)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# Train Model
# ---------------------------
model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

# ---------------------------
# Prediction
# ---------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
