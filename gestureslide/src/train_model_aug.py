"""Train the MLP with data augmentation and test it on a hard test set.

Run from the repository root:  python src/train_model_aug.py
Saves models/gesture_model_aug.pkl (used by the web app and ppt_control.py).
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

os.makedirs("models", exist_ok=True)
rng = np.random.default_rng(42)
df = pd.read_csv("data/gestures.csv")
X = df.drop("label", axis=1).values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)


def perturb(X):
    """Rotation (+-25 deg), scaling (0.85-1.15) and Gaussian noise (0.02)."""
    pts = X.reshape(len(X), 21, 2)
    ang = np.deg2rad(rng.uniform(-25, 25, size=(len(X), 1)))
    c, s = np.cos(ang), np.sin(ang)
    nx = pts[:, :, 0] * c - pts[:, :, 1] * s
    ny = pts[:, :, 0] * s + pts[:, :, 1] * c
    pts = np.stack([nx, ny], axis=2)
    pts = pts * rng.uniform(0.85, 1.15, size=(len(X), 1, 1))
    pts = pts + rng.normal(0, 0.02, pts.shape)
    return pts.reshape(len(X), 42)


def augment(X, y, copies=4):
    Xs, ys = [X], [y]
    for _ in range(copies):
        Xs.append(perturb(X))
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


X_aug, y_aug = augment(X_train, y_train)
X_hard = perturb(X_test)   # tilted / resized / noisy hands (hard test)

base = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
base.fit(X_train, y_train)
robust = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
robust.fit(X_aug, y_aug)

print("Normal test  - without aug:", round(accuracy_score(y_test, base.predict(X_test)), 4),
      "| with aug:", round(accuracy_score(y_test, robust.predict(X_test)), 4))
print("Hard test    - without aug:", round(accuracy_score(y_test, base.predict(X_hard)), 4),
      "| with aug:", round(accuracy_score(y_test, robust.predict(X_hard)), 4))

joblib.dump(robust, "models/gesture_model_aug.pkl")
print("Saved: models/gesture_model_aug.pkl")
