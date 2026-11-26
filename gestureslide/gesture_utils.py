"""Shared helpers for the GestureSlide web app.

* landmarks_to_features : MediaPipe landmarks -> 42 normalised values
* augment / perturb     : data augmentation used when the model is trained here
* load_model            : load the trained MLP (or retrain from data/gestures.csv)
* GestureTrigger        : confidence + hold-time + cooldown + re-arm logic
* HandPredictor         : MediaPipe Hands + our MLP classifier
"""
from __future__ import annotations

import threading
import time
import warnings
from pathlib import Path

import numpy as np

# gesture class -> text shown in the app
ACTION_TEXT = {
    "next": "Next slide",
    "previous": "Previous slide",
    "start": "Start (first slide)",
}


# ------------------------------------------------------------------ features
def landmarks_to_features(landmarks):
    """21 MediaPipe landmarks -> 42 values, independent of position and size."""
    pts = np.array([[p.x, p.y] for p in landmarks.landmark], dtype=float)
    pts = pts - pts[0]                      # wrist becomes the origin
    m = np.abs(pts).max()
    if m == 0:
        return None
    return (pts / m).flatten()              # scale-free values in [-1, 1]


# -------------------------------------------------------------- augmentation
def perturb(X, rng):
    """Random rotation (+-25 deg), scaling (0.85-1.15) and Gaussian noise (0.02)."""
    pts = X.reshape(len(X), 21, 2)
    ang = np.deg2rad(rng.uniform(-25, 25, size=(len(X), 1)))
    c, s = np.cos(ang), np.sin(ang)
    nx = pts[:, :, 0] * c - pts[:, :, 1] * s
    ny = pts[:, :, 0] * s + pts[:, :, 1] * c
    pts = np.stack([nx, ny], axis=2)
    pts = pts * rng.uniform(0.85, 1.15, size=(len(X), 1, 1))
    pts = pts + rng.normal(0, 0.02, pts.shape)
    return pts.reshape(len(X), 42)


def augment(X, y, copies=4, seed=42):
    rng = np.random.default_rng(seed)
    Xs, ys = [X], [y]
    for _ in range(copies):
        Xs.append(perturb(X, rng))
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys)


# ------------------------------------------------------------- model loading
def train_from_csv(csv_path):
    import pandas as pd
    from sklearn.neural_network import MLPClassifier

    df = pd.read_csv(csv_path)
    X = df.drop("label", axis=1).values
    y = df["label"].values
    X_aug, y_aug = augment(X, y)
    model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
    model.fit(X_aug, y_aug)
    return model


def load_model(model_path, csv_path):
    """Return (model, description).

    The saved model is used when it loads cleanly with the installed
    scikit-learn. Otherwise the same MLP is trained again from the CSV.
    """
    model_path, csv_path = Path(model_path), Path(csv_path)
    if model_path.exists():
        try:
            import joblib
            from sklearn.exceptions import InconsistentVersionWarning

            with warnings.catch_warnings():
                warnings.simplefilter("error", InconsistentVersionWarning)
                model = joblib.load(model_path)
            if hasattr(model, "predict_proba") and getattr(model, "n_features_in_", 42) == 42:
                return model, f"Loaded trained model ({model_path.name})"
        except Exception:
            pass                            # fall back to re-training below
    if csv_path.exists():
        return train_from_csv(csv_path), "Model trained at start-up from data/gestures.csv"
    raise FileNotFoundError(
        "Neither models/gesture_model_aug.pkl nor data/gestures.csv was found. "
        "Add one of them to the repository (see README)."
    )


# ---------------------------------------------------------- trigger logic
class GestureTrigger:
    """Accept a gesture only if it is confident, stable and not repeated.

    One gesture = one action: after an action is sent, another gesture
    (for example the closed fist) must be seen before it can repeat.
    """

    def __init__(self, hold=0.25, cooldown=0.6, rearm=0.3, min_conf=0.55):
        self.hold, self.cooldown, self.rearm, self.min_conf = hold, cooldown, rearm, min_conf
        self.cand, self.cand_since = None, 0.0
        self.last_fired, self.away_since, self.last_time = None, None, 0.0

    def update(self, label, conf, now=None):
        now = time.time() if now is None else now
        if label in (None, "no hand"):
            raw = "no hand"
        elif conf >= self.min_conf:
            raw = label
        else:
            raw = "uncertain"
        if raw != self.cand:
            self.cand, self.cand_since = raw, now
        stable = self.cand if (now - self.cand_since) >= self.hold else None

        action = None
        if stable in ACTION_TEXT and stable != self.last_fired and now - self.last_time > self.cooldown:
            action = stable
            self.last_fired, self.last_time, self.away_since = stable, now, None
        elif raw != self.last_fired and raw != "uncertain":
            if self.away_since is None:
                self.away_since = now
            elif now - self.away_since > self.rearm:
                self.last_fired = None
        else:
            self.away_since = None
        return raw, action


# --------------------------------------------------------------- prediction
class HandPredictor:
    """MediaPipe Hands (pretrained) + our MLP classifier (trained by the team)."""

    def __init__(self, model, static_image_mode=False, complexity=0):
        import cv2
        import mediapipe as mp

        self.cv2 = cv2
        self.mp_hands = mp.solutions.hands
        self.drawer = mp.solutions.drawing_utils
        self.model = model
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=1,
            model_complexity=complexity,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self._lock = threading.Lock()

    def predict(self, bgr, both=True):
        """Return (label, confidence, annotated BGR image).

        The training data was recorded in mirror view. With both=True the
        image is tested as it is and mirrored, and the more confident
        result is used (useful for single photos from a browser camera).
        """
        cv2 = self.cv2
        h, w = bgr.shape[:2]
        small = cv2.resize(bgr, (320, max(1, int(h * 320 / w)))) if w > 320 else bgr
        best_label, best_conf, best_lm, best_flip = "no hand", 0.0, None, True
        for flip in ((True, False) if both else (True,)):
            view = cv2.flip(small, 1) if flip else small
            with self._lock:
                res = self.hands.process(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
            if not res.multi_hand_landmarks:
                continue
            lm = res.multi_hand_landmarks[0]
            feat = landmarks_to_features(lm)
            if feat is None:
                continue
            probs = self.model.predict_proba([feat])[0]
            i = int(np.argmax(probs))
            if float(probs[i]) > best_conf:
                best_label, best_conf = str(self.model.classes_[i]), float(probs[i])
                best_lm, best_flip = lm, flip
        out = cv2.flip(bgr, 1) if best_flip else bgr.copy()
        if best_lm is not None:
            self.drawer.draw_landmarks(out, best_lm, self.mp_hands.HAND_CONNECTIONS)
        return best_label, best_conf, out
