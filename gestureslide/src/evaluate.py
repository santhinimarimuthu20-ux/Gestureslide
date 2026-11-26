"""Five-fold cross-validation and prediction time.

Run from the repository root:  python src/evaluate.py
Optional: put samples recorded in another place in data/other_place.csv
to measure accuracy on a new environment.
"""
import os
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

df = pd.read_csv("data/gestures.csv")
X = df.drop("label", axis=1).values
y = df["label"].values

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("5-fold cross-validation")
for name, m in models.items():
    s = cross_val_score(m, X, y, cv=cv)
    print(f"{name}: mean={s.mean():.4f}  std={s.std():.4f}")

model = joblib.load("models/gesture_model_aug.pkl")
t = time.time()
for _ in range(200):
    model.predict_proba(X[:1])
print(f"\nPrediction time per frame: {(time.time() - t) / 200 * 1000:.2f} ms")

if os.path.exists("data/other_place.csv"):
    d2 = pd.read_csv("data/other_place.csv")
    X2, y2 = d2.drop("label", axis=1).values, d2["label"].values
    pred = model.predict(X2)
    print("\nOther-place accuracy:", round(accuracy_score(y2, pred), 4))
    print(classification_report(y2, pred))
