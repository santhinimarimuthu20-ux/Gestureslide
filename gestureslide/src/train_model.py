"""Train and compare Random Forest, KNN and MLP.

Run from the repository root:  python src/train_model.py
Saves models/gesture_model.pkl and docs/confusion_matrix.png.
"""
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

os.makedirs("models", exist_ok=True)
os.makedirs("docs", exist_ok=True)

df = pd.read_csv("data/gestures.csv")
X = df.drop("label", axis=1)
y = df["label"]
print(df["label"].value_counts(), "\n")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "MLP (Neural Net)": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
}

best_name, best_model, best_acc = None, None, 0
for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"{name}: accuracy = {acc:.4f}")
    if acc > best_acc:
        best_name, best_model, best_acc = name, model, acc

print(f"\nBest model: {best_name} ({best_acc:.4f})\n")
print(classification_report(y_test, best_model.predict(X_test)))

ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test)
plt.title(f"Confusion Matrix - {best_name}")
plt.savefig("docs/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

joblib.dump(best_model, "models/gesture_model.pkl")
print("Saved: models/gesture_model.pkl")
