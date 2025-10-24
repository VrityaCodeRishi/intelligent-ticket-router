import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tensorflow.keras.models import load_model

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
IMAGES_DIR = BASE_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

X_test = np.load(MODELS_DIR / "X_test.npy")
y_test = np.load(MODELS_DIR / "y_test.npy")

with open(MODELS_DIR / "label_encoder.pkl", "rb") as f:
    label_encoder = pickle.load(f)

model = load_model(MODELS_DIR / "best_model.h5")
print(" Loaded best model")

y_pred_proba = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_proba, axis=1)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n Test Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")

print("\n Classification Report:")
print("=" * 70)
report = classification_report(
    y_test,
    y_pred,
    target_names=label_encoder.classes_,
    digits=4,
)
print(report)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(10, 8))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=label_encoder.classes_,
    yticklabels=label_encoder.classes_,
)
plt.title("Confusion Matrix - Ticket Routing System")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "confusion_matrix.png", dpi=150)
print("\n Saved: images/confusion_matrix.png")
plt.show()

print("\n Per-Class Accuracy:")
print("=" * 50)
for idx, team in enumerate(label_encoder.classes_):
    class_mask = y_test == idx
    if class_mask.sum():
        class_acc = (y_pred[class_mask] == idx).sum() / class_mask.sum()
        print(f"  {team:15s}: {class_acc:.4f} ({class_acc * 100:.2f}%)")
