import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
IMAGES_DIR = BASE_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

X_train = np.load(MODELS_DIR / "X_train.npy")
X_test = np.load(MODELS_DIR / "X_test.npy")
y_train = np.load(MODELS_DIR / "y_train.npy")
y_test = np.load(MODELS_DIR / "y_test.npy")

with open(MODELS_DIR / "config.pkl", "rb") as f:
    config = pickle.load(f)

print(" Loaded preprocessed data")
print(f"  Training samples: {len(X_train)}")
print(f"  Testing samples:  {len(X_test)}")

num_classes = config["num_classes"]
y_train_cat = to_categorical(y_train, num_classes)
y_test_cat = to_categorical(y_test, num_classes)

embedding_input_dim = config["max_words"]
sequence_length = config["max_len"]

print("\n Building LSTM model...")
model = Sequential(
    [
        Embedding(
            input_dim=embedding_input_dim,
            output_dim=128,
            input_length=sequence_length,
        ),
        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.3),
        Bidirectional(LSTM(32)),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(num_classes, activation="softmax"),
    ]
)

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

print("\n Model architecture:")
model.summary()

callbacks = [
    EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
    ModelCheckpoint(
        MODELS_DIR / "best_model.h5",
        save_best_only=True,
        monitor="val_accuracy",
        verbose=1,
    ),
    ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
]

print("\n Training model...")
history = model.fit(
    X_train,
    y_train_cat,
    validation_split=0.2,
    epochs=30,
    batch_size=32,
    callbacks=callbacks,
    verbose=1,
)

model.save(MODELS_DIR / "ticket_routing_model.h5")
print("\n Model training complete!")
print("  Saved: best_model.h5 (best validation accuracy)")
print("  Saved: ticket_routing_model.h5 (final model)")

plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig(IMAGES_DIR / "training_history.png", dpi=150)
print(" Saved: images/training_history.png")

plt.show()
