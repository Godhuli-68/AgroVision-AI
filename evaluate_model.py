
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

ROOT = Path(__file__).resolve().parent
SPLIT_DIR = ROOT / "dataset" / "splits"
MODEL_PATH = ROOT / "models" / "plant_disease_model.keras"
OUTPUT_DIR = ROOT / "models"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# Check required files
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

# Load test dataset
test_df = pd.read_csv(SPLIT_DIR / "test.csv")

with open(SPLIT_DIR / "class_names.json", encoding="utf-8") as f:
    class_names = json.load(f)

print("Test images:", len(test_df))
print("Number of classes:", len(class_names))

# Load trained model
print("\nLoading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)

# Image preprocessing
def load_image(path, label):
    image = tf.io.read_file(path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMAGE_SIZE)

    image = tf.keras.applications.mobilenet_v2.preprocess_input(
        image
    )

    return image, label

# Create test dataset
test_ds = tf.data.Dataset.from_tensor_slices((
    test_df["filepath"].astype(str).values,
    test_df["label"].astype("int32").values
))

test_ds = test_ds.map(
    load_image,
    num_parallel_calls=tf.data.AUTOTUNE
)

test_ds = test_ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# Evaluate model
print("\nEvaluating model...")
test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)

# Generate predictions
y_true = test_df["label"].astype(int).values
predictions = model.predict(test_ds, verbose=1)
y_pred = np.argmax(predictions, axis=1)

# Calculate accuracy
accuracy = accuracy_score(y_true, y_pred)

print("\n" + "=" * 55)
print("       AGROVISION AI - MODEL EVALUATION")
print("=" * 55)

print(f"\nTest Loss: {test_loss:.4f}")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# Classification report
report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:\n")
print(report)

with open(
    OUTPUT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)

# Save confusion matrix
cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(class_names)))
)

plt.figure(figsize=(20, 17))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("AgroVision AI - Confusion Matrix")
plt.colorbar()

positions = np.arange(len(class_names))
labels = [
    name.replace("___", "\n").replace("_", " ")
    for name in class_names
]

plt.xticks(positions, labels, rotation=90, fontsize=7)
plt.yticks(positions, labels, fontsize=7)
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=180,
    bbox_inches="tight"
)
plt.close()

print("\nEvaluation completed successfully!")
print("Saved: models/classification_report.txt")
print("Saved: models/confusion_matrix.png")
