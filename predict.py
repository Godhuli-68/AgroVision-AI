
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.utils import load_img, img_to_array

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "plant_disease_model.keras"
CLASS_NAMES_PATH = ROOT / "dataset" / "splits" / "class_names.json"

IMAGE_SIZE = (224, 224)

# Load the trained model and class names
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not CLASS_NAMES_PATH.exists():
    raise FileNotFoundError(f"Class names not found: {CLASS_NAMES_PATH}")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)


def predict_image(image_path):
    """Predict the plant disease from a leaf image."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    # Load and resize image
    image = load_img(
        image_path,
        target_size=IMAGE_SIZE,
        color_mode="rgb"
    )

    image_array = img_to_array(image)

    # Apply MobileNetV2 preprocessing
    image_array = preprocess_input(image_array)

    # Add batch dimension
    image_array = np.expand_dims(image_array, axis=0)

    # Generate prediction
    predictions = model.predict(image_array, verbose=0)[0]

    predicted_index = int(np.argmax(predictions))
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[predicted_index]) * 100

    # Get top 3 predictions
    top_indices = np.argsort(predictions)[-3:][::-1]

    top_predictions = []

    for index in top_indices:
        top_predictions.append({
            "class": class_names[int(index)],
            "confidence": round(float(predictions[index]) * 100, 2)
        })

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 2),
        "top_predictions": top_predictions
    }


# Run directly from terminal for testing
if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    image_path = sys.argv[1]

    try:
        result = predict_image(image_path)

        print("\n" + "=" * 50)
        print("       AGROVISION AI - PREDICTION")
        print("=" * 50)

        print("\nPredicted Disease:", result["predicted_class"])
        print("Confidence:", f'{result["confidence"]}%')

        print("\nTop 3 Predictions:")

        for item in result["top_predictions"]:
            print(
                f'{item["class"]}: '
                f'{item["confidence"]}%'
            )

        print("\nPrediction completed successfully!")

    except Exception as error:
        print("Prediction failed:", error)
        sys.exit(1)
