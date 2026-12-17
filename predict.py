
import os

# ---------------- TENSORFLOW CPU CONFIGURATION ----------------

# Set these before importing TensorFlow.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import json
import sys
import logging
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.utils import load_img, img_to_array


# ---------------- CONFIGURATION ----------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "plant_disease_model.keras"
CLASS_NAMES_PATH = ROOT / "dataset" / "splits" / "class_names.json"

IMAGE_SIZE = (224, 224)


# ---------------- FORCE CPU EXECUTION ----------------

try:
    tf.config.set_visible_devices([], "GPU")
except RuntimeError as error:
    logger.warning("TensorFlow device configuration: %s", error)

try:
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
except RuntimeError as error:
    logger.warning("TensorFlow threading configuration: %s", error)


# ---------------- LOAD MODEL ----------------

logger.info("Loading AgroVision AI model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not CLASS_NAMES_PATH.exists():
    raise FileNotFoundError(
        f"Class names not found: {CLASS_NAMES_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    class_names = json.load(file)

if not isinstance(class_names, list) or not class_names:
    raise ValueError("Invalid class_names.json format.")

logger.info("Model loaded successfully.")
logger.info("Number of disease classes: %d", len(class_names))

if model.output_shape[-1] != len(class_names):
    raise ValueError(
        f"Model output classes ({model.output_shape[-1]}) "
        f"do not match class names ({len(class_names)})."
    )


# ---------------- PREDICTION FUNCTION ----------------

def predict_image(image_path):
    """Predict plant disease from an uploaded leaf image."""

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    logger.info("Processing image: %s", image_path.name)

    # Load and resize image
    image = load_img(
        image_path,
        target_size=IMAGE_SIZE,
        color_mode="rgb"
    )

    image_array = img_to_array(image)

    # MobileNetV2 preprocessing
    image_array = preprocess_input(image_array)

    # Add batch dimension
    image_array = np.expand_dims(
        image_array,
        axis=0
    ).astype(np.float32)

    # Direct model inference instead of model.predict()
    logger.info("Running CPU inference...")

    predictions = model(
        image_array,
        training=False
    )

    predictions = np.asarray(predictions)[0]

    if predictions.size != len(class_names):
        raise ValueError(
            "Prediction output does not match class names."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Model returned invalid prediction values.")

    predicted_index = int(np.argmax(predictions))

    predicted_class = class_names[predicted_index]

    confidence = float(
        predictions[predicted_index]
    ) * 100

    # Top 3 predictions
    top_indices = np.argsort(predictions)[-3:][::-1]

    top_predictions = []

    for index in top_indices:
        top_predictions.append({
            "class": class_names[int(index)],
            "confidence": round(
                float(predictions[index]) * 100,
                2
            )
        })

    logger.info(
        "Prediction completed: %s (%.2f%%)",
        predicted_class,
        confidence
    )

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 2),
        "top_predictions": top_predictions
    }


# ---------------- TERMINAL TESTING ----------------

if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)

    try:
        result = predict_image(sys.argv[1])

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

    except Exception:
        logger.exception("Prediction failed.")
        sys.exit(1)
