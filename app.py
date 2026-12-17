
import os

# ---------------- TENSORFLOW CONFIGURATION ----------------

# Must be set before importing predict.py or TensorFlow.
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import sqlite3
import time
from pathlib import Path
from datetime import datetime
from uuid import uuid4

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    send_from_directory
)

from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError

from predict import predict_image


# ---------------- PATH CONFIGURATION ----------------

ROOT = Path(__file__).resolve().parent

UPLOAD_FOLDER = Path(
    os.environ.get("UPLOAD_FOLDER", str(ROOT / "uploads"))
)

DATABASE_PATH = Path(
    os.environ.get(
        "DATABASE_PATH",
        str(ROOT / "database" / "agrovision.db")
    )
)

DATABASE_FOLDER = DATABASE_PATH.parent

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
MAX_FILE_SIZE = 8 * 1024 * 1024  # 8 MB

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
DATABASE_FOLDER.mkdir(parents=True, exist_ok=True)


# ---------------- FLASK CONFIGURATION ----------------

app = Flask(__name__)

app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY")

if not app.config["SECRET_KEY"]:
    raise RuntimeError(
        "SECRET_KEY environment variable is not configured."
    )

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE


# ---------------- DATABASE ----------------

def get_connection():
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_name TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        connection.commit()


initialize_database()


# ---------------- FILE VALIDATION ----------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def validate_image(image_path):
    """Validate the actual uploaded image content."""

    try:
        with Image.open(image_path) as image:
            image.verify()

        return True

    except (UnidentifiedImageError, OSError, ValueError):
        return False


# ---------------- HOME ROUTE ----------------

@app.route("/")
def home():
    return render_template("index.html")


# ---------------- IMAGE UPLOAD AND PREDICTION ----------------

@app.route("/predict", methods=["POST"])
def predict():

    app.logger.info("Prediction request received.")

    if "leaf_image" not in request.files:
        flash("Please select a leaf image.")
        return redirect(url_for("home"))

    file = request.files["leaf_image"]

    if not file or file.filename == "":
        flash("No image selected.")
        return redirect(url_for("home"))

    if not allowed_file(file.filename):
        flash("Only JPG, JPEG and PNG images are allowed.")
        return redirect(url_for("home"))

    saved_filename = None
    start_time = time.time()

    try:
        filename = secure_filename(file.filename)

        if not filename:
            flash("Invalid image filename.")
            return redirect(url_for("home"))

        # Generate a unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = uuid4().hex[:8]

        saved_filename = f"{timestamp}_{unique_id}_{filename}"
        image_path = UPLOAD_FOLDER / saved_filename

        # Save uploaded image
        file.save(image_path)

        app.logger.info("Image uploaded: %s", saved_filename)

        # Validate image content
        if not validate_image(image_path):
            image_path.unlink(missing_ok=True)
            flash("Uploaded file is not a valid image.")
            return redirect(url_for("home"))

        app.logger.info("Image validation successful.")

        # Generate AI prediction
        app.logger.info("Starting TensorFlow prediction.")

        prediction_start = time.time()
        result = predict_image(image_path)

        prediction_duration = time.time() - prediction_start

        app.logger.info(
            "Prediction completed in %.2f seconds.",
            prediction_duration
        )

        # Save prediction to database
        with get_connection() as connection:
            connection.execute("""
                INSERT INTO predictions (
                    image_name,
                    predicted_class,
                    confidence,
                    created_at
                )
                VALUES (?, ?, ?, ?)
            """, (
                saved_filename,
                result["predicted_class"],
                result["confidence"],
                datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            ))

            connection.commit()

        app.logger.info(
            "Prediction saved successfully. Total time: %.2f seconds.",
            time.time() - start_time
        )

        return render_template(
            "result.html",
            result=result,
            image_name=saved_filename
        )

    except Exception:
        app.logger.exception("Image prediction failed.")

        # Remove uploaded file if prediction or database saving fails
        if saved_filename:
            failed_image = UPLOAD_FOLDER / saved_filename
            failed_image.unlink(missing_ok=True)

        flash(
            "Unable to process this image. "
            "Please try another leaf image."
        )

        return redirect(url_for("home"))


# ---------------- SERVE UPLOADED IMAGES ----------------

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# ---------------- PREDICTION HISTORY ----------------

@app.route("/history")
def history():

    with get_connection() as connection:
        records = connection.execute("""
            SELECT *
            FROM predictions
            ORDER BY id DESC
        """).fetchall()

    return render_template(
        "history.html",
        records=records
    )


# ---------------- ERROR HANDLERS ----------------

@app.errorhandler(413)
def file_too_large(error):
    flash("Image is too large. Maximum allowed size is 8 MB.")
    return redirect(url_for("home"))


@app.errorhandler(404)
def page_not_found(error):
    return "Page not found.", 404


@app.errorhandler(500)
def internal_server_error(error):
    app.logger.exception("Internal server error")
    return "An internal server error occurred.", 500


# ---------------- APPLICATION ENTRY POINT ----------------

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
