
import os

# Limit TensorFlow CPU thread usage before importing TensorFlow.
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import uuid
import logging
import time

import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request, url_for
from werkzeug.utils import secure_filename
from PIL import Image, UnidentifiedImageError
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "my_model.h5")
CLASS_FILE = os.path.join(BASE_DIR, "classes.txt")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
IMAGE_SIZE = (224, 224)


# --------------------------------------------------
# TENSORFLOW THREAD CONFIGURATION
# --------------------------------------------------

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

print("Loading butterfly classification model...", flush=True)

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("Model loaded successfully!", flush=True)
print("Model output shape:", model.output_shape, flush=True)


# --------------------------------------------------
# LOAD CLASS NAMES
# --------------------------------------------------

if not os.path.exists(CLASS_FILE):
    raise FileNotFoundError("classes.txt was not found.")

with open(CLASS_FILE, "r", encoding="utf-8") as file:
    CLASS_NAMES = [
        line.strip()
        for line in file
        if line.strip()
    ]

if len(CLASS_NAMES) != model.output_shape[-1]:
    raise ValueError(
        f"Found {len(CLASS_NAMES)} class names, "
        f"but model has {model.output_shape[-1]} outputs."
    )

print(f"Loaded {len(CLASS_NAMES)} butterfly classes.", flush=True)


# --------------------------------------------------
# VALIDATE FILE
# --------------------------------------------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def prepare_image(image_path):

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image = image.resize(IMAGE_SIZE)

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

    image_array = preprocess_input(image_array)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    return image_array


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def predict_butterfly(image_path):

    start_time = time.time()

    print("PREDICTION: Starting image preprocessing...", flush=True)

    processed_image = prepare_image(image_path)

    print(
        "PREDICTION: Image preprocessing completed.",
        flush=True
    )

    print("PREDICTION: Starting model inference...", flush=True)

    # Direct inference instead of model.predict()
    predictions = model(
        processed_image,
        training=False
    )

    scores = np.asarray(
        predictions.numpy()[0],
        dtype=np.float64
    )

    print("PREDICTION: Model inference completed.", flush=True)

    # Convert logits to probabilities if necessary.
    if (
        np.any(scores < 0)
        or np.any(scores > 1)
        or not np.isclose(np.sum(scores), 1.0, atol=0.01)
    ):
        scores = tf.nn.softmax(scores).numpy()

    top_indices = np.argsort(scores)[-3:][::-1]

    predicted_index = int(top_indices[0])

    species = CLASS_NAMES[predicted_index]

    confidence = float(scores[predicted_index] * 100)

    top_predictions = []

    for index in top_indices:
        top_predictions.append({
            "name": CLASS_NAMES[int(index)],
            "score": float(scores[int(index)] * 100)
        })

    print(
        f"PREDICTION: Completed in {time.time() - start_time:.2f} seconds.",
        flush=True
    )

    return species, confidence, top_predictions


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/", methods=["GET"])
def home():

    return render_template(
        "index.html",
        result=None,
        error=None
    )


# --------------------------------------------------
# PREDICTION ROUTE
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    image_path = None

    print("UPLOAD: Received prediction request.", flush=True)

    if "butterfly_image" not in request.files:
        return render_template(
            "index.html",
            result=None,
            error="Please select a butterfly image."
        )

    file = request.files["butterfly_image"]

    if file.filename == "":
        return render_template(
            "index.html",
            result=None,
            error="Please choose an image before predicting."
        )

    if not allowed_file(file.filename):
        return render_template(
            "index.html",
            result=None,
            error="Please upload JPG, JPEG, PNG or WEBP images only."
        )

    original_name = secure_filename(file.filename)

    extension = original_name.rsplit(".", 1)[1].lower()

    unique_filename = f"{uuid.uuid4().hex}.{extension}"

    image_path = os.path.join(
        UPLOAD_FOLDER,
        unique_filename
    )

    try:

        print("UPLOAD: Saving image...", flush=True)

        file.save(image_path)

        print("UPLOAD: Verifying image...", flush=True)

        with Image.open(image_path) as image:
            image.verify()

        print("UPLOAD: Image verification successful.", flush=True)

        species, confidence, top_predictions = predict_butterfly(
            image_path
        )

        result = {
            "species": species,
            "confidence": confidence,
            "top_predictions": top_predictions,
            "image_url": url_for(
                "static",
                filename=f"uploads/{unique_filename}"
            ),
            "filename": original_name
        }

        print("UPLOAD: Returning prediction result.", flush=True)

        return render_template(
            "index.html",
            result=result,
            error=None
        )

    except (UnidentifiedImageError, OSError) as error:

        print("IMAGE ERROR:", str(error), flush=True)

        return render_template(
            "index.html",
            result=None,
            error="The selected file is not a valid image. Please upload a valid JPG or PNG."
        )

    except Exception as error:

        logging.exception("Prediction failed")

        return render_template(
            "index.html",
            result=None,
            error="Unable to predict this image. Please try again."
        )

    finally:

        if image_path and os.path.exists(image_path):
            try:
                os.remove(image_path)
                print("UPLOAD: Temporary image removed.", flush=True)
            except OSError as error:
                print("UPLOAD CLEANUP ERROR:", error, flush=True)


# --------------------------------------------------
# FILE SIZE ERROR
# --------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):

    return render_template(
        "index.html",
        result=None,
        error="Image size exceeds the 10 MB upload limit."
    ), 413


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
