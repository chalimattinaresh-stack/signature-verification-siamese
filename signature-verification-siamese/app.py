from pathlib import Path
from uuid import uuid4

from flask import Flask, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from predictor import PredictionError, SignaturePredictor


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
MODEL_PATH = BASE_DIR / "models" / "siamese_signature_model.pt"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

predictor = SignaturePredictor(model_path=MODEL_PATH)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_uploaded_file(file_storage, prefix: str) -> Path:
    filename = secure_filename(file_storage.filename or "")
    extension = filename.rsplit(".", 1)[1].lower()
    target = UPLOAD_DIR / f"{prefix}-{uuid4().hex}.{extension}"
    file_storage.save(target)
    return target


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    warning = None

    if request.method == "POST":
        reference_file = request.files.get("reference_signature")
        test_file = request.files.get("test_signature")

        if not reference_file or not test_file:
            error = "Please upload both the reference signature and the test signature."
        elif not reference_file.filename or not test_file.filename:
            error = "Both upload inputs require an image file."
        elif not allowed_file(reference_file.filename) or not allowed_file(test_file.filename):
            error = "Unsupported file type. Upload PNG, JPG, JPEG, BMP, TIF, or TIFF images."
        else:
            reference_path = save_uploaded_file(reference_file, "reference")
            test_path = save_uploaded_file(test_file, "test")

            try:
                prediction = predictor.predict(reference_path, test_path)
                result = {
                    "reference_image": url_for("uploaded_file", filename=reference_path.name),
                    "test_image": url_for("uploaded_file", filename=test_path.name),
                    **prediction,
                }
                if not predictor.model_loaded:
                    warning = (
                        "No trained model file was found yet. Train the Siamese network before "
                        "using this app for real signature decisions."
                    )
            except PredictionError as exc:
                error = str(exc)

    return render_template("index.html", result=result, error=error, warning=warning)


@app.route("/uploads/<path:filename>")
def uploaded_file(filename: str):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


if __name__ == "__main__":
    app.run(debug=True)
