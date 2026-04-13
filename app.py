from pathlib import Path
from uuid import uuid4

from flask import Flask, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from signature_utils import SignatureVerificationError, verify_signatures


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_uploaded_file(file_storage, prefix: str) -> Path:
    original_name = secure_filename(file_storage.filename or "")
    extension = original_name.rsplit(".", 1)[1].lower()
    target_name = f"{prefix}-{uuid4().hex}.{extension}"
    target_path = UPLOAD_DIR / target_name
    file_storage.save(target_path)
    return target_path


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    result = None

    if request.method == "POST":
        reference_file = request.files.get("reference_signature")
        test_file = request.files.get("test_signature")

        if not reference_file or not test_file:
            error = "Please upload both a reference signature and a test signature."
        elif not reference_file.filename or not test_file.filename:
            error = "Both upload fields must contain an image file."
        elif not allowed_file(reference_file.filename) or not allowed_file(test_file.filename):
            error = "Unsupported file type. Please upload PNG, JPG, JPEG, BMP, TIF, or TIFF images."
        else:
            reference_path = save_uploaded_file(reference_file, "reference")
            test_path = save_uploaded_file(test_file, "test")

            try:
                verification = verify_signatures(reference_path, test_path)
                result = {
                    "reference_image": url_for("uploaded_file", filename=reference_path.name),
                    "test_image": url_for("uploaded_file", filename=test_path.name),
                    "decision": verification["decision"],
                    "verdict_class": verification["verdict_class"],
                    "similarity_percentage": verification["similarity_percentage"],
                    "threshold_percentage": verification["threshold_percentage"],
                    "confidence_percentage": verification["confidence_percentage"],
                    "summary": verification["summary"],
                    "pipeline": verification["pipeline"],
                    "feature_breakdown": verification["feature_breakdown"],
                }
            except SignatureVerificationError as exc:
                error = str(exc)

    return render_template("index.html", error=error, result=result)


@app.route("/uploads/<path:filename>")
def uploaded_file(filename: str):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


if __name__ == "__main__":
    app.run(debug=True)
