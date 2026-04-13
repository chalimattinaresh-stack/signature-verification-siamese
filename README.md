# Signature Verification Using Image Analysis

This project is a web-based Flask application for verifying whether a test signature is genuine or forged by comparing it against a reference signature image.

## Features

- Upload a reference signature and a test signature through a browser.
- Apply digital image processing steps:
  - Gaussian blur for noise removal
  - Grayscale conversion
  - Otsu thresholding for binarization
  - Skeletonization for thinning
- Apply computer vision techniques:
  - Signature-region extraction
  - Contour detection
  - Stroke, shape, and edge analysis
  - Feature-vector generation
- Compare signatures using weighted similarity scoring and cosine similarity.
- Display the uploaded images, similarity percentage, confidence, and final verdict.

## Project Structure

- `app.py` - Flask application and upload workflow
- `signature_utils.py` - Image-processing and verification pipeline
- `templates/index.html` - Frontend page
- `static/css/styles.css` - Styles
- `static/js/app.js` - Image preview behavior
- `uploads/` - Uploaded image storage

## Run Locally

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the Flask server:

```bash
python app.py
```

4. Open `http://127.0.0.1:5000` in your browser.

## Notes

- The verification engine uses a transparent similarity-based approach that aligns with DIP, CV, and ANN-inspired comparison workflows.
- For production-grade signature forensics, a trained CNN or Siamese network with a labeled dataset should be added on top of this pipeline.
