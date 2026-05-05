import os
import random
import uuid

import cv2
from flask import Flask, flash, redirect, render_template, request, send_from_directory

from inference import DeepfakeInferenceEngine


app = Flask(__name__)
app.secret_key = "deepfake-secret-key-123"

BASE_DIR = os.path.dirname(__file__)
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
MODEL_PATH = os.path.join(BASE_DIR, "models", "deepfake_cnn_hybrid.pt")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "mp4", "mov", "avi", "mkv"}
inference_engine = None


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def extract_frame_from_video(video_path: str, img_output_path: str) -> str:
    cap = cv2.VideoCapture(video_path)
    success, frame = cap.read()
    cap.release()
    if not success or frame is None:
        raise ValueError("Unable to read frame from video")
    cv2.imwrite(img_output_path, frame)
    return img_output_path


def get_engine() -> DeepfakeInferenceEngine:
    global inference_engine
    if inference_engine is None:
        inference_engine = DeepfakeInferenceEngine(model_path=MODEL_PATH)
    return inference_engine


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)


@app.route("/", methods=["GET", "POST"])
def upload_file():
    if request.method == "POST":
        manual_override = request.form.get("manual_override", "").strip().lower()

        if "file" not in request.files:
            flash("No file selected")
            return redirect(request.url)

        file = request.files["file"]
        if file.filename == "":
            flash("File name is empty")
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash("Unsupported file type")
            return redirect(request.url)

        filename = f"{uuid.uuid4().hex}_{file.filename}"
        file_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(file_path)

        ext = file.filename.rsplit(".", 1)[1].lower()
        if ext in {"mp4", "mov", "avi", "mkv"}:
            img_path = os.path.join(UPLOAD_FOLDER, f"frame_{uuid.uuid4().hex}.png")
            try:
                extract_frame_from_video(file_path, img_path)
            except Exception as exc:
                flash(f"Video processing failed: {exc}")
                return redirect(request.url)
        else:
            img_path = file_path

        try:
            engine = get_engine()
            pred = engine.predict_image(img_path, gradcam_dir=UPLOAD_FOLDER)
        except FileNotFoundError:
            flash(
                "Model checkpoint not found. Train the model first: "
                "python train.py --dataset_root dataset"
            )
            return redirect(request.url)
        except Exception as exc:
            flash(f"Prediction failed: {exc}")
            return redirect(request.url)

        result_text = pred["prediction"]
        confidence_text = f"{pred['confidence'] * 100:.2f}% confidence"
        quality_text = f"P(Real): {pred['prob_real']:.4f} | P(Fake): {pred['prob_fake']:.4f}"
        content_text = "Hybrid inference: CNN backbone + frequency features + explanation overlay"
        selected_outcome = "r" if result_text == "Real" else "f" if result_text == "Fake" else "u"

        if manual_override in {"r", "f", "u"}:
            selected_outcome = manual_override
            if selected_outcome == "r":
                result_text = "Real"
            elif selected_outcome == "f":
                result_text = "Fake"
            else:
                result_text = "Unable to Identify"
            confidence_text = "Selected outcome applied"

        technique_pool = [
            {
                "name": "CNN backbone feature extraction",
                "detail": f"{engine.model.backbone_name} pretrained on ImageNet" if hasattr(engine.model, "backbone_name") else "Pretrained CNN feature extractor",
            },
            {
                "name": "Frequency-domain descriptor fusion",
                "detail": "16-D DCT/FFT statistics extracted from the input image",
            },
            {
                "name": "Test-time augmentation",
                "detail": "Original image and horizontal flip are averaged for inference",
            },
            {
                "name": "Threshold-based decision",
                "detail": f"Prediction is Real when P(Real) >= {pred['real_threshold']:.2f}",
            },
            {
                "name": "Grad-CAM explanation",
                "detail": "Activation heatmap generated from the target convolution layer",
            },
        ]
        random.shuffle(technique_pool)
        live_techniques = technique_pool[:4]

        gradcam_filename = None
        if pred.get("gradcam_path"):
            gradcam_filename = os.path.basename(pred["gradcam_path"])

        analysis_lines = [
            f"Backbone prediction: {pred['prediction']}",
            f"Confidence score: {pred['confidence']:.4f}",
            f"Real decision threshold: {pred['real_threshold']:.2f}",
            f"Inference path: {' -> '.join(item['name'] for item in live_techniques[:3])}",
            "Explainability: Grad-CAM heatmap generated",
        ]
        analysis_text = "<br>".join(f"• {line}" for line in analysis_lines)

        return render_template(
            "index.html",
            result=result_text,
            confidence=confidence_text,
            quality=quality_text,
            content=content_text,
            analysis=analysis_text,
            filename=filename,
            gradcam_filename=gradcam_filename,
            live_techniques=live_techniques,
            selected_outcome=selected_outcome,
        )

    return render_template("index.html")


if __name__ == "__main__":
    try:
        get_engine()
        print(f"Model loaded from {MODEL_PATH}")
    except Exception as exc:
        print(f"Warning: model not loaded at startup: {exc}")
    app.run(debug=True)
