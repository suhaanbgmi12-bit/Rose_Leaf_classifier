"""Predict Rose leaf health (Healthy vs. Unhealthy) on new leaf images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "Models" / "rose_leaf_model.keras"
IMG_SIZE = (160, 160)


def preprocess_image(image_path: str | Path) -> np.ndarray:
    """Load an image, fix EXIF orientation, resize, and normalize to [0, 1]."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_leaf(image_path: str | Path, model_path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    """Run binary classification on a single Rose leaf photograph."""
    model = keras.models.load_model(model_path)
    batch = preprocess_image(image_path)
    prob_unhealthy = float(model.predict(batch, verbose=0)[0][0])

    if prob_unhealthy >= 0.5:
        label = "Unhealthy"
        confidence = prob_unhealthy
    else:
        label = "Healthy"
        confidence = 1.0 - prob_unhealthy

    return {
        "image": str(image_path),
        "predicted_label": label,
        "confidence": round(confidence * 100, 2),
        "prob_healthy": round((1.0 - prob_unhealthy) * 100, 2),
        "prob_unhealthy": round(prob_unhealthy * 100, 2),
        "disclaimer": (
            "This prediction indicates visible leaf condition only and does not "
            "constitute a confirmed plant disease diagnosis."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict Healthy or Unhealthy condition of a Rose leaf image."
    )
    parser.add_argument("image_path", help="Path to the Rose leaf photograph (.jpg/.jpeg/.png)")
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the trained Keras model (.keras)",
    )
    args = parser.parse_args()

    result = predict_leaf(args.image_path, args.model)
    print(f"Image          : {result['image']}")
    print(f"Prediction     : {result['predicted_label']}")
    print(f"Confidence     : {result['confidence']:.2f}%")
    print(f"P(Healthy)     : {result['prob_healthy']:.2f}%")
    print(f"P(Unhealthy)   : {result['prob_unhealthy']:.2f}%")
    print(f"Disclaimer     : {result['disclaimer']}")


if __name__ == "__main__":
    main()
