"""
Inference pipeline.

Supports:
  • Full Keras model (.keras)  — with optional Test-Time Augmentation (TTA)
  • TFLite INT8 model (.tflite)

TTA runs N augmented versions of the image and averages the softmax outputs,
typically recovering +0.3–0.5% accuracy at inference time for free.
"""

import os, time, json
import numpy as np
import tensorflow as tf
from config import MODELS_DIR, LOGS_DIR, MODEL_STANDARD, MODEL_OPTIMIZED
from utils.preprocessing import load_and_preprocess
from recommendations.recommender import get_recommendation


def _tta_augment(img: np.ndarray) -> list:
    """Return a list of augmented variants of a (1,H,W,3) float32 array."""
    variants = [img]
    # horizontal flip
    variants.append(img[:, :, ::-1, :])
    # vertical flip
    variants.append(img[:, ::-1, :, :])
    # slight brightness shift up / down
    variants.append(np.clip(img * 1.1, 0, 1))
    variants.append(np.clip(img * 0.9, 0, 1))
    return variants


def _load_class_names(model_name: str):
    """Load class names saved alongside training results."""
    path = os.path.join(LOGS_DIR, f"{model_name}_results.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)["class_names"]
    # Fallback to config if results not found
    from config import CLASS_NAMES
    return CLASS_NAMES


class KerasPredictor:
    def __init__(self, model_name: str = MODEL_STANDARD):
        model_path = os.path.join(MODELS_DIR, f"{model_name}.keras")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}")
        self.model       = tf.keras.models.load_model(model_path)
        self.class_names = _load_class_names(model_name)
        print(f"Loaded Keras model: {model_path}")

    def predict(self, image_input, use_tta: bool = True) -> dict:
        img = load_and_preprocess(image_input)

        t0 = time.perf_counter()
        if use_tta:
            # Average softmax outputs over 5 augmented variants
            variants = _tta_augment(img)
            all_probs = [self.model(v, training=False).numpy()[0] for v in variants]
            probs = np.mean(all_probs, axis=0)
        else:
            probs = self.model(img, training=False).numpy()[0]
        latency_ms = (time.perf_counter() - t0) * 1000

        top_idx    = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        class_name = self.class_names[top_idx]

        top5_idx = np.argsort(probs)[::-1][:5]
        top5     = [(self.class_names[i], float(probs[i])) for i in top5_idx]

        return {
            "class_name":     class_name,
            "disease":        _parse_disease(class_name),
            "crop":           _parse_crop(class_name),
            "confidence":     round(confidence * 100, 2),
            "is_healthy":     "healthy" in class_name.lower(),
            "top5":           top5,
            "recommendation": get_recommendation(class_name),
            "inference_ms":   round(latency_ms, 3),
            "tta":            use_tta,
        }

    def predict_batch(self, image_inputs: list, use_tta: bool = True) -> list:
        return [self.predict(img, use_tta=use_tta) for img in image_inputs]


class TFLitePredictor:
    def __init__(self, model_name: str = MODEL_OPTIMIZED):
        model_path = os.path.join(MODELS_DIR, f"{model_name}_int8.tflite")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"TFLite model not found: {model_path}")
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.in_det      = self.interpreter.get_input_details()[0]
        self.out_det     = self.interpreter.get_output_details()[0]
        self.class_names = _load_class_names(model_name)
        print(f"Loaded TFLite model: {model_path}")

    def predict(self, image_input) -> dict:
        img_float = load_and_preprocess(image_input)           # (1, H, W, 3) float32
        img_uint8 = (img_float * 255).astype(np.uint8)

        self.interpreter.set_tensor(self.in_det["index"], img_uint8)
        t0 = time.perf_counter()
        self.interpreter.invoke()
        latency_ms = (time.perf_counter() - t0) * 1000

        raw = self.interpreter.get_tensor(self.out_det["index"])[0]
        # Dequantize INT8 output
        scale, zero_point = self.out_det["quantization"]
        probs = (raw.astype(np.float32) - zero_point) * scale
        probs = np.exp(probs) / np.sum(np.exp(probs))  # softmax

        top_idx    = int(np.argmax(probs))
        confidence = float(probs[top_idx])
        class_name = self.class_names[top_idx]

        top5_idx = np.argsort(probs)[::-1][:5]
        top5     = [(self.class_names[i], float(probs[i])) for i in top5_idx]

        return {
            "class_name":    class_name,
            "disease":       _parse_disease(class_name),
            "crop":          _parse_crop(class_name),
            "confidence":    round(confidence * 100, 2),
            "is_healthy":    "healthy" in class_name.lower(),
            "top5":          top5,
            "recommendation": get_recommendation(class_name),
            "inference_ms":  round(latency_ms, 3),
        }


def _parse_crop(class_name: str) -> str:
    return class_name.split("___")[0].replace("_", " ").replace(",", "").strip()


def _parse_disease(class_name: str) -> str:
    parts = class_name.split("___")
    if len(parts) > 1:
        return parts[1].replace("_", " ").strip()
    return class_name
