"""Single-image preprocessing helpers used by the inference pipeline."""

import numpy as np
import tensorflow as tf
from PIL import Image
from config import IMAGE_SIZE


def load_and_preprocess(image_input) -> np.ndarray:
    """
    Accept a file path (str), PIL Image, or raw numpy array.
    Returns a float32 array of shape (1, H, W, 3) normalised to [0, 1].
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("RGB")
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input.astype(np.uint8)).convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")

    img = img.resize(IMAGE_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def preprocess_batch(paths: list) -> np.ndarray:
    """Preprocess a list of image paths into a batched numpy array."""
    return np.concatenate([load_and_preprocess(p) for p in paths], axis=0)
