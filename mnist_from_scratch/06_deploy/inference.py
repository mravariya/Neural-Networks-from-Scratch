"""
inference.py — Single-image prediction pipeline for a trained MNIST network.

Takes a trained NeuralNetwork and a single digit image, runs it through the
forward pass, and returns the predicted class with confidence scores.  Also
provides helpers for loading images from files and displaying predictions
with matplotlib.

Usage:
    python -m 06_deploy.inference
"""

import importlib
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Imports from digit-prefixed sibling packages via importlib
# ---------------------------------------------------------------------------
_network_mod = importlib.import_module("03_network.network")
NeuralNetwork = _network_mod.NeuralNetwork

_preprocess_mod = importlib.import_module("02_etl.preprocess")
normalise = _preprocess_mod.normalise

# Import save_load from this same package (relative import works here
# when run as a module, but we use importlib for consistency)
from .save_load import load_model, DEFAULT_MODEL_PATH


# =========================================================================
# Core prediction function
# =========================================================================

def predict_digit(network, image):
    """
    Run a single image through the network and return the prediction.

    Handles two input formats:
      1. Raw image:     shape (28, 28), dtype uint8, values 0–255
      2. Pre-processed: shape (784,),   dtype float32, values 0.0–1.0

    Parameters
    ----------
    network : NeuralNetwork
        A trained network (weights loaded from disk or just finished training).
    image : ndarray
        Either a (28, 28) uint8 array or a (784,) float32 array.

    Returns
    -------
    predicted_digit : int
        The class with the highest probability (0–9).
    confidence : float
        The probability assigned to the predicted class (0.0–1.0).
    probabilities : ndarray, shape (10,)
        Full probability distribution over all 10 digit classes.
    """
    # --- Detect and handle the input format ---
    image = np.asarray(image)  # ensure it's a numpy array

    if image.ndim == 2 and image.shape == (28, 28):
        # Raw 28×28 image — needs normalisation (flatten + scale to [0, 1])
        # normalise() expects shape (N, 28, 28), so we add a batch dimension
        flat = normalise(image[np.newaxis, :, :])  # (1, 784)
    elif image.ndim == 1 and image.shape[0] == 784:
        # Already flattened — just add the batch dimension
        flat = image[np.newaxis, :].astype(np.float32)  # (1, 784)
        # If values are in 0–255 range, scale them down
        if flat.max() > 1.0:
            flat = flat / 255.0
    else:
        raise ValueError(
            f"Expected image shape (28, 28) or (784,), got {image.shape}. "
            f"Pass a single MNIST digit image."
        )

    # --- Forward pass through the network ---
    # Output shape: (1, 10) — softmax probabilities for one image
    probabilities = network.forward(flat)

    # Remove the batch dimension: (1, 10) → (10,)
    probabilities = probabilities[0]

    # The predicted digit is the class with the highest probability
    predicted_digit = int(np.argmax(probabilities))

    # Confidence is the probability of the predicted class
    confidence = float(probabilities[predicted_digit])

    return predicted_digit, confidence, probabilities


# =========================================================================
# Load and predict from an image file
# =========================================================================

def predict_from_file(network, image_path):
    """
    Load an image file from disk, preprocess it, and predict the digit.

    Handles colour and grayscale images of any size by converting to
    grayscale and resizing to 28×28 using nearest-neighbour interpolation.

    Parameters
    ----------
    network : NeuralNetwork
        A trained network.
    image_path : str
        Path to an image file (PNG, JPEG, etc.).

    Returns
    -------
    predicted_digit : int
    confidence : float
    probabilities : ndarray, shape (10,)
    original_image : ndarray, shape (28, 28)
        The preprocessed image (for display purposes).
    """
    import matplotlib.image as mpimg

    # Load the image — matplotlib reads it as a float array in [0, 1]
    # for PNG or uint8 in [0, 255] for JPEG.
    raw = mpimg.imread(image_path)

    # --- Convert to grayscale if the image has colour channels ---
    if raw.ndim == 3:
        if raw.shape[2] == 4:
            # RGBA — drop the alpha channel first
            raw = raw[:, :, :3]
        # Standard luminance formula: 0.299*R + 0.587*G + 0.114*B
        # This matches human perception (we're most sensitive to green)
        gray = np.dot(raw[:, :, :3], [0.299, 0.587, 0.114])
    else:
        # Already grayscale
        gray = raw.copy()

    # Ensure values are in [0, 255] uint8 range
    if gray.max() <= 1.0:
        gray = (gray * 255).astype(np.uint8)
    else:
        gray = gray.astype(np.uint8)

    # --- Resize to 28×28 using nearest-neighbour interpolation ---
    # We implement this manually to avoid depending on PIL or scipy.
    resized = _resize_nearest(gray, target_h=28, target_w=28)

    # --- Predict ---
    predicted_digit, confidence, probabilities = predict_digit(network, resized)

    return predicted_digit, confidence, probabilities, resized


def _resize_nearest(image, target_h, target_w):
    """
    Resize a 2-D array to (target_h, target_w) using nearest-neighbour
    interpolation.  Pure numpy — no PIL, no scipy.

    Nearest-neighbour simply maps each output pixel to the closest input
    pixel.  It's not the smoothest method, but it preserves sharp edges
    in handwritten digits and is trivial to implement.

    Parameters
    ----------
    image : ndarray, shape (H, W)
    target_h, target_w : int

    Returns
    -------
    ndarray, shape (target_h, target_w), same dtype as input.
    """
    src_h, src_w = image.shape[:2]

    # Compute the row and column indices in the source image that each
    # output pixel maps to.  np.linspace gives evenly spaced points;
    # clipping ensures we never index out of bounds.
    row_indices = np.linspace(0, src_h - 1, target_h).round().astype(int)
    col_indices = np.linspace(0, src_w - 1, target_w).round().astype(int)

    # Use numpy's advanced indexing: row_indices[:, None] broadcasts
    # against col_indices[None, :] to form a (target_h, target_w) grid
    # of source pixel coordinates.
    resized = image[row_indices[:, None], col_indices[None, :]]

    return resized


# =========================================================================
# Visualisation
# =========================================================================

def display_prediction(image, prediction, confidence, probabilities):
    """
    Show the image alongside a bar chart of class probabilities.

    Creates a matplotlib figure with two panels:
      Left:  the digit image with the predicted label as the title
      Right: horizontal bar chart showing P(digit) for all 10 classes

    Parameters
    ----------
    image : ndarray, shape (28, 28) or (784,)
        The digit image to display.
    prediction : int
        The predicted digit (0–9).
    confidence : float
        Confidence score for the prediction (0.0–1.0).
    probabilities : ndarray, shape (10,)
        Full softmax output for all 10 classes.
    """
    import matplotlib.pyplot as plt

    # Reshape to 28×28 if the image was passed in flat form
    if image.ndim == 1:
        image = image.reshape(28, 28)

    # Ensure pixel values are displayable (float in [0, 1] or uint8)
    display_img = image.astype(np.float32)
    if display_img.max() > 1.0:
        display_img = display_img / 255.0

    # --- Create figure with two subplots side by side ---
    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(10, 4),
                                          gridspec_kw={"width_ratios": [1, 2]})

    # Left panel: the digit image
    ax_img.imshow(display_img, cmap="gray_r", interpolation="nearest")
    ax_img.set_title(f"Predicted: {prediction}\nConfidence: {confidence:.1%}",
                     fontsize=14, fontweight="bold")
    ax_img.axis("off")

    # Right panel: horizontal bar chart of probabilities
    digits = np.arange(10)
    colours = ["#2196F3"] * 10  # default blue
    colours[prediction] = "#4CAF50"  # highlight the predicted class in green

    bars = ax_bar.barh(digits, probabilities, color=colours, edgecolor="white",
                       linewidth=0.5)
    ax_bar.set_xlabel("Probability", fontsize=12)
    ax_bar.set_ylabel("Digit", fontsize=12)
    ax_bar.set_yticks(digits)
    ax_bar.set_xlim(0, 1)
    ax_bar.set_title("Class Probabilities", fontsize=14)
    ax_bar.invert_yaxis()  # digit 0 at the top

    # Add probability labels on each bar
    for i, (bar, prob) in enumerate(zip(bars, probabilities)):
        label = f" {prob:.3f}"
        ax_bar.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                    label, va="center", fontsize=9)

    plt.tight_layout()
    plt.show()


# =========================================================================
# Entrypoint — load a saved model and predict on a random test image
# =========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Inference Pipeline — Demo")
    print("=" * 60)

    # --- Load test data ---
    print("\n── Step 1: Load test data ──")
    _loader_mod = importlib.import_module("01_data.loader")
    load_mnist = _loader_mod.load_mnist
    raw_data = load_mnist()
    test_images = raw_data["test_images"]   # (10000, 28, 28) uint8
    test_labels = raw_data["test_labels"]   # (10000,) uint8

    # --- Load the trained model ---
    print("\n── Step 2: Load trained model ──")
    try:
        network = load_model()
    except FileNotFoundError:
        print("  No saved model found. Creating a random (untrained) network.")
        print("  (Predictions will be meaningless — train a model first!)")
        network = NeuralNetwork([784, 128, 64, 10], seed=42)

    # --- Pick a random test image ---
    print("\n── Step 3: Predict on random test images ──")
    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(test_images), size=5, replace=False)

    for idx in sample_indices:
        image = test_images[idx]       # (28, 28) uint8
        true_label = test_labels[idx]  # int

        # Run prediction
        digit, conf, probs = predict_digit(network, image)

        # Show result
        status = "✓" if digit == true_label else "✗"
        print(f"  Image {idx:>5d}: true={true_label}, "
              f"predicted={digit}, confidence={conf:.4f}  {status}")

    # --- Display the last prediction with matplotlib ---
    print(f"\n── Step 4: Display prediction for image {sample_indices[-1]} ──")
    last_image = test_images[sample_indices[-1]]
    digit, conf, probs = predict_digit(network, last_image)
    display_prediction(last_image, digit, conf, probs)

    print("\n✓ Inference pipeline demo complete!")
