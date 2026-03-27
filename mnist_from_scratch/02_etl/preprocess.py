"""
preprocess.py — Transform raw MNIST arrays into training-ready tensors.

Takes the raw uint8 images (0–255) and integer labels (0–9) produced by
01_data.loader and converts them into:
  • Normalised, flattened float32 images  (N, 784)   in [0, 1]
  • One-hot encoded labels                (N, 10)    float32
  • Train / validation / test splits

Usage:
    python -m 02_etl.preprocess
"""

import importlib
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Import the data loader from sibling package 01_data.
# Because "01_data" starts with a digit, we can't write a normal import
# statement (Python identifiers can't start with numbers). Instead we use
# importlib.import_module which accepts any valid module name string.
# ---------------------------------------------------------------------------
_loader = importlib.import_module("01_data.loader")
load_mnist = _loader.load_mnist


# =========================================================================
# Individual transforms
# =========================================================================

def normalise(images):
    """
    Scale pixel values from [0, 255] uint8 to [0.0, 1.0] float32 and
    flatten each 28×28 image into a 784-element vector.

    Parameters
    ----------
    images : ndarray, shape (N, 28, 28), dtype uint8
        Raw pixel arrays straight from the loader.

    Returns
    -------
    ndarray, shape (N, 784), dtype float32
        Flattened and normalised image vectors.

    Why normalise?
    - Keeps all input values in a small, consistent range.
    - Prevents large pixel values (like 255) from producing huge gradients
      that make training unstable.
    - Speeds up convergence because the optimiser doesn't have to "zoom in"
      from a [0, 255] scale down to the weight scale (~0.01).
    """
    # Number of images in the batch
    n = images.shape[0]

    # Cast to float32 FIRST, then divide. Integer division would truncate
    # everything to 0 or 1 since 0/255 = 0 and 255/255 = 1 in int math.
    # Reshaping (N, 28, 28) → (N, 784) in the same step saves memory.
    normalised = images.reshape(n, -1).astype(np.float32) / 255.0

    return normalised


def flatten(images):
    """
    Reshape images from (N, 28, 28) to (N, 784) without changing dtype.

    Useful when you want the flat layout but haven't normalised yet
    (e.g., for visualisation of raw pixel values).

    Parameters
    ----------
    images : ndarray, shape (N, 28, 28)

    Returns
    -------
    ndarray, shape (N, 784)
    """
    n = images.shape[0]

    # -1 tells numpy to compute 28*28 = 784 automatically
    return images.reshape(n, -1)


def one_hot_encode(labels, num_classes=10):
    """
    Convert integer class labels into one-hot row vectors.

    Example: label 3 → [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]

    Parameters
    ----------
    labels : ndarray, shape (N,), dtype uint8
        Integer labels in [0, num_classes).
    num_classes : int
        Total number of classes (10 for MNIST digits 0–9).

    Returns
    -------
    ndarray, shape (N, num_classes), dtype float32
        Each row is a probability vector with a single 1.0.

    Why one-hot?
    - Cross-entropy loss compares the network's output probability
      distribution against the "true" distribution. A one-hot vector IS
      that true distribution: 100 % on the correct class, 0 % elsewhere.
    - Without one-hot, you'd need special index-based loss functions.
      One-hot keeps the math clean and vectorised.
    """
    n = labels.shape[0]

    # Start with all zeros — shape (N, 10)
    one_hot = np.zeros((n, num_classes), dtype=np.float32)

    # Use fancy indexing to set exactly one element per row to 1.0.
    # np.arange(n) gives row indices [0, 1, 2, …, N-1],
    # labels gives the column index for each row.
    one_hot[np.arange(n), labels] = 1.0

    return one_hot


def train_val_split(images, labels, val_fraction=0.1, seed=42):
    """
    Split a dataset into training and validation subsets.

    Parameters
    ----------
    images : ndarray, shape (N, D)
        Feature matrix (already normalised and flattened).
    labels : ndarray, shape (N, C) or (N,)
        Labels (one-hot or integer).
    val_fraction : float
        Fraction of the data to hold out for validation (default 10 %).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    train_images, val_images, train_labels, val_labels

    Why split?
    - The validation set lets us detect overfitting DURING training.
    - We NEVER train on validation data — it simulates "unseen" examples.
    - The test set stays completely untouched until final evaluation.

    Why shuffle?
    - MNIST images are stored in order (all 0s, then all 1s, …).
    - Without shuffling, the validation set would contain only the last
      few digit classes, giving a misleading accuracy estimate.
    """
    n = images.shape[0]
    val_size = int(n * val_fraction)

    # Create a reproducible random number generator (no global state mutation)
    rng = np.random.default_rng(seed)

    # Generate a random permutation of indices [0, 1, …, N-1]
    indices = rng.permutation(n)

    # First val_size indices go to validation, the rest to training
    val_idx = indices[:val_size]
    train_idx = indices[val_size:]

    # Fancy-index into images and labels to create the split
    train_images = images[train_idx]
    val_images = images[val_idx]
    train_labels = labels[train_idx]
    val_labels = labels[val_idx]

    return train_images, val_images, train_labels, val_labels


# =========================================================================
# Orchestrator — one call to get everything ready for training
# =========================================================================

def prepare_mnist(data_dir=None):
    """
    End-to-end preprocessing pipeline for MNIST.

    1. Load raw data from disk      (via 01_data.loader.load_mnist)
    2. Normalise & flatten images   (uint8 → float32, [0,1], 784-dim)
    3. One-hot encode labels        (int → 10-dim probability vector)
    4. Split training data           (90 % train / 10 % validation)
    5. Return everything in a dict

    Parameters
    ----------
    data_dir : str, optional
        Path to the directory containing the four .gz files.
        Defaults to 01_data/raw/ (same default as load_mnist).

    Returns
    -------
    dict with keys:
        'train_images'  : ndarray (54000, 784)  float32
        'train_labels'  : ndarray (54000, 10)   float32
        'val_images'    : ndarray (6000, 784)   float32
        'val_labels'    : ndarray (6000, 10)    float32
        'test_images'   : ndarray (10000, 784)  float32
        'test_labels'   : ndarray (10000, 10)   float32
    """
    # ---- Step 1: Load raw data from binary files ----
    raw = load_mnist(data_dir)

    # ---- Step 2: Normalise images (uint8 → float32, flatten to 784) ----
    # Training images: (60000, 28, 28) → (60000, 784) float32 in [0, 1]
    train_images = normalise(raw["train_images"])

    # Test images: same transform, independently
    # IMPORTANT: we do NOT fit any statistics on test data (no data leakage)
    test_images = normalise(raw["test_images"])

    # ---- Step 3: One-hot encode labels ----
    # (60000,) uint8 → (60000, 10) float32
    train_labels = one_hot_encode(raw["train_labels"])
    test_labels = one_hot_encode(raw["test_labels"])

    # ---- Step 4: Split training data into train + validation ----
    # 54000 train + 6000 validation (default 10 % held out)
    train_images, val_images, train_labels, val_labels = train_val_split(
        train_images, train_labels, val_fraction=0.1, seed=42
    )

    # ---- Summary ----
    print("\n── Preprocessing complete ──")
    print(f"  Train:      {train_images.shape[0]:>6,} samples  "
          f"images {train_images.shape}  labels {train_labels.shape}")
    print(f"  Validation: {val_images.shape[0]:>6,} samples  "
          f"images {val_images.shape}  labels {val_labels.shape}")
    print(f"  Test:       {test_images.shape[0]:>6,} samples  "
          f"images {test_images.shape}  labels {test_labels.shape}")
    print(f"  dtype: {train_images.dtype}  |  "
          f"pixel range: [{train_images.min():.1f}, {train_images.max():.1f}]")

    return {
        "train_images": train_images,
        "train_labels": train_labels,
        "val_images": val_images,
        "val_labels": val_labels,
        "test_images": test_images,
        "test_labels": test_labels,
    }


# =========================================================================
# Entrypoint — lets you run:  python -m 02_etl.preprocess
# =========================================================================

if __name__ == "__main__":
    # Run the full pipeline and print a demonstration
    data = prepare_mnist()

    print("\n── Quick sanity checks ──")

    # Verify shapes
    print(f"\n  train_images shape : {data['train_images'].shape}")
    print(f"  train_labels shape : {data['train_labels'].shape}")
    print(f"  val_images shape   : {data['val_images'].shape}")
    print(f"  val_labels shape   : {data['val_labels'].shape}")
    print(f"  test_images shape  : {data['test_images'].shape}")
    print(f"  test_labels shape  : {data['test_labels'].shape}")

    # Verify normalisation range
    print(f"\n  Pixel value range  : "
          f"[{data['train_images'].min():.4f}, "
          f"{data['train_images'].max():.4f}]")

    # Show what a one-hot label looks like
    # Find which class the first training sample belongs to
    first_label = data["train_labels"][0]
    class_idx = np.argmax(first_label)
    print(f"\n  First training label (one-hot): {first_label}")
    print(f"  Decoded class: {class_idx}")

    # Verify no data leakage: train and val should have different sizes
    print(f"\n  Train size ({data['train_images'].shape[0]}) + "
          f"Val size ({data['val_images'].shape[0]}) = "
          f"{data['train_images'].shape[0] + data['val_images'].shape[0]}  "
          f"(should be 60,000)")
