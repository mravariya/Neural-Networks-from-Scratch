"""
augment.py — Simple numpy-based data augmentation for MNIST.

Generates new training samples by applying small transformations (shifts,
noise) to existing images. This increases the effective size of the training
set without collecting new data, which helps prevent overfitting.

All functions operate on FLATTENED, NORMALISED images (784,) in [0, 1].
Internally they reshape to (28, 28) when spatial operations are needed,
then flatten back before returning.

Usage:
    python -m 02_etl.augment
"""

import importlib

import numpy as np

# ---------------------------------------------------------------------------
# Import the preprocessing pipeline so the __main__ demo can use it
# ---------------------------------------------------------------------------
_preprocess = importlib.import_module("02_etl.preprocess")
prepare_mnist = _preprocess.prepare_mnist


# =========================================================================
# Individual augmentation transforms
# =========================================================================

def shift_image(image, dx, dy):
    """
    Translate a single image by (dx, dy) pixels, filling exposed edges
    with zeros (black).

    Parameters
    ----------
    image : ndarray, shape (784,), dtype float32
        A single flattened, normalised image.
    dx : int
        Horizontal shift. Positive = shift right, negative = shift left.
    dy : int
        Vertical shift. Positive = shift down, negative = shift up.

    Returns
    -------
    ndarray, shape (784,), dtype float32
        The shifted image, flattened back to 784 elements.

    How it works
    ------------
    np.roll wraps pixels around (what falls off the right reappears on
    the left). After rolling, we zero out the wrapped rows/columns so
    the image looks like it was translated on a black canvas.
    """
    # Reshape from flat (784,) to spatial (28, 28) for 2D operations
    img_2d = image.reshape(28, 28).copy()

    # --- Vertical shift (dy) ---
    if dy != 0:
        # np.roll shifts elements along an axis; axis=0 = rows (vertical)
        img_2d = np.roll(img_2d, dy, axis=0)

        # Zero-fill the rows that "wrapped around" from the other side
        if dy > 0:
            # Shifted down → top rows are garbage (wrapped from bottom)
            img_2d[:dy, :] = 0.0
        else:
            # Shifted up → bottom rows are garbage (wrapped from top)
            img_2d[dy:, :] = 0.0

    # --- Horizontal shift (dx) ---
    if dx != 0:
        # axis=1 = columns (horizontal)
        img_2d = np.roll(img_2d, dx, axis=1)

        # Zero-fill the columns that wrapped around
        if dx > 0:
            # Shifted right → left columns are garbage
            img_2d[:, :dx] = 0.0
        else:
            # Shifted left → right columns are garbage
            img_2d[:, dx:] = 0.0

    # Flatten back to (784,) for consistency with the rest of the pipeline
    return img_2d.reshape(-1)


def add_noise(image, noise_level=0.05):
    """
    Add Gaussian noise to a single image.

    Parameters
    ----------
    image : ndarray, shape (784,), dtype float32
        A flattened, normalised image with values in [0, 1].
    noise_level : float
        Standard deviation of the Gaussian noise. Default 0.05 means most
        noise values fall within ±0.1 (2 sigma), which is subtle but enough
        to regularise.

    Returns
    -------
    ndarray, shape (784,), dtype float32
        The noisy image, clipped to [0, 1].
    """
    # Generate noise from N(0, noise_level²) — same shape as the image
    noise = np.random.randn(*image.shape).astype(np.float32) * noise_level

    # Add noise and clip to valid range [0, 1]
    # Without clipping, some pixels could go negative or above 1,
    # which would confuse the network (it expects [0, 1] inputs).
    noisy = np.clip(image + noise, 0.0, 1.0)

    return noisy


def augment_batch(images, labels, augment_fraction=0.2, seed=42):
    """
    Augment a random subset of the training batch and APPEND the
    augmented samples to the original data.

    Parameters
    ----------
    images : ndarray, shape (N, 784), dtype float32
        Training images (normalised, flattened).
    labels : ndarray, shape (N, C), dtype float32
        Training labels (one-hot encoded). The label for an augmented
        image is the same as its original — shifting a "3" doesn't
        make it a "5".
    augment_fraction : float
        Fraction of the dataset to augment (default 20 %).
        The augmented copies are APPENDED, so the dataset grows by
        this fraction. E.g., 54000 images × 0.2 = 10800 new images,
        total becomes 64800.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    aug_images : ndarray, shape (N + K, 784), dtype float32
    aug_labels : ndarray, shape (N + K, C), dtype float32
        Original data with augmented samples appended at the end.
    """
    rng = np.random.default_rng(seed)

    n = images.shape[0]
    num_augment = int(n * augment_fraction)

    # Randomly select which images to augment (without replacement)
    aug_indices = rng.choice(n, size=num_augment, replace=False)

    # Pre-allocate the array for augmented images
    aug_images = np.empty((num_augment, images.shape[1]), dtype=np.float32)

    for i, idx in enumerate(aug_indices):
        img = images[idx].copy()

        # Randomly choose which augmentation(s) to apply
        # Each augmentation has a 50% chance of being applied,
        # so some images get both, some get one, some get neither.
        apply_shift = rng.random() < 0.5
        apply_noise = rng.random() < 0.5

        if apply_shift:
            # Random shift between -2 and +2 pixels in each direction.
            # Larger shifts would move digits off the edge and lose information.
            dx = rng.integers(-2, 3)  # 3 is exclusive → range is [-2, 2]
            dy = rng.integers(-2, 3)
            img = shift_image(img, dx, dy)

        if apply_noise:
            # Subtle Gaussian noise — enough to regularise but not to obscure
            img = add_noise(img, noise_level=0.05)

        # If neither was applied (25% chance), the image is just a copy.
        # This is fine — it still adds a duplicate which slightly changes
        # the class balance (a mild form of oversampling).
        aug_images[i] = img

    # The labels for augmented images are the same as the originals
    aug_labels = labels[aug_indices]

    # Append augmented samples to the original dataset
    combined_images = np.concatenate([images, aug_images], axis=0)
    combined_labels = np.concatenate([labels, aug_labels], axis=0)

    print(f"\n── Augmentation complete ──")
    print(f"  Original samples:  {n:,}")
    print(f"  Augmented samples: {num_augment:,}")
    print(f"  Total samples:     {combined_images.shape[0]:,}")

    return combined_images, combined_labels


# =========================================================================
# Entrypoint — lets you run:  python -m 02_etl.augment
# =========================================================================

if __name__ == "__main__":
    # Load and preprocess the data first
    data = prepare_mnist()

    train_images = data["train_images"]
    train_labels = data["train_labels"]

    print(f"\nBefore augmentation: {train_images.shape[0]:,} training samples")

    # Augment 20% of the training data
    aug_images, aug_labels = augment_batch(
        train_images, train_labels, augment_fraction=0.2, seed=42
    )

    print(f"After augmentation:  {aug_images.shape[0]:,} training samples")

    # ---- Visual demo: show original vs augmented versions ----
    print("\n── Augmentation demo (first sample) ──")

    # Pick a sample and show the pixel stats before/after transforms
    sample = train_images[0]
    print(f"\n  Original  — min: {sample.min():.4f}, "
          f"max: {sample.max():.4f}, mean: {sample.mean():.4f}")

    # Apply shift
    shifted = shift_image(sample, dx=2, dy=-1)
    print(f"  Shifted   — min: {shifted.min():.4f}, "
          f"max: {shifted.max():.4f}, mean: {shifted.mean():.4f}")

    # Apply noise
    noisy = add_noise(sample, noise_level=0.05)
    print(f"  Noisy     — min: {noisy.min():.4f}, "
          f"max: {noisy.max():.4f}, mean: {noisy.mean():.4f}")

    # Apply both
    both = add_noise(shift_image(sample, dx=1, dy=1), noise_level=0.05)
    print(f"  Both      — min: {both.min():.4f}, "
          f"max: {both.max():.4f}, mean: {both.mean():.4f}")

    # ---- ASCII preview: original vs shifted ----
    ascii_chars = " .:-=+*#%@"
    print("\n  Original image (ASCII):")
    orig_2d = sample.reshape(28, 28)
    for row in orig_2d:
        line = "  "
        for pixel in row:
            idx = int(pixel * (len(ascii_chars) - 1))
            line += ascii_chars[idx]
        print(line)

    print("\n  Shifted image (dx=2, dy=-1) (ASCII):")
    shifted_2d = shifted.reshape(28, 28)
    for row in shifted_2d:
        line = "  "
        for pixel in row:
            idx = int(pixel * (len(ascii_chars) - 1))
            line += ascii_chars[idx]
        print(line)
