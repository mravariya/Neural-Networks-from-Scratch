"""
loader.py — Parse the raw MNIST IDX binary files into numpy arrays.

The IDX file format is a simple binary layout invented by Yann LeCun for
storing multi-dimensional arrays of unsigned bytes (or other types). This
module reads the gzipped IDX files produced by download.py and returns
clean numpy arrays ready for training.

Usage:
    python -m 01_data.loader
"""

import gzip
import os
import struct

import numpy as np

# ---------------------------------------------------------------------------
# Directory where the raw .gz files live (written by download.py)
# ---------------------------------------------------------------------------

RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")


# ---------------------------------------------------------------------------
# IDX format primer (needed to understand the code below)
# ---------------------------------------------------------------------------
#
# Every IDX file starts with a 4-byte "magic number":
#
#   Byte 0: always 0x00
#   Byte 1: always 0x00
#   Byte 2: data type  (0x08 = unsigned byte, which is all MNIST uses)
#   Byte 3: number of dimensions (1 for labels, 3 for images)
#
# After the magic number come N 32-bit big-endian integers, one per
# dimension, giving the size along that axis. Then the raw data follows.
#
# Example — label file (1-D):
#   magic = 0x00000801  →  dtype=uint8, ndim=1
#   dim0  = 60000       →  60,000 labels
#   data  = 60,000 bytes (one byte per label, values 0–9)
#
# Example — image file (3-D):
#   magic = 0x00000803  →  dtype=uint8, ndim=3
#   dim0  = 60000       →  60,000 images
#   dim1  = 28          →  28 rows
#   dim2  = 28          →  28 columns
#   data  = 60000 × 28 × 28 = 47,040,000 bytes
# ---------------------------------------------------------------------------


def load_images(filepath):
    """
    Read an IDX image file (gzipped) and return a numpy array.

    Parameters
    ----------
    filepath : str
        Path to a gzipped IDX file like 'train-images-idx3-ubyte.gz'.

    Returns
    -------
    numpy.ndarray of shape (N, 28, 28), dtype uint8
        Each element is a pixel intensity from 0 (black) to 255 (white).
    """
    # gzip.open works just like open() but transparently decompresses.
    # "rb" = read-binary, which is mandatory for raw byte data.
    with gzip.open(filepath, "rb") as f:

        # --- Read the 4-byte magic number ---
        # struct.unpack(">I", ...) means:
        #   ">"  = big-endian byte order
        #   "I"  = unsigned 32-bit integer
        # The [0] unpacks the single-element tuple that unpack() returns.
        magic = struct.unpack(">I", f.read(4))[0]

        # Sanity check: image files have magic number 2051 (0x00000803).
        # If this fails, the file is corrupted or not an MNIST image file.
        if magic != 2051:
            raise ValueError(
                f"Invalid magic number {magic} in {filepath}. "
                f"Expected 2051 for an image file."
            )

        # --- Read the dimension sizes ---
        # Images have 3 dimensions: (num_images, rows, cols)
        # Each dimension size is a 32-bit big-endian unsigned int.
        num_images = struct.unpack(">I", f.read(4))[0]
        num_rows = struct.unpack(">I", f.read(4))[0]
        num_cols = struct.unpack(">I", f.read(4))[0]

        # --- Read ALL the pixel data in one shot ---
        # After the header, the rest of the file is raw pixel bytes.
        # Reading everything at once is MUCH faster than reading row-by-row.
        raw_data = f.read()

        # Convert the raw bytes into a numpy array.
        # np.frombuffer interprets a bytes object as a flat 1-D array.
        images = np.frombuffer(raw_data, dtype=np.uint8)

        # Reshape from flat (N*28*28,) into (N, 28, 28).
        # -1 tells numpy to infer that dimension automatically.
        images = images.reshape(num_images, num_rows, num_cols)

    # Print shape for a quick sanity check when developing.
    print(f"  Loaded images from {os.path.basename(filepath)}: "
          f"shape={images.shape}, dtype={images.dtype}")

    return images


def load_labels(filepath):
    """
    Read an IDX label file (gzipped) and return a numpy array.

    Parameters
    ----------
    filepath : str
        Path to a gzipped IDX file like 'train-labels-idx1-ubyte.gz'.

    Returns
    -------
    numpy.ndarray of shape (N,), dtype uint8
        Each element is a digit from 0 to 9.
    """
    with gzip.open(filepath, "rb") as f:

        # --- Read the 4-byte magic number ---
        magic = struct.unpack(">I", f.read(4))[0]

        # Label files have magic number 2049 (0x00000801).
        if magic != 2049:
            raise ValueError(
                f"Invalid magic number {magic} in {filepath}. "
                f"Expected 2049 for a label file."
            )

        # --- Read number of labels ---
        # Labels are 1-D so there's only one dimension size.
        num_labels = struct.unpack(">I", f.read(4))[0]

        # --- Read all label bytes at once ---
        raw_data = f.read()

        # Each label is one byte: a digit 0–9.
        labels = np.frombuffer(raw_data, dtype=np.uint8)

    # Sanity check: the number of bytes should match the header.
    if len(labels) != num_labels:
        raise ValueError(
            f"Header says {num_labels} labels but file contains {len(labels)} bytes."
        )

    print(f"  Loaded labels from {os.path.basename(filepath)}: "
          f"shape={labels.shape}, dtype={labels.dtype}, "
          f"unique values={np.unique(labels)}")

    return labels


def load_mnist(data_dir=None):
    """
    Load the full MNIST dataset and return a dict of numpy arrays.

    Parameters
    ----------
    data_dir : str, optional
        Directory containing the four .gz files. Defaults to 01_data/raw/.

    Returns
    -------
    dict with keys:
        'train_images' : ndarray (60000, 28, 28) uint8
        'train_labels' : ndarray (60000,)         uint8
        'test_images'  : ndarray (10000, 28, 28)  uint8
        'test_labels'  : ndarray (10000,)          uint8
    """
    # Default to the raw/ directory next to this file.
    if data_dir is None:
        data_dir = RAW_DIR

    # Build full paths to each of the four files.
    train_img_path = os.path.join(data_dir, "train-images-idx3-ubyte.gz")
    train_lbl_path = os.path.join(data_dir, "train-labels-idx1-ubyte.gz")
    test_img_path = os.path.join(data_dir, "t10k-images-idx3-ubyte.gz")
    test_lbl_path = os.path.join(data_dir, "t10k-labels-idx1-ubyte.gz")

    # Check that all files exist before trying to parse them.
    for path in [train_img_path, train_lbl_path, test_img_path, test_lbl_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing file: {path}\n"
                f"Run  python -m 01_data.download  first to fetch the data."
            )

    print("Loading MNIST dataset …\n")

    # Parse each file using the dedicated loaders above.
    train_images = load_images(train_img_path)
    train_labels = load_labels(train_lbl_path)
    test_images = load_images(test_img_path)
    test_labels = load_labels(test_lbl_path)

    # Final sanity check: images and labels must have matching counts.
    assert train_images.shape[0] == train_labels.shape[0], (
        f"Training set mismatch: {train_images.shape[0]} images vs "
        f"{train_labels.shape[0]} labels"
    )
    assert test_images.shape[0] == test_labels.shape[0], (
        f"Test set mismatch: {test_images.shape[0]} images vs "
        f"{test_labels.shape[0]} labels"
    )

    print(f"\n✓ MNIST loaded successfully!")
    print(f"  Training: {train_images.shape[0]:,} samples")
    print(f"  Test:     {test_images.shape[0]:,} samples")

    return {
        "train_images": train_images,
        "train_labels": train_labels,
        "test_images": test_images,
        "test_labels": test_labels,
    }


# ---------------------------------------------------------------------------
# Entrypoint — lets you run:  python -m 01_data.loader
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Load everything and print a summary.
    data = load_mnist()

    # Show a quick pixel-level peek at the first training image.
    first_image = data["train_images"][0]
    first_label = data["train_labels"][0]

    print(f"\nFirst training image — label: {first_label}")
    print(f"  Shape: {first_image.shape}")
    print(f"  Min pixel: {first_image.min()}, Max pixel: {first_image.max()}")

    # Render a tiny ASCII art version of the digit (fun sanity check).
    # Map pixel values 0–255 to a 10-character brightness ramp.
    ascii_chars = " .:-=+*#%@"
    print("\n  ASCII preview:")
    for row in first_image:
        line = ""
        for pixel in row:
            # Scale 0–255 to index 0–9
            idx = int(pixel / 255 * (len(ascii_chars) - 1))
            line += ascii_chars[idx]
        print(f"  {line}")
