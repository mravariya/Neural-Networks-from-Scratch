"""
download.py — Download the raw MNIST dataset files from the web.

This script fetches the four gzipped binary files that make up the MNIST
handwritten-digit dataset and saves them into 01_data/raw/.

Usage:
    python -m 01_data.download
"""

import os
import sys
import requests  # the ONE external HTTP library we allow

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Base URL for the MNIST mirror hosted by Meta / PyTorch's OSSCI bucket.
# Each file is a gzip-compressed IDX binary (we'll parse them in loader.py).
BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"

# The four files that together constitute the full MNIST dataset:
#   • train-images  →  60 000 training images  (28×28 grayscale)
#   • train-labels  →  60 000 training labels   (digits 0-9)
#   • t10k-images   →  10 000 test images
#   • t10k-labels   →  10 000 test labels
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]

# Where to save the downloaded files, relative to THIS file's directory.
# os.path.dirname(__file__) gives us ".../01_data/", so we append "raw".
RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")


# ---------------------------------------------------------------------------
# Helper: human-readable file sizes
# ---------------------------------------------------------------------------

def _format_bytes(num_bytes):
    """Convert a byte count into a friendly string like '11.5 MB'."""
    # Walk through SI-ish units until the number is small enough to read.
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"


# ---------------------------------------------------------------------------
# Core download logic
# ---------------------------------------------------------------------------

def _download_file(url, dest_path):
    """
    Stream-download a single file from *url* and write it to *dest_path*.

    We use requests with stream=True so we never hold the entire file in
    memory at once — important for large files and for showing a progress bar.
    """
    # Start the request but DON'T download the body yet (stream=True).
    response = requests.get(url, stream=True, timeout=30)

    # Raise an exception if the server returned an error (4xx / 5xx).
    response.raise_for_status()

    # The server tells us how big the file is via Content-Length header.
    # We'll use this to show a percentage-based progress bar.
    total_size = int(response.headers.get("content-length", 0))

    # Track how many bytes we've written so far.
    downloaded = 0

    # Chunk size: 8 KB is a reasonable balance between progress-bar
    # granularity and system-call overhead.
    chunk_size = 8192

    # Open the destination file in *binary write* mode — the data is
    # gzipped bytes, NOT text.
    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=chunk_size):
            # iter_content can yield empty chunks when keep-alive fires;
            # skip them to avoid pointless writes.
            if not chunk:
                continue

            f.write(chunk)
            downloaded += len(chunk)

            # --- progress bar ---
            if total_size > 0:
                # Calculate percentage and build a simple ASCII bar.
                pct = downloaded / total_size
                bar_len = 40
                filled = int(bar_len * pct)
                bar = "█" * filled + "░" * (bar_len - filled)
                # \r moves the cursor back to the start of the line so
                # we overwrite the previous bar — gives an "animation".
                sys.stdout.write(
                    f"\r  [{bar}] {pct:6.1%}  "
                    f"{_format_bytes(downloaded)} / {_format_bytes(total_size)}"
                )
                sys.stdout.flush()

    # Print a newline so the next print starts on a fresh line.
    print()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def download_mnist(dest_dir=None):
    """
    Download all four MNIST .gz files into *dest_dir* (default: 01_data/raw/).

    Files that already exist on disk are skipped, so it's safe to call this
    function more than once — it's *idempotent*.
    """
    # Fall back to the default raw directory if the caller didn't specify one.
    if dest_dir is None:
        dest_dir = RAW_DIR

    # Create the target folder (and any parents) if it doesn't exist yet.
    # exist_ok=True means "don't crash if the folder is already there".
    os.makedirs(dest_dir, exist_ok=True)

    print(f"MNIST download directory: {dest_dir}\n")

    for filename in FILES:
        dest_path = os.path.join(dest_dir, filename)

        # ---- Skip already-downloaded files ----
        if os.path.exists(dest_path):
            size_str = _format_bytes(os.path.getsize(dest_path))
            print(f"✓ {filename} already exists ({size_str}) — skipping")
            continue

        # ---- Download the file ----
        url = BASE_URL + filename
        print(f"↓ Downloading {filename} …")
        print(f"  URL: {url}")

        try:
            _download_file(url, dest_path)
            size_str = _format_bytes(os.path.getsize(dest_path))
            print(f"  ✓ Saved ({size_str})")
        except requests.exceptions.RequestException as e:
            # Network errors, timeouts, HTTP errors, etc.
            print(f"  ✗ FAILED: {e}")
            # Clean up a partial download so the next run retries.
            if os.path.exists(dest_path):
                os.remove(dest_path)
            continue

        print()

    print("\nDone! All files are in:", dest_dir)


# ---------------------------------------------------------------------------
# Entrypoint — lets you run:  python -m 01_data.download
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    download_mnist()
