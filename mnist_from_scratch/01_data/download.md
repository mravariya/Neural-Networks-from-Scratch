# `download.py` — Fetching MNIST from the Internet

## What this file does

This script downloads the four raw MNIST dataset files (gzip-compressed binary) from a public Amazon S3 mirror and saves them to the `01_data/raw/` directory. It shows a progress bar during each download and skips files that already exist on disk, making it safe to run repeatedly.

---

## Key concepts

| Concept | Why it matters |
|---|---|
| **HTTP GET request** | The fundamental way browsers (and our code) ask a web server for a file. We send a GET to a URL; the server streams the bytes back. |
| **Streaming downloads** | Instead of loading the entire file into RAM, we read it in small chunks (8 KB). This keeps memory usage constant no matter how big the file is. |
| **Binary files** | The MNIST data is raw bytes, not human-readable text. We must open files in `"wb"` (write-binary) mode or the OS will corrupt the data by trying to translate newlines. |
| **Gzip compression** | Each file is compressed with gzip to save bandwidth. We save the `.gz` files as-is; `loader.py` will decompress them later when reading. |
| **Idempotency** | "If I run this twice, the same thing happens." We check `os.path.exists()` before downloading so repeated runs don't waste time or bandwidth. |
| **Content-Length header** | The HTTP response header that tells us the total file size *before* we start reading. We use it to calculate the percentage for our progress bar. |

---

## Code walkthrough

### Imports

```python
import os       # File/directory operations (path joining, mkdir, exists)
import sys      # Low-level stdout control for the progress bar
import requests  # Third-party HTTP library — simpler than urllib
```

- **`os`** — We need `os.path.join` to build cross-platform file paths, `os.makedirs` to create directories, and `os.path.exists` to check for already-downloaded files.
- **`sys`** — `sys.stdout.write` + `sys.stdout.flush` lets us overwrite the same terminal line for an animated progress bar (print() always adds a newline, which we don't want here).
- **`requests`** — Python's built-in `urllib` works, but `requests` is universally preferred for its cleaner API. It's the *one* external dependency we allow for HTTP.

### Configuration block

```python
BASE_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"

FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]

RAW_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
```

**Why four files?** MNIST separates images from labels, and training data from test data:

| File | Contains | Count |
|---|---|---|
| `train-images-idx3-ubyte.gz` | 60,000 training images (28×28 pixels) | 60k |
| `train-labels-idx1-ubyte.gz` | 60,000 training labels (0–9) | 60k |
| `t10k-images-idx3-ubyte.gz` | 10,000 test images | 10k |
| `t10k-labels-idx1-ubyte.gz` | 10,000 test labels | 10k |

**`RAW_DIR`**: We build the path relative to *this file's* location using `__file__`, not the current working directory. This means the script works no matter where you `cd` before running it.

### The progress bar helper

```python
def _format_bytes(num_bytes):
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024.0
    return f"{num_bytes:.1f} TB"
```

Think of this like an odometer that switches units. If the number is less than 1024, we display it in the current unit. Otherwise, divide by 1024 and try the next unit up. So 11,520 bytes → 11.3 KB → displayed as "11.3 KB".

### The download engine

```python
def _download_file(url, dest_path):
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()
    total_size = int(response.headers.get("content-length", 0))
    ...
```

**`stream=True`** is the crucial argument. Without it, `requests.get()` downloads the *entire* response into memory before returning. With streaming, it just opens the connection and lets us pull chunks on demand — like a garden hose vs. filling a bucket first.

**`raise_for_status()`** checks the HTTP status code. If the server returned 404 (not found) or 500 (server error), this line throws an exception immediately instead of silently saving an error page as if it were data.

**`timeout=30`** prevents the script from hanging forever if the server doesn't respond.

```python
    with open(dest_path, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            if not chunk:
                continue
            f.write(chunk)
            downloaded += len(chunk)
```

We iterate over 8 KB chunks and write each one to disk. The `if not chunk` guard skips empty keep-alive chunks that the server may send to keep the connection open.

**Progress bar animation:**

```python
            sys.stdout.write(f"\r  [{bar}] {pct:6.1%} ...")
            sys.stdout.flush()
```

`\r` is a *carriage return* — it moves the cursor to the beginning of the current line *without* advancing to the next line. This creates the illusion of an updating progress bar. `flush()` forces the output to appear immediately (Python normally buffers stdout).

### The public API

```python
def download_mnist(dest_dir=None):
    if dest_dir is None:
        dest_dir = RAW_DIR
    os.makedirs(dest_dir, exist_ok=True)
    ...
```

**`os.makedirs(..., exist_ok=True)`** creates the directory *and* all parent directories. The `exist_ok=True` parameter means "don't crash if it already exists." Without it, calling this twice would raise `FileExistsError`.

**Skip logic:**

```python
        if os.path.exists(dest_path):
            print(f"✓ {filename} already exists — skipping")
            continue
```

This is the idempotency guard. `continue` skips to the next iteration of the `for` loop, so we never re-download a file we already have.

**Error handling:**

```python
        except requests.exceptions.RequestException as e:
            print(f"  ✗ FAILED: {e}")
            if os.path.exists(dest_path):
                os.remove(dest_path)
```

If a download fails mid-way, we *delete the partial file*. Why? Because on the next run, `os.path.exists()` would see the partial file and think the download succeeded. Deleting it ensures a clean retry.

---

## Common mistakes

### 1. Opening binary files in text mode
```python
# WRONG — "w" is text mode, will corrupt binary data on Windows
with open(path, "w") as f:
    f.write(chunk)

# RIGHT — "wb" means write-binary
with open(path, "wb") as f:
    f.write(chunk)
```
On Windows, text mode translates `\n` to `\r\n`. For gzip data that happens to contain `0x0A` bytes, this silently corrupts the file. Always use `"wb"` for non-text data.

### 2. Not using `stream=True`
```python
# WRONG — loads entire file into memory before you can process it
response = requests.get(url)

# RIGHT — data stays on the server until you pull chunks
response = requests.get(url, stream=True)
```
For a 10 MB file this doesn't matter much, but it's a bad habit. For a 5 GB file, your process would eat 5 GB of RAM.

### 3. Leaving partial downloads on disk
If you don't clean up after a failed download, the next run will think the file is already downloaded (because it exists) and skip it — but the file is truncated and unusable. Always delete on failure.

---

## Try this

1. **Add a SHA-256 checksum check.** After downloading, compute the file's SHA-256 hash using `hashlib.sha256()` and compare it against a known-good value. This catches corrupted downloads that *don't* trigger an HTTP error.

2. **Swap `requests` for `urllib`.** Replace the `requests.get(stream=True)` call with Python's built-in `urllib.request.urlopen()`. You'll need to read chunks manually with `.read(8192)`. This removes the one external dependency.

3. **Add a `--force` flag.** Use `argparse` to add a `--force` command-line argument that re-downloads files even if they already exist. Useful when a download was corrupted but the file is the right size.
