# `loader.py` — Parsing MNIST Binary Files into Numpy Arrays

## What this file does

This module reads the four gzip-compressed IDX binary files (downloaded by `download.py`) and converts them into numpy arrays that the rest of our neural network code can work with. It handles decompression, binary header parsing, and reshaping the raw bytes into properly dimensioned arrays: `(60000, 28, 28)` for images and `(60000,)` for labels.

---

## Key concepts

| Concept | Why it matters |
|---|---|
| **IDX file format** | A simple binary format invented by Yann LeCun specifically for storing arrays of numbers. Understanding it teaches you how binary file formats work in general. |
| **Big-endian byte order** | Multi-byte numbers can be stored with the *most* significant byte first (big-endian) or *least* significant byte first (little-endian). IDX uses big-endian. |
| **`struct.unpack`** | Python's tool for interpreting raw bytes as numbers. Think of it as a decoder ring for binary data. |
| **`gzip` module** | Python stdlib module that transparently decompresses `.gz` files while reading. We never need to decompress to disk. |
| **`np.frombuffer`** | Converts raw bytes directly into a numpy array without copying — extremely fast. |
| **Array reshaping** | Turning a flat 1-D array of pixels into a 3-D array of images (N × 28 × 28). No data is copied; only the "view" changes. |

---

## The IDX binary format in detail

Think of the IDX format like a shipping label on a box:

```
┌────────────────────────────────────────────────────┐
│  HEADER (the "shipping label")                     │
│  ┌──────────────────────────────────────────────┐  │
│  │ Bytes 0–3: Magic number                      │  │
│  │   Byte 0: 0x00 (always zero)                 │  │
│  │   Byte 1: 0x00 (always zero)                 │  │
│  │   Byte 2: 0x08 (data type = unsigned byte)   │  │
│  │   Byte 3: 0x03 (number of dimensions = 3)    │  │
│  ├──────────────────────────────────────────────┤  │
│  │ Bytes 4–7:   Dimension 0 size (e.g. 60000)   │  │
│  │ Bytes 8–11:  Dimension 1 size (e.g. 28)      │  │
│  │ Bytes 12–15: Dimension 2 size (e.g. 28)      │  │
│  └──────────────────────────────────────────────┘  │
│                                                    │
│  DATA (the "contents of the box")                  │
│  ┌──────────────────────────────────────────────┐  │
│  │ 60000 × 28 × 28 = 47,040,000 bytes           │  │
│  │ (raw pixel values, 0–255, row by row)         │  │
│  └──────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────┘
```

### Magic number breakdown

The magic number `2051` (for images) looks like this in hexadecimal: `0x00000803`.

| Byte position | Hex value | Meaning |
|---|---|---|
| 0 | `0x00` | Always zero |
| 1 | `0x00` | Always zero |
| 2 | `0x08` | Data type: unsigned byte (uint8) |
| 3 | `0x03` | Number of dimensions: 3 |

For the label files, the magic number is `2049` = `0x00000801` — same data type, but only 1 dimension.

### Why big-endian?

When you store the number `60000` (which is `0x0000EA60`) in 4 bytes, there are two conventions:

```
Big-endian:    [00] [00] [EA] [60]   ← most significant byte first
Little-endian: [60] [EA] [00] [00]   ← least significant byte first
```

Big-endian is the "natural" reading order for humans (you read left to right, most significant first) and is also the standard for network protocols (hence its nickname "network byte order"). IDX uses big-endian. Most modern x86 CPUs use little-endian internally, which is why we need `struct.unpack` with the `>` prefix to tell Python "these bytes are big-endian, translate them for me."

---

## Code walkthrough

### Imports

```python
import gzip     # Decompress .gz files on the fly
import os       # File path operations
import struct   # Decode binary data into Python integers

import numpy as np  # Array operations
```

### `load_images()` — step by step

**Step 1: Open the gzipped file**

```python
with gzip.open(filepath, "rb") as f:
```

`gzip.open` wraps the file in a decompression layer. Every `f.read()` call returns *decompressed* bytes. We never create an uncompressed file on disk — the decompression happens in memory as we read.

**Step 2: Read the magic number**

```python
magic = struct.unpack(">I", f.read(4))[0]
```

Let's break this down piece by piece:

- `f.read(4)` — Read exactly 4 bytes from the file.
- `struct.unpack(">I", ...)` — Interpret those 4 bytes as:
  - `>` — big-endian byte order
  - `I` — one unsigned 32-bit integer
- `[0]` — `struct.unpack` always returns a *tuple*, even for a single value. The `[0]` extracts the integer from the tuple.

**Common format codes for `struct.unpack`:**

| Code | Type | Size |
|---|---|---|
| `B` | unsigned byte | 1 byte |
| `H` | unsigned short | 2 bytes |
| `I` | unsigned int | 4 bytes |
| `>` | big-endian prefix | — |
| `<` | little-endian prefix | — |

**Step 3: Read dimension sizes**

```python
num_images = struct.unpack(">I", f.read(4))[0]   # e.g. 60000
num_rows   = struct.unpack(">I", f.read(4))[0]   # 28
num_cols   = struct.unpack(">I", f.read(4))[0]   # 28
```

After the magic number, each dimension gets its own 4-byte big-endian integer. For images there are 3 dimensions; for labels there's just 1.

**Step 4: Read all pixel data at once**

```python
raw_data = f.read()
images = np.frombuffer(raw_data, dtype=np.uint8)
```

`f.read()` with no argument reads *everything remaining* in the file. `np.frombuffer` interprets the raw bytes as a flat array of unsigned 8-bit integers — no loops, no Python-level iteration. This is **fast** because it's a single C-level memory copy.

At this point, `images.shape` is `(47040000,)` — a flat 1-D array.

**Step 5: Reshape into (N, 28, 28)**

```python
images = images.reshape(num_images, num_rows, num_cols)
```

`reshape` doesn't copy data. It just changes how numpy *indexes* into the same block of memory. After this, `images[0]` gives us the first 28×28 image, `images[1]` the second, and so on.

**Expected shapes at each step:**

| Step | Shape | Total elements |
|---|---|---|
| After `np.frombuffer` | `(47040000,)` | 47,040,000 |
| After `reshape` | `(60000, 28, 28)` | 47,040,000 |
| Single image `images[0]` | `(28, 28)` | 784 |

### `load_labels()` — same pattern, simpler

The label loader follows the exact same pattern but with fewer dimensions:

```python
magic = struct.unpack(">I", f.read(4))[0]    # Expect 2049
num_labels = struct.unpack(">I", f.read(4))[0]
raw_data = f.read()
labels = np.frombuffer(raw_data, dtype=np.uint8)
```

No reshape needed — labels are already 1-D. Each byte is a digit 0–9.

### `load_mnist()` — the convenience wrapper

This function ties everything together:

1. Builds file paths for all four `.gz` files.
2. Checks that every file exists (gives a helpful error if not).
3. Calls `load_images()` and `load_labels()` for both train and test sets.
4. Asserts that the number of images matches the number of labels.
5. Returns a clean dictionary:

```python
{
    "train_images": ndarray(60000, 28, 28),   # uint8
    "train_labels": ndarray(60000,),           # uint8
    "test_images":  ndarray(10000, 28, 28),    # uint8
    "test_labels":  ndarray(10000,),            # uint8
}
```

### The ASCII art preview

When you run `python -m 01_data.loader`, the `__main__` block renders the first digit as ASCII art:

```python
ascii_chars = " .:-=+*#%@"
for row in first_image:
    for pixel in row:
        idx = int(pixel / 255 * (len(ascii_chars) - 1))
        line += ascii_chars[idx]
```

This maps pixel brightness (0 = black, 255 = white) to characters of increasing "visual density." A pixel value of 0 maps to a space (empty), while 255 maps to `@` (dense). The result is a recognizable digit printed right in your terminal — a quick sanity check that the data loaded correctly.

---

## Common mistakes

### 1. Forgetting the big-endian prefix

```python
# WRONG — uses your CPU's native byte order (probably little-endian)
magic = struct.unpack("I", f.read(4))[0]

# RIGHT — explicitly specify big-endian with ">"
magic = struct.unpack(">I", f.read(4))[0]
```

On a little-endian machine (most x86/ARM CPUs), omitting `>` would read `0x00000803` as `0x03080000` = 50,856,960 instead of 2051. Your magic number check would fail with a confusing error.

### 2. Not reading the right number of header bytes

```python
# WRONG — tries to read pixel data starting at byte 4
f.read(4)      # magic number
raw_data = f.read()  # oops, this includes the dimension sizes!

# RIGHT — read ALL header fields before the pixel data
f.read(4)  # magic number
f.read(4)  # num_images
f.read(4)  # num_rows
f.read(4)  # num_cols
raw_data = f.read()  # NOW this is pure pixel data
```

If you skip the dimension reads, your "pixel data" will start with 12 extra bytes (the three dimension sizes), and your reshape will fail because the element count won't match.

### 3. Using `np.fromfile` instead of `np.frombuffer` with gzip

```python
# WRONG — np.fromfile expects a real file descriptor, not a gzip wrapper
with gzip.open(path, "rb") as f:
    data = np.fromfile(f, dtype=np.uint8)  # TypeError or wrong data!

# RIGHT — read bytes first, then convert
with gzip.open(path, "rb") as f:
    raw = f.read()
    data = np.frombuffer(raw, dtype=np.uint8)
```

`np.fromfile` tries to use low-level C file I/O which doesn't work with Python's gzip wrapper. Always `f.read()` into bytes first, then use `np.frombuffer`.

---

## Try this

1. **Load a single image and display it with matplotlib.**
   ```python
   import matplotlib.pyplot as plt
   data = load_mnist()
   plt.imshow(data["train_images"][0], cmap="gray")
   plt.title(f"Label: {data['train_labels'][0]}")
   plt.show()
   ```

2. **Count how many of each digit appear in the training set.** Use `np.bincount(data["train_labels"])` and see if the classes are balanced. (Spoiler: they're roughly balanced but not perfectly.)

3. **Write a `save_idx` function** that does the reverse — takes a numpy array and writes it back out as an IDX binary file. You'll need `struct.pack(">I", ...)` to write big-endian integers. This solidifies your understanding of the format.

4. **Benchmark `np.frombuffer` vs a Python loop.** Try loading pixels one-by-one in a Python for-loop and compare the wall-clock time against the `np.frombuffer` approach. You'll see why we use numpy for everything.
