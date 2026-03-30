# `save_load.py` — Model Serialisation and Deserialisation

## What this file does

This module saves a trained neural network's parameters (weights and biases) to disk and loads them back into a fresh network for later use. Without serialisation, you'd have to retrain the model every single time you wanted to make predictions — a process that might take minutes or hours.

---

## Key concepts

| Concept | Why it matters |
|---|---|
| **Serialisation** | Turning in-memory objects (numpy arrays) into a byte stream that can be written to a file. The reverse — reading bytes back into objects — is **deserialisation**. |
| **`.npz` format** | Numpy's built-in archive format. It's a ZIP file containing one `.npy` file per array. Each `.npy` file stores the array's dtype, shape, and raw data — everything needed to reconstruct it exactly. |
| **Metadata** | We save `layer_sizes` alongside the weights so the file is self-describing. Without it, you'd need to remember the exact architecture used during training. |
| **`np.savez`** | Writes multiple named arrays into a single `.npz` archive. Call it like `np.savez("file.npz", weights=W, biases=b)` and load with `np.load("file.npz")["weights"]`. |
| **`np.load`** | Returns a lazy `NpzFile` object (dict-like). Arrays aren't read into memory until you access them by key — efficient for large models. |
| **`allow_pickle=False`** | A security flag. Pickle can execute arbitrary Python code on load, so disabling it prevents malicious `.npz` files from running code on your machine. |

---

## Why save `layer_sizes` as metadata?

The weights alone aren't enough to reconstruct a network. Consider these two architectures:

```
Architecture A: [784, 128, 64, 10]   → 3 dense layers
Architecture B: [784, 256, 10]       → 2 dense layers
```

Both are valid MNIST networks, but their weight shapes are completely different. If you saved weights from Architecture A and tried to load them into Architecture B, the shapes would mismatch and the load would fail (or worse, silently corrupt the network).

By storing `layer_sizes = [784, 128, 64, 10]` in the `.npz` file, the `load_model` function can automatically reconstruct the correct architecture without the caller needing to remember it.

---

## The `.npz` archive format

A `.npz` file is just a standard ZIP archive where each entry is a `.npy` file:

```
mnist_model.npz (ZIP archive)
├── layer_sizes.npy    → [784, 128, 64, 10]
├── layer_0_W.npy      → float32 array, shape (784, 128)
├── layer_0_b.npy      → float32 array, shape (1, 128)
├── layer_1_W.npy      → float32 array, shape (128, 64)
├── layer_1_b.npy      → float32 array, shape (1, 64)
├── layer_2_W.npy      → float32 array, shape (64, 10)
└── layer_2_b.npy      → float32 array, shape (1, 10)
```

Each `.npy` file stores:
1. A small header with the array's dtype and shape
2. The raw binary data (the actual numbers, in memory layout order)

You can even unzip a `.npz` file with a regular ZIP tool and inspect the individual `.npy` files.

---

## Code walkthrough

### `save_model()` — writing parameters to disk

**Step 1: Create the output directory**

```python
parent_dir = os.path.dirname(filepath)
if parent_dir:
    os.makedirs(parent_dir, exist_ok=True)
```

`os.makedirs` with `exist_ok=True` creates the full directory tree (like `mkdir -p` in the shell). It won't error if the directory already exists.

**Step 2: Collect arrays into a dictionary**

```python
arrays_to_save = {}
arrays_to_save["layer_sizes"] = np.array(network.layer_sizes, dtype=np.int64)

for i, layer in enumerate(network.layers):
    arrays_to_save[f"layer_{i}_W"] = layer.W
    arrays_to_save[f"layer_{i}_b"] = layer.b
```

We use a consistent naming convention (`layer_0_W`, `layer_0_b`, `layer_1_W`, ...) so that `load_model` can find arrays by index. The `layer_sizes` array is the metadata that describes the overall architecture.

**Step 3: Write to disk**

```python
np.savez(filepath, **arrays_to_save)
```

The `**` unpacks the dictionary into keyword arguments. This is equivalent to writing:
```python
np.savez(filepath, layer_sizes=..., layer_0_W=..., layer_0_b=..., ...)
```

### `load_model()` — restoring parameters from disk

**Step 1: Load the archive**

```python
data = np.load(filepath, allow_pickle=False)
```

This returns a lazy object — arrays aren't loaded into memory until you access them.

**Step 2: Determine the architecture**

```python
if layer_sizes is None:
    layer_sizes = data["layer_sizes"].tolist()
```

`.tolist()` converts the numpy array back to a plain Python list, which is what the `NeuralNetwork` constructor expects.

**Step 3: Create a fresh network and overwrite weights**

```python
network = NeuralNetwork(layer_sizes)

for i in range(num_layers):
    network.layers[i].W = data[f"layer_{i}_W"]
    network.layers[i].b = data[f"layer_{i}_b"]
```

The constructor initialises random weights, but we immediately replace them with the saved values. This two-step process (create then overwrite) is simpler than trying to inject weights during construction.

**Step 4: Validate shapes**

```python
if saved_W.shape != network.layers[i].W.shape:
    raise ValueError(...)
```

This catches mismatches early. Without it, a wrong-shaped weight matrix might silently produce garbage predictions instead of an obvious error.

---

## Common mistakes

### 1. Shape mismatch when loading

```python
# WRONG — saved with [784, 128, 64, 10], loading as [784, 256, 10]
net = load_model("model.npz", layer_sizes=[784, 256, 10])
# ValueError: shape mismatch!

# RIGHT — use the same architecture, or let the file decide
net = load_model("model.npz")  # reads layer_sizes from the file
```

This is the most common error. It happens when you change the architecture after training but try to load old weights. The shape check in `load_model` catches this immediately.

### 2. Wrong layer order

```python
# WRONG — manually assigning weights in the wrong order
network.layers[0].W = data["layer_2_W"]  # layer 2 weights in layer 0!

# RIGHT — use the index-based naming convention
for i in range(num_layers):
    network.layers[i].W = data[f"layer_{i}_W"]
```

Swapping layer weights produces a network that runs without errors but gives completely wrong predictions. The consistent `layer_{i}_W` naming convention prevents this.

### 3. Forgetting `allow_pickle=False`

```python
# RISKY — allows pickle, potential security vulnerability
data = np.load("model.npz", allow_pickle=True)

# SAFE — only loads plain numpy arrays
data = np.load("model.npz", allow_pickle=False)
```

If someone gives you a malicious `.npz` file that contains pickled objects, `allow_pickle=True` could execute arbitrary code on your machine. Always use `False` when you only expect numeric arrays.

### 4. Not creating parent directories

```python
# WRONG — fails if saved_models/ doesn't exist
np.savez("saved_models/model.npz", ...)
# FileNotFoundError!

# RIGHT — create the directory first
os.makedirs("saved_models", exist_ok=True)
np.savez("saved_models/model.npz", ...)
```

---

## Try this

1. **Inspect a saved model.** After saving, use `np.load` interactively to explore the file:
   ```python
   data = np.load("06_deploy/saved_models/mnist_model.npz")
   print(list(data.keys()))           # see all array names
   print(data["layer_sizes"])          # architecture
   print(data["layer_0_W"].shape)      # first layer weight shape
   print(data["layer_0_W"].mean())     # weight statistics
   ```

2. **Try loading with the wrong architecture.** Deliberately pass `layer_sizes=[784, 256, 10]` to `load_model` and observe the `ValueError`. Understanding error messages helps when debugging real issues.

3. **Compare file sizes.** Save the same model with `np.savez` (uncompressed) and `np.savez_compressed`, then compare the file sizes. For MNIST-sized models the difference is small, but for large models compression can save significant disk space.

4. **Build a model versioning system.** Modify `save_model` to include a timestamp and accuracy score in the filename (e.g., `model_2024-01-15_acc97.3.npz`). This lets you keep track of which training run produced which model.
