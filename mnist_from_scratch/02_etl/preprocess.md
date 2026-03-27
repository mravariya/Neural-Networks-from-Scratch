# `preprocess.py` — Turning Raw Bytes into Training-Ready Tensors

## What this file does

This module is the bridge between **raw data** (uint8 pixels, integer labels) and **training-ready data** (normalised float32 vectors, one-hot labels, train/val/test splits). It takes the numpy arrays produced by `01_data.loader` and applies a series of transforms that every neural network needs before it can learn.

The main entry point is `prepare_mnist()`, which orchestrates the entire pipeline in one call and returns a dictionary with six arrays: train/val/test images and labels.

---

## Key concepts

| Concept | Why it matters |
|---|---|
| **Normalisation** | Scaling pixel values from [0, 255] to [0.0, 1.0] so gradients flow smoothly and training converges faster. |
| **Flattening** | Reshaping 28×28 images into 784-element vectors because our fully-connected network expects 1-D input. |
| **One-hot encoding** | Converting integer labels (e.g. `3`) into probability vectors (e.g. `[0,0,0,1,0,0,0,0,0,0]`) so cross-entropy loss works. |
| **Train/validation split** | Holding out a portion of the training data to detect overfitting during training, without touching the test set. |
| **Data leakage** | Accidentally letting information from the validation or test set influence training — the cardinal sin of ML evaluation. |

---

## Why normalise?

Imagine you're training a network where the first layer receives raw pixel values 0–255 and the weights are initialised around ±0.01. The forward pass would produce enormous pre-activation values (255 × 0.01 × 784 inputs ≈ 2000), which would:

1. **Saturate activation functions** — sigmoid/tanh would output values stuck near 0 or 1, with near-zero gradients ("vanishing gradients").
2. **Produce huge gradients** in the loss, causing weight updates that overshoot wildly ("exploding gradients").
3. **Slow convergence** — the optimiser wastes iterations just scaling things down before it can learn meaningful patterns.

By dividing by 255.0, all inputs land in [0, 1], which is the same order of magnitude as the initial weights. This lets the network start learning immediately.

```
Before normalisation:   pixel = 178     →  big activations, unstable training
After normalisation:    pixel = 0.698   →  well-scaled activations, smooth training
```

### Why divide by 255 specifically?

255 is the maximum value a uint8 pixel can have. Dividing by 255 maps the full range [0, 255] → [0.0, 1.0]. Some frameworks normalise to [-1, 1] or use per-channel mean/std normalisation (common for colour images), but for MNIST's single-channel greyscale images, simple [0, 1] scaling works perfectly.

---

## Why one-hot encode?

Cross-entropy loss — the standard loss for classification — is defined as:

```
L = -Σ y_i · log(ŷ_i)
```

where `y` is the **true distribution** and `ŷ` is the **predicted distribution** (softmax output). For a classification problem, the true distribution puts 100% probability on the correct class:

```
Label = 3  →  y = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
                              ↑ 100% on class 3
```

This is exactly what one-hot encoding produces. The loss simplifies to `-log(ŷ_3)` — we only care about the probability the network assigns to the correct class.

### The alternative: sparse labels

Some frameworks accept integer labels directly and use "sparse cross-entropy" internally. We use one-hot because:
- It makes the loss computation fully vectorised (element-wise multiply + sum).
- It's transparent — you can see exactly what the loss function receives.
- It generalises to "soft labels" (label smoothing) with zero code changes.

---

## Code walkthrough

### Imports

```python
import importlib
import numpy as np

_loader = importlib.import_module("01_data.loader")
load_mnist = _loader.load_mnist
```

We use `importlib` because `01_data` starts with a digit, which is not a valid Python identifier. `importlib.import_module("01_data.loader")` works around this limitation.

### `normalise(images)` — the workhorse transform

```python
def normalise(images):
    n = images.shape[0]
    normalised = images.reshape(n, -1).astype(np.float32) / 255.0
    return normalised
```

**Line by line:**

1. `n = images.shape[0]` — Get the batch size (60000 for training, 10000 for test).
2. `images.reshape(n, -1)` — Flatten each 28×28 image into 784 elements. The `-1` tells numpy to compute the second dimension automatically: 28 × 28 = 784.
3. `.astype(np.float32)` — Convert from uint8 (integers 0–255) to float32. This MUST happen before division, because `uint8(178) / 255` in integer arithmetic gives `0`, not `0.698`.
4. `/ 255.0` — Scale to [0, 1]. This is a vectorised operation — numpy divides all 60000 × 784 = 47 million values in one C-level loop, not 47 million Python divisions.

**Shape progression:**

| Step | Shape | dtype |
|---|---|---|
| Input | `(60000, 28, 28)` | uint8 |
| After reshape | `(60000, 784)` | uint8 |
| After astype | `(60000, 784)` | float32 |
| After / 255.0 | `(60000, 784)` | float32 |

### `flatten(images)` — reshape without normalising

```python
def flatten(images):
    n = images.shape[0]
    return images.reshape(n, -1)
```

Same reshape as `normalise()` but keeps the original dtype. Useful when you want flat vectors for visualisation or distance calculations but don't need float scaling.

### `one_hot_encode(labels, num_classes=10)` — fancy indexing trick

```python
def one_hot_encode(labels, num_classes=10):
    n = labels.shape[0]
    one_hot = np.zeros((n, num_classes), dtype=np.float32)
    one_hot[np.arange(n), labels] = 1.0
    return one_hot
```

**The key line is `one_hot[np.arange(n), labels] = 1.0`:**

```
np.arange(n) = [0, 1, 2, …, 59999]     ← row indices
labels       = [5, 0, 4, …, 8]          ← column indices

Together:  one_hot[0, 5] = 1.0     (sample 0 is digit 5)
           one_hot[1, 0] = 1.0     (sample 1 is digit 0)
           one_hot[2, 4] = 1.0     (sample 2 is digit 4)
           …
```

This numpy "fancy indexing" sets 60,000 values in one vectorised operation — no Python loops.

### `train_val_split(images, labels, val_fraction=0.1, seed=42)`

```python
rng = np.random.default_rng(seed)
indices = rng.permutation(n)

val_idx   = indices[:val_size]
train_idx = indices[val_size:]
```

**Why `default_rng(seed)` instead of `np.random.seed()`?**

`np.random.seed()` sets *global* state, which means any other code using `np.random` could interfere. `default_rng()` creates an independent random number generator — safer, more reproducible, and the modern numpy way.

**Why shuffle before splitting?**

MNIST samples are stored in rough class order. If we just took the last 10% without shuffling, the validation set would be almost entirely 8s and 9s — a terrible proxy for real-world performance.

### `prepare_mnist(data_dir=None)` — the orchestrator

```python
def prepare_mnist(data_dir=None):
    raw = load_mnist(data_dir)           # Step 1: load from disk
    train_images = normalise(raw["train_images"])   # Step 2a
    test_images  = normalise(raw["test_images"])    # Step 2b
    train_labels = one_hot_encode(raw["train_labels"])  # Step 3a
    test_labels  = one_hot_encode(raw["test_labels"])   # Step 3b
    train_images, val_images, train_labels, val_labels = train_val_split(
        train_images, train_labels                  # Step 4
    )
    return { … }                                    # Step 5
```

Notice the pipeline order matters:
1. Normalise BEFORE splitting — ensures train and val have identical preprocessing.
2. One-hot encode BEFORE splitting — so the split applies to both images and labels consistently.
3. Split ONLY the training data — the test set is returned as-is (untouched until final evaluation).

---

## Data leakage — the silent model killer

Data leakage happens when information from the validation or test set "leaks" into the training process. Common ways this sneaks in:

### Leakage example 1: Normalising with test statistics

```python
# WRONG — computes mean/std using ALL data including test
all_images = np.concatenate([train, test])
mean = all_images.mean()
std  = all_images.std()
train = (train - mean) / std
test  = (test - mean) / std

# RIGHT — compute statistics only on training data
mean = train.mean()
std  = train.std()
train = (train - mean) / std
test  = (test - mean) / std    # use TRAINING mean/std
```

For MNIST's simple /255 normalisation this isn't a concern (255 is a constant, not a learned statistic), but it becomes critical when you use mean/std normalisation.

### Leakage example 2: Splitting after augmentation

```python
# WRONG — augmented copies might end up in both train and val
augmented = augment(all_training_data)
train, val = split(augmented)   # a sample and its augmented twin
                                # could land in different sets!

# RIGHT — split first, then augment only the training portion
train, val = split(all_training_data)
train = augment(train)   # val stays clean
```

### Leakage example 3: Tuning on the test set

```python
# WRONG — you're fitting hyperparameters to the test set
for lr in [0.1, 0.01, 0.001]:
    model = train(lr=lr)
    acc = evaluate(model, test_data)   # picking lr based on test!

# RIGHT — use validation set for tuning, test set only at the very end
for lr in [0.1, 0.01, 0.001]:
    model = train(lr=lr)
    acc = evaluate(model, val_data)
best_model = ...
final_acc = evaluate(best_model, test_data)  # once, at the end
```

---

## Common mistakes

### 1. Forgetting to normalise

```python
# WRONG — feeding raw uint8 pixels to the network
data = load_mnist()
model.train(data["train_images"])  # values 0–255, exploding gradients!

# RIGHT — always normalise first
data = prepare_mnist()
model.train(data["train_images"])  # values 0.0–1.0, smooth training
```

### 2. Integer division instead of float division

```python
# WRONG — uint8 / 255 in numpy gives uint8 result (0 or 1)
images = raw_images / 255

# RIGHT — cast to float first
images = raw_images.astype(np.float32) / 255.0
```

### 3. Wrong one-hot shape

```python
# WRONG — transposed or missing the batch dimension
one_hot = np.zeros((num_classes, n))   # (10, 60000) — backwards!

# RIGHT — (N, num_classes) matches the network output shape
one_hot = np.zeros((n, num_classes))   # (60000, 10)
```

### 4. Not shuffling before splitting

```python
# WRONG — sequential split on sorted data
val = images[-6000:]     # almost all 8s and 9s!
train = images[:-6000]

# RIGHT — random shuffle first
indices = rng.permutation(n)
val = images[indices[:6000]]
```

---

## Try this

1. **Verify the normalisation visually.** Take a normalised image (784,), reshape it back to (28, 28), and display it with matplotlib. It should look identical to the raw image, just with a [0, 1] colour scale.

   ```python
   import matplotlib.pyplot as plt
   data = prepare_mnist()
   img = data["train_images"][0].reshape(28, 28)
   plt.imshow(img, cmap="gray", vmin=0, vmax=1)
   plt.title(f"Label: {np.argmax(data['train_labels'][0])}")
   plt.show()
   ```

2. **Check class balance in train vs val.** After splitting, count how many samples of each digit ended up in train and val. They should be roughly proportional. Use `np.argmax(labels, axis=1)` to convert one-hot back to integers, then `np.bincount()`.

3. **Experiment with val_fraction.** Try `val_fraction=0.2` (20% validation). Does it change training accuracy? More validation data gives more reliable accuracy estimates but less training data. What's the trade-off?

4. **Implement z-score normalisation.** Instead of `/255`, compute the mean and standard deviation of the training images and normalise as `(x - mean) / std`. Remember: compute mean/std only on training data, then apply those same values to validation and test data. Compare training convergence with both methods.
