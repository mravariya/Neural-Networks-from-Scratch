# `inference.py` — Single-Image Prediction Pipeline

## What this file does

This module provides the final step of a machine-learning workflow: taking a trained model and using it to make predictions on new, unseen images. It bridges the gap between "I have a trained network in memory" and "tell me what digit this is."

The pipeline handles all the messy real-world details: accepting images in different formats, normalising them to match the training data, running the forward pass, and presenting results in a human-friendly way.

---

## Key concepts

| Concept | Why it matters |
|---|---|
| **Inference** | Using a trained model to make predictions (as opposed to training, where we update weights). The forward pass is the same code — we just don't call `backward()`. |
| **Input normalisation** | The network was trained on float32 values in [0, 1]. If we feed it uint8 values in [0, 255], the huge input magnitudes would produce meaningless outputs. The input must match training preprocessing exactly. |
| **Batch dimension** | Our network's `forward()` expects shape `(N, 784)` — a batch of N images. For a single image we add a fake batch dimension: `image[np.newaxis, :]` gives shape `(1, 784)`. |
| **`np.argmax`** | Returns the index of the largest value in an array. For softmax output `[0.01, 0.02, 0.90, ...]`, `argmax` returns `2` — the predicted class. |
| **Nearest-neighbour resize** | The simplest image resizing algorithm: each output pixel takes the value of the closest input pixel. No blending, no smoothing. Good enough for 28×28 digits. |
| **Grayscale conversion** | Colour images have 3 channels (RGB). We collapse them into 1 channel using the luminance formula: `0.299R + 0.587G + 0.114B`, which approximates human brightness perception. |

---

## Code walkthrough

### `predict_digit()` — the core prediction function

**Step 1: Detect input format**

```python
if image.ndim == 2 and image.shape == (28, 28):
    flat = normalise(image[np.newaxis, :, :])  # (1, 784)
elif image.ndim == 1 and image.shape[0] == 784:
    flat = image[np.newaxis, :].astype(np.float32)
```

The function accepts two formats:
- **Raw image** `(28, 28)` uint8 — the same format from the data loader. We run it through `normalise()` which flattens and scales it.
- **Pre-processed** `(784,)` float32 — already flattened and normalised. We just add the batch dimension.

This flexibility means the function works whether you're loading raw test images or processing data that's already been through the ETL pipeline.

**Step 2: Forward pass**

```python
probabilities = network.forward(flat)  # (1, 10)
probabilities = probabilities[0]        # (10,)
```

The network returns softmax probabilities for all 10 classes. We remove the batch dimension since we only have one image.

**Step 3: Extract the prediction**

```python
predicted_digit = int(np.argmax(probabilities))
confidence = float(probabilities[predicted_digit])
```

`np.argmax` finds which digit has the highest probability. The confidence score tells us how sure the network is — a confidence of 0.99 means the network is very certain, while 0.3 means it's guessing.

### `predict_from_file()` — loading images from disk

This function handles the messiness of real-world images:

1. **Load** with `matplotlib.image.imread()` — works for PNG, JPEG, BMP
2. **Convert to grayscale** if the image has colour channels (using the luminance formula)
3. **Drop alpha channel** if present (RGBA → RGB → gray)
4. **Resize to 28×28** using nearest-neighbour interpolation
5. **Predict** using `predict_digit()`

### `_resize_nearest()` — manual image resizing

```python
row_indices = np.linspace(0, src_h - 1, target_h).round().astype(int)
col_indices = np.linspace(0, src_w - 1, target_w).round().astype(int)
resized = image[row_indices[:, None], col_indices[None, :]]
```

This is a vectorised nearest-neighbour resize in three lines:
1. `np.linspace` creates evenly spaced points mapping target pixels to source pixels
2. `.round().astype(int)` snaps to the nearest source pixel
3. Advanced indexing builds the full output grid in one operation (no Python loops)

### `display_prediction()` — showing results

Creates a two-panel matplotlib figure:
- **Left panel**: the digit image with the prediction and confidence
- **Right panel**: horizontal bar chart showing the probability for each of the 10 digit classes, with the predicted class highlighted in green

---

## Common mistakes

### 1. Forgetting to normalise the input

```python
# WRONG — feeding raw uint8 values to a network trained on [0, 1] floats
image = test_images[0]  # shape (28, 28), dtype uint8, values 0–255
probs = network.forward(image.reshape(1, 784))  # huge activations → garbage

# RIGHT — normalise first
flat = normalise(image[np.newaxis, :, :])  # (1, 784), float32, [0, 1]
probs = network.forward(flat)

# OR just use predict_digit() which handles this automatically
digit, conf, probs = predict_digit(network, image)
```

The network learned weights calibrated for inputs in [0, 1]. Inputs in [0, 255] would produce activations 255× larger than expected, causing overflow in the softmax.

### 2. Missing the batch dimension

```python
# WRONG — shape (784,) has no batch dimension
flat_image = normalise(image[np.newaxis])[0]  # (784,)
probs = network.forward(flat_image)  # shape error!

# RIGHT — keep or add the batch dimension
flat_image = normalise(image[np.newaxis])  # (1, 784)
probs = network.forward(flat_image)        # (1, 10)
```

The network's dense layers do matrix multiplication `X @ W` which requires X to be 2-D. A 1-D array doesn't have a "batch axis" and the matmul fails.

### 3. Inverted pixel values

```python
# WRONG — MNIST uses white-on-black (digit=bright, background=dark)
# but many image editors save black-on-white (digit=dark, background=bright)
image = mpimg.imread("my_digit.png")  # black digit on white background

# If the network was trained on white-on-black, invert the colours:
image = 255 - image  # now it's white-on-black like MNIST
```

If your drawn digit looks "negative" compared to MNIST (dark digit on light background instead of light on dark), the network will see a completely different pattern and predict wrong.

### 4. Wrong image size without resizing

```python
# WRONG — a 280×280 image has 78,400 pixels, not 784
image = load_large_image()  # (280, 280)
predict_digit(network, image)  # ValueError: expected (28, 28)!

# RIGHT — resize first, or use predict_from_file() which handles it
digit, conf, probs, resized = predict_from_file(network, "large_digit.png")
```

---

## Try this

1. **Predict on all test images and calculate accuracy.**
   ```python
   correct = 0
   for i in range(len(test_images)):
       digit, _, _ = predict_digit(network, test_images[i])
       if digit == test_labels[i]:
           correct += 1
   print(f"Accuracy: {correct / len(test_images):.2%}")
   ```
   Compare this with the batch evaluation in `05_evaluation/evaluate.py`.

2. **Draw your own digit.** Open any image editor, create a 28×28 canvas with a black background, draw a white digit, save as PNG, and use `predict_from_file()`. How well does the network recognise your handwriting?

3. **Find the least confident prediction.** Loop through test images and find the one where the network's confidence is lowest. Display it — is it genuinely ambiguous (e.g., a 4 that looks like a 9)?

4. **Show the top-3 predictions.** Modify `predict_digit` to return the top 3 classes instead of just the best one. Use `np.argsort(probabilities)[-3:][::-1]` to get the indices sorted by probability.
