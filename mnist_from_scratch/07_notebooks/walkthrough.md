# Neural Networks from Scratch — The Complete Walkthrough

> **Format:** This is written as a live class. Read it top to bottom, run each code block as you go, and pause where prompted. By the end you will have trained a neural network that recognises handwritten digits — and you will understand every line of code that makes it happen.

---

## Introduction — What We're Building and Why

Open any ML tutorial and you'll see something like this:

```python
model = Sequential([Dense(128), Dense(10)])
model.compile(optimizer="adam", loss="categorical_crossentropy")
model.fit(X, y, epochs=20)
```

Three lines, 97% accuracy. *Magic.*

But what actually happens inside `Dense`? What is `categorical_crossentropy`? How does `fit` know which direction to nudge each of the 100,000+ weights?

In this project, we answer every one of those questions by building the entire thing ourselves — no TensorFlow, no PyTorch, no scikit-learn. Just Python and NumPy.

Here's the roadmap:

| Chapter | What we build | Key concept |
|---|---|---|
| 1 | Data pipeline | Binary file parsing, IDX format |
| 2 | Preprocessing | Normalisation, one-hot encoding |
| 3 | Network core | Activations, dense layers, loss functions |
| 4 | Network assembly | Forward pass, backward pass, chain rule |
| 5 | Training loop | Mini-batch SGD, momentum, LR scheduling |
| 6 | Evaluation | Accuracy, confusion matrix, overfitting diagnosis |
| 7 | Deployment | Model serialisation, HTTP server with a drawing canvas |

Our target: **>95% accuracy on the MNIST test set**, trained on a laptop CPU in under 3 minutes.

Let's begin.

---

## Chapter 1: Getting the Data

### 1.1 What is MNIST?

MNIST is a dataset of 70,000 handwritten digit images (0–9). Each image is a tiny 28×28 pixel grayscale picture — small enough that a dense network can handle it, large enough that there's real structure to learn.

Think of it as the "Hello, World!" of machine learning. If your network can't learn MNIST, something is fundamentally broken.

The dataset is split into:
- **60,000 training images** — what the network learns from
- **10,000 test images** — the final exam, never seen during training

### 1.2 Downloading the raw files

```bash
python -m 01_data.download
```

This fetches four gzip-compressed binary files from an Amazon S3 mirror:

| File | Contents | Count |
|---|---|---|
| `train-images-idx3-ubyte.gz` | Training images (28×28 pixels each) | 60,000 |
| `train-labels-idx1-ubyte.gz` | Training labels (digits 0–9) | 60,000 |
| `t10k-images-idx3-ubyte.gz` | Test images | 10,000 |
| `t10k-labels-idx1-ubyte.gz` | Test labels | 10,000 |

The download is streamed in 8 KB chunks with a progress bar, and it's idempotent — run it twice and it skips files that already exist. If a download fails halfway, the partial file is deleted so the next run starts clean.

### 1.3 Parsing the IDX binary format

Here's where things get interesting. These aren't CSV files or JSON. They're raw binary — bytes packed in a format called IDX, invented by Yann LeCun specifically for storing arrays.

Think of it like a shipping box with a label:

```
┌─────────────────────────────────────────────────┐
│  HEADER (the shipping label)                     │
│    Bytes 0–3:  Magic number (0x00000803)         │
│    Bytes 4–7:  Number of images (60,000)         │
│    Bytes 8–11: Rows per image (28)               │
│    Bytes 12–15: Columns per image (28)           │
│                                                   │
│  DATA (the contents)                              │
│    60,000 × 28 × 28 = 47,040,000 raw bytes       │
│    Each byte is a pixel value from 0 to 255       │
└─────────────────────────────────────────────────┘
```

The magic number `2051` (hex `0x00000803`) tells us: two zero bytes, then `0x08` = unsigned byte data type, then `0x03` = three dimensions. For labels, the magic is `2049` (`0x01` = one dimension).

All multi-byte integers are stored **big-endian** (most significant byte first), which is why we use `struct.unpack(">I", ...)` — the `>` tells Python "these bytes are big-endian."

```bash
python -m 01_data.loader
```

You should see an ASCII art rendering of the first digit and output like:

```
Loaded 60,000 training images — shape: (60000, 28, 28), dtype: uint8
Loaded 60,000 training labels — shape: (60000,), dtype: uint8
Loaded 10,000 test images — shape: (10000, 28, 28), dtype: uint8
Loaded 10,000 test labels — shape: (10000,), dtype: uint8
```

> **Pause and think:** Why does `np.frombuffer` turn 47 million raw bytes into a numpy array almost instantly, while a Python for-loop over the same bytes would take minutes? The answer is that `frombuffer` is a single C-level memory interpretation — no Python-level iteration at all.

---

## Chapter 2: Preparing the Data

Raw pixels (integers 0–255 in a 28×28 grid) aren't ready for a neural network. We need three transforms, and each one has a concrete reason.

### 2.1 Normalisation: [0, 255] → [0.0, 1.0]

```python
normalised = images.reshape(n, -1).astype(np.float32) / 255.0
```

**Why?** Imagine a weight is 0.01 and a pixel value is 200. The product is 2.0 — already huge. Now multiply by 128 neurons and you get astronomical activations that blow up the gradients. Scaling to [0, 1] keeps everything in a numerically well-behaved range.

This single line does two things at once:
1. **Flatten** — reshape from (N, 28, 28) to (N, 784). Dense layers expect flat vectors, not 2D grids.
2. **Scale** — cast to float32 and divide by 255. We cast *first* because integer division `200 / 255` would truncate to `0`.

**Before:**
```
Shape: (60000, 28, 28)  dtype: uint8   range: [0, 255]
```

**After:**
```
Shape: (60000, 784)     dtype: float32  range: [0.0, 1.0]
```

### 2.2 One-hot encoding: integer → probability vector

The label `3` becomes `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`.

**Why?** Our network's output layer produces a probability distribution over 10 classes via softmax. Cross-entropy loss compares two distributions — the network's guess and the "true" distribution. A one-hot vector *is* that true distribution: 100% on the correct class, 0% everywhere else.

```python
one_hot = np.zeros((n, 10), dtype=np.float32)
one_hot[np.arange(n), labels] = 1.0
```

That fancy indexing trick — `one_hot[np.arange(n), labels]` — uses row indices `[0, 1, 2, ...]` paired with column indices from `labels` to set exactly one element per row to 1.0. No loops needed.

### 2.3 Train/validation split

We carve out 10% of the training data (6,000 samples) as a **validation set**. This gives us three splits:

| Split | Samples | Purpose |
|---|---|---|
| Train | 54,000 | The network learns from these |
| Validation | 6,000 | We check progress *during* training (detects overfitting) |
| Test | 10,000 | Final exam — touched only once, at the very end |

The data is shuffled before splitting because MNIST images are stored in class order (all 0s, then all 1s, ...). Without shuffling, the validation set would contain only the last few digit classes.

```bash
python -m 02_etl.preprocess
```

Expected output:

```
── Preprocessing complete ──
  Train:      54,000 samples  images (54000, 784)  labels (54000, 10)
  Validation:  6,000 samples  images (6000, 784)   labels (6000, 10)
  Test:       10,000 samples  images (10000, 784)  labels (10000, 10)
  dtype: float32  |  pixel range: [0.0, 1.0]
```

### 2.4 Data augmentation (optional)

`augment.py` creates new training samples by applying small transformations — shifting images by 1–2 pixels and adding subtle Gaussian noise. The label stays the same (shifting a "3" doesn't make it a "5").

This increases the effective dataset size by ~20%, which helps prevent overfitting. It's like a student practising with slightly different versions of the same problem set.

```bash
python -m 02_etl.augment
```

> **Pause and think:** Why do we normalise the test set using the same `/255.0` formula and *not* recompute statistics from the test data? Because in production, you won't have a test set. You'll have one image at a time. The transform must be identical to what was applied during training.

---

## Chapter 3: Building the Network Core

This is the heart of the project. We build three pieces: activations, dense layers, and the loss function.

### 3.1 Activation functions — Why non-linearity matters

Here's a fundamental truth: stacking linear layers does nothing useful.

If layer 1 computes \( z_1 = W_1 x + b_1 \) and layer 2 computes \( z_2 = W_2 z_1 + b_2 \), then:

\[
z_2 = W_2 (W_1 x + b_1) + b_2 = (W_2 W_1) x + (W_2 b_1 + b_2)
\]

That's just *another* linear function. No matter how many layers you stack, you could collapse them into a single layer. You'd never learn anything more complex than a straight line through the data.

Activation functions break this linearity. We implement three:

#### ReLU — Rectified Linear Unit

\[
\text{ReLU}(z) = \max(0, z)
\]

The simplest possible non-linearity: keep positive values, zero out negatives. Think of it as a gate that either passes the signal through or blocks it completely.

```python
def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(z.dtype)   # 1 where z > 0, 0 elsewhere
```

The derivative is dead simple: 1 if the neuron was active, 0 if it was dead. This is why ReLU is fast — no exponentials, no divisions.

**The catch:** "dying ReLU." If a neuron's weights drift such that z < 0 for *every* input, the gradient is permanently zero and it never recovers. He initialisation (coming up) helps prevent this.

#### Sigmoid

\[
\sigma(z) = \frac{1}{1 + e^{-z}}
\]

Squashes any real number into (0, 1). Historically used everywhere, but suffers from **vanishing gradients**: when z is large (positive or negative), the derivative \( \sigma'(z) = \sigma(z)(1 - \sigma(z)) \) is nearly zero. Gradients in early layers shrink to nothing, and training stalls.

We clip z to [-500, 500] to prevent `exp()` overflow.

#### Softmax — The probability maker

\[
\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}
\]

Takes a vector of raw scores ("logits") and converts them into a probability distribution: all values positive, summing to 1. This is the output activation for multi-class classification.

The numerical stability trick: subtract the row-wise max before computing exponentials. Mathematically equivalent, but prevents `exp(1000) = inf`.

```bash
python -m 03_network.activations
```

### 3.2 Dense layers — The building block

A dense layer computes one thing:

\[
z = X \cdot W + b
\]

where \( X \) is the input (batch_size, input_size), \( W \) is the weight matrix (input_size, output_size), and \( b \) is the bias vector (1, output_size).

Think of it as a voting system. Each neuron in the output takes a **weighted vote** from every input feature, adds a bias (its personal opinion), and produces a score.

#### Weight initialisation matters enormously

If weights start too large, signals explode through the layers. Too small, and signals vanish. **He initialisation** draws weights from:

\[
W \sim \mathcal{N}\left(0, \sqrt{\frac{2}{\text{fan\_in}}}\right)
\]

The factor of 2 accounts for ReLU killing ~half the neurons. This keeps the variance of activations roughly constant across layers — the "Goldilocks zone" for training.

#### Forward pass

```python
def forward(self, inputs):
    self.inputs = inputs          # save for backward
    z = inputs @ self.W + self.b  # linear transform
    return z
```

We store `inputs` because the backward pass needs them to compute weight gradients.

#### Backward pass — Where the learning happens

Given the gradient of the loss with respect to this layer's *output* ( \( \frac{\partial L}{\partial z} \) ), we compute three things:

1. **Weight gradient:** \( \frac{\partial L}{\partial W} = X^T \cdot \frac{\partial L}{\partial z} \) — how to adjust each weight
2. **Bias gradient:** \( \frac{\partial L}{\partial b} = \sum \frac{\partial L}{\partial z} \) — how to adjust each bias
3. **Input gradient:** \( \frac{\partial L}{\partial X} = \frac{\partial L}{\partial z} \cdot W^T \) — what to pass to the previous layer

```python
def backward(self, grad_output):
    self.dW = self.inputs.T @ grad_output
    self.db = np.sum(grad_output, axis=0, keepdims=True)
    grad_input = grad_output @ self.W.T
    return grad_input
```

> **Pause and think:** Why is `dW = X^T @ grad_output` the correct formula? Each weight \( W_{ij} \) connects input \( i \) to output \( j \). Its gradient depends on (a) how active input \( i \) was and (b) how much the output \( j \) error signal is. The matrix product computes all these pairings at once.

```bash
python -m 03_network.layers
```

### 3.3 Cross-entropy loss — The scoreboard

\[
L = -\frac{1}{N} \sum_n \sum_c t_{nc} \log(p_{nc})
\]

Cross-entropy measures how "surprised" we are by the predictions. If the model predicts \( p = 0.95 \) for the correct class, \( \log(0.95) \approx -0.05 \) — low loss, small surprise. If it predicts \( p = 0.01 \), \( \log(0.01) \approx -4.6 \) — high loss, big surprise.

The beautiful thing about **softmax + cross-entropy together**: the gradient simplifies to:

\[
\frac{\partial L}{\partial z} = \frac{p - t}{N}
\]

where \( p \) is the softmax output and \( t \) is the one-hot target. For the correct class: \( p - 1 \) (negative gradient, pushes probability up). For wrong classes: \( p - 0 \) (positive gradient, pushes probability down). Elegantly simple, and we never need to compute the full softmax Jacobian.

We clip predictions to `[1e-15, 1 - 1e-15]` before taking the log to avoid `log(0) = -inf`.

```bash
python -m 03_network.losses
```

---

## Chapter 4: Assembling the Network

Now we connect the pieces. Our MNIST architecture:

```
Input (784) → Dense(128) → ReLU → Dense(64) → ReLU → Dense(10) → Softmax
```

### 4.1 Building the architecture

```python
from 03_network.network import NeuralNetwork

net = NeuralNetwork([784, 128, 64, 10], seed=42)
```

This creates three dense layers:
- **Layer 0:** 784 → 128 (100,480 weights + 128 biases)
- **Layer 1:** 128 → 64 (8,192 weights + 64 biases)
- **Layer 2:** 64 → 10 (640 weights + 10 biases)

**Total: 109,514 trainable parameters.** That's 109K numbers we need to find the right values for.

### 4.2 Forward pass — Data flows left to right

Let's trace a concrete batch of 64 images through the network:

```
X                  (64, 784)    ← 64 flattened images
  → Dense Layer 0
z1 = X @ W0 + b0   (64, 128)    ← linear transform
a1 = ReLU(z1)      (64, 128)    ← kill negatives
  → Dense Layer 1
z2 = a1 @ W1 + b1  (64, 64)     ← linear transform
a2 = ReLU(z2)      (64, 64)     ← kill negatives
  → Dense Layer 2
z3 = a2 @ W2 + b2  (64, 10)     ← linear transform
output = softmax(z3)(64, 10)     ← probabilities
```

Each row of the output is a probability distribution over 10 digits. The network's prediction for sample `i` is `argmax(output[i])`.

### 4.3 Backward pass — Gradients flow right to left

The backward pass is the chain rule applied layer by layer, in reverse order:

```
loss_grad = (predictions - targets) / N     (64, 10)   ← dL/dz3

  → Layer 2 backward
    dW2 = a2.T @ loss_grad                  (64, 10)   ← weight gradient
    db2 = sum(loss_grad)                     (1, 10)    ← bias gradient
    grad = loss_grad @ W2.T                  (64, 64)   ← dL/da2

  → ReLU derivative
    grad = grad * relu_derivative(z2)        (64, 64)   ← dL/dz2

  → Layer 1 backward
    dW1 = a1.T @ grad                       (128, 64)   ← weight gradient
    db1 = sum(grad)                          (1, 64)    ← bias gradient
    grad = grad @ W1.T                       (64, 128)  ← dL/da1

  → ReLU derivative
    grad = grad * relu_derivative(z1)        (64, 128)  ← dL/dz1

  → Layer 0 backward
    dW0 = X.T @ grad                        (784, 128)  ← weight gradient
    db0 = sum(grad)                          (1, 128)   ← bias gradient
```

After this, every layer has `dW` and `db` — the direction to nudge each weight and bias to reduce the loss. The optimiser reads these and applies the update.

```bash
python -m 03_network.network
```

This runs both forward and backward passes on random data and includes a numerical gradient check to verify that our analytical gradients match finite-difference approximations.

> **Pause and think:** The backward pass processes layers in *reverse* order. Why? Because each layer's input gradient depends on the *next* layer's output gradient. The chain rule is literally a chain — you must start at the end and work backwards.

---

## Chapter 5: Training

Training is the iterative process of: show data → compute loss → compute gradients → update weights → repeat.

### 5.1 Mini-batch SGD

We don't feed all 54,000 training samples at once. Instead, we shuffle and split into **mini-batches** of 64:

```
54,000 samples ÷ 64 per batch = 844 batches per epoch
```

**Why mini-batches?**
- **Full batch** (all 54K): Precise gradients, but very slow per step, high memory usage.
- **Single sample** (batch=1): Very noisy gradients that zigzag wildly. Can't exploit vectorised hardware.
- **Mini-batch** (32–256): The sweet spot. Fast matrix ops AND enough noise to escape shallow local minima.

One full pass through all 844 batches = **one epoch**.

### 5.2 Momentum — Rolling downhill faster

Plain SGD: \( W = W - \eta \cdot \nabla L \)

With momentum: \( v_t = \beta \cdot v_{t-1} - \eta \cdot \nabla L \), then \( W = W + v_t \)

Think of a ball rolling down a hilly landscape. Without momentum, the ball stops at every little dip. With momentum (\(\beta = 0.9\)), the ball carries 90% of its previous velocity forward, helping it blast through small bumps and settle into deeper valleys.

### 5.3 Learning rate decay

We halve the learning rate every 5 epochs:

| Epochs | Learning rate |
|---|---|
| 1–5 | 0.10000 |
| 6–10 | 0.05000 |
| 11–15 | 0.02500 |
| 16–20 | 0.01250 |

**The parking analogy:** Drive fast on the highway (high LR, explore broadly). Slow down in the parking lot (low LR, fine-tune near the optimum). If you pull into a parking spot at highway speed, you'll overshoot.

### 5.4 One complete training step — end to end

Here's exactly what happens for a single mini-batch:

```
1. Pick 64 random training samples         (X_batch, y_batch)
2. Forward pass:
   predictions = network.forward(X_batch)  → softmax probs (64, 10)
3. Compute loss:
   loss = cross_entropy_loss(predictions, y_batch)  → scalar (e.g. 0.3421)
4. Compute loss gradient:
   grad = (predictions - y_batch) / 64     → (64, 10)
5. Backward pass:
   network.backward(grad)                  → stores dW, db in every layer
6. Optimiser step:
   for each layer: W += momentum * v - lr * dW
```

Repeat 844 times = one epoch. Repeat 20 epochs = training is done.

### 5.5 Running the trainer

```bash
python -m 04_training.trainer
```

Expected output:

```
========================================================================
  Training started
  54,000 training samples, 6,000 validation samples
  20 epochs, batch_size=64, lr=0.1, momentum=0.9
  LR schedule: halve every 5 epochs
  844 batches per epoch
========================================================================
  Epoch   1/20  │  lr 0.10000  │  train_loss 0.4321  val_loss 0.2156  │  train_acc 0.8712  val_acc 0.9345  │  8.2s
  Epoch   2/20  │  lr 0.10000  │  train_loss 0.1987  val_loss 0.1678  │  train_acc 0.9412  val_acc 0.9498  │  7.9s
  ...
  Epoch  20/20  │  lr 0.01250  │  train_loss 0.0198  val_loss 0.0834  │  train_acc 0.9945  val_acc 0.9712  │  7.8s
========================================================================
  Training complete in 162.3s
  Best val_acc: 0.9732 (epoch 18)
========================================================================

  Test accuracy: 0.9687  (96.87%)
  ✓ Target achieved! (>= 95%)
```

Watch the two loss columns carefully:
- `train_loss` drops steadily — the network is memorising the training data.
- `val_loss` drops *and then starts rising* — the network is beginning to overfit.

The gap between train accuracy (99.4%) and validation accuracy (97.1%) tells you exactly how much the network has memorised vs. genuinely learned. A small gap is healthy; a large gap means overfitting.

> **Pause and think:** At epoch 1, accuracy is already ~87%. Random guessing on 10 classes gives 10%. Why does the network learn so fast in the first epoch? Because the initial gradient signal is enormous — the loss starts high, and the correction is proportional to how wrong the predictions are.

---

## Chapter 6: Evaluation

Training is done. Now comes the honest test: how well does the network handle images it has *never* seen?

### 6.1 Test set evaluation

```bash
python -m 05_evaluation.evaluate
```

This loads the saved model (or trains one if none exists), runs all 10,000 test images through the forward pass, and reports:

```
  Overall test accuracy: 0.9687  (96.87%)
  ✓ Exceeds 95% target!
```

96.87% means the network correctly identifies ~9,687 out of 10,000 handwritten digits. Not bad for a two-hidden-layer network built from scratch!

### 6.2 Per-class classification report

Not all digits are equally easy. The report shows precision, recall, and F1 for each class:

```
  Class   Precision    Recall       F1   Support
--------------------------------------------------
      0      0.9812    0.9908    0.9860       980
      1      0.9868    0.9903    0.9885      1135
      2      0.9622    0.9612    0.9617      1032
      ...
      8      0.9548    0.9630    0.9589       974
      9      0.9582    0.9495    0.9538      1009
```

- **Precision** ("Of everything I called a 3, how many actually were 3?")
- **Recall** ("Of everything that IS a 3, how many did I find?")
- **F1** = harmonic mean of precision and recall

You'll typically see that `1` has high accuracy (simple vertical stroke, hard to confuse) while `9` and `4` tend to get confused with each other (they share a similar top curve).

### 6.3 Confusion matrix

The confusion matrix is a 10×10 grid where `cm[predicted][true]` = count. A perfect classifier has counts only on the diagonal.

Look at the off-diagonal entries to find systematic errors:
- `cm[4][9] = 12` means 12 nines were mistaken for fours
- `cm[3][5] = 8` means 8 fives were mistaken for threes

### 6.4 Diagnosing overfitting

Compare your training and validation curves:

| Scenario | Train loss | Val loss | Diagnosis |
|---|---|---|---|
| Both dropping together | ↓ | ↓ | Good — keep training |
| Train drops, val flattens | ↓ | → | Starting to overfit — consider stopping |
| Train drops, val rises | ↓ | ↑ | Overfitting — stop, or add regularisation |
| Both flat and high | → | → | Underfitting — bigger network or lower LR |

### 6.5 Generating the plots

```bash
python -m 05_evaluation.visualise
```

This generates three plots saved as PNG files:
1. **`training_curves.png`** — loss and accuracy over epochs (the dashboard view)
2. **`sample_predictions.png`** — 16 random test images with predicted vs true labels (wrong predictions highlighted in red)
3. **`confusion_matrix.png`** — heatmap of the confusion matrix

> **Pause and think:** If your validation accuracy is 97% but your training accuracy is 99.9%, is that good or bad? It's *fine* for MNIST — a 2.9% gap is typical for this architecture. But if the gap were 20%, you'd have a serious overfitting problem and should consider dropout, data augmentation, or early stopping.

---

## Chapter 7: Deployment

A model that only lives in a training script isn't useful. Let's make it permanent, portable, and interactive.

### 7.1 Saving the model

```python
from 06_deploy.save_load import save_model
save_model(network, "06_deploy/saved_models/mnist_model.npz")
```

We use NumPy's `.npz` format — a zip archive of named arrays. For our network, the file contains:

| Key | Shape | Description |
|---|---|---|
| `layer_sizes` | `(4,)` | `[784, 128, 64, 10]` — the architecture |
| `layer_0_W` | `(784, 128)` | First layer weights |
| `layer_0_b` | `(1, 128)` | First layer biases |
| `layer_1_W` | `(128, 64)` | Second layer weights |
| `layer_1_b` | `(1, 64)` | Second layer biases |
| `layer_2_W` | `(64, 10)` | Output layer weights |
| `layer_2_b` | `(1, 10)` | Output layer biases |

The entire model is about 430 KB. All 109K parameters, saved and restorable.

### 7.2 Loading the model

```python
from 06_deploy.save_load import load_model
network = load_model("06_deploy/saved_models/mnist_model.npz")
```

This creates a fresh `NeuralNetwork([784, 128, 64, 10])` with random weights, then overwrites every `W` and `b` with the saved values. Shape checks catch mismatches — you can't accidentally load weights from a different architecture.

```bash
python -m 06_deploy.save_load
```

This runs a round-trip test: save → load → compare predictions. The maximum difference should be `0.00e+00` (exact match).

### 7.3 Single-image inference

```bash
python -m 06_deploy.inference
```

The inference pipeline handles two input formats:
1. **Raw image** — (28, 28) uint8 array → auto-normalised
2. **Pre-processed** — (784,) float32 array → used directly

It returns the predicted digit, confidence score, and full probability distribution.

```
  Image  8062: true=2, predicted=2, confidence=0.9987  ✓
  Image  3370: true=0, predicted=0, confidence=0.9999  ✓
  Image  6890: true=4, predicted=4, confidence=0.9812  ✓
```

### 7.4 The HTTP server — Draw and predict

This is the grand finale. A web server with a drawing canvas, built entirely with Python's stdlib `http.server` — no Flask, no Express, no frameworks.

```bash
python -m 06_deploy.server
```

Open `http://localhost:8000` in your browser. You'll see a dark canvas with a crosshair cursor. Draw a digit with your mouse, click "Predict," and watch the neural network recognise it in real time.

**How it works:**

```
Browser                          Server
  │                                │
  │  1. User draws on 280×280      │
  │     HTML5 canvas               │
  │                                │
  │  2. JS downsamples to 28×28    │
  │     and extracts 784 floats    │
  │                                │
  │  3. POST /predict              │
  │     {"pixels": [0.0, ...]}  ──→│  4. Server parses JSON
  │                                │  5. Calls predict_digit(network, pixels)
  │                                │  6. forward() → softmax → argmax
  │  7. JSON response           ←──│
  │     {"digit": 7,               │
  │      "confidence": 0.98,       │
  │      "probabilities": [...]}   │
  │                                │
  │  8. JS updates UI with         │
  │     big digit + bar chart      │
  │                                │
```

The server also shows a 28×28 preview of what the network actually sees — toggle the grid overlay to visualise the pixel grid.

**Tip:** Draw digits that fill most of the canvas and are roughly centred. MNIST digits are centred in the 28×28 frame, so off-centre or tiny drawings may confuse the network.

> **Pause and think:** The server handles the entire HTML page as a single Python string — no template files, no static assets. For a demo this is perfect. For production, you'd separate HTML/CSS/JS into static files served by nginx, with the Python backend handling only the `/predict` API endpoint.

---

## What We Learned

Let's recap every concept we've built from scratch:

**Data Engineering**
- Downloading files with streaming HTTP and progress bars
- Parsing the IDX binary format with `struct.unpack`
- Big-endian byte order and `np.frombuffer`

**Preprocessing**
- Normalisation and why neural networks need small input ranges
- One-hot encoding and its connection to cross-entropy loss
- Train/validation/test splits and why each matters
- Data augmentation with shifts and Gaussian noise

**Neural Network Fundamentals**
- Why non-linearity is essential (composition of linear functions is linear)
- ReLU, sigmoid, and softmax — their formulas, derivatives, and trade-offs
- Dense layers: \( z = XW + b \), forward pass, backward pass
- He initialisation and the "Goldilocks zone" for weight variance

**The Math of Learning**
- Cross-entropy loss and why it's better than MSE for classification
- The elegant softmax + cross-entropy gradient: \( (p - t) / N \)
- Chain rule / backpropagation: propagating gradients layer by layer
- Numerical gradient checking to verify analytical gradients

**Training**
- Mini-batch SGD and why batch size matters
- Momentum and the ball-rolling-downhill analogy
- Learning rate scheduling (step decay)
- The training loop: forward → loss → backward → optimise → repeat

**Evaluation**
- Accuracy, precision, recall, F1-score
- Confusion matrix and how to read it
- Diagnosing overfitting from loss curves
- The train–val gap as a measure of generalisation

**Deployment**
- Model serialisation with numpy's `.npz` format
- Single-image inference with format auto-detection
- A complete HTTP prediction server with an interactive drawing canvas

---

## Next Steps

Congratulations — you've built a working neural network from nothing. Here are ideas for taking it further:

### Architectural improvements
- **Dropout** — randomly zero out neurons during training (p=0.2–0.5) to prevent co-adaptation and reduce overfitting. Implement it as a mask applied after each ReLU.
- **Batch normalisation** — normalise activations within each mini-batch to stabilise training. Adds two learnable parameters (scale and shift) per layer.
- **More layers** — try `[784, 256, 128, 64, 10]`. Deeper networks can learn more complex features, but are harder to train.

### Better optimisers
- **Adam** (Adaptive Moment Estimation) — maintains per-parameter learning rates using first and second moment estimates. Usually converges faster than SGD with momentum.
- **Learning rate warmup** — start with a tiny LR and ramp up over the first few epochs. Helps stabilise early training.

### Convolutional neural networks (CNNs)
Dense layers treat every pixel independently. A convolutional layer uses a small sliding window (e.g., 3×3) that *shares weights* across the image, learning local patterns like edges and corners. A simple CNN can hit 99%+ on MNIST.

Implementing a conv layer from scratch means writing the `im2col` transform (or nested loops) and the corresponding backward pass — a fantastic next project.

### Regularisation and data
- **L2 regularisation** — add \( \frac{\lambda}{2} \|W\|^2 \) to the loss to penalise large weights
- **More aggressive augmentation** — rotations, elastic distortions, scaling
- **Early stopping** — stop training when validation loss starts rising

### Beyond MNIST
- **Fashion-MNIST** — same 28×28 format, but clothing items instead of digits. Drop-in replacement, much harder.
- **CIFAR-10** — 32×32 colour images (3 channels). Requires architectural changes to handle the increased input size.

### Understanding deeper
- Implement **automatic differentiation** (like PyTorch's autograd) so you don't have to hand-code backward passes
- Build a **computation graph** that records operations and replays them in reverse
- Add **GPU support** with CuPy (numpy-compatible, runs on CUDA GPUs)

---

> **Final thought:** The point of this project was never to compete with PyTorch. It was to remove the mystery. The next time you write `model.fit()`, you'll know exactly what's happening inside — every matrix multiply, every gradient, every weight update. That understanding is yours to keep.

Happy building.
