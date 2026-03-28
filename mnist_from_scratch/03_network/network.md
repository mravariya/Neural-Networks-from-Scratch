# network.py — Assembling the Neural Network

## What this file does

This file ties everything together. It takes the individual building blocks — dense layers, activation functions, and loss gradients — and assembles them into a complete, trainable **feedforward neural network**.

Think of it as the **assembly line foreman** who knows the order of operations, keeps track of intermediate results, and coordinates the forward and backward passes.

For MNIST, our network has this architecture:

```
Input (784) → Dense → ReLU → Dense → ReLU → Dense → Softmax → Output (10)
     pixels     128 neurons    64 neurons    10 probabilities
```

---

## Key concepts

### How layers chain together

A neural network is a **pipeline**. Data flows through a sequence of transformations, each one slightly reshaping and refining the representation:

```
Raw pixels  →  "edge-like features"  →  "shape-like features"  →  "digit probabilities"
  (784)            (128)                      (64)                      (10)
```

Each dense layer + activation is one step in this pipeline. The first layer learns to detect low-level features (edges, strokes). The second layer combines those into higher-level features (curves, loops). The final layer maps features to class probabilities.

### Data flow with concrete shapes

For a batch of 64 images through the architecture `[784, 128, 64, 10]`:

```
X:  (64, 784)  — 64 flattened MNIST images

── Layer 0: Dense(784 → 128) ──
z₁ = X @ W₀ + b₀
    (64, 784) @ (784, 128) + (1, 128)  =  (64, 128)
a₁ = ReLU(z₁)                             (64, 128)  — ~half the values become 0

── Layer 1: Dense(128 → 64) ──
z₂ = a₁ @ W₁ + b₁
    (64, 128) @ (128, 64) + (1, 64)    =  (64, 64)
a₂ = ReLU(z₂)                             (64, 64)

── Layer 2: Dense(64 → 10) ──
z₃ = a₂ @ W₂ + b₂
    (64, 64) @ (64, 10) + (1, 10)      =  (64, 10)
output = Softmax(z₃)                      (64, 10)  — probabilities, rows sum to 1
```

**Total parameters:** (784×128 + 128) + (128×64 + 64) + (64×10 + 10) = **109,386**

---

## Backpropagation: the reverse-mode chain rule

### The assembly line analogy

Imagine a car factory assembly line with 3 stations:

1. **Station A** bends metal sheets into body panels
2. **Station B** welds panels together into a frame
3. **Station C** paints the finished frame

A quality inspector at the end finds a scratch. To fix it, they need to trace the problem backward:

- Is it from painting (Station C)? → Adjust the paint nozzle.
- Did a bad weld (Station B) cause it? → Adjust the welding angle.
- Was the metal bent wrong (Station A)? → Adjust the bending tool.

**The inspector passes a "blame signal" backward through each station.** Each station asks: "How much of this defect is my fault?" and adjusts accordingly.

**Backpropagation works exactly the same way:**
- The loss function is the quality inspector
- Each layer is a station
- The gradient is the "blame signal"
- Weight updates are the adjustments

### The full backward pass, step by step

Starting from the loss gradient (the combined softmax + cross-entropy shortcut):

```
loss_grad = (predictions - targets) / N
    shape: (64, 10)  — this is dL/dz₃ (gradient w.r.t. pre-softmax logits)
```

**Step 1: Backprop through Layer 2 (Dense 64→10)**

```
dW₂ = a₂ᵀ @ loss_grad         (64, 10) → stored for optimiser
    (64, 64)ᵀ @ (64, 10) = (64, 10)

db₂ = sum(loss_grad, axis=0)   (1, 10)  → stored for optimiser

grad = loss_grad @ W₂ᵀ         (64, 64) → dL/da₂ (blame for layer 1's output)
    (64, 10) @ (10, 64) = (64, 64)
```

**Step 2: Backprop through ReLU (after Layer 1)**

```
grad = grad * relu_derivative(z₂)
    (64, 64) * (64, 64) = (64, 64) → dL/dz₂

This zeros out gradients for neurons where z₂ ≤ 0 (inactive ReLU neurons
receive no blame and their weights don't change).
```

**Step 3: Backprop through Layer 1 (Dense 128→64)**

```
dW₁ = a₁ᵀ @ grad              (128, 64) → stored for optimiser
db₁ = sum(grad, axis=0)        (1, 64)   → stored for optimiser
grad = grad @ W₁ᵀ              (64, 128) → dL/da₁
```

**Step 4: Backprop through ReLU (after Layer 0)**

```
grad = grad * relu_derivative(z₁)
    (64, 128) * (64, 128) = (64, 128) → dL/dz₁
```

**Step 5: Backprop through Layer 0 (Dense 784→128)**

```
dW₀ = Xᵀ @ grad               (784, 128) → stored for optimiser
db₀ = sum(grad, axis=0)        (1, 128)   → stored for optimiser
grad = grad @ W₀ᵀ              (64, 784)  → dL/dX (not used — no layer before input)
```

After this, every layer has its `dW` and `db` stored, ready for the optimiser to apply:

```
W -= learning_rate * dW
b -= learning_rate * db
```

---

## Why the output layer is special

Notice that in the backward pass, we **skip the softmax derivative** for the output layer. This is because the loss gradient from `cross_entropy_gradient` already accounts for it:

```
dL/dz = dL/dp · dp/dz = (-t/p) · softmax_jacobian = (p - t) / N
```

If we applied the softmax derivative again, we'd be differentiating twice, producing incorrect (and much smaller) gradients.

For hidden layers, we DO apply the ReLU derivative because it's NOT baked into the loss gradient.

---

## The `get_params` and `get_gradients` interface

The network exposes its parameters and gradients through two methods:

```python
params = net.get_params()       # [(W0, b0), (W1, b1), (W2, b2)]
grads = net.get_gradients()     # [(dW0, db0), (dW1, db1), (dW2, db2)]
```

This clean interface lets the optimiser (which we'll build in the next module) update weights without knowing anything about the network's internal structure. The optimiser just iterates through the paired lists and applies its update rule.

---

## Common mistakes

1. **Applying softmax derivative in the backward pass.** Since `cross_entropy_gradient` returns `(p - t) / N` which already includes the softmax derivative, multiplying by it again produces wrong gradients. The backward loop correctly skips the output activation.

2. **Wrong loop order in backward pass.** Layers must be processed in **reverse** order. If you go forward instead of backward, each layer receives gradients that haven't been processed by the layers above it.

3. **Forgetting to store `z_values` during forward.** The backward pass needs the pre-activation values `z` to compute `relu_derivative(z)`. Without them, you can't tell which neurons were active.

4. **Using the same seed for all layers.** If every layer has identical random initialisation, symmetry means they all learn the same features — the network effectively has only one neuron per layer. We use `seed + i` to break symmetry.

5. **Mixing up `get_params` and `get_gradients` order.** The optimiser assumes `params[i]` and `grads[i]` correspond to the same layer. If the lists are in different orders, weight updates are applied to the wrong layers.

---

## Try this

### 1. Add a `predict` method

```python
def predict(self, X):
    """Return predicted class indices (not probabilities)."""
    probs = self.forward(X)
    return np.argmax(probs, axis=1)
```

### 2. Experiment with architecture

Try different layer sizes and depths:
- Shallow: `[784, 10]` — logistic regression, ~92% accuracy
- Our default: `[784, 128, 64, 10]` — good balance, ~97% accuracy
- Wider: `[784, 256, 128, 10]` — more parameters, potentially better
- Deeper: `[784, 128, 64, 32, 10]` — more layers, diminishing returns without more techniques

### 3. Implement batch normalisation

Add a `BatchNormLayer` that normalises activations to zero mean and unit variance within each batch. This stabilises training and allows higher learning rates.

### 4. Visualise what the network learns

After training, extract the first layer's weights `W₀` (shape `784×128`). Each column is a 784-dimensional vector that can be reshaped to 28×28 and visualised as an image. These "filters" show what patterns each neuron has learned to detect.

```python
import matplotlib.pyplot as plt
W = net.layers[0].W  # (784, 128)
fig, axes = plt.subplots(4, 8, figsize=(12, 6))
for i, ax in enumerate(axes.flat):
    ax.imshow(W[:, i].reshape(28, 28), cmap='gray')
    ax.axis('off')
plt.suptitle("Learned first-layer filters")
plt.show()
```
