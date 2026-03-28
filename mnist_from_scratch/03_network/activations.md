# activations.py — Activation Functions

## What this file does

This file implements **activation functions** — the non-linear "switches" that give a neural network its power. Without them, any stack of linear layers would mathematically collapse into a single linear layer, no matter how deep the network. Activation functions break that linearity and let the network learn complex, curved decision boundaries.

We implement three activations:

| Function | Where used | Output range |
|----------|-----------|-------------|
| **ReLU** | Hidden layers | [0, ∞) |
| **Sigmoid** | Binary classification (included for completeness) | (0, 1) |
| **Softmax** | Output layer (multi-class) | (0, 1), sums to 1 |

---

## Key concepts

### 1. Why do we need activation functions?

Consider two linear layers stacked together:

```
Layer 1:  z₁ = W₁·x + b₁
Layer 2:  z₂ = W₂·z₁ + b₂
```

Substitute layer 1 into layer 2:

```
z₂ = W₂·(W₁·x + b₁) + b₂
   = (W₂·W₁)·x + (W₂·b₁ + b₂)
   = A·x + c          ← still just a linear function!
```

No matter how many linear layers you stack, the result is always equivalent to a **single** linear transformation. That means a 100-layer linear network has exactly the same representational power as a 1-layer network — useless for learning complex patterns like handwritten digits.

Inserting a non-linear activation function `f` between layers breaks this:

```
a₁ = f(W₁·x + b₁)       ← non-linear!
z₂ = W₂·a₁ + b₂          ← can no longer be simplified
```

Now the composition is genuinely more powerful with each layer added.

### 2. Non-linearity

A function is non-linear if `f(a + b) ≠ f(a) + f(b)`. ReLU is non-linear because `max(0, -1 + 2) = 1` but `max(0, -1) + max(0, 2) = 0 + 2 = 2`.

### 3. Vanishing gradients

During backpropagation, gradients are **multiplied** through each layer. If the activation's derivative is small (e.g. sigmoid outputs values near 0 or 1 where the derivative ≈ 0), the gradient shrinks exponentially as it flows backward through many layers. Early layers barely learn — this is the **vanishing gradient problem**.

ReLU helps because its derivative is either 0 or 1 — no shrinking for active neurons.

### 4. Numerical stability

Naively computing `exp(1000)` or `log(0)` produces `inf` or `-inf`, which corrupt all subsequent calculations. We handle this with:
- **Softmax**: subtract the row-wise maximum before exponentiating
- **Sigmoid**: clip inputs to `[-500, 500]`

---

## The math

### ReLU (Rectified Linear Unit)

**Formula:**

$$\text{ReLU}(z) = \max(0,\, z)$$

**Plain English:** "If the input is positive, pass it through unchanged. If negative, output zero."

**Derivative:**

$$\text{ReLU}'(z) = \begin{cases} 1 & \text{if } z > 0 \\ 0 & \text{if } z \leq 0 \end{cases}$$

**Plain English:** "The gradient flows through unchanged for positive inputs, and is completely blocked for negative inputs."

### Sigmoid

**Formula:**

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

**Plain English:** "Squash any real number into a value between 0 and 1. Large positive inputs → close to 1. Large negative inputs → close to 0."

**Derivative:**

$$\sigma'(z) = \sigma(z) \cdot (1 - \sigma(z))$$

**Plain English:** "The gradient is largest (0.25) when z = 0, and shrinks toward zero for large |z|. This is why sigmoid causes vanishing gradients."

### Softmax

**Formula:**

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{C} e^{z_j}}$$

**Plain English:** "Convert a vector of raw scores (logits) into a probability distribution. Each output is positive and the whole vector sums to 1."

**Numerically stable version:**

$$\text{softmax}(z_i) = \frac{e^{z_i - \max(z)}}{\sum_{j} e^{z_j - \max(z)}}$$

This is mathematically identical (the `max(z)` terms cancel) but prevents `exp()` overflow because the largest exponent is now `exp(0) = 1`.

---

## The numerical stability trick for softmax

Why subtracting the max works — a concrete example:

```
z = [1000, 1001, 1002]

# Naive softmax (BROKEN):
exp(1000) = inf,  exp(1001) = inf,  exp(1002) = inf
softmax = [inf/inf, inf/inf, inf/inf] = [NaN, NaN, NaN]  ← disaster!

# Stable softmax (subtract max = 1002):
z_shifted = [-2, -1, 0]
exp(-2) = 0.135,  exp(-1) = 0.368,  exp(0) = 1.0
sum = 1.503
softmax = [0.090, 0.245, 0.665]  ← correct!
```

The mathematical proof that subtracting a constant `c` doesn't change the result:

```
exp(z_i - c) / Σ exp(z_j - c)
= exp(z_i)/exp(c)  /  Σ(exp(z_j)/exp(c))
= exp(z_i)/exp(c)  /  (1/exp(c)) · Σ exp(z_j)
= exp(z_i) / Σ exp(z_j)
= softmax(z_i)
```

---

## Code walkthrough

### ReLU

```python
def relu(z):
    return np.maximum(0, z)

# Input:  z.shape = (64, 128)   — batch of 64, hidden layer with 128 neurons
# Output: shape = (64, 128)     — same shape, negatives replaced with 0
```

### ReLU derivative

```python
def relu_derivative(z):
    return (z > 0).astype(z.dtype)

# Input:  z.shape = (64, 128)   — the ORIGINAL pre-activation values
# Output: shape = (64, 128)     — binary mask: 1.0 where z > 0, else 0.0
```

### Softmax

```python
def softmax(z):
    z_shifted = z - np.max(z, axis=1, keepdims=True)  # subtract row max
    exp_z = np.exp(z_shifted)                          # safe exponentials
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

# Input:  z.shape = (64, 10)    — batch of 64, 10 class logits
# Output: shape = (64, 10)      — probabilities, each row sums to 1.0
```

Key detail: `axis=1` and `keepdims=True`. The max and sum operate **per row** (per sample), and `keepdims=True` keeps the shape as `(64, 1)` so numpy broadcasting divides each row correctly.

---

## Common mistakes

1. **Forgetting the numerical stability trick in softmax.** Without subtracting the max, `exp()` overflows for logits > ~710, producing `NaN`. This is easy to miss in testing (small random values work fine) but fails during real training when weights grow.

2. **Using the activated output instead of `z` for the derivative.** The derivative functions take the **pre-activation** `z`, not `relu(z)`. If you pass `relu(z)` into `relu_derivative`, you'd get all 1s (since `relu(z) >= 0` always), which is wrong.

3. **Forgetting `keepdims=True` in softmax.** Without it, `np.max(z, axis=1)` returns shape `(64,)` instead of `(64, 1)`, and the subtraction broadcasts incorrectly — subtracting column-wise instead of row-wise.

4. **Applying softmax derivative separately during backprop.** When using cross-entropy loss with softmax, the combined gradient simplifies to `(predictions - targets) / N`. If you also multiply by the softmax Jacobian, you're differentiating twice.

5. **Sigmoid vanishing gradients.** Using sigmoid in hidden layers of a deep network causes training to stall because the maximum gradient is only 0.25, and it shrinks exponentially with depth. Use ReLU for hidden layers.

---

## Try this

### Implement Leaky ReLU

Leaky ReLU fixes the "dying ReLU" problem by allowing a small gradient (α = 0.01) for negative inputs, so neurons can recover:

$$\text{LeakyReLU}(z) = \begin{cases} z & \text{if } z > 0 \\ \alpha \cdot z & \text{if } z \leq 0 \end{cases}$$

```python
def leaky_relu(z, alpha=0.01):
    # Hint: use np.where(condition, value_if_true, value_if_false)
    pass

def leaky_relu_derivative(z, alpha=0.01):
    # Hint: derivative is 1 for z > 0, alpha for z <= 0
    pass
```

### Experiment

1. **Visualise activations:** Plot ReLU, sigmoid, and their derivatives on the range `[-5, 5]` using matplotlib. Where is the sigmoid gradient largest? Smallest?

2. **Test the softmax invariance:** Verify that `softmax(z)` and `softmax(z + 1000)` give the same result (they should — that's the whole point of the stability trick).

3. **Count dead neurons:** After a forward pass with random data, check what fraction of ReLU outputs are exactly 0. With He initialisation, roughly half should be active.
