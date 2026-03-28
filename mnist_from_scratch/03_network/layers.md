# layers.py — Dense (Fully Connected) Layer

## What this file does

This file implements a **dense layer** (also called a "fully connected layer" or "linear layer") — the most fundamental building block of a neural network. Every neuron in a dense layer is connected to every neuron in the previous layer by a learnable weight.

A dense layer performs one operation: **matrix multiplication plus a bias**.

```
z = X @ W + b
```

That's it. One line of linear algebra. But when you stack multiple dense layers with non-linear activations between them, you get a neural network that can learn to recognise handwritten digits.

---

## Key concepts

### The forward pass: matrix multiplication + bias

In plain English: "Take every input feature, multiply it by a weight, add them all up, and add a bias term."

**Math:**

$$z = XW + b$$

where:
- $X$ is the input matrix — shape `(batch_size, input_size)`
- $W$ is the weight matrix — shape `(input_size, output_size)`
- $b$ is the bias vector — shape `(1, output_size)`
- $z$ is the output — shape `(batch_size, output_size)`

**Plain English:** Each output neuron computes a weighted sum of all inputs, plus its own bias. The weight matrix $W$ contains one column per output neuron, and each column holds the weights connecting all inputs to that neuron.

### Concrete shape example (MNIST)

For the first hidden layer with `batch=64, input=784, output=128`:

```
X:  (64, 784)   — 64 flattened images, each 784 pixels
W:  (784, 128)  — 784 input connections × 128 neurons = 100,352 weights
b:  (1, 128)    — one bias per neuron
z:  (64, 128)   — 64 samples, each with 128 neuron outputs

Operation:
  (64, 784) @ (784, 128) + (1, 128)  →  (64, 128)
                                           ↑ bias broadcasts across all 64 rows
```

---

## The backward pass (chain rule)

During training, we need to compute three things:

1. **dW** — how much to adjust each weight
2. **db** — how much to adjust each bias
3. **dX** — the gradient to pass to the previous layer (chain rule)

Given `grad_output = dL/dz` (the gradient of the loss with respect to this layer's output, shape `(batch_size, output_size)`):

### Weight gradient: dW = Xᵀ @ dL/dz

$$\frac{\partial L}{\partial W} = X^T \cdot \frac{\partial L}{\partial z}$$

**Shape:** `(input_size, batch) @ (batch, output_size) = (input_size, output_size)` — same shape as W.

**Plain English:** "Each weight $W_{ij}$ connects input $i$ to output $j$. Its gradient is: how active was input $i$ (from $X^T$) times how much the output $j$ error signal is (from $dL/dz$)."

### Bias gradient: db = sum(dL/dz, axis=0)

$$\frac{\partial L}{\partial b} = \sum_{n=1}^{N} \frac{\partial L}{\partial z_n}$$

**Shape:** sum over batch → `(1, output_size)` — same shape as b.

**Plain English:** "The bias is shared across all samples in the batch. So we sum the gradients from every sample."

### Input gradient: dX = dL/dz @ Wᵀ

$$\frac{\partial L}{\partial X} = \frac{\partial L}{\partial z} \cdot W^T$$

**Shape:** `(batch, output_size) @ (output_size, input_size) = (batch, input_size)` — same shape as X.

**Plain English:** "Route the error signal backward through the weights. Each input feature receives a gradient proportional to how strongly it was connected (via $W^T$) to the outputs that had errors."

### Concrete backward shapes (MNIST first layer)

```
grad_output: (64, 128)    — dL/dz from the layer above

dW:  (784, 64) @ (64, 128)  = (784, 128)  — matches W shape ✓
db:  sum over 64 samples     = (1, 128)    — matches b shape ✓
dX:  (64, 128) @ (128, 784)  = (64, 784)   — matches X shape ✓
```

---

## He initialisation

### The problem

If we initialise weights randomly (e.g., standard normal $N(0, 1)$), the variance of the output grows with the number of inputs:

$$\text{Var}(z) = n_{\text{in}} \cdot \text{Var}(W) \cdot \text{Var}(X)$$

For 784 inputs with $\text{Var}(W) = 1$: the output variance is 784× the input variance. After several layers, values explode to astronomical numbers → training fails.

### The solution

**He initialisation** (also called Kaiming init, after Kaiming He who proposed it):

$$W \sim \mathcal{N}\left(0,\; \sqrt{\frac{2}{n_{\text{in}}}}\right)$$

**Plain English:** "Draw weights from a normal distribution with standard deviation $\sqrt{2/n_{\text{in}}}$."

The **factor of 2** accounts for ReLU killing ~half the neurons (those with $z < 0$). Since half the activations are zeroed out, the surviving half needs twice the variance to maintain the overall signal strength.

### Why this works

With He init, the output variance at each layer stays approximately equal to the input variance:

```
Var(z) = n_in × Var(W) × Var(X)
       = n_in × (2/n_in) × Var(X)
       = 2 × Var(X)
       ≈ Var(X)    (after ReLU kills ~half, the effective variance ≈ Var(X))
```

This keeps the signal magnitude roughly constant across all layers — both in the forward pass (activations don't explode/vanish) and the backward pass (gradients don't explode/vanish).

---

## Common mistakes

1. **Transposing the wrong matrix in the backward pass.** The correct formula is `dW = X.T @ grad_output`, NOT `grad_output.T @ X`. If you swap, the shapes will be wrong. Always verify: dW must have the same shape as W.

2. **Forgetting to store inputs during forward pass.** You need `self.inputs` in `backward()` to compute `dW = self.inputs.T @ grad_output`. If you don't save it, you can't compute weight gradients.

3. **Forgetting `keepdims=True` for db.** Without it, `np.sum(grad_output, axis=0)` returns shape `(output_size,)` instead of `(1, output_size)`, which can cause subtle broadcasting bugs.

4. **Using `np.random.randn` instead of `default_rng`.** The old `np.random.randn` uses global state, making experiments unreproducible when other code also uses random numbers. `default_rng` is self-contained.

5. **Wrong initialisation scale.** Using `sqrt(1/n)` (Xavier init) instead of `sqrt(2/n)` (He init) for ReLU networks. Xavier assumes the activation preserves all values (like tanh), but ReLU kills half of them, so you need the extra factor of 2.

---

## Try this

### 1. Experiment with initialisation

Try training with different weight scales and see what happens:

```python
# Too small: signals vanish
layer.W *= 0.001

# Too large: signals explode
layer.W *= 100.0

# Just right: He init (what we use)
layer.W = rng.normal(0, np.sqrt(2.0 / fan_in), size=shape)
```

### 2. Add a `num_parameters` property

```python
@property
def num_parameters(self):
    # Return the total number of trainable parameters (weights + biases)
    pass
```

### 3. Implement gradient checking

Numerically verify the analytical gradient by perturbing each weight by a tiny `ε` and computing `(loss(W+ε) - loss(W-ε)) / (2ε)`. The result should match the analytical gradient to within ~1e-5 relative error.

### 4. Implement a `DropoutLayer`

During training, randomly set a fraction of activations to zero (and scale the rest by `1/(1-p)` to maintain expected values). During inference, pass everything through unchanged. This is a powerful regularisation technique.
