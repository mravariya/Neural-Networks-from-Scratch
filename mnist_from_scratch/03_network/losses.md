# losses.py — Loss Functions

## What this file does

This file implements the **cross-entropy loss function** — the standard way to measure how wrong a classification model's predictions are. The loss tells the optimiser "how far off are we?" and the gradient tells it "which direction to adjust."

We also implement the **combined softmax + cross-entropy gradient**, which is the elegant shortcut that makes backpropagation through the output layer beautifully simple.

---

## Key concepts

### Intuition: how surprised are we?

Cross-entropy measures **surprise**. If I tell you "the sun rose this morning," you're not surprised (low cross-entropy). If I tell you "the sun rose in the west," you're very surprised (high cross-entropy).

Applied to a neural network:
- Model predicts 90% chance of "7" and the image IS a 7 → low loss (not surprised)
- Model predicts 1% chance of "7" and the image IS a 7 → high loss (very surprised)
- Model predicts 90% chance of "3" and the image is actually a 7 → high loss (wrong and confident)

The key insight: **cross-entropy penalises confident wrong answers much more than uncertain ones.** This is exactly the behaviour we want — it forces the model to be calibrated.

### The formula

$$L = -\frac{1}{N} \sum_{n=1}^{N} \sum_{c=1}^{C} t_{nc} \cdot \log(p_{nc})$$

where:
- $N$ = number of samples in the batch
- $C$ = number of classes (10 for MNIST)
- $t_{nc}$ = target probability (1 for the correct class, 0 for others — one-hot)
- $p_{nc}$ = predicted probability (softmax output)

**Plain English:** "For each sample, look at the predicted probability for the correct class, take the negative log, and average over the batch."

Since targets are one-hot (only one $t_{nc} = 1$ per sample), the inner sum collapses:

$$L = -\frac{1}{N} \sum_{n=1}^{N} \log(p_{n,\, c^*_n})$$

where $c^*_n$ is the correct class for sample $n$.

### Why the negative log?

```
If prediction p = 0.9:   -log(0.9) ≈ 0.105   → small loss  (good)
If prediction p = 0.5:   -log(0.5) ≈ 0.693   → medium loss
If prediction p = 0.01:  -log(0.01) ≈ 4.605  → huge loss   (bad)
If prediction p = 0.001: -log(0.001) ≈ 6.908 → enormous    (very bad)
```

The $-\log$ curve creates a steep penalty as $p \to 0$. The model is punished exponentially for being confidently wrong.

---

## Why cross-entropy beats MSE for classification

Mean Squared Error (MSE) seems like a natural choice: `(prediction - target)²`. But for classification with softmax, it has a critical flaw:

### The gradient problem

With MSE, the gradient is:
$$\frac{\partial L_{\text{MSE}}}{\partial z} = 2(p - t) \cdot \sigma'(z)$$

That $\sigma'(z)$ term (the softmax/sigmoid derivative) is small when the prediction is near 0 or 1. So when the model is **confidently wrong** ($p \approx 0$ for the correct class), the gradient is tiny and learning stalls.

With cross-entropy + softmax, the gradient is:
$$\frac{\partial L_{\text{CE}}}{\partial z} = p - t$$

No $\sigma'(z)$ term! The gradient is **proportional to the error** — large when wrong, small when correct. Learning is fast when it matters most.

---

## The softmax + cross-entropy gradient shortcut

This is one of the most beautiful results in neural network math.

### The long way

To backpropagate through cross-entropy and then through softmax, you'd need:

$$\frac{\partial L}{\partial z} = \frac{\partial L}{\partial p} \cdot \frac{\partial p}{\partial z}$$

where $\partial L / \partial p$ involves $-t/p$ terms, and $\partial p / \partial z$ is the full softmax Jacobian matrix (a $C \times C$ matrix per sample). This is messy and slow.

### The shortcut

When you work through the algebra, everything cancels beautifully:

$$\frac{\partial L}{\partial z} = \frac{p - t}{N}$$

**Plain English:** "The gradient is simply the difference between what the model predicted and what the answer actually was, divided by the batch size."

### Why it simplifies

For the correct class $c^*$:
- $\partial L / \partial p_{c^*} = -1/p_{c^*}$
- Softmax Jacobian: $\partial p_{c^*} / \partial z_{c^*} = p_{c^*}(1 - p_{c^*})$
- Combined: $-1/p_{c^*} \cdot p_{c^*}(1 - p_{c^*}) = -(1 - p_{c^*}) = p_{c^*} - 1$

For other classes $j \neq c^*$:
- $\partial L / \partial p_j = 0$ (target is 0)
- But the softmax Jacobian couples all outputs, adding a $-p_j \cdot (-1/p_{c^*}) \cdot p_{c^*} = p_j$ term

The result: gradient for class $j$ = $p_j - t_j$ for all $j$. Elegantly uniform.

---

## Numerical stability: the log(0) problem

If the softmax output is exactly 0 for some class (which can happen with very negative logits), then `log(0) = -inf`, which poisons the entire loss computation.

We prevent this by **clipping** the predictions:

```python
predictions_clipped = np.clip(predictions, 1e-15, 1 - 1e-15)
```

`1e-15` is tiny enough that it doesn't affect normal predictions, but prevents `-inf`. The resulting maximum loss per sample is `-log(1e-15) ≈ 34.5`, which is large but finite.

---

## Code walkthrough

### Computing the loss

```python
def cross_entropy_loss(predictions, targets):
    n = predictions.shape[0]
    predictions_clipped = np.clip(predictions, 1e-15, 1 - 1e-15)
    loss = -np.sum(targets * np.log(predictions_clipped)) / n
    return loss

# predictions: (64, 10) — softmax outputs for 64 samples, 10 classes
# targets:     (64, 10) — one-hot labels
# loss:        scalar   — single number summarising the batch error
```

Step by step:
1. `np.log(predictions_clipped)` — take element-wise log → shape `(64, 10)`
2. `targets * log_probs` — multiply by one-hot targets → only correct-class terms survive
3. `np.sum(...)` — sum all surviving terms → scalar
4. `/ n` — average over the batch
5. Negate with `-` — because log of probabilities is negative

### Computing the gradient

```python
def cross_entropy_gradient(predictions, targets):
    n = predictions.shape[0]
    return (predictions - targets) / n

# Output: (64, 10) — gradient for each logit, ready for backward pass
```

This output goes directly into the last dense layer's `backward()` method. The softmax derivative is already accounted for.

---

## Common mistakes

1. **Computing `log(0)`.** If you forget to clip, any zero prediction will produce `-inf`, which propagates through all subsequent computations as `NaN`. Always clip before taking the log.

2. **Forgetting to average over the batch.** The `/ N` is important! Without it, the loss (and gradients) scale with the batch size, meaning the effective learning rate changes when you change the batch size. Dividing by N keeps things consistent.

3. **Applying softmax derivative during backprop.** The gradient `(predictions - targets) / N` already accounts for the softmax derivative. If you multiply by the softmax Jacobian again, you're effectively differentiating twice, which produces wrong gradients and the network won't learn.

4. **Using integer labels instead of one-hot.** The formula `targets * log(predictions)` requires `targets` to be one-hot `(N, 10)`, not integer labels `(N,)`. If you pass integers, numpy will broadcast incorrectly and the loss will be wrong.

5. **Confusing the loss value with accuracy.** A loss of 0.3 doesn't mean 30% error. Cross-entropy loss is in "nats" (natural log units). For 10-class uniform random guessing, the expected loss is $-\log(0.1) \approx 2.30$. A loss of 0.3 is quite good.

---

## Try this

### 1. Implement mean squared error loss

```python
def mse_loss(predictions, targets):
    # L = (1/N) * sum((predictions - targets)²)
    pass

def mse_gradient(predictions, targets):
    # dL/dp = 2 * (predictions - targets) / N
    # Note: you'd also need the softmax Jacobian — that's why CE is simpler!
    pass
```

Train the network with MSE instead of cross-entropy and compare the learning speed. You should see that cross-entropy converges significantly faster.

### 2. Implement label smoothing

Instead of hard one-hot targets `[0, 0, 1, 0, ...]`, use soft targets like `[0.01, 0.01, 0.93, 0.01, ...]`. This prevents the model from becoming overconfident and often improves generalisation.

```python
def smooth_labels(targets, smoothing=0.1):
    # Hint: targets = targets * (1 - smoothing) + smoothing / num_classes
    pass
```

### 3. Track loss over training

Plot the training loss and validation loss per epoch. You should see both decrease initially, but validation loss will eventually plateau or increase (overfitting).
