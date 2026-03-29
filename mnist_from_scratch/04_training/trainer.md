# Trainer — The Training Loop

## The big picture

Training a neural network is a loop:

```
for each epoch:
    for each mini-batch:
        1. Forward pass    → predictions
        2. Compute loss    → how wrong are we?
        3. Backward pass   → which weights caused the error?
        4. Optimiser step  → nudge the weights to reduce the error
```

That's it. Everything else (learning rate schedules, metrics, early stopping) is built on top of this core loop.

---

## Mini-Batch SGD: Why batches?

Instead of computing the gradient on the entire training set (60,000 images) or on a single image, we use **mini-batches** (typically 32–256 samples).

### Three flavours of gradient descent

| Method | Batch Size | Pros | Cons |
|--------|-----------|------|------|
| **Full-batch GD** | All N samples | Exact gradient, smooth convergence | Slow per step, huge memory, gets stuck in sharp minima |
| **Pure SGD** | 1 sample | Fast per step, good at escaping local minima | Very noisy, can't leverage vectorised hardware |
| **Mini-batch SGD** | 32–256 | Best of both worlds | Need to choose batch size |

### Why is noise actually good?

Mini-batch gradients are noisy approximations of the true gradient. This noise acts like a **regulariser**:
- It prevents the model from settling into sharp, narrow minima (which tend to generalise poorly).
- It helps the model find **flat minima**, which are robust to small weight perturbations and generalise better to unseen data.

Think of it like shaking a box of balls: the balls settle into the deepest, widest valleys — not into tiny crevices where they'd be easily knocked out.

---

## Walking through one training step

Let's trace exactly what happens for a single mini-batch of 64 MNIST images:

### Step 1: Forward pass

```
Input: X_batch (64, 784)           ← 64 flattened images
  → Dense(784, 128) → z1 (64, 128) → ReLU → a1 (64, 128)
  → Dense(128, 64)  → z2 (64, 64)  → ReLU → a2 (64, 64)
  → Dense(64, 10)   → z3 (64, 10)  → Softmax → predictions (64, 10)
```

Each of the 64 images now has a 10-dimensional probability vector: "30% chance this is a 3, 60% chance it's a 5, ..."

### Step 2: Compute loss

```
loss = cross_entropy(predictions, targets)
     = -mean( sum( target * log(prediction) ) )
     ≈ 0.35  (for a partially trained network)
```

A single scalar number that says "on average, how surprised the model is by the correct answer."

### Step 3: Backward pass

```
loss_gradient = (predictions - targets) / 64     ← (64, 10)
  → Layer 2 backward → dW2, db2 stored; gradient (64, 64)
  → × relu_derivative(z2) → gradient (64, 64)
  → Layer 1 backward → dW1, db1 stored; gradient (64, 128)
  → × relu_derivative(z1) → gradient (64, 128)
  → Layer 0 backward → dW0, db0 stored; gradient (64, 784) ← not used
```

After this, every layer has `dW` and `db` attributes filled with "how much each weight contributed to the loss."

### Step 4: Optimiser step

```
For each layer:
    v_W = 0.9 * v_W - 0.1 * dW     ← momentum update
    v_b = 0.9 * v_b - 0.1 * db
    W += v_W                         ← apply to weights
    b += v_b
```

Weights are nudged in the direction that reduces the loss, smoothed by momentum from previous batches.

---

## Train/validation split: Detecting overfitting

We split the 60,000 MNIST training images into:
- **Training set** (54,000): The network learns from these.
- **Validation set** (6,000): The network is evaluated on these but NEVER trained on them.
- **Test set** (10,000): Completely untouched until the very end.

### Why not just use all 60,000 for training?

Because we need to know if the model is **memorising** (overfitting) or **learning** (generalising).

**Signs of overfitting:**
- Training accuracy keeps improving, but validation accuracy plateaus or drops.
- Training loss keeps decreasing, but validation loss starts increasing.

```
Epoch  Train_acc  Val_acc   ← What's happening?
  1      0.85      0.84    ← Normal: both improving
  5      0.95      0.94    ← Good: still improving
 10      0.99      0.96    ← Starting to overfit (gap growing)
 20      1.00      0.95    ← Overfitting: memorised training data
```

The validation set is our "canary in the coal mine" — it warns us when the model stops learning useful patterns and starts memorising noise.

---

## Expected output

When you run `python -m 04_training.trainer`, you should see something like:

```
  Epoch   1/20  │  lr 0.10000  │  train_loss 0.4132  val_loss 0.2015  │  train_acc 0.8847  val_acc 0.9418  │  3.2s
  Epoch   2/20  │  lr 0.10000  │  train_loss 0.1812  val_loss 0.1498  │  train_acc 0.9482  val_acc 0.9572  │  3.1s
  ...
  Epoch  20/20  │  lr 0.01250  │  train_loss 0.0078  val_loss 0.0742  │  train_acc 0.9982  val_acc 0.9768  │  3.0s

  Test accuracy: 0.9755  (97.55%)
  ✓ Target achieved! (>= 95%)
```

Key things to notice:
- **Train loss** decreases steadily (the model is learning).
- **Val loss** decreases initially then may plateau or slightly increase (slight overfitting is normal).
- **LR drops** at epochs 5, 10, 15 — you can often see the val loss drop slightly right after.
- **Final test accuracy** should be **≥ 95%**, typically around **97%**.

---

## Common mistakes

1. **Not shuffling between epochs**: If the same batch order is used every epoch, the model can "memorise" the batch sequence. Always re-shuffle at the start of each epoch.

2. **Using the test set as validation**: If you tune hyperparameters based on test-set performance, the test set is no longer "unseen." Your reported accuracy is now optimistically biased. Keep the test set locked away until the final evaluation.

3. **Forgetting to update the learning rate**: If the scheduler computes a new LR but you forget to call `optimiser.set_learning_rate()`, the LR stays at its initial value. Our `train()` function handles this automatically.

4. **Computing metrics inside the training loop**: If you compute accuracy by doing another forward pass inside `train_one_epoch`, you waste compute and may overwrite internal state needed for backprop. Compute metrics AFTER the epoch's training is done.

5. **Not clipping or checking for NaN**: If the learning rate is too high, loss can become NaN (not-a-number) due to numerical overflow. If you see NaN, reduce the learning rate.

---

## Try this

1. **Change the architecture**: Try `[784, 256, 128, 64, 10]` (deeper) or `[784, 32, 10]` (shallower). How does accuracy change? How about training time?

2. **Change the batch size**: Try 16, 128, 512. Smaller batches are noisier but update more often. Larger batches are smoother but update fewer times per epoch.

3. **Plot the training curves**: Use matplotlib to plot train_loss, val_loss, train_acc, and val_acc across epochs. Can you see where overfitting begins?

4. **Add early stopping**: Stop training when val_loss hasn't improved for 3 consecutive epochs. Does this save time without hurting accuracy?

5. **Try training for 50 epochs**: Does accuracy keep improving? When does overfitting become severe?
