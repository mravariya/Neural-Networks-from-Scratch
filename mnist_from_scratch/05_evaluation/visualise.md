# `visualise.py` — Plotting Training Diagnostics and Model Performance

## What this file does

This module generates five types of diagnostic plots that let you visually inspect how training went and where the model succeeds or fails:

| Function | What it shows | Saved to |
|---|---|---|
| `plot_loss_curves(history)` | Train vs validation loss over epochs | *(optional save_path)* |
| `plot_accuracy_curves(history)` | Train vs validation accuracy over epochs | *(optional save_path)* |
| `plot_training_history(history)` | Combined 2×1 dashboard (loss + accuracy) | `training_curves.png` |
| `plot_sample_predictions(network, X, y)` | Grid of test images with predicted/true labels | `sample_predictions.png` |
| `plot_confusion_matrix(cm)` | Heatmap of the 10×10 confusion matrix | `confusion_matrix.png` |

Every function both saves a `.png` file to disk (via `plt.savefig()`) and displays the plot interactively (via `plt.show()`). The saved images are useful for documentation, reports, and sharing; the interactive display lets you zoom and inspect details.

---

## Key concepts

| Concept | Why it matters |
|---|---|
| **Loss curves** | The single most important training diagnostic. Plotting train and validation loss side-by-side immediately reveals whether the model is underfitting, overfitting, or converging well. |
| **Learning diagnostics** | Rather than guessing, plots let you *see* what's happening inside training. Is the learning rate too high? Too low? Is the model capacity sufficient? The curves tell you. |
| **Confusion matrix heatmap** | A colour-coded version of the numeric confusion matrix. Patterns (e.g., a bright off-diagonal cell) jump out visually in ways that a table of numbers can't convey. |
| **matplotlib rcParams** | Matplotlib's global configuration system. Setting style once via `rcParams.update()` gives all plots a consistent, professional look without repeating style code. |
| **savefig + show pattern** | `savefig()` writes to disk (for reports); `show()` opens an interactive window (for exploration). Calling both ensures you always have a persisted copy AND can interact live. |

---

## How to read loss curves

Loss curves are the "vital signs" of training. Here's how to diagnose the four common patterns:

### 1. Good fit (healthy training)

```
Loss
 │╲
 │ ╲ ── train (blue, solid)
 │  ╲╲
 │   ╲╲── val (red, dashed)
 │    ╲╲
 │     ══════  ← both converge together
 └──────────── Epoch
```

**What you see:** Both curves drop together and level off at similar values.

**What it means:** The model is learning general patterns that work on unseen data. The small gap between train and val is normal — the model always fits training data slightly better.

### 2. Overfitting

```
Loss
 │
 │      ╱── val (rises or plateaus)
 │     ╱
 │  ──╱──────
 │  ╲
 │   ╲── train (keeps dropping)
 │    ╲
 │     ───── ← train approaches 0
 └──────────── Epoch
```

**What you see:** Training loss keeps dropping, but validation loss stops improving or starts *increasing*.

**What it means:** The model is memorising training examples instead of learning generalisable features. The growing gap between the curves is the **generalisation gap**. Remedies: more training data, data augmentation, dropout, early stopping, or a smaller model.

### 3. Underfitting

```
Loss
 │ ═══════════ ← both stay high
 │ ═══════════
 │
 │
 └──────────── Epoch
```

**What you see:** Both curves are high and flat, barely decreasing.

**What it means:** The model isn't powerful enough to learn the patterns in the data, or the learning rate is too low for training to make progress. Remedies: larger model (more neurons/layers), higher learning rate, more epochs.

### 4. Learning rate too high

```
Loss
 │ ╱╲  ╱╲  ╱╲
 │╱  ╲╱  ╲╱  ╲ ← chaotic oscillation
 │
 └──────────── Epoch
```

**What you see:** Loss oscillates wildly instead of decreasing smoothly.

**What it means:** The optimiser is taking steps that are too large, overshooting the minimum on every step. Remedy: reduce the learning rate.

---

## Code walkthrough

### Style configuration: `_apply_style()`

```python
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    ...
})
```

Instead of styling each plot individually, we set global defaults once. Key choices:

- **Remove top/right spines**: Following Edward Tufte's principle of maximising the data-to-ink ratio. Borders that don't convey information are removed.
- **Light grey background** (`#fafafa`): Subtle contrast with the white figure background helps visually separate the plot area.
- **Dashed grid at 30% alpha**: Gridlines help read exact values but shouldn't compete with the data.
- **150 DPI**: Produces crisp text on high-resolution (retina) displays without huge file sizes.

### Loss and accuracy curves

```python
ax.plot(epochs, train_loss, "o-", color="#2196F3", linewidth=2,
        markersize=4, label="Training Loss")
ax.plot(epochs, val_loss, "s--", color="#F44336", linewidth=2,
        markersize=4, label="Validation Loss")
```

Both curves use a consistent colour scheme across the module:
- **Blue** (`#2196F3`, Material Design Blue 500) = training metrics
- **Red** (`#F44336`, Material Design Red 500) = validation metrics

The format strings encode line style and markers:
- `"o-"` = solid line with circle markers (training)
- `"s--"` = dashed line with square markers (validation)

Using both colour AND line style/marker means the plots are distinguishable even in black-and-white printouts.

### Combined dashboard: `plot_training_history()`

```python
fig, (ax_loss, ax_acc) = plt.subplots(nrows=2, ncols=1, figsize=(9, 8), sharex=True)
```

`sharex=True` is important: it links the x-axes of both subplots so they always show the same epoch range. This means:
- Zooming one panel zooms both
- Only the bottom panel needs x-tick labels (reducing clutter)
- You can visually correlate "loss started rising at epoch 10" with "accuracy plateaued at epoch 10"

### Sample predictions grid

```python
rng = np.random.default_rng(seed=123)
indices = rng.choice(X_test.shape[0], size=num_samples, replace=False)
```

We use a fixed random seed so every run shows the *same* 16 images. This makes it easy to compare model versions — if image #7 was wrong before and correct now, you can see the improvement.

```python
is_correct = (pred == true)
title_color = "#2E7D32" if is_correct else "#C62828"
```

Colour-coding correct (green) vs wrong (red) predictions makes errors pop out immediately. A quick scan of the grid tells you roughly how many and which types of mistakes the model makes.

### Confusion matrix heatmap

```python
im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
```

`imshow` treats the 2D numpy array as an image. The "Blues" colourmap maps:
- Low values (few samples) → white/light blue
- High values (many samples) → dark blue

On a good model, the diagonal cells are dark (many correct predictions) and off-diagonal cells are white (few errors). A bright off-diagonal cell signals a systematic confusion (e.g., the model consistently predicts 4 when it sees 9).

```python
threshold = cm.max() / 2.0
text_color = "white" if value > threshold else "black"
```

Text annotations on each cell make the exact counts readable. The contrast logic ensures text is always visible: white text on dark cells, black text on light cells.

---

## Common mistakes

### 1. Forgetting `plt.close(fig)` after `plt.show()`

```python
# BAD — figure stays in memory, accumulating across many calls
plt.show()
# ...next function creates another figure...

# GOOD — explicitly free the figure after displaying
plt.show()
plt.close(fig)
```

Each `plt.subplots()` allocates memory for the figure. If you create dozens of plots without closing them, you'll eventually run out of memory. `plt.close(fig)` releases the specific figure object.

### 2. Saving after `plt.show()` and getting a blank image

```python
# BAD — show() clears the figure in some backends
plt.show()
fig.savefig("plot.png")  # saves a blank white image!

# GOOD — save before show
fig.savefig("plot.png")
plt.show()
```

Some matplotlib backends clear the figure when `show()` is called. Always `savefig()` first, then `show()`. Our code follows this order in every function.

### 3. Not setting `ylim(bottom=0)` on loss curves

```python
# MISLEADING — if loss ranges from 0.12 to 0.15, matplotlib auto-scales
# the y-axis to [0.12, 0.15], making a tiny change look dramatic
ax.plot(epochs, loss)

# HONEST — anchoring at 0 shows the true magnitude
ax.set_ylim(bottom=0)
```

Auto-scaled axes can make a 2% difference look like a 50% improvement. Starting the y-axis at 0 gives an honest visual impression.

### 4. Using a sequential colourmap for the confusion matrix that doesn't start at white

```python
# BAD — "viridis" starts at dark purple, so zero-count cells aren't white
ax.imshow(cm, cmap="viridis")

# GOOD — "Blues" starts at white (zero) → dark blue (max)
ax.imshow(cm, cmap="Blues")
```

For confusion matrices, a colourmap that starts at white (= zero errors) and goes to a dark colour (= many samples) is most intuitive. "Blues", "Greens", and "Oranges" all work well.

### 5. Plotting training curves from a loaded model (no history)

```python
# CRASH — history is None when model was loaded from disk
plot_training_history(results["history"])
```

If the model was loaded from a saved `.npz` file rather than trained in this session, there is no training history. Our `__main__` block checks for this explicitly and prints a helpful message instead of crashing.

---

## Try this

1. **Add a learning rate curve.** The `history` dict also contains `"learning_rate"` — a list of the LR at each epoch. Add a third subplot (or a twin y-axis on the loss plot) showing how the learning rate decayed over training. Correlate the LR drops with sudden changes in the loss curve.

2. **Plot per-class accuracy.** Using the classification report data, create a bar chart showing accuracy (or F1-score) for each digit. Which digits does the model find hardest? Compare this to the confusion matrix.

3. **Highlight the worst predictions.** Instead of random samples, find the test images where the model was *most confident* but *wrong* — i.e., where `max(softmax_output)` is high but the argmax doesn't match the true label. These reveal systematic blind spots.

4. **Animate training.** Save sample prediction grids at multiple checkpoints during training (epoch 1, 5, 10, 15, 20) and view them as a flipbook. You'll see the model's predictions go from random to accurate over time.

5. **Normalise the confusion matrix.** Divide each column by its sum to get percentages instead of raw counts. This compensates for class imbalance (if any) and makes it easier to compare recall across classes.
