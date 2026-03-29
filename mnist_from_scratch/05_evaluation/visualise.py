"""
visualise.py — Plotting and visualisation for training diagnostics.

Provides functions to plot:
  - Loss curves (train vs validation)
  - Accuracy curves (train vs validation)
  - Combined training history (2×1 subplot)
  - Sample predictions with true/predicted labels
  - Confusion matrix heatmap

All plots are saved to disk AND displayed interactively.

Usage:
    python -m 05_evaluation.visualise
"""

import importlib  # needed for digit-prefixed package imports
import os         # file path manipulation — join, dirname, abspath

import numpy as np            # numerical operations on arrays
import matplotlib             # base library (we configure rcParams below)
import matplotlib.pyplot as plt  # the pyplot state-machine API for creating figures

# ---------------------------------------------------------------------------
# Resolve the directory this file lives in (for saving plots next to it).
# Using __file__ ensures paths are relative to the source, not the cwd.
# All generated .png files land in 05_evaluation/ alongside this script.
# ---------------------------------------------------------------------------
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


# =========================================================================
# Style Configuration
# =========================================================================

def _apply_style():
    """
    Apply a clean, professional look to all plots.

    We configure matplotlib's rcParams once so every subsequent plot
    inherits the same font sizes, grid style, and layout settings.
    This avoids repeating style code in every function.
    """
    # rcParams is matplotlib's global configuration dictionary.  Setting it
    # once here means every subsequent plt.subplots() / ax.plot() call
    # inherits these values — no need to repeat styling in every function.
    plt.rcParams.update({
        "figure.facecolor": "white",       # white background → clean saved PNGs
        "axes.facecolor": "#fafafa",        # very light grey plot area (not pure white)
        "axes.grid": True,                  # gridlines help read exact values
        "grid.alpha": 0.3,                  # subtle grid so data stands out
        "grid.linestyle": "--",             # dashed to distinguish from data lines
        "axes.spines.top": False,           # remove top border → cleaner look
        "axes.spines.right": False,         # remove right border → Tufte-style
        "font.size": 11,                    # base font readable at 150 dpi
        "axes.titlesize": 14,              # titles slightly larger than body
        "axes.labelsize": 12,              # axis labels between title and body
        "legend.fontsize": 10,             # legend text slightly smaller
        "figure.dpi": 150,                 # high-res for crisp text on retina
        "savefig.bbox": "tight",           # auto-crop whitespace when saving
        "savefig.pad_inches": 0.2,         # thin padding so labels aren't clipped
    })


# =========================================================================
# Loss Curves
# =========================================================================

def plot_loss_curves(history, save_path=None):
    """
    Plot training and validation loss over epochs on the same axes.

    This is the single most important diagnostic plot in deep learning.
    By comparing the two curves you can immediately diagnose:
      - Underfitting: both curves are high and flat
      - Overfitting: train loss drops but val loss rises or plateaus
      - Good fit: both curves drop together and converge

    Parameters
    ----------
    history : dict
        Must contain 'train_loss' and 'val_loss' lists (one value per epoch).
    save_path : str or None
        If provided, save the figure to this path. Otherwise, don't save.
    """
    _apply_style()

    # Pull the per-epoch loss values recorded by the training loop.
    # Each list has one float per epoch: [epoch1_loss, epoch2_loss, …]
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    # 1-indexed epochs for human-readable x-axis (Epoch 1, 2, 3…)
    epochs = range(1, len(train_loss) + 1)

    # Create a single-axes figure with a comfortable aspect ratio
    fig, ax = plt.subplots(figsize=(8, 5))

    # Two curves on the same axes for direct visual comparison.
    # "o-" = solid line with circle markers; "s--" = dashed with squares.
    # Blue (#2196F3) = training, Red (#F44336) = validation — consistent
    # colour scheme used across all plots in this module.
    ax.plot(epochs, train_loss, "o-", color="#2196F3", linewidth=2,
            markersize=4, label="Training Loss")
    ax.plot(epochs, val_loss, "s--", color="#F44336", linewidth=2,
            markersize=4, label="Validation Loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Loss Curves — Training vs Validation")
    ax.legend(loc="upper right")

    # Force y-axis to start at 0 so the viewer can't be misled by a
    # zoomed-in view that exaggerates small differences.
    ax.set_ylim(bottom=0)

    if save_path:
        fig.savefig(save_path)  # writes the .png to disk
        print(f"  Saved loss curves to {save_path}")

    plt.show()       # display interactively (opens a window or inline in notebooks)
    plt.close(fig)   # free the figure's memory after display


# =========================================================================
# Accuracy Curves
# =========================================================================

def plot_accuracy_curves(history, save_path=None):
    """
    Plot training and validation accuracy over epochs.

    Accuracy is more intuitive than loss for communicating results:
    "97% of test images were classified correctly."

    The gap between train and val accuracy indicates overfitting:
      - Small gap → model generalises well
      - Large gap → model memorised the training data

    Parameters
    ----------
    history : dict
        Must contain 'train_accuracy' and 'val_accuracy' lists.
    save_path : str or None
        If provided, save the figure to this path.
    """
    _apply_style()

    # Per-epoch accuracy values — fractions in [0.0, 1.0]
    train_acc = history["train_accuracy"]
    val_acc = history["val_accuracy"]
    epochs = range(1, len(train_acc) + 1)  # 1-indexed for display

    fig, ax = plt.subplots(figsize=(8, 5))

    # Same colour scheme as loss curves: blue=train, red=validation
    ax.plot(epochs, train_acc, "o-", color="#2196F3", linewidth=2,
            markersize=4, label="Training Accuracy")
    ax.plot(epochs, val_acc, "s--", color="#F44336", linewidth=2,
            markersize=4, label="Validation Accuracy")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy Curves — Training vs Validation")
    ax.legend(loc="lower right")

    # Show the full [0, 1] range so accuracy improvements are in proper context.
    # 1.05 top gives a tiny margin so the 100% line isn't at the very edge.
    ax.set_ylim(0, 1.05)

    # Horizontal reference line at 95% — a common benchmark for MNIST.
    # Dotted + semi-transparent so it doesn't compete with actual data.
    ax.axhline(y=0.95, color="green", linestyle=":", alpha=0.5, label="95% target")
    ax.legend(loc="lower right")  # re-call to pick up the new hline entry

    if save_path:
        fig.savefig(save_path)
        print(f"  Saved accuracy curves to {save_path}")

    plt.show()
    plt.close(fig)


# =========================================================================
# Combined Training History (2×1 subplot)
# =========================================================================

def plot_training_history(history, save_path=None):
    """
    Create a 2×1 subplot figure with loss (top) and accuracy (bottom).

    This is the "dashboard" view: one glance tells you everything about
    how training went. Saved to 05_evaluation/training_curves.png by default.

    Parameters
    ----------
    history : dict
        Must contain 'train_loss', 'val_loss', 'train_accuracy', 'val_accuracy'.
    save_path : str or None
        Where to save. Defaults to 05_evaluation/training_curves.png.
    """
    _apply_style()

    # Default save location: right next to this source file
    if save_path is None:
        save_path = os.path.join(_THIS_DIR, "training_curves.png")

    # Unpack all four metric lists from the history dict
    train_loss = history["train_loss"]
    val_loss = history["val_loss"]
    train_acc = history["train_accuracy"]
    val_acc = history["val_accuracy"]
    epochs = range(1, len(train_loss) + 1)

    # 2×1 layout: loss on top, accuracy on bottom.  sharex=True links the
    # x-axes so zooming one panel zooms both — and removes duplicate tick labels.
    fig, (ax_loss, ax_acc) = plt.subplots(
        nrows=2, ncols=1, figsize=(9, 8), sharex=True
    )

    # ---- Top subplot: Loss ----
    ax_loss.plot(epochs, train_loss, "o-", color="#2196F3", linewidth=2,
                 markersize=4, label="Training Loss")
    ax_loss.plot(epochs, val_loss, "s--", color="#F44336", linewidth=2,
                 markersize=4, label="Validation Loss")
    ax_loss.set_ylabel("Cross-Entropy Loss")
    ax_loss.set_title("Training History", fontsize=16, fontweight="bold")
    ax_loss.legend(loc="upper right")
    ax_loss.set_ylim(bottom=0)  # anchor at zero for honest comparison

    # ---- Bottom subplot: Accuracy ----
    ax_acc.plot(epochs, train_acc, "o-", color="#2196F3", linewidth=2,
                markersize=4, label="Training Accuracy")
    ax_acc.plot(epochs, val_acc, "s--", color="#F44336", linewidth=2,
                markersize=4, label="Validation Accuracy")
    ax_acc.axhline(y=0.95, color="green", linestyle=":", alpha=0.5,
                   label="95% target")
    ax_acc.set_xlabel("Epoch")  # only label x on the bottom panel
    ax_acc.set_ylabel("Accuracy")
    ax_acc.legend(loc="lower right")
    ax_acc.set_ylim(0, 1.05)

    # h_pad = vertical gap in inches between the two subplots
    fig.tight_layout(h_pad=2.0)

    # Always save the combined dashboard — this is the canonical training summary
    fig.savefig(save_path)
    print(f"  Saved training history to {save_path}")

    plt.show()
    plt.close(fig)


# =========================================================================
# Sample Predictions Grid
# =========================================================================

def plot_sample_predictions(network, X_test, y_test, num_samples=16,
                            save_path=None):
    """
    Display a grid of test images with predicted vs true labels.

    Correct predictions are shown in green; wrong predictions in red.
    This gives a qualitative feel for what the network gets right and
    where it struggles (e.g., confusing 4 and 9).

    Parameters
    ----------
    network : NeuralNetwork
        A trained network with a .forward() method.
    X_test : ndarray, shape (N, 784)
        Flattened, normalised test images.
    y_test : ndarray, shape (N, 10)
        One-hot encoded test labels.
    num_samples : int
        Number of images to display. Must be a perfect square (e.g., 16).
    save_path : str or None
        Where to save. Defaults to 05_evaluation/sample_predictions.png.
    """
    _apply_style()

    if save_path is None:
        save_path = os.path.join(_THIS_DIR, "sample_predictions.png")

    # Arrange images in a square grid.  ceil(√16) = 4 → 4×4 grid.
    grid_size = int(np.ceil(np.sqrt(num_samples)))

    # Fixed seed so re-running the script shows the SAME random images.
    # This makes it easy to compare across model versions.
    rng = np.random.default_rng(seed=123)
    indices = rng.choice(X_test.shape[0], size=num_samples, replace=False)

    # Slice out the selected samples and run inference
    X_sample = X_test[indices]       # (num_samples, 784)
    y_sample = y_test[indices]       # (num_samples, 10) one-hot
    predictions = network.forward(X_sample)  # (num_samples, 10) softmax probs

    # Convert probability vectors → single integer class labels
    pred_classes = np.argmax(predictions, axis=1)  # predicted digit
    true_classes = np.argmax(y_sample, axis=1)     # actual digit

    # Create the image grid — each cell is 2" wide, 2.3" tall (extra for title)
    fig, axes = plt.subplots(
        grid_size, grid_size,
        figsize=(grid_size * 2, grid_size * 2.3)
    )
    fig.suptitle("Sample Predictions — Test Set",
                 fontsize=16, fontweight="bold", y=1.01)

    for idx in range(grid_size * grid_size):
        # axes.flat gives us a 1-D iterator over the 2-D axes array
        ax = axes.flat[idx]

        if idx < num_samples:
            # Undo the flattening: (784,) → (28, 28) for imshow
            image = X_sample[idx].reshape(28, 28)
            pred = pred_classes[idx]
            true = true_classes[idx]

            # gray_r = reversed greyscale (0=white, 1=black) matches how
            # we think of ink on paper.  "nearest" avoids blurry interpolation.
            ax.imshow(image, cmap="gray_r", interpolation="nearest")

            # Colour-code the title so correct/wrong jumps out visually.
            # Green (#2E7D32) = correct, Red (#C62828) = wrong.
            is_correct = (pred == true)
            title_color = "#2E7D32" if is_correct else "#C62828"
            # "P:3  T:3" reads as "Predicted 3, True 3"
            title_text = f"P:{pred}  T:{true}"
            ax.set_title(title_text, fontsize=10, color=title_color,
                         fontweight="bold")
        else:
            # Hide unused grid cells (e.g., 16 images in a 5×5 grid)
            ax.set_visible(False)

        # Pixel-coordinate ticks are meaningless for digit images
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(save_path)
    print(f"  Saved sample predictions to {save_path}")

    plt.show()
    plt.close(fig)


# =========================================================================
# Confusion Matrix Heatmap
# =========================================================================

def plot_confusion_matrix(cm, class_names=None, save_path=None):
    """
    Display the confusion matrix as a colour-coded heatmap.

    Darker cells = more samples. Diagonal cells = correct predictions.
    Off-diagonal cells reveal systematic errors (e.g., many 5s predicted as 3s).

    Parameters
    ----------
    cm : ndarray, shape (C, C)
        Confusion matrix where cm[pred][true] = count.
        Rows = predicted class, columns = true class.
    class_names : list of str or None
        Labels for each class. Defaults to ["0", "1", ..., "9"].
    save_path : str or None
        Where to save. Defaults to 05_evaluation/confusion_matrix.png.
    """
    _apply_style()

    if save_path is None:
        save_path = os.path.join(_THIS_DIR, "confusion_matrix.png")

    num_classes = cm.shape[0]
    # Default class names for MNIST: digits "0" through "9"
    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    fig, ax = plt.subplots(figsize=(9, 8))

    # imshow treats the 2D array as an image: each cell gets a colour
    # proportional to its value.  "Blues" colourmap: white = 0, dark blue = max.
    # Diagonal cells (correct predictions) should be the darkest.
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")

    # Colour bar on the right maps colours back to numeric counts
    # fraction/pad control its size and spacing relative to the axes
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Count", fontsize=11)

    # Place tick marks at integer positions (one per class)
    tick_positions = np.arange(num_classes)
    ax.set_xticks(tick_positions)
    ax.set_yticks(tick_positions)
    ax.set_xticklabels(class_names, fontsize=10)
    ax.set_yticklabels(class_names, fontsize=10)
    ax.set_xlabel("True Label", fontsize=12)
    ax.set_ylabel("Predicted Label", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=16, fontweight="bold")

    # Annotate every cell with the numeric count so the plot is self-contained.
    # Text colour adapts to the cell's background: white on dark cells for
    # contrast, black on light cells.  The threshold at max/2 is a simple
    # heuristic that works well with the "Blues" colourmap.
    threshold = cm.max() / 2.0
    for i in range(num_classes):
        for j in range(num_classes):
            value = cm[i, j]
            text_color = "white" if value > threshold else "black"
            # text(x, y, …) — x = column index, y = row index (imshow convention)
            ax.text(j, i, str(value), ha="center", va="center",
                    fontsize=9, color=text_color, fontweight="bold")

    fig.tight_layout()
    fig.savefig(save_path)
    print(f"  Saved confusion matrix to {save_path}")

    plt.show()
    plt.close(fig)


# =========================================================================
# Entrypoint — run:  python -m 05_evaluation.visualise
# =========================================================================

if __name__ == "__main__":
    # Running as:  python -m 05_evaluation.visualise
    # This generates all diagnostic plots for the current model.
    print("=" * 60)
    print("  Visualisation — Generating All Plots")
    print("=" * 60)

    # --- Import the evaluation pipeline to get a trained model + data ---
    # evaluate_model() either loads a saved model or trains from scratch,
    # then returns the network, predictions, metrics, and raw data.
    from .evaluate import evaluate_model

    results = evaluate_model()

    # --- Plot training history (only available if we just trained) ---
    # If the model was loaded from disk, there's no training history to plot.
    if results["history"] is not None:
        print("\n── Plotting training curves ──")
        plot_training_history(results["history"])
    else:
        print("\n── Skipping training curves (model was loaded, no history) ──")
        print("  To see training curves, delete the saved model and re-run:")
        print("    rm 06_deploy/saved_models/mnist_model.npz")
        print("    python -m 05_evaluation.visualise")

    # --- Plot sample predictions ---
    # Shows a 4×4 grid of test images with predicted vs true labels.
    # Wrong predictions are highlighted in red for quick visual inspection.
    print("\n── Plotting sample predictions ──")
    plot_sample_predictions(
        results["network"],
        results["test_images"],
        results["test_labels"],
        num_samples=16,
    )

    # --- Plot confusion matrix ---
    # Heatmap showing which digit pairs the model confuses most often.
    print("\n── Plotting confusion matrix ──")
    plot_confusion_matrix(results["confusion_matrix"])

    print("\n✓ All plots generated!")
