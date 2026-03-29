"""
evaluate.py — Run the trained MNIST model against the held-out test set.

This script is the final checkpoint in our pipeline:
  1. Load a previously saved model (or train a fresh one if none exists)
  2. Run every test image through the network
  3. Print overall accuracy, per-class precision/recall/F1, and confusion matrix

Think of this as the "exam day" for the neural network — the test set
contains images it has NEVER seen during training or validation.

Usage:
    python -m 05_evaluation.evaluate
"""

import importlib  # needed because our package dirs start with digits (01_, 02_, ...)
import os         # file path operations — joining, existence checks
import sys        # unused but available for future CLI argument parsing

import numpy as np  # all numeric operations run through numpy

# ---------------------------------------------------------------------------
# Cross-package imports (digit-prefixed packages require importlib)
# ---------------------------------------------------------------------------
# Python identifiers can't start with a digit, so "import 02_etl.preprocess"
# is a SyntaxError.  importlib.import_module() accepts any valid module-name
# string, bypassing the parser's identifier rules.  We immediately bind the
# functions we need to module-level names so the rest of the code reads like
# a normal import.

# Data loading and preprocessing — gives us the full MNIST pipeline
_preprocess = importlib.import_module("02_etl.preprocess")
prepare_mnist = _preprocess.prepare_mnist  # returns dict with train/val/test splits

# Network class — we need it to reconstruct the architecture when loading
_network_mod = importlib.import_module("03_network.network")
NeuralNetwork = _network_mod.NeuralNetwork

# Training function — only called if no saved model exists on disk
_trainer = importlib.import_module("04_training.trainer")
train = _trainer.train  # returns a history dict with loss/accuracy per epoch

# Evaluation metrics — accuracy, confusion matrix, classification report
_metrics = importlib.import_module("04_training.metrics")
accuracy = _metrics.accuracy                       # (predictions, targets) → float
confusion_matrix = _metrics.confusion_matrix       # (predictions, targets) → (C, C) array
classification_report = _metrics.classification_report  # prints + returns per-class stats

# Model persistence — save/load numpy weight arrays to/from .npz files
_save_load = importlib.import_module("06_deploy.save_load")
save_model = _save_load.save_model    # (network, filepath) → writes .npz
load_model = _save_load.load_model    # (filepath, layer_sizes) → NeuralNetwork

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

# Absolute path to the directory this source file lives in.
# Using __file__ makes the path relative to the code, not the working directory,
# so the script works no matter where you cd before running it.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# Default location for the saved model weights.
# We go up one level from 05_evaluation/ to the project root, then into
# 06_deploy/saved_models/.  This keeps model artefacts with the deploy module.
_MODEL_DIR = os.path.join(
    os.path.dirname(_THIS_DIR), "06_deploy", "saved_models"
)
_MODEL_PATH = os.path.join(_MODEL_DIR, "mnist_model.npz")


# =========================================================================
# Evaluation Pipeline
# =========================================================================

def evaluate_model(model_path=None, layer_sizes=None):
    """
    Full evaluation pipeline: load model → predict → report metrics.

    Parameters
    ----------
    model_path : str or None
        Path to a saved .npz model file. If None, uses the default
        location: 06_deploy/saved_models/mnist_model.npz
    layer_sizes : list of int or None
        Architecture of the network (e.g. [784, 128, 64, 10]).
        Required to reconstruct the network when loading weights.
        If None, defaults to [784, 128, 64, 10].

    Returns
    -------
    dict
        Contains 'network', 'accuracy', 'report', 'confusion_matrix',
        'predictions', and 'history' (None if model was loaded, dict if
        freshly trained).
    """
    # --- Default arguments ---
    if model_path is None:
        model_path = _MODEL_PATH  # 06_deploy/saved_models/mnist_model.npz
    if layer_sizes is None:
        # Architecture: 784 input neurons (28×28 pixels flattened) →
        #   128 hidden → 64 hidden → 10 output (one per digit class)
        layer_sizes = [784, 128, 64, 10]

    # --- Load and preprocess the MNIST data ---
    # prepare_mnist() handles: download check → load binary → normalise →
    # one-hot encode → train/val/test split.  Returns a dict of numpy arrays.
    print("\n" + "=" * 60)
    print("  MNIST Evaluation Pipeline")
    print("=" * 60)
    print("\n── Loading and preprocessing data ──")
    data = prepare_mnist()

    # --- Load or train the model ---
    # history tracks loss/accuracy per epoch — only available if we train here
    history = None

    if os.path.exists(model_path):
        # A saved model exists — reconstruct the architecture from layer_sizes
        # and fill in the weight matrices from the .npz file on disk
        print(f"\n── Loading saved model from {model_path} ──")
        network = load_model(model_path, layer_sizes)
        print("  Model loaded successfully.")
    else:
        # No saved model found — train one from scratch so we have something
        # to evaluate.  This makes the script self-contained: you can run it
        # even on a fresh checkout without manually training first.
        print(f"\n── No saved model found at {model_path} ──")
        print("  Training a fresh model...")

        # Build the network with a fixed seed for reproducible initialisation
        network = NeuralNetwork(layer_sizes, seed=42)

        # Train with sensible defaults — same hyperparameters as the main
        # training script (04_training/trainer.py __main__ block).
        history = train(
            network,
            train_X=data["train_images"],   # (54000, 784) normalised floats
            train_y=data["train_labels"],   # (54000, 10)  one-hot vectors
            val_X=data["val_images"],       # (6000, 784)  held-out validation
            val_y=data["val_labels"],       # (6000, 10)
            epochs=20,
            batch_size=64,
            learning_rate=0.1,
            momentum=0.9,
        )

        # Persist the trained weights so subsequent runs skip training.
        # exist_ok=True avoids FileExistsError if the directory already exists.
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        save_model(network, model_path)
        print(f"  Model saved to {model_path}")

    # --- Run the full test set through the network ---
    # The test set contains 10,000 images the network has NEVER seen — not
    # during training and not during validation.  This is the only honest
    # measure of how well the model generalises to new data.
    print("\n── Evaluating on test set ──")
    # forward() returns softmax probabilities: shape (10000, 10)
    test_predictions = network.forward(data["test_images"])

    # --- Overall accuracy ---
    # accuracy() converts softmax → argmax predicted class, compares to true
    # class (also argmax of one-hot), returns fraction correct ∈ [0, 1].
    test_acc = accuracy(test_predictions, data["test_labels"])
    print(f"\n  Overall test accuracy: {test_acc:.4f}  ({test_acc * 100:.2f}%)")

    # Quick qualitative feedback — 95% is a reasonable target for a from-scratch
    # 2-hidden-layer network on MNIST without data augmentation or dropout.
    if test_acc >= 0.95:
        print("  ✓ Exceeds 95% target!")
    elif test_acc >= 0.90:
        print("  ~ Decent (90–95%), consider more training or tuning.")
    else:
        print("  ✗ Below 90%. Model may need more epochs or architecture changes.")

    # --- Per-class classification report ---
    # Prints precision, recall, F1, and support for each digit class (0–9),
    # plus macro averages.  Returns a dict for programmatic access.
    print("\n── Per-Class Classification Report (Test Set) ──")
    report = classification_report(
        test_predictions, data["test_labels"], num_classes=10
    )

    # --- Confusion matrix ---
    # cm[i, j] = number of times class j (true) was predicted as class i.
    # A perfect model has counts ONLY on the diagonal (i == j).
    # Off-diagonal entries reveal which digits the model confuses.
    cm = confusion_matrix(
        test_predictions, data["test_labels"], num_classes=10
    )
    print("\n── Confusion Matrix (predicted rows × true columns) ──")

    # Pretty-print with row/column headers so it's easy to read in the terminal.
    # T=c labels the True class columns, P=c labels the Predicted class rows.
    header = "        " + "".join(f"  T={c}" for c in range(10))
    print(header)
    for pred_class in range(10):
        # Build one row of the matrix: the predicted class label followed
        # by the count for each true class, right-aligned to 4 characters
        row_str = f"  P={pred_class}  " + "".join(
            f"  {cm[pred_class, true_class]:4d}"
            for true_class in range(10)
        )
        print(row_str)

    # Sanity check: every test sample must appear exactly once in the matrix.
    # If this doesn't match, something went wrong with argmax or indexing.
    total_in_cm = cm.sum()
    print(f"\n  Total samples in matrix: {total_in_cm}  "
          f"(expected {data['test_images'].shape[0]})")

    print("\n" + "=" * 60)
    print("  Evaluation complete.")
    print("=" * 60)

    # Return everything the caller (or visualise.py) might need:
    #   network       — the loaded/trained model (for further inference)
    #   accuracy      — single float for the headline metric
    #   report        — per-class P/R/F1 dict
    #   confusion_matrix — (10, 10) int array for heatmap plotting
    #   predictions   — raw softmax output for deeper analysis
    #   history       — training curves (None if model was loaded from disk)
    #   test_images/labels — so visualise.py can plot sample predictions
    return {
        "network": network,
        "accuracy": test_acc,
        "report": report,
        "confusion_matrix": cm,
        "predictions": test_predictions,
        "history": history,
        "test_images": data["test_images"],
        "test_labels": data["test_labels"],
    }


# =========================================================================
# Entrypoint — run:  python -m 05_evaluation.evaluate
# =========================================================================

if __name__ == "__main__":
    results = evaluate_model()
