"""
metrics.py — Evaluation metrics for classification.

Provides accuracy, confusion matrix, and a full classification report
(precision, recall, F1-score) computed in plain numpy — no scikit-learn.

These metrics answer the question: "How good is our trained model?"
Accuracy alone can be misleading (e.g., 90% accuracy on a 90/10 class
split is trivially achievable by always predicting the majority class),
so we also provide per-class precision, recall, and F1.

Usage:
    python -m 04_training.metrics
"""

import numpy as np


# =========================================================================
# Accuracy
# =========================================================================

def accuracy(predictions, targets):
    """
    Compute classification accuracy.

    Parameters
    ----------
    predictions : ndarray, shape (N, C)
        Softmax output probabilities. Each row sums to 1.
    targets : ndarray, shape (N, C)
        One-hot encoded true labels. Each row has a single 1.

    Returns
    -------
    float
        Fraction of correctly classified samples, in [0.0, 1.0].
    """
    # Convert softmax probabilities to predicted class indices
    # argmax returns the index of the highest value in each row
    pred_classes = np.argmax(predictions, axis=1)

    # Convert one-hot targets to class indices the same way
    true_classes = np.argmax(targets, axis=1)

    # Compare predicted vs true: element-wise equality gives a boolean array,
    # .mean() converts True→1 and False→0, then averages
    acc = np.mean(pred_classes == true_classes)

    return float(acc)


# =========================================================================
# Confusion Matrix
# =========================================================================

def confusion_matrix(predictions, targets, num_classes=10):
    """
    Build a confusion matrix showing predicted vs actual class counts.

    The element at [i, j] counts how many times class i was predicted
    when the true class was j:
        rows    = predicted class
        columns = true (actual) class

    A perfect classifier has counts only on the diagonal.

    Parameters
    ----------
    predictions : ndarray, shape (N, C)
        Softmax output probabilities.
    targets : ndarray, shape (N, C)
        One-hot encoded true labels.
    num_classes : int
        Number of classes (10 for MNIST).

    Returns
    -------
    ndarray, shape (num_classes, num_classes), dtype int
        Confusion matrix. cm[pred][true] = count.
    """
    # Convert to class indices
    pred_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(targets, axis=1)

    # Build the matrix using numpy's 2D histogram-like approach:
    # For each sample, increment cm[predicted, actual] by 1.
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)

    # np.add.at performs unbuffered in-place addition — it correctly
    # handles duplicate index pairs (unlike cm[pred, true] += 1 which
    # can miss duplicates due to buffered assignment).
    np.add.at(cm, (pred_classes, true_classes), 1)

    return cm


# =========================================================================
# Classification Report
# =========================================================================

def classification_report(predictions, targets, num_classes=10):
    """
    Print and return per-class precision, recall, and F1-score.

    Definitions for class c:
        Precision = TP_c / (TP_c + FP_c)   — "Of everything I predicted as c,
                                               how many actually were c?"
        Recall    = TP_c / (TP_c + FN_c)   — "Of everything that IS c, how
                                               many did I correctly find?"
        F1        = 2 * P * R / (P + R)    — Harmonic mean of precision & recall.

    Parameters
    ----------
    predictions : ndarray, shape (N, C)
        Softmax output probabilities.
    targets : ndarray, shape (N, C)
        One-hot encoded true labels.
    num_classes : int
        Number of classes (10 for MNIST).

    Returns
    -------
    dict
        Keys: 'per_class' (list of dicts with precision/recall/f1/support),
              'accuracy' (float), 'macro_avg' (dict with avg P/R/F1).
    """
    # Get the confusion matrix: cm[pred][true]
    cm = confusion_matrix(predictions, targets, num_classes)

    # Per-class metrics
    per_class = []

    for c in range(num_classes):
        # True positives: predicted c AND actually c → cm[c, c]
        tp = cm[c, c]

        # False positives: predicted c BUT actually something else
        # Sum of row c (all predictions of c) minus the diagonal (true c's)
        fp = cm[c, :].sum() - tp

        # False negatives: actually c BUT predicted something else
        # Sum of column c (all actual c's) minus the diagonal (correct c's)
        fn = cm[:, c].sum() - tp

        # Support: total number of true examples of class c
        support = cm[:, c].sum()

        # Precision: TP / (TP + FP), with zero-division protection
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0

        # Recall: TP / (TP + FN), with zero-division protection
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        # F1: harmonic mean of precision and recall
        f1 = (2 * precision * recall / (precision + recall)
               if (precision + recall) > 0 else 0.0)

        per_class.append({
            "class": c,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(support),
        })

    # Macro average: simple average across all classes (treats each class equally)
    macro_precision = np.mean([m["precision"] for m in per_class])
    macro_recall = np.mean([m["recall"] for m in per_class])
    macro_f1 = np.mean([m["f1"] for m in per_class])

    # Overall accuracy
    acc = accuracy(predictions, targets)

    # ---- Print the report in a formatted table ----
    print(f"\n{'Class':>7}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}  {'Support':>8}")
    print("-" * 50)
    for m in per_class:
        print(f"  {m['class']:>5d}  {m['precision']:>10.4f}  "
              f"{m['recall']:>8.4f}  {m['f1']:>8.4f}  {m['support']:>8d}")
    print("-" * 50)
    print(f"{'macro':>7}  {macro_precision:>10.4f}  "
          f"{macro_recall:>8.4f}  {macro_f1:>8.4f}  "
          f"{sum(m['support'] for m in per_class):>8d}")
    print(f"{'accuracy':>7}  {'':>10}  {'':>8}  {acc:>8.4f}  "
          f"{sum(m['support'] for m in per_class):>8d}")

    return {
        "per_class": per_class,
        "accuracy": acc,
        "macro_avg": {
            "precision": float(macro_precision),
            "recall": float(macro_recall),
            "f1": float(macro_f1),
        },
    }


# =========================================================================
# Entrypoint — demonstrate with synthetic data
# =========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Classification Metrics — Demo")
    print("=" * 60)

    # --- Create synthetic predictions and targets ---
    # 100 samples, 4 classes
    np.random.seed(42)
    num_samples = 100
    num_classes = 4

    # Random true labels
    true_labels = np.random.randint(0, num_classes, size=num_samples)

    # Create one-hot targets
    targets = np.zeros((num_samples, num_classes), dtype=np.float32)
    targets[np.arange(num_samples), true_labels] = 1.0

    # Simulate a decent model: 80% correct, 20% random mistakes
    pred_labels = true_labels.copy()
    # Flip 20% of predictions to random wrong classes
    flip_mask = np.random.rand(num_samples) < 0.2
    pred_labels[flip_mask] = np.random.randint(0, num_classes, size=flip_mask.sum())

    # Convert to softmax-like probabilities (put 0.85 on predicted class)
    predictions = np.full((num_samples, num_classes), 0.05, dtype=np.float32)
    predictions[np.arange(num_samples), pred_labels] = 0.85

    # --- Test accuracy ---
    acc = accuracy(predictions, targets)
    print(f"\n  Accuracy: {acc:.4f}  (expected ≈ 0.80)")

    # --- Test confusion matrix ---
    cm = confusion_matrix(predictions, targets, num_classes)
    print(f"\n  Confusion matrix (pred rows × true cols):")
    # Header row
    header = "       " + "".join(f"  T={c:d}" for c in range(num_classes))
    print(header)
    for i in range(num_classes):
        row_str = f"  P={i:d}  " + "".join(f"  {cm[i, j]:4d}" for j in range(num_classes))
        print(row_str)

    # Verify: total counts should equal num_samples
    total = cm.sum()
    print(f"\n  Total in confusion matrix: {total}  (expected {num_samples})")
    assert total == num_samples, "Confusion matrix counts don't sum to N!"

    # --- Test classification report ---
    print("\n  Classification Report:")
    report = classification_report(predictions, targets, num_classes)
    print(f"\n  Report dict keys: {list(report.keys())}")
    print(f"  Macro F1: {report['macro_avg']['f1']:.4f}")

    print("\n✓ All metrics working correctly!")
