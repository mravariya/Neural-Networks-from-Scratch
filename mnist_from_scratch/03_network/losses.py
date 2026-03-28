"""
losses.py — Loss functions for training the neural network.

The loss function measures how far the network's predictions are from the
true labels. Training is the process of minimising this loss by adjusting
weights via gradient descent.

We implement cross-entropy loss, the standard choice for multi-class
classification (like MNIST's 10-digit classes).

Usage:
    python -m 03_network.losses
"""

import numpy as np


# =========================================================================
# Cross-Entropy Loss
# =========================================================================
# Formula:  L = -(1/N) * Σ_n Σ_c  t_nc * log(p_nc)
#
# Where:
#   N = number of samples in the batch
#   C = number of classes (10 for MNIST)
#   t_nc = target probability (1 for correct class, 0 elsewhere — one-hot)
#   p_nc = predicted probability (softmax output)
#
# Intuition: cross-entropy measures how "surprised" we are by the prediction.
# If the model predicts p=0.9 for the correct class, log(0.9) ≈ −0.105 → low loss.
# If the model predicts p=0.01 for the correct class, log(0.01) ≈ −4.6 → high loss.
# The model is heavily penalised for being confidently wrong.
#
# Why NOT mean squared error (MSE)?
# MSE = (1/N) * Σ (prediction − target)^2  works for regression, but for
# classification with softmax:
#   - MSE gradients are small when the prediction is very wrong (sigmoid/softmax
#     saturates), so learning is slow when it matters most.
#   - Cross-entropy gradients are LARGE when predictions are wrong and
#     SMALL when correct — exactly the behaviour we want.
#   - Cross-entropy + softmax gives the elegantly simple gradient
#     (predictions − targets), making backpropagation efficient.
# =========================================================================

def cross_entropy_loss(predictions, targets):
    """
    Compute the mean cross-entropy loss over a batch.

    Parameters
    ----------
    predictions : ndarray, shape (N, C)
        Softmax output probabilities. Each row sums to 1.
    targets : ndarray, shape (N, C)
        One-hot encoded true labels. Each row has a single 1.

    Returns
    -------
    float
        Scalar loss value, averaged over the batch.
    """
    n = predictions.shape[0]

    # Clip predictions to avoid log(0) = -inf.
    # log(1e-15) ≈ -34.5, which is a large but finite penalty.
    # Clipping from above at (1 - 1e-15) is for symmetry, though softmax
    # outputs are always < 1 in practice.
    predictions_clipped = np.clip(predictions, 1e-15, 1.0 - 1e-15)

    # Element-wise: t * log(p), then sum over all classes and all samples.
    # Since targets are one-hot, only the correct class contributes
    # (all other terms are 0 * log(p) = 0).
    log_probs = np.log(predictions_clipped)
    loss = -np.sum(targets * log_probs) / n

    return loss


def cross_entropy_gradient(predictions, targets):
    """
    Gradient of cross-entropy loss combined with softmax activation.

    The combined gradient is beautifully simple:
        dL/dz = (predictions − targets) / N

    where z is the pre-softmax logits (NOT the softmax output).

    WHY is it so simple?
    If you work through the calculus of dL/dp * dp/dz (chain rule through
    softmax), many terms cancel, leaving just (p − t) / N. This is one of
    the main reasons softmax + cross-entropy is the standard pairing.

    Parameters
    ----------
    predictions : ndarray, shape (N, C)
        Softmax output probabilities.
    targets : ndarray, shape (N, C)
        One-hot encoded true labels.

    Returns
    -------
    ndarray, shape (N, C)
        Gradient dL/dz with respect to the pre-softmax logits.
        This goes directly into the last dense layer's backward pass
        (skipping the softmax derivative, which is already accounted for).
    """
    n = predictions.shape[0]

    # (predictions - targets) / N
    # For the correct class: (p - 1) / N → negative gradient → pushes p up
    # For wrong classes:      (p - 0) / N → positive gradient → pushes p down
    # Exactly what we want!
    return (predictions - targets) / n


# =========================================================================
# Entrypoint — quick demo
# =========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Cross-Entropy Loss — Demo")
    print("=" * 60)

    # --- Setup: 3 samples, 4 classes ---
    # Targets: class 0, class 2, class 1
    targets = np.array([
        [1, 0, 0, 0],
        [0, 0, 1, 0],
        [0, 1, 0, 0],
    ], dtype=np.float32)

    # Case 1: Perfect predictions (high confidence on correct class)
    perfect = np.array([
        [0.97, 0.01, 0.01, 0.01],
        [0.01, 0.01, 0.97, 0.01],
        [0.01, 0.97, 0.01, 0.01],
    ], dtype=np.float32)

    # Case 2: Terrible predictions (high confidence on WRONG class)
    terrible = np.array([
        [0.01, 0.01, 0.01, 0.97],
        [0.97, 0.01, 0.01, 0.01],
        [0.01, 0.01, 0.97, 0.01],
    ], dtype=np.float32)

    # Case 3: Uniform predictions (maximum uncertainty)
    uniform = np.array([
        [0.25, 0.25, 0.25, 0.25],
        [0.25, 0.25, 0.25, 0.25],
        [0.25, 0.25, 0.25, 0.25],
    ], dtype=np.float32)

    print(f"\n  Targets (one-hot):\n{targets}")

    # Compute losses
    loss_perfect = cross_entropy_loss(perfect, targets)
    loss_terrible = cross_entropy_loss(terrible, targets)
    loss_uniform = cross_entropy_loss(uniform, targets)

    print(f"\n  Loss (perfect predictions):  {loss_perfect:.4f}  (should be ≈ 0.03)")
    print(f"  Loss (uniform predictions):  {loss_uniform:.4f}  (should be ≈ 1.39 = ln(4))")
    print(f"  Loss (terrible predictions): {loss_terrible:.4f}  (should be >> 1)")
    print(f"\n  Ordering: perfect < uniform < terrible ✓" if loss_perfect < loss_uniform < loss_terrible
          else "\n  ✗ Loss ordering is wrong!")

    # Gradient demo
    grad = cross_entropy_gradient(perfect, targets)
    print(f"\n  Gradient (perfect predictions):")
    print(f"    Shape: {grad.shape}  (expected: (3, 4))")
    print(f"    Values:\n{np.round(grad, 4)}")
    print(f"    (small values → model is already close to correct)")

    grad_bad = cross_entropy_gradient(terrible, targets)
    print(f"\n  Gradient (terrible predictions):")
    print(f"    Values:\n{np.round(grad_bad, 4)}")
    print(f"    (large values → model needs big corrections)")

    # Edge case: log(0) protection
    edge = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    edge_target = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    edge_loss = cross_entropy_loss(edge, edge_target)
    print(f"\n  Edge case (prediction=0 for correct class):")
    print(f"    Loss: {edge_loss:.4f}  (should be large but NOT inf)")
    assert np.isfinite(edge_loss), "Loss should be finite even with zero predictions!"

    print("\n✓ Cross-entropy loss working correctly!")
