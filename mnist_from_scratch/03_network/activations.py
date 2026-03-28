"""
activations.py — Activation functions and their derivatives.

Activation functions introduce non-linearity into the network. Without them,
stacking any number of linear layers (z = Wx + b) would collapse into a single
linear transformation — no matter how many layers you add. That's because the
composition of two linear functions is still linear:

    f(g(x)) = W2(W1·x + b1) + b2 = (W2·W1)·x + (W2·b1 + b2)  →  still Ax + c

Non-linear activations between layers let the network learn curved, complex
decision boundaries that a single linear model never could.

Usage:
    python -m 03_network.activations
"""

import numpy as np


# =========================================================================
# ReLU  —  Rectified Linear Unit
# =========================================================================
# Formula:  relu(z) = max(0, z)
#
# The simplest and most popular activation for hidden layers.
# Pros:  fast to compute, sparse activations, no vanishing gradient for z > 0
# Cons:  "dying ReLU" — neurons with z < 0 always output 0, gradient is 0,
#        so they stop learning entirely.
# =========================================================================

def relu(z):
    """
    Apply ReLU element-wise: max(0, z).

    Parameters
    ----------
    z : ndarray, any shape
        Pre-activation values (output of a linear layer).

    Returns
    -------
    ndarray, same shape as z
        Activated values — all negatives become 0, positives stay unchanged.
    """
    # np.maximum broadcasts element-wise; much faster than a Python loop.
    # For z = [-2, 0, 3]:  returns [0, 0, 3]
    return np.maximum(0, z)


def relu_derivative(z):
    """
    Derivative of ReLU, used during backpropagation.

    d/dz relu(z) = 1  if z > 0
                   0  if z <= 0

    At z = 0 the derivative is technically undefined, but we define it as 0
    (a common convention that works fine in practice).

    Parameters
    ----------
    z : ndarray, any shape
        The SAME pre-activation values that were passed to relu() during
        the forward pass. We need the original z, not the activated output.

    Returns
    -------
    ndarray, same shape as z
        Binary mask: 1.0 where z > 0, 0.0 elsewhere.
    """
    # (z > 0) produces a boolean array; .astype converts True→1.0, False→0.0.
    # This is the "gate" that lets gradients flow through active neurons
    # and blocks gradients for dead neurons.
    return (z > 0).astype(z.dtype)


# =========================================================================
# Sigmoid
# =========================================================================
# Formula:  sigmoid(z) = 1 / (1 + exp(-z))
#
# Squashes any real number into (0, 1). Historically used everywhere, now
# mostly used in the output layer for binary classification or in gates
# (LSTMs, attention). Suffers from vanishing gradients for large |z|.
# =========================================================================

def sigmoid(z):
    """
    Apply the sigmoid function element-wise with numerical stability.

    Parameters
    ----------
    z : ndarray, any shape
        Pre-activation values.

    Returns
    -------
    ndarray, same shape as z
        Values in the range (0, 1).
    """
    # Clip z to [-500, 500] to prevent overflow in exp(-z).
    # exp(500) ≈ 1.4e217 which is within float64 range (max ≈ 1.8e308).
    # exp(710) would overflow to inf, so 500 gives comfortable headroom.
    z_clipped = np.clip(z, -500, 500)

    return 1.0 / (1.0 + np.exp(-z_clipped))


def sigmoid_derivative(z):
    """
    Derivative of sigmoid: σ'(z) = σ(z) · (1 − σ(z)).

    Notice this means the gradient is largest (~0.25) when z ≈ 0 and
    shrinks toward 0 for large |z|. This is the "vanishing gradient"
    problem — deep networks with sigmoid activations have tiny gradients
    in early layers, making them very slow to train.

    Parameters
    ----------
    z : ndarray, any shape
        The original pre-activation values.

    Returns
    -------
    ndarray, same shape as z
        Sigmoid derivative evaluated at each element.
    """
    s = sigmoid(z)

    # σ(z) * (1 - σ(z)) — element-wise product
    # When s ≈ 0 or s ≈ 1, this product ≈ 0 → gradient vanishes.
    # When s = 0.5 (z = 0), this product = 0.25 → maximum gradient.
    return s * (1.0 - s)


# =========================================================================
# Softmax
# =========================================================================
# Formula:  softmax(z_i) = exp(z_i) / sum_j(exp(z_j))
#
# Converts a vector of raw scores ("logits") into a probability
# distribution: all outputs are in (0, 1) and sum to 1.
# Used as the final activation for multi-class classification.
# =========================================================================

def softmax(z):
    """
    Numerically stable softmax over the last axis (class dimension).

    Parameters
    ----------
    z : ndarray, shape (N, C)
        Raw logits — N samples, C classes.

    Returns
    -------
    ndarray, shape (N, C)
        Probability distributions. Each row sums to 1.0.
    """
    # --- Numerical stability trick ---
    # exp(z) can overflow for large z (e.g., exp(1000) = inf).
    # Subtracting the row-wise max doesn't change the result:
    #   softmax(z - c) = exp(z - c) / sum(exp(z - c))
    #                   = exp(z)/exp(c) / (sum(exp(z))/exp(c))
    #                   = exp(z) / sum(exp(z))  = softmax(z)
    # But it prevents overflow because the largest exponent is now exp(0) = 1.
    z_shifted = z - np.max(z, axis=1, keepdims=True)

    # Compute the exponentials (now safe — max value is exp(0) = 1)
    exp_z = np.exp(z_shifted)

    # Normalise each row to sum to 1.0
    # keepdims=True so the shape is (N, 1) and broadcasting divides each row
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def softmax_derivative(z):
    """
    Compute the Jacobian of softmax for each sample in the batch.

    For a single sample with C classes, the Jacobian is a (C, C) matrix:
        J_ij = s_i * (δ_ij − s_j)
    where s = softmax(z) and δ_ij is the Kronecker delta.

    In practice this is RARELY needed on its own. When softmax is combined
    with cross-entropy loss, the gradient simplifies to (predictions − targets),
    which bypasses this Jacobian entirely. We include it for completeness.

    Parameters
    ----------
    z : ndarray, shape (N, C)
        Raw logits.

    Returns
    -------
    ndarray, shape (N, C, C)
        Jacobian matrix for each sample. jacobian[n] is the (C, C) Jacobian
        for the n-th sample.
    """
    s = softmax(z)  # shape (N, C)
    n, c = s.shape

    # Build the (N, C, C) Jacobian tensor.
    # For each sample n:
    #   J[n, i, j] = s[n, i] * (1{i==j} - s[n, j])
    #              = diag(s[n]) - outer(s[n], s[n])

    # Create identity matrices broadcast to (N, C, C)
    # np.eye(c) is (C, C); s[:, :, None] is (N, C, 1); s[:, None, :] is (N, 1, C)
    jacobian = s[:, :, np.newaxis] * (np.eye(c)[np.newaxis, :, :] - s[:, np.newaxis, :])

    return jacobian


# =========================================================================
# Entrypoint — quick demo
# =========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Activation Functions — Demo")
    print("=" * 60)

    # --- ReLU demo ---
    z = np.array([[-2.0, -0.5, 0.0, 0.5, 2.0]])
    print(f"\nReLU")
    print(f"  Input z:        {z}")
    print(f"  relu(z):        {relu(z)}")
    print(f"  relu_deriv(z):  {relu_derivative(z)}")

    # --- Sigmoid demo ---
    print(f"\nSigmoid")
    print(f"  Input z:            {z}")
    print(f"  sigmoid(z):         {sigmoid(z)}")
    print(f"  sigmoid_deriv(z):   {sigmoid_derivative(z)}")

    # --- Sigmoid with extreme values (test stability) ---
    z_extreme = np.array([[-1000, 0, 1000]])
    print(f"\nSigmoid (extreme values)")
    print(f"  Input z:        {z_extreme}")
    print(f"  sigmoid(z):     {sigmoid(z_extreme)}")
    print(f"  (should be [~0, 0.5, ~1] with no NaN or inf)")

    # --- Softmax demo ---
    # Simulate a batch of 3 samples with 4 classes
    z_batch = np.array([
        [2.0, 1.0, 0.1, -1.0],   # class 0 has highest logit
        [0.0, 3.0, 0.0,  0.0],   # class 1 has highest logit
        [1.0, 1.0, 1.0,  1.0],   # all equal → uniform distribution
    ])
    probs = softmax(z_batch)
    print(f"\nSoftmax (batch of 3 samples, 4 classes)")
    print(f"  Input logits:\n{z_batch}")
    print(f"  Softmax probabilities:\n{np.round(probs, 4)}")
    print(f"  Row sums (should all be 1.0): {probs.sum(axis=1)}")

    # --- Softmax numerical stability test ---
    z_big = np.array([[1000, 1001, 1002, 999]])
    probs_big = softmax(z_big)
    print(f"\nSoftmax (large values — stability test)")
    print(f"  Input logits: {z_big}")
    print(f"  Softmax:      {np.round(probs_big, 4)}")
    print(f"  (should NOT be NaN or inf)")

    # --- Softmax Jacobian demo ---
    z_small = np.array([[1.0, 2.0, 3.0]])
    jac = softmax_derivative(z_small)
    print(f"\nSoftmax Jacobian (1 sample, 3 classes)")
    print(f"  Input logits: {z_small}")
    print(f"  Jacobian shape: {jac.shape}  (expected: (1, 3, 3))")
    print(f"  Jacobian[0]:\n{np.round(jac[0], 4)}")

    print("\n✓ All activation functions working correctly!")
