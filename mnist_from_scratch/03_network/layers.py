"""
layers.py — Dense (fully connected) layer with forward and backward passes.

A dense layer is the fundamental building block of a neural network.
It computes a linear transformation:  z = X @ W + b

    X : input activations    (batch_size, input_size)
    W : learnable weights     (input_size, output_size)
    b : learnable biases      (1, output_size)
    z : pre-activation output (batch_size, output_size)

During training, the layer also computes gradients (dW, db) and passes
the gradient signal backward through the chain rule.

Usage:
    python -m 03_network.layers
"""

import numpy as np


class DenseLayer:
    """
    A single fully connected (dense) layer.

    Each neuron in this layer is connected to every neuron in the previous
    layer. The computation is a simple matrix multiply plus a bias vector,
    applied to the entire batch at once.
    """

    def __init__(self, input_size, output_size, seed=None):
        """
        Initialise weights and biases.

        Parameters
        ----------
        input_size : int
            Number of input features (fan-in). For the first hidden layer
            on MNIST, this would be 784 (28×28 pixels).
        output_size : int
            Number of neurons in this layer (fan-out). This becomes the
            input_size for the next layer.
        seed : int, optional
            Random seed for reproducible weight initialisation.

        Weight initialisation — He (Kaiming) init
        ------------------------------------------
        We draw weights from N(0, sqrt(2 / fan_in)).

        WHY He init?
        - If weights are too small, signals shrink as they pass through layers
          and gradients vanish (the "vanishing signal" problem).
        - If weights are too large, signals explode and training diverges.
        - He init is designed for ReLU activations. ReLU zeroes out ~half the
          neurons (those with z < 0), so the surviving half needs to carry
          twice the variance → factor of 2 in the numerator.
        - This keeps the variance of activations roughly constant across
          layers, which means gradients are neither vanishing nor exploding.
        """
        # Create a reproducible random number generator
        rng = np.random.default_rng(seed)

        # He initialisation: scale = sqrt(2 / fan_in)
        # Draw from a normal distribution with mean=0 and std=scale
        scale = np.sqrt(2.0 / input_size)
        self.W = rng.normal(loc=0.0, scale=scale, size=(input_size, output_size)).astype(np.float32)

        # Biases start at zero — this is the standard convention.
        # Some people initialise them to small positive values for ReLU
        # to avoid dead neurons, but zero works well in practice.
        self.b = np.zeros((1, output_size), dtype=np.float32)

        # Placeholders for values computed during forward/backward passes
        self.inputs = None   # stored for backward pass
        self.dW = None       # gradient of loss w.r.t. weights
        self.db = None       # gradient of loss w.r.t. biases

    def forward(self, inputs):
        """
        Forward pass: compute the linear transformation z = X @ W + b.

        Parameters
        ----------
        inputs : ndarray, shape (batch_size, input_size)
            Activations from the previous layer (or the raw input data).

        Returns
        -------
        ndarray, shape (batch_size, output_size)
            Pre-activation values (before applying an activation function).
        """
        # Store inputs — we'll need them during backward() to compute dW.
        # Without this, we can't compute dW = inputs^T @ grad_output.
        self.inputs = inputs

        # Matrix multiply: (batch, input_size) @ (input_size, output_size) = (batch, output_size)
        # Then add bias: (batch, output_size) + (1, output_size) broadcasts along the batch axis
        z = inputs @ self.W + self.b

        return z

    def backward(self, grad_output):
        """
        Backward pass: compute gradients and propagate the error signal.

        Given dL/dz (the gradient of the loss with respect to this layer's
        OUTPUT), we compute:
            dW = X^T @ dL/dz          — gradient for weights
            db = sum(dL/dz, axis=0)    — gradient for biases
            dX = dL/dz @ W^T           — gradient to pass to the previous layer

        Parameters
        ----------
        grad_output : ndarray, shape (batch_size, output_size)
            dL/dz — the gradient flowing back from the layer above.

        Returns
        -------
        ndarray, shape (batch_size, input_size)
            dL/dX — the gradient to pass to the previous layer.
        """
        # --- dW: how should we adjust each weight? ---
        # dL/dW = X^T @ dL/dz
        # Shape: (input_size, batch) @ (batch, output_size) = (input_size, output_size)
        # This makes intuitive sense: each weight W_ij connects input_i to output_j,
        # so its gradient depends on how much input_i was active (X^T) times
        # how much the output_j error signal is (grad_output).
        self.dW = self.inputs.T @ grad_output

        # --- db: how should we adjust each bias? ---
        # dL/db = sum of dL/dz over the batch dimension
        # Shape: (1, output_size)
        # The bias is shared across all samples in the batch, so we sum
        # the gradients from each sample. keepdims=True preserves the (1, C) shape.
        self.db = np.sum(grad_output, axis=0, keepdims=True)

        # --- grad_input: pass the error signal backward ---
        # dL/dX = dL/dz @ W^T
        # Shape: (batch, output_size) @ (output_size, input_size) = (batch, input_size)
        # This "un-does" the forward multiplication to route the gradient
        # back to each input feature proportional to its weight.
        grad_input = grad_output @ self.W.T

        return grad_input

    def __repr__(self):
        """Readable string representation for debugging."""
        in_size, out_size = self.W.shape
        return f"DenseLayer({in_size} → {out_size})"


# =========================================================================
# Entrypoint — quick demo
# =========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Dense Layer — Demo")
    print("=" * 60)

    # Create a layer: 4 inputs → 3 outputs
    layer = DenseLayer(input_size=4, output_size=3, seed=42)
    print(f"\n{layer}")
    print(f"  W shape: {layer.W.shape}  (expected: (4, 3))")
    print(f"  b shape: {layer.b.shape}  (expected: (1, 3))")
    print(f"  W dtype: {layer.W.dtype}")

    # Verify He init statistics
    # For fan_in=4: std should be sqrt(2/4) = sqrt(0.5) ≈ 0.707
    print(f"\n  He init check:")
    print(f"    Expected std ≈ {np.sqrt(2.0 / 4):.4f}")
    print(f"    Actual W std  = {layer.W.std():.4f}")
    print(f"    Actual W mean = {layer.W.mean():.4f}  (should be ≈ 0)")

    # Forward pass with a batch of 2 samples
    X = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [0.5, 1.5, 2.5, 3.5],
    ], dtype=np.float32)

    z = layer.forward(X)
    print(f"\n  Forward pass:")
    print(f"    Input X shape:  {X.shape}  (batch=2, features=4)")
    print(f"    Output z shape: {z.shape}  (batch=2, neurons=3)")
    print(f"    Output z:\n{z}")

    # Backward pass with a fake gradient
    fake_grad = np.ones_like(z, dtype=np.float32)
    grad_input = layer.backward(fake_grad)

    print(f"\n  Backward pass:")
    print(f"    grad_output shape: {fake_grad.shape}")
    print(f"    dW shape: {layer.dW.shape}  (expected: (4, 3))")
    print(f"    db shape: {layer.db.shape}  (expected: (1, 3))")
    print(f"    grad_input shape: {grad_input.shape}  (expected: (2, 4))")
    print(f"    dW:\n{layer.dW}")
    print(f"    db: {layer.db}")

    # Verify gradient shapes match weight/bias shapes
    assert layer.dW.shape == layer.W.shape, "dW shape mismatch!"
    assert layer.db.shape == layer.b.shape, "db shape mismatch!"
    assert grad_input.shape == X.shape, "grad_input shape mismatch!"

    print("\n✓ Dense layer forward and backward passes working correctly!")
