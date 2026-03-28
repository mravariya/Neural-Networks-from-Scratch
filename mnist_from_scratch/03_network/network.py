"""
network.py — Assemble layers and activations into a trainable neural network.

This module ties together DenseLayer, activation functions, and the loss
function into a complete feedforward neural network. It handles:
  1. Building the architecture from a list of layer sizes
  2. Forward pass: data flows input → hidden layers → output
  3. Backward pass: gradients flow output → hidden layers → input
  4. Exposing parameters and gradients for an external optimiser

Architecture for MNIST:
    Input (784) → Dense → ReLU → Dense → ReLU → Dense → Softmax → Output (10)

Usage:
    python -m 03_network.network
"""

import numpy as np

from .activations import relu, relu_derivative, softmax
from .layers import DenseLayer


class NeuralNetwork:
    """
    A feedforward neural network built from dense layers.

    The network uses:
      - ReLU activation for all hidden layers
      - Softmax activation for the output layer
      - He weight initialisation (handled by DenseLayer)

    Example
    -------
    >>> net = NeuralNetwork([784, 128, 64, 10])
    >>> predictions = net.forward(X_batch)  # shape (batch, 10)
    """

    def __init__(self, layer_sizes, seed=42):
        """
        Build the network from a list of layer sizes.

        Parameters
        ----------
        layer_sizes : list of int
            Number of neurons in each layer, including input and output.
            Example: [784, 128, 64, 10] creates 3 dense layers:
                Dense(784→128) → ReLU → Dense(128→64) → ReLU → Dense(64→10) → Softmax

        seed : int
            Base random seed. Each layer gets seed + i so they have
            different but reproducible initialisations.
        """
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes) - 1  # number of dense layers

        # Create the dense layers
        # Layer i connects layer_sizes[i] inputs to layer_sizes[i+1] outputs
        self.layers = []
        for i in range(self.num_layers):
            layer = DenseLayer(
                input_size=layer_sizes[i],
                output_size=layer_sizes[i + 1],
                seed=seed + i,  # different seed per layer for variety
            )
            self.layers.append(layer)

        # Pre-activation values stored during forward pass for use in backward.
        # z_values[i] is the output of layers[i] BEFORE activation.
        self.z_values = []

        # The final output of the forward pass (softmax probabilities)
        self.output = None

        # Print architecture summary
        print(f"Network architecture: {' → '.join(str(s) for s in layer_sizes)}")
        for i, layer in enumerate(self.layers):
            activation = "Softmax" if i == self.num_layers - 1 else "ReLU"
            print(f"  Layer {i}: {layer}  →  {activation}")
        total_params = sum(l.W.size + l.b.size for l in self.layers)
        print(f"  Total parameters: {total_params:,}")

    def forward(self, X):
        """
        Forward pass: propagate input through all layers.

        Data flow (for [784, 128, 64, 10]):
            X (N, 784)
            → Dense → z1 (N, 128) → ReLU → a1 (N, 128)
            → Dense → z2 (N, 64)  → ReLU → a2 (N, 64)
            → Dense → z3 (N, 10)  → Softmax → output (N, 10)

        Parameters
        ----------
        X : ndarray, shape (batch_size, input_size)
            Input data. For MNIST: (batch_size, 784).

        Returns
        -------
        ndarray, shape (batch_size, output_size)
            Softmax probabilities. For MNIST: (batch_size, 10).
        """
        self.z_values = []
        a = X  # "a" = current activation; starts as the raw input

        for i, layer in enumerate(self.layers):
            # Linear transformation: z = a @ W + b
            # The layer stores `a` internally (needed for backward dW computation)
            z = layer.forward(a)
            self.z_values.append(z)

            if i < self.num_layers - 1:
                # Hidden layers: apply ReLU
                a = relu(z)
            else:
                # Output layer: apply softmax to get probabilities
                a = softmax(z)

        # Store the final output for convenience
        self.output = a
        return a

    def backward(self, loss_gradient):
        """
        Backward pass: propagate gradients from output back to input.

        The loss_gradient is expected to be the combined softmax + cross-entropy
        gradient: (predictions - targets) / N.  This is already dL/dz for the
        last layer, so we skip the softmax derivative.

        Gradient flow (for [784, 128, 64, 10]):
            loss_grad (N, 10) = dL/dz3
            → Layer 2 backward → grad (N, 64) = dL/da2
            → * relu_derivative(z2) → (N, 64) = dL/dz2
            → Layer 1 backward → grad (N, 128) = dL/da1
            → * relu_derivative(z1) → (N, 128) = dL/dz1
            → Layer 0 backward → grad (N, 784) = dL/dX  (not used)

        Each layer's backward() stores its own dW and db for the optimiser.

        Parameters
        ----------
        loss_gradient : ndarray, shape (batch_size, output_size)
            dL/dz for the output layer. Comes from cross_entropy_gradient().
        """
        grad = loss_gradient

        # Process the output layer first (softmax derivative is baked into loss_gradient)
        grad = self.layers[-1].backward(grad)

        # Process hidden layers in reverse order
        # After a layer's backward(), grad = dL/da for the previous layer.
        # We need to multiply by the activation derivative to get dL/dz,
        # then pass that into the next layer's backward().
        for i in range(self.num_layers - 2, -1, -1):
            # Apply ReLU derivative: dL/dz = dL/da * relu'(z)
            # relu_derivative returns 1 where z > 0 and 0 elsewhere,
            # acting as a gate that blocks gradients for inactive neurons.
            grad = grad * relu_derivative(self.z_values[i])

            # Pass through the dense layer to get dL/da for the layer before
            grad = self.layers[i].backward(grad)

    def get_params(self):
        """
        Return all trainable parameters as a list of (W, b) tuples.

        The optimiser uses this to read current parameter values and
        apply updates (e.g., W -= learning_rate * dW).

        Returns
        -------
        list of (ndarray, ndarray)
            [(W0, b0), (W1, b1), ...] for each dense layer.
        """
        return [(layer.W, layer.b) for layer in self.layers]

    def get_gradients(self):
        """
        Return all parameter gradients as a list of (dW, db) tuples.

        Must be called AFTER backward(). The optimiser uses these gradients
        to compute weight updates.

        Returns
        -------
        list of (ndarray, ndarray)
            [(dW0, db0), (dW1, db1), ...] for each dense layer.
        """
        return [(layer.dW, layer.db) for layer in self.layers]

    def __repr__(self):
        sizes = " → ".join(str(s) for s in self.layer_sizes)
        return f"NeuralNetwork({sizes})"


# =========================================================================
# Entrypoint — demonstrate forward pass with random data
# =========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Neural Network — Demo")
    print("=" * 60)

    # --- Build a network with the MNIST architecture ---
    net = NeuralNetwork([784, 128, 64, 10], seed=42)

    # --- Create a fake batch of 4 "images" (random noise) ---
    np.random.seed(123)
    batch_size = 4
    X_fake = np.random.randn(batch_size, 784).astype(np.float32)

    # --- Forward pass ---
    print(f"\nForward pass with batch of {batch_size} random inputs:")
    predictions = net.forward(X_fake)
    print(f"  Input shape:      {X_fake.shape}       (batch=4, pixels=784)")
    print(f"  Output shape:     {predictions.shape}   (batch=4, classes=10)")
    print(f"  Output dtype:     {predictions.dtype}")

    # Verify softmax properties
    row_sums = predictions.sum(axis=1)
    print(f"\n  Softmax sanity checks:")
    print(f"    Row sums (should all be 1.0): {np.round(row_sums, 6)}")
    print(f"    All values > 0: {(predictions > 0).all()}")
    print(f"    All values < 1: {(predictions < 1).all()}")

    # Show predicted classes
    predicted_classes = np.argmax(predictions, axis=1)
    print(f"    Predicted classes: {predicted_classes}")
    print(f"    (random — untrained network, so these are meaningless)")

    # --- Demonstrate backward pass ---
    # Create fake one-hot targets
    targets = np.zeros((batch_size, 10), dtype=np.float32)
    targets[np.arange(batch_size), [3, 7, 1, 9]] = 1.0

    # Compute loss gradient (softmax + cross-entropy shortcut)
    loss_grad = (predictions - targets) / batch_size
    print(f"\n  Loss gradient shape: {loss_grad.shape}")

    # Run backward pass
    net.backward(loss_grad)

    # Verify gradients exist and have correct shapes
    print(f"\n  Backward pass — gradient shapes:")
    for i, layer in enumerate(net.layers):
        print(f"    Layer {i}: dW {layer.dW.shape}, db {layer.db.shape}")
        assert layer.dW.shape == layer.W.shape, f"Layer {i}: dW shape mismatch!"
        assert layer.db.shape == layer.b.shape, f"Layer {i}: db shape mismatch!"

    # --- Verify get_params and get_gradients ---
    params = net.get_params()
    grads = net.get_gradients()
    print(f"\n  get_params():     {len(params)} layers")
    print(f"  get_gradients():  {len(grads)} layers")
    for i, ((W, b), (dW, db)) in enumerate(zip(params, grads)):
        print(f"    Layer {i}: W{W.shape} b{b.shape} | dW{dW.shape} db{db.shape}")

    # --- Quick numerical gradient check (centered finite differences) ---
    # Perturb one weight in both directions and compare to the analytical gradient.
    # We use float64 precision because the perturbation-induced loss change is
    # tiny (~gradient * eps ≈ 1e-9) and would vanish in float32 rounding.
    print(f"\n  Numerical gradient check (layer 0, weight [0, 0]):")

    from .losses import cross_entropy_loss

    # Use float64 inputs for precise gradient checking
    X_check = X_fake.astype(np.float64)
    targets_check = targets.astype(np.float64)

    # Temporarily cast layer weights to float64
    original_dtypes = []
    for layer in net.layers:
        original_dtypes.append((layer.W.dtype, layer.b.dtype))
        layer.W = layer.W.astype(np.float64)
        layer.b = layer.b.astype(np.float64)

    eps = 1e-5

    # Centered difference: (loss(W+eps) - loss(W-eps)) / (2*eps)
    # More accurate than one-sided difference (error is O(eps²) vs O(eps))
    net.layers[0].W[0, 0] += eps
    pred_plus = net.forward(X_check)
    loss_plus = cross_entropy_loss(pred_plus, targets_check)

    net.layers[0].W[0, 0] -= 2 * eps  # go from +eps to -eps
    pred_minus = net.forward(X_check)
    loss_minus = cross_entropy_loss(pred_minus, targets_check)

    net.layers[0].W[0, 0] += eps  # restore original value
    numerical_grad = (loss_plus - loss_minus) / (2 * eps)

    # Analytical gradient (from backward pass at the original weights)
    pred_fresh = net.forward(X_check)
    loss_grad_fresh = (pred_fresh - targets_check) / batch_size
    net.backward(loss_grad_fresh)
    analytical_grad = net.layers[0].dW[0, 0]

    # Restore float32 dtypes
    for layer, (wd, bd) in zip(net.layers, original_dtypes):
        layer.W = layer.W.astype(wd)
        layer.b = layer.b.astype(bd)

    print(f"    Numerical:   {numerical_grad:.8f}")
    print(f"    Analytical:  {analytical_grad:.8f}")
    rel_error = abs(numerical_grad - analytical_grad) / (abs(numerical_grad) + abs(analytical_grad) + 1e-8)
    print(f"    Relative error: {rel_error:.2e}  {'✓ (< 1e-5)' if rel_error < 1e-5 else '✗ too high!'}")

    print("\n✓ Neural network forward and backward passes working correctly!")
