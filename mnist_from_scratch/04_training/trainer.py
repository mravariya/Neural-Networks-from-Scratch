"""
trainer.py — The main training loop for the neural network.

Orchestrates the full training process:
  1. Split data into mini-batches (shuffled each epoch)
  2. For each batch: forward → loss → backward → optimiser step
  3. Track training/validation metrics every epoch
  4. Apply learning-rate decay via a scheduler

This is the file you run to actually train the MNIST classifier:
    python -m 04_training.trainer

Usage:
    python -m 04_training.trainer
"""

import importlib
import time

import numpy as np

# ---------------------------------------------------------------------------
# Cross-package imports (digit-prefixed packages require importlib)
# ---------------------------------------------------------------------------
_losses = importlib.import_module("03_network.losses")
cross_entropy_loss = _losses.cross_entropy_loss
cross_entropy_gradient = _losses.cross_entropy_gradient

# ---------------------------------------------------------------------------
# Same-package imports (relative imports work inside a package)
# ---------------------------------------------------------------------------
from .optimiser import SGDMomentum, StepDecayScheduler
from .metrics import accuracy


# =========================================================================
# Mini-Batch Creation
# =========================================================================

def create_batches(X, y, batch_size, seed=None):
    """
    Shuffle the dataset and split it into mini-batches.

    Parameters
    ----------
    X : ndarray, shape (N, D)
        Input features (e.g., flattened images).
    y : ndarray, shape (N, C)
        Targets (e.g., one-hot labels).
    batch_size : int
        Number of samples per mini-batch.
    seed : int or None
        Random seed for shuffling. None = different shuffle each call.

    Returns
    -------
    list of (ndarray, ndarray)
        List of (X_batch, y_batch) tuples. The last batch may be smaller
        than batch_size if N is not evenly divisible.

    Why mini-batches?
    - Full-batch gradient descent (all N samples at once) is slow per step
      and needs lots of memory.
    - Single-sample SGD (batch_size=1) is very noisy and can't leverage
      vectorised hardware (GPUs, SIMD).
    - Mini-batches (typically 32–256) are the sweet spot: fast matrix ops
      AND enough noise to escape shallow local minima.
    """
    n = X.shape[0]

    # Create a random permutation of sample indices
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)

    # Reorder both X and y using the shuffled indices
    X_shuffled = X[indices]
    y_shuffled = y[indices]

    # Split into chunks of batch_size
    batches = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batches.append((X_shuffled[start:end], y_shuffled[start:end]))

    return batches


# =========================================================================
# Single Epoch
# =========================================================================

def train_one_epoch(network, X, y, optimiser, batch_size=64):
    """
    Run one full pass through the training data.

    For each mini-batch:
      1. Forward pass  → predictions
      2. Compute loss  → scalar loss value
      3. Backward pass → gradients stored in each layer
      4. Optimiser step → weights updated in-place

    Parameters
    ----------
    network : NeuralNetwork
        The network to train.
    X : ndarray, shape (N, D)
        Training features.
    y : ndarray, shape (N, C)
        Training targets (one-hot).
    optimiser : SGDMomentum
        Optimiser that will update the weights.
    batch_size : int
        Mini-batch size.

    Returns
    -------
    float
        Average loss across all mini-batches in this epoch.
    """
    # Shuffle and split the data into mini-batches (no fixed seed →
    # different shuffle every epoch, which is important for generalisation)
    batches = create_batches(X, y, batch_size, seed=None)
    num_batches = len(batches)

    # Accumulate loss over the epoch to report an average
    total_loss = 0.0

    for X_batch, y_batch in batches:
        # --- Step 1: Forward pass ---
        # Push the batch through the network to get softmax probabilities
        predictions = network.forward(X_batch)

        # --- Step 2: Compute the loss ---
        # Cross-entropy measures how far predictions are from targets
        batch_loss = cross_entropy_loss(predictions, y_batch)
        total_loss += batch_loss

        # --- Step 3: Backward pass ---
        # Compute the gradient of the loss w.r.t. the pre-softmax logits.
        # For softmax + cross-entropy, this simplifies to (pred - target) / N.
        loss_grad = cross_entropy_gradient(predictions, y_batch)

        # Backpropagate: compute dW and db for every layer
        network.backward(loss_grad)

        # --- Step 4: Optimiser step ---
        # Read the current parameters and their gradients from the network,
        # then update the parameters in-place using momentum SGD.
        params = network.get_params()
        gradients = network.get_gradients()
        optimiser.step(params, gradients)

    # Return the average loss across all batches
    avg_loss = total_loss / num_batches
    return avg_loss


# =========================================================================
# Full Training Loop
# =========================================================================

def train(network, train_X, train_y, val_X, val_y,
          epochs=20, batch_size=64, learning_rate=0.1, momentum=0.9):
    """
    Train the network for multiple epochs with metrics and LR scheduling.

    Parameters
    ----------
    network : NeuralNetwork
        The network to train (modified in-place).
    train_X : ndarray, shape (N_train, D)
        Training features.
    train_y : ndarray, shape (N_train, C)
        Training labels (one-hot).
    val_X : ndarray, shape (N_val, D)
        Validation features.
    val_y : ndarray, shape (N_val, C)
        Validation labels (one-hot).
    epochs : int
        Number of full passes through the training data.
    batch_size : int
        Mini-batch size.
    learning_rate : float
        Initial learning rate for SGD.
    momentum : float
        Momentum coefficient.

    Returns
    -------
    dict
        Training history with keys:
        'train_loss', 'val_loss', 'train_accuracy', 'val_accuracy',
        'learning_rate' — each a list of per-epoch values.
    """
    # --- Create the optimiser and learning-rate scheduler ---
    optimiser = SGDMomentum(learning_rate=learning_rate, momentum=momentum)
    scheduler = StepDecayScheduler(
        initial_lr=learning_rate,
        drop_factor=0.5,    # halve the LR at each drop
        drop_every=5,       # drop every 5 epochs
    )

    # History dict to track all metrics across epochs
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "learning_rate": [],
    }

    # Number of training batches (for display)
    num_batches = int(np.ceil(train_X.shape[0] / batch_size))

    print("\n" + "=" * 72)
    print("  Training started")
    print(f"  {train_X.shape[0]:,} training samples, "
          f"{val_X.shape[0]:,} validation samples")
    print(f"  {epochs} epochs, batch_size={batch_size}, "
          f"lr={learning_rate}, momentum={momentum}")
    print(f"  LR schedule: halve every 5 epochs")
    print(f"  {num_batches} batches per epoch")
    print("=" * 72)

    total_start = time.time()

    for epoch in range(epochs):
        epoch_start = time.time()

        # --- Update learning rate from the scheduler ---
        lr = scheduler.get_lr(epoch)
        optimiser.set_learning_rate(lr)

        # --- Train for one epoch ---
        train_loss = train_one_epoch(
            network, train_X, train_y, optimiser, batch_size
        )

        # --- Evaluate on training set ---
        # Forward pass on the full training set to compute accuracy.
        # This overwrites the network's internal state (z_values etc.)
        # but that's fine — we're done with backprop for this epoch.
        train_pred = network.forward(train_X)
        train_acc = accuracy(train_pred, train_y)

        # --- Evaluate on validation set ---
        val_pred = network.forward(val_X)
        val_loss = cross_entropy_loss(val_pred, val_y)
        val_acc = accuracy(val_pred, val_y)

        # --- Record history ---
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_accuracy"].append(float(train_acc))
        history["val_accuracy"].append(float(val_acc))
        history["learning_rate"].append(float(lr))

        # --- Print formatted progress ---
        elapsed = time.time() - epoch_start
        print(f"  Epoch {epoch + 1:3d}/{epochs}  │  "
              f"lr {lr:.5f}  │  "
              f"train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  │  "
              f"train_acc {train_acc:.4f}  val_acc {val_acc:.4f}  │  "
              f"{elapsed:.1f}s")

    total_time = time.time() - total_start
    print("=" * 72)
    print(f"  Training complete in {total_time:.1f}s")
    print(f"  Best val_acc: {max(history['val_accuracy']):.4f} "
          f"(epoch {np.argmax(history['val_accuracy']) + 1})")
    print("=" * 72)

    return history


# =========================================================================
# Entrypoint — train the MNIST classifier
# =========================================================================

if __name__ == "__main__":
    print("=" * 72)
    print("  MNIST Training — Neural Network from Scratch")
    print("=" * 72)

    # --- Load and preprocess the data ---
    # importlib is needed because the package names start with digits
    _preprocess = importlib.import_module("02_etl.preprocess")
    prepare_mnist = _preprocess.prepare_mnist

    _network_mod = importlib.import_module("03_network.network")
    NeuralNetwork = _network_mod.NeuralNetwork

    print("\n── Loading data ──")
    data = prepare_mnist()

    # --- Build the network ---
    # Architecture: 784 input → 128 hidden → 64 hidden → 10 output
    # This gives us ~109K trainable parameters — plenty for MNIST.
    print("\n── Building network ──")
    network = NeuralNetwork([784, 128, 64, 10], seed=42)

    # --- Train ---
    history = train(
        network,
        train_X=data["train_images"],
        train_y=data["train_labels"],
        val_X=data["val_images"],
        val_y=data["val_labels"],
        epochs=20,
        batch_size=64,
        learning_rate=0.1,
        momentum=0.9,
    )

    # --- Final evaluation on the held-out test set ---
    print("\n── Final Test Evaluation ──")
    test_pred = network.forward(data["test_images"])
    test_acc = accuracy(test_pred, data["test_labels"])

    print(f"\n  Test accuracy: {test_acc:.4f}  ({test_acc * 100:.2f}%)")

    if test_acc >= 0.95:
        print(f"  ✓ Target achieved! (>= 95%)")
    else:
        print(f"  ✗ Below target (< 95%). Consider more epochs or tuning.")

    # --- Show per-class breakdown ---
    from .metrics import classification_report as cls_report
    print("\n── Per-Class Report (Test Set) ──")
    report = cls_report(test_pred, data["test_labels"])
