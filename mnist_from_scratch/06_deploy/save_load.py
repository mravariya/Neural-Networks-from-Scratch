"""
save_load.py — Serialise and deserialise a trained NeuralNetwork to disk.

Trained weights and biases are stored in numpy's .npz archive format, which
bundles multiple named arrays into a single compressed file.  We also store
the network's layer_sizes list as metadata so the architecture can be
reconstructed without remembering the original configuration.

Usage:
    python -m 06_deploy.save_load
"""

import importlib
import os

import numpy as np

# ---------------------------------------------------------------------------
# Import NeuralNetwork from the digit-prefixed sibling package.
# Standard "from 03_network.network import NeuralNetwork" would be a
# SyntaxError because Python identifiers can't start with a digit.
# ---------------------------------------------------------------------------
_network_mod = importlib.import_module("03_network.network")
NeuralNetwork = _network_mod.NeuralNetwork

# Default location for saved model files — lives inside this package
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "saved_models", "mnist_model.npz"
)


# =========================================================================
# Save
# =========================================================================

def save_model(network, filepath=None):
    """
    Persist a NeuralNetwork's parameters to a .npz file.

    What gets saved
    ---------------
    For a network with L dense layers we write 2*L + 1 arrays:
      - layer_sizes : 1-D int array, e.g. [784, 128, 64, 10]
      - layer_0_W, layer_0_b
      - layer_1_W, layer_1_b
      - ...

    Parameters
    ----------
    network : NeuralNetwork
        A trained (or untrained) network whose weights we want to save.
    filepath : str, optional
        Destination path.  Parent directories are created automatically.
        Defaults to 06_deploy/saved_models/mnist_model.npz.
    """
    # Fall back to the default path if the caller didn't specify one
    if filepath is None:
        filepath = DEFAULT_MODEL_PATH

    # Create the parent directory tree if it doesn't exist yet.
    # os.makedirs with exist_ok=True is safe to call even if the dir
    # already exists — no race condition, no error.
    parent_dir = os.path.dirname(filepath)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    # Build a dictionary of arrays to save.
    # np.savez expects keyword arguments where each key becomes the name
    # of an array inside the .npz archive.
    arrays_to_save = {}

    # Store the architecture so load_model can reconstruct the network
    # without the caller having to remember [784, 128, 64, 10].
    arrays_to_save["layer_sizes"] = np.array(network.layer_sizes, dtype=np.int64)

    # Store each layer's weights and biases under predictable keys.
    # Using a consistent naming scheme (layer_0_W, layer_0_b, ...) makes
    # it trivial to match arrays back to layers on load.
    for i, layer in enumerate(network.layers):
        arrays_to_save[f"layer_{i}_W"] = layer.W
        arrays_to_save[f"layer_{i}_b"] = layer.b

    # np.savez writes an uncompressed .npz archive (a zip of .npy files).
    # For MNIST-sized models (~100 KB) compression isn't needed.  If the
    # model were much larger, np.savez_compressed would shrink the file
    # but take longer to save/load.
    np.savez(filepath, **arrays_to_save)

    # Calculate total file size for the status message
    file_size = os.path.getsize(filepath)
    total_params = sum(layer.W.size + layer.b.size for layer in network.layers)

    print(f"Model saved to: {filepath}")
    print(f"  Architecture: {' → '.join(str(s) for s in network.layer_sizes)}")
    print(f"  Parameters:   {total_params:,}")
    print(f"  File size:    {file_size / 1024:.1f} KB")


# =========================================================================
# Load
# =========================================================================

def load_model(filepath=None, layer_sizes=None):
    """
    Reconstruct a NeuralNetwork from a saved .npz file.

    Process
    -------
    1. Load the .npz archive.
    2. Read layer_sizes from the archive (or use the caller-supplied list).
    3. Create a fresh NeuralNetwork with those sizes (random init).
    4. Overwrite each layer's W and b with the saved arrays.
    5. Return the network, ready for inference.

    Parameters
    ----------
    filepath : str, optional
        Path to a .npz file created by save_model().
        Defaults to 06_deploy/saved_models/mnist_model.npz.
    layer_sizes : list of int, optional
        Network architecture, e.g. [784, 128, 64, 10].
        If None, the architecture is read from the .npz metadata.

    Returns
    -------
    NeuralNetwork
        A network with weights restored from the file.

    Raises
    ------
    FileNotFoundError
        If the .npz file doesn't exist.
    ValueError
        If shapes in the file don't match the network architecture.
    """
    # Fall back to the default path
    if filepath is None:
        filepath = DEFAULT_MODEL_PATH

    # Check that the file exists before trying to load it
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"No saved model found at: {filepath}\n"
            f"  Train a model first, then call save_model()."
        )

    # np.load returns a lazy dict-like object (NpzFile).
    # allow_pickle=False is a security measure — we only store plain
    # numeric arrays, so we don't need pickle (which can execute
    # arbitrary code on load).
    data = np.load(filepath, allow_pickle=False)

    # Determine the architecture: prefer the caller's explicit list,
    # fall back to the metadata stored in the file.
    if layer_sizes is None:
        if "layer_sizes" not in data:
            raise ValueError(
                "No layer_sizes found in the .npz file and none provided. "
                "Pass layer_sizes=[784, 128, 64, 10] explicitly."
            )
        layer_sizes = data["layer_sizes"].tolist()  # numpy array → Python list

    # Build a fresh network (weights are randomly initialised here, but
    # we'll immediately overwrite them with the saved values below).
    network = NeuralNetwork(layer_sizes)

    # Restore saved weights and biases into each layer
    num_layers = len(network.layers)
    for i in range(num_layers):
        w_key = f"layer_{i}_W"
        b_key = f"layer_{i}_b"

        # Verify the keys exist in the archive
        if w_key not in data or b_key not in data:
            raise ValueError(
                f"Missing key '{w_key}' or '{b_key}' in the .npz file. "
                f"The file may have been saved with a different architecture."
            )

        saved_W = data[w_key]
        saved_b = data[b_key]

        # Shape check: catch mismatches early with a clear error message.
        # A mismatch would silently corrupt the network if we didn't check.
        if saved_W.shape != network.layers[i].W.shape:
            raise ValueError(
                f"Layer {i} weight shape mismatch: "
                f"file has {saved_W.shape}, network expects {network.layers[i].W.shape}. "
                f"Check that layer_sizes matches the saved model."
            )
        if saved_b.shape != network.layers[i].b.shape:
            raise ValueError(
                f"Layer {i} bias shape mismatch: "
                f"file has {saved_b.shape}, network expects {network.layers[i].b.shape}."
            )

        # Overwrite the random weights with the saved ones
        network.layers[i].W = saved_W
        network.layers[i].b = saved_b

    total_params = sum(layer.W.size + layer.b.size for layer in network.layers)
    print(f"Model loaded from: {filepath}")
    print(f"  Architecture: {' → '.join(str(s) for s in layer_sizes)}")
    print(f"  Parameters:   {total_params:,}")

    return network


# =========================================================================
# Entrypoint — demonstrate save and load round-trip
# =========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  Save / Load — Demo")
    print("=" * 60)

    # --- Create a network and run a forward pass to verify it works ---
    print("\n── Step 1: Create a fresh network ──")
    net_original = NeuralNetwork([784, 128, 64, 10], seed=42)

    # Generate a tiny batch of random data to verify predictions
    rng = np.random.default_rng(99)
    X_test = rng.standard_normal((3, 784)).astype(np.float32)
    preds_before = net_original.forward(X_test)
    print(f"\n  Predictions before save (first sample): "
          f"{np.argmax(preds_before[0])} "
          f"(confidence: {preds_before[0].max():.4f})")

    # --- Save the model ---
    print("\n── Step 2: Save to disk ──")
    test_path = os.path.join(
        os.path.dirname(__file__), "saved_models", "test_model.npz"
    )
    save_model(net_original, test_path)

    # --- Load into a brand new network ---
    print("\n── Step 3: Load from disk ──")
    net_loaded = load_model(test_path)

    # --- Verify that predictions are identical ---
    print("\n── Step 4: Verify round-trip ──")
    preds_after = net_loaded.forward(X_test)
    print(f"  Predictions after load  (first sample): "
          f"{np.argmax(preds_after[0])} "
          f"(confidence: {preds_after[0].max():.4f})")

    # The loaded network should produce EXACTLY the same output
    max_diff = np.max(np.abs(preds_before - preds_after))
    print(f"\n  Max absolute difference: {max_diff:.2e}")
    assert max_diff < 1e-7, f"Round-trip mismatch! Max diff = {max_diff}"

    print("\n✓ Save/load round-trip verified — predictions match exactly!")

    # --- Clean up the test file ---
    os.remove(test_path)
    print(f"  (Cleaned up test file: {test_path})")
