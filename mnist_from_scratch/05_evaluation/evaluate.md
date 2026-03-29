# `evaluate.py` — Testing a Trained Neural Network on Unseen Data

## What this file does

This module runs the complete evaluation pipeline for our MNIST classifier. It loads a previously saved model (or trains a fresh one if no saved weights exist), feeds the entire 10,000-image test set through the network, and reports three levels of performance measurement:

1. **Overall accuracy** — what fraction of test images were classified correctly.
2. **Per-class classification report** — precision, recall, and F1-score for each digit (0–9).
3. **Confusion matrix** — a 10×10 grid showing exactly which digits the model confuses with each other.

The results are both printed to the terminal and returned as a Python dict so that `visualise.py` can plot them.

---

## Key concepts

| Concept | Why it matters |
|---|---|
| **Model evaluation** | Training loss/accuracy tells you how well the model fits the training data. Evaluation on a *separate* test set tells you how well it actually works on new, unseen data — which is what matters in practice. |
| **Test set** | A held-out subset of the data that the model NEVER sees during training or hyperparameter tuning. It simulates real-world deployment conditions. |
| **Overfitting detection** | If the model scores 99% on training data but 85% on test data, it has memorised the training examples instead of learning general patterns. Evaluation exposes this gap. |
| **Generalisation** | The ability of a model to perform well on data it hasn't been trained on. Good generalisation means the network learned *features* (edges, curves, loops) rather than specific pixel patterns. |
| **Classification report** | Accuracy alone can be misleading. A model that always predicts "1" gets ~11% accuracy on MNIST — but 100% recall for digit 1 and 0% for everything else. Precision, recall, and F1 catch this. |
| **Confusion matrix** | A table where entry `[i, j]` counts how many times the model predicted class `i` when the true class was `j`. A perfect model has all counts on the diagonal. Off-diagonal entries reveal systematic errors (e.g., confusing 4 and 9). |

---

## Why a separate test set?

This is one of the most important concepts in machine learning. Here's the analogy:

```
Training data   = textbook problems you study from
Validation data = practice exam (you check your answers and adjust your study plan)
Test data       = final exam (sealed until exam day — you only get one shot)
```

### The data splits in our pipeline

| Split | Size | Used for | Seen during training? |
|---|---|---|---|
| Training | 54,000 | Weight updates (forward → loss → backward → optimiser) | Yes — every epoch |
| Validation | 6,000 | Monitoring overfitting during training, tuning hyperparameters | Partially — we compute loss/accuracy but never backpropagate through it |
| Test | 10,000 | Final, unbiased performance estimate | **Never** — first touched in this file |

### Why not just evaluate on training data?

A network with enough parameters can memorise every training example perfectly (100% training accuracy) while failing completely on new images. This is like a student who memorises every answer in the textbook but can't solve a new problem. The test set catches this because the model has never seen these images before.

### Why not reuse the validation set?

The validation set influences training indirectly: you use it to decide when to stop training, which learning rate to use, how many layers to have, etc. Over many experiments, you're effectively "fitting" your hyperparameters to the validation set. The test set is the truly independent check.

---

## Code walkthrough

### Imports via importlib

```python
_preprocess = importlib.import_module("02_etl.preprocess")
prepare_mnist = _preprocess.prepare_mnist
```

Because our directories start with digits (`01_data`, `02_etl`, …), normal Python `import` syntax doesn't work — identifiers can't start with digits. `importlib.import_module()` takes a string, bypassing the parser. We immediately bind the function we need to a clean module-level name.

### The `evaluate_model()` function

**Step 1: Prepare data**

```python
data = prepare_mnist()
```

This single call triggers the full data pipeline: download MNIST (if needed) → load binary files → normalise pixels to [0, 1] → flatten 28×28 to 784 → one-hot encode labels → split into train/val/test. The returned dict contains six numpy arrays.

**Step 2: Load or train**

```python
if os.path.exists(model_path):
    network = load_model(model_path, layer_sizes)
else:
    network = NeuralNetwork(layer_sizes, seed=42)
    history = train(network, ...)
    save_model(network, model_path)
```

This "load-or-train" pattern makes the script self-contained. On a fresh checkout, it trains automatically. After the first run, it loads instantly. The `layer_sizes` argument (default `[784, 128, 64, 10]`) is needed to reconstruct the architecture before loading weights.

**Step 3: Forward pass on test set**

```python
test_predictions = network.forward(data["test_images"])
```

This pushes all 10,000 test images through the network in one batch. The output is a `(10000, 10)` array of softmax probabilities — one 10-element row per image, where each element is the model's estimated probability for that digit class.

**Step 4: Compute metrics**

```python
test_acc = accuracy(test_predictions, data["test_labels"])
report = classification_report(test_predictions, data["test_labels"], num_classes=10)
cm = confusion_matrix(test_predictions, data["test_labels"], num_classes=10)
```

- `accuracy()` converts softmax → argmax → compares to true labels → fraction correct
- `classification_report()` computes per-class precision/recall/F1 from the confusion matrix
- `confusion_matrix()` builds the 10×10 count matrix using `np.add.at`

**Step 5: Return results**

The function returns a dict with everything the caller needs — the network itself, all metrics, raw predictions, and the test data arrays. `visualise.py` uses these to generate plots without re-running inference.

### The `__main__` block

```python
if __name__ == "__main__":
    results = evaluate_model()
```

When you run `python -m 05_evaluation.evaluate`, the `__main__` guard triggers and calls `evaluate_model()` with default arguments. The function prints all metrics to the terminal. The returned dict is available if you're running interactively or importing this from another script.

---

## Common mistakes

### 1. Evaluating on training data and thinking you're done

```python
# WRONG — this measures memorisation, not generalisation
train_predictions = network.forward(data["train_images"])
acc = accuracy(train_predictions, data["train_labels"])
print(f"Accuracy: {acc}")  # might show 99.5% — misleadingly high
```

Always evaluate on `data["test_images"]`. If your test accuracy is much lower than train accuracy, the model is overfitting.

### 2. Using test data during training

```python
# WRONG — the test set must NEVER influence weight updates
history = train(
    network,
    train_X=data["test_images"],   # ← data leak!
    train_y=data["test_labels"],
    ...
)
```

This is called **data leakage**. The test accuracy will look great, but it's meaningless — you've effectively given the student the answer key before the exam.

### 3. Cherry-picking results

Running the evaluation 10 times with different random seeds and reporting only the best result is a form of cheating. The test set should be evaluated **once** after all design decisions are finalised. If you find yourself tweaking the model to improve test accuracy, you're implicitly fitting to the test set.

### 4. Forgetting to reconstruct the architecture before loading weights

```python
# WRONG — layer_sizes doesn't match the saved weights
network = load_model("model.npz", [784, 256, 128, 10])  # saved as [784, 128, 64, 10]
```

The weight matrices have shapes determined by the architecture. Loading 128×64 weights into a 256×128 layer will crash or silently produce garbage.

### 5. Confusing confusion matrix axes

Our convention is `cm[predicted][true]`. Some libraries use the transpose. Always check the documentation and verify with a small example where you know the answer.

---

## Try this

1. **Compare train vs test accuracy.** After evaluation, also run `network.forward(data["train_images"])` and compute its accuracy. The gap between train accuracy and test accuracy is the **generalisation gap** — a direct measure of overfitting.

2. **Find the hardest digits.** Look at the confusion matrix: which digit pair has the most off-diagonal errors? Common confusions are 4↔9 (similar top halves), 3↔5 (similar curves), and 7↔1 (similar strokes). Pull out the misclassified images and look at them — you'll often see that even humans would find them ambiguous.

3. **Evaluate at different training checkpoints.** Modify the training loop to save the model every 5 epochs, then evaluate each checkpoint. You'll see test accuracy improve, plateau, and possibly start to decline as overfitting kicks in. This motivates **early stopping** — a regularisation technique we haven't implemented yet.

4. **Try a different architecture.** Change `layer_sizes` to `[784, 256, 128, 10]` (wider) or `[784, 64, 10]` (shallower) and compare test accuracy. More parameters don't always mean better generalisation.
