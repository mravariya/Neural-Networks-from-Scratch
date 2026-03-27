# Neural Networks from Scratch — Handwritten Digit Classifier (MNIST)

> A fully working neural network built in **pure Python + NumPy** — no PyTorch, no TensorFlow, no scikit-learn. Every matrix multiply, every gradient, every weight update is ours.

## Why This Exists

Most ML tutorials hand you a framework and say "call `model.fit()`." You learn the API, not the math. This project is different — we build every piece of a neural network from raw numpy arrays so you actually understand what happens inside.

By the end you will have:
- Downloaded and parsed the raw MNIST binary files yourself
- Implemented forward and backward passes for dense layers
- Written ReLU, Sigmoid, and Softmax activations (and their derivatives)
- Built cross-entropy loss from scratch
- Trained with SGD + momentum and a learning-rate schedule
- Hit **≥ 95% test accuracy** in under 20 epochs on a laptop CPU

## Project Structure

```
mnist_from_scratch/
├── 01_data/          ← download and load raw MNIST binary data
├── 02_etl/           ← normalise, flatten, one-hot encode, augment
├── 03_network/       ← activations, dense layers, loss functions, network assembly
├── 04_training/      ← optimiser, training loop, metrics
├── 05_evaluation/    ← test-set evaluation, visualisation
├── 06_deploy/        ← save/load weights, single-image inference, HTTP server
└── 07_notebooks/     ← step-by-step walkthrough tying everything together
```

Every `.py` file has a matching `.md` file that explains the code line by line — like a live coding class.

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/mravariya/Neural-Networks-from-Scratch.git
cd Neural-Networks-from-Scratch/mnist_from_scratch
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Download MNIST data

```bash
python -m 01_data.download
```

This downloads the four MNIST `.gz` files into `01_data/raw/`.

### 3. Train the network

```bash
python -m 04_training.trainer
```

You should see per-epoch loss and accuracy printed to stdout. Training takes about 2–3 minutes on an M1 MacBook Air.

### 4. Evaluate on the test set

```bash
python -m 05_evaluation.evaluate
```

### 5. Launch the prediction server (optional)

```bash
python -m 06_deploy.server
```

Then open `http://localhost:8000` and POST a 28×28 image to get a digit prediction.

## Requirements

- Python 3.11+
- numpy, matplotlib, requests (see `requirements.txt`)
- No GPU needed — runs on CPU, optimised for Apple M1/M2

## Philosophy

- **Readable over clever** — no one-liners that hide logic
- **Teach the WHY** — every markdown file explains concepts before code
- **Shapes matter** — we print and assert tensor shapes at every step
- **Mistakes are learning** — each `.md` has a "Common Mistakes" section

## Licence

MIT — use it, learn from it, teach with it.
