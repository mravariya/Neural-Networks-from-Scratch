"""
server.py — Minimal HTTP server for MNIST digit prediction.

Serves a web page with an HTML5 canvas where users can draw digits with
their mouse.  When they click "Predict", the canvas data is sent to the
server, run through the trained neural network, and the prediction is
returned as JSON and displayed on the page.

Built entirely with Python's stdlib http.server — no Flask, no Django,
no external web framework.

Architecture:
    Browser (HTML/CSS/JS)  ←→  Python HTTP Server  ←→  NeuralNetwork
         draw digit              POST /predict           forward pass
         display result          JSON response            softmax output

Usage:
    python -m 06_deploy.server
    # Then open http://localhost:8000 in your browser
"""

import importlib
import json
import os
import sys
import base64
from http.server import HTTPServer, BaseHTTPRequestHandler

import numpy as np

# ---------------------------------------------------------------------------
# Import the neural network and inference utilities
# ---------------------------------------------------------------------------
_network_mod = importlib.import_module("03_network.network")
NeuralNetwork = _network_mod.NeuralNetwork

from .save_load import load_model, DEFAULT_MODEL_PATH
from .inference import predict_digit

# ---------------------------------------------------------------------------
# The HTML page served at GET /
# Contains the drawing canvas, controls, and prediction display.
# Everything is embedded in a single Python string — no external files.
# ---------------------------------------------------------------------------

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MNIST Digit Recogniser</title>
<style>
    /* --- Reset and base --- */
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    body {
        font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
        background: #0f1117;
        color: #e0e0e0;
        min-height: 100vh;
        display: flex;
        flex-direction: column;
        align-items: center;
        padding: 2rem 1rem;
    }

    h1 {
        font-size: 1.8rem;
        font-weight: 600;
        margin-bottom: 0.3rem;
        color: #ffffff;
    }

    .subtitle {
        font-size: 0.95rem;
        color: #888;
        margin-bottom: 2rem;
    }

    /* --- Main layout --- */
    .container {
        display: flex;
        gap: 2.5rem;
        align-items: flex-start;
        flex-wrap: wrap;
        justify-content: center;
    }

    /* --- Canvas panel --- */
    .canvas-panel {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 1rem;
    }

    .canvas-wrapper {
        position: relative;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 4px 24px rgba(0, 0, 0, 0.5);
    }

    #draw-canvas {
        display: block;
        background: #1a1a2e;
        cursor: crosshair;
        border-radius: 12px;
    }

    /* Grid overlay (toggled via JS) */
    #grid-canvas {
        position: absolute;
        top: 0;
        left: 0;
        pointer-events: none;
        border-radius: 12px;
    }

    .controls {
        display: flex;
        gap: 0.6rem;
        flex-wrap: wrap;
        justify-content: center;
    }

    button {
        padding: 0.6rem 1.3rem;
        border: none;
        border-radius: 8px;
        font-size: 0.9rem;
        font-weight: 500;
        cursor: pointer;
        transition: transform 0.1s, box-shadow 0.2s;
    }

    button:active { transform: scale(0.96); }

    .btn-predict {
        background: linear-gradient(135deg, #4CAF50, #2E7D32);
        color: white;
        font-size: 1rem;
        padding: 0.7rem 2rem;
        box-shadow: 0 2px 12px rgba(76, 175, 80, 0.3);
    }
    .btn-predict:hover { box-shadow: 0 4px 20px rgba(76, 175, 80, 0.5); }

    .btn-clear {
        background: #ef5350;
        color: white;
    }

    .btn-grid {
        background: #424242;
        color: #ccc;
    }
    .btn-grid.active {
        background: #616161;
        color: #fff;
    }

    .brush-controls {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.85rem;
        color: #999;
    }

    .brush-controls input[type="range"] {
        width: 80px;
        accent-color: #4CAF50;
    }

    /* --- Result panel --- */
    .result-panel {
        min-width: 280px;
        max-width: 340px;
    }

    .prediction-display {
        text-align: center;
        margin-bottom: 1.5rem;
        padding: 1.5rem;
        background: #1a1a2e;
        border-radius: 12px;
        box-shadow: 0 4px 24px rgba(0, 0, 0, 0.3);
    }

    .predicted-digit {
        font-size: 5rem;
        font-weight: 700;
        line-height: 1;
        color: #4CAF50;
    }

    .confidence-text {
        font-size: 1.1rem;
        color: #aaa;
        margin-top: 0.3rem;
    }

    .placeholder-text {
        color: #555;
        font-size: 1rem;
        padding: 2rem 0;
    }

    /* --- Bar chart --- */
    .chart-title {
        font-size: 0.95rem;
        color: #999;
        margin-bottom: 0.7rem;
    }

    .bar-row {
        display: flex;
        align-items: center;
        margin-bottom: 0.35rem;
        gap: 0.5rem;
    }

    .bar-label {
        width: 1.2rem;
        text-align: right;
        font-size: 0.85rem;
        font-weight: 600;
        color: #aaa;
    }

    .bar-track {
        flex: 1;
        height: 20px;
        background: #1a1a2e;
        border-radius: 4px;
        overflow: hidden;
    }

    .bar-fill {
        height: 100%;
        border-radius: 4px;
        transition: width 0.4s ease;
        min-width: 0;
    }

    .bar-value {
        width: 3.2rem;
        font-size: 0.8rem;
        color: #777;
        text-align: left;
    }

    .bar-row.highlight .bar-label { color: #4CAF50; }
    .bar-row.highlight .bar-value { color: #4CAF50; font-weight: 600; }
    .bar-row.highlight .bar-fill { background: #4CAF50; }
    .bar-row:not(.highlight) .bar-fill { background: #37474f; }

    /* --- Footer --- */
    .footer {
        margin-top: 2.5rem;
        font-size: 0.8rem;
        color: #444;
    }

    /* --- 28x28 preview --- */
    .preview-section {
        margin-top: 1.2rem;
        text-align: center;
    }

    .preview-section canvas {
        border: 1px solid #333;
        border-radius: 4px;
        image-rendering: pixelated;
    }

    .preview-label {
        font-size: 0.8rem;
        color: #555;
        margin-bottom: 0.3rem;
    }
</style>
</head>
<body>

<h1>MNIST Digit Recogniser</h1>
<p class="subtitle">Draw a digit (0–9) and let the neural network identify it</p>

<div class="container">
    <!-- Left: Drawing canvas -->
    <div class="canvas-panel">
        <div class="canvas-wrapper">
            <canvas id="draw-canvas" width="280" height="280"></canvas>
            <canvas id="grid-canvas" width="280" height="280"></canvas>
        </div>
        <div class="controls">
            <button class="btn-predict" onclick="predict()">Predict</button>
            <button class="btn-clear" onclick="clearCanvas()">Clear</button>
            <button class="btn-grid" id="grid-btn" onclick="toggleGrid()">Grid</button>
        </div>
        <div class="brush-controls">
            <label for="brush-size">Brush:</label>
            <input type="range" id="brush-size" min="8" max="32" value="18">
            <span id="brush-value">18px</span>
        </div>
        <!-- Small preview of the 28x28 downsampled image -->
        <div class="preview-section">
            <div class="preview-label">Network sees (28×28):</div>
            <canvas id="preview-canvas" width="28" height="28"
                    style="width:84px; height:84px;"></canvas>
        </div>
    </div>

    <!-- Right: Prediction result -->
    <div class="result-panel">
        <div class="prediction-display" id="prediction-display">
            <div class="placeholder-text">Draw a digit and click Predict</div>
        </div>
        <div class="chart-title">Class probabilities</div>
        <div id="chart"></div>
    </div>
</div>

<div class="footer">Neural Networks from Scratch — MNIST deployment demo</div>

<script>
// ===================================================================
// Canvas drawing logic
// ===================================================================

const canvas = document.getElementById('draw-canvas');
const ctx = canvas.getContext('2d');
const gridCanvas = document.getElementById('grid-canvas');
const gridCtx = gridCanvas.getContext('2d');
const previewCanvas = document.getElementById('preview-canvas');
const previewCtx = previewCanvas.getContext('2d');
const brushSlider = document.getElementById('brush-size');
const brushValue = document.getElementById('brush-value');

let isDrawing = false;
let lastX = 0;
let lastY = 0;
let gridVisible = false;

// Initialise the canvas to dark background
function initCanvas() {
    ctx.fillStyle = '#1a1a2e';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    updatePreview();
}
initCanvas();

// Brush size control
brushSlider.addEventListener('input', () => {
    brushValue.textContent = brushSlider.value + 'px';
});

// --- Mouse events for desktop ---
canvas.addEventListener('mousedown', (e) => {
    isDrawing = true;
    const rect = canvas.getBoundingClientRect();
    lastX = (e.clientX - rect.left) * (canvas.width / rect.width);
    lastY = (e.clientY - rect.top) * (canvas.height / rect.height);
    // Draw a dot at the click position (for single-click dots)
    drawDot(lastX, lastY);
});

canvas.addEventListener('mousemove', (e) => {
    if (!isDrawing) return;
    const rect = canvas.getBoundingClientRect();
    const x = (e.clientX - rect.left) * (canvas.width / rect.width);
    const y = (e.clientY - rect.top) * (canvas.height / rect.height);
    drawLine(lastX, lastY, x, y);
    lastX = x;
    lastY = y;
});

canvas.addEventListener('mouseup', () => { isDrawing = false; updatePreview(); });
canvas.addEventListener('mouseleave', () => { isDrawing = false; updatePreview(); });

// --- Touch events for mobile ---
canvas.addEventListener('touchstart', (e) => {
    e.preventDefault();
    isDrawing = true;
    const rect = canvas.getBoundingClientRect();
    const touch = e.touches[0];
    lastX = (touch.clientX - rect.left) * (canvas.width / rect.width);
    lastY = (touch.clientY - rect.top) * (canvas.height / rect.height);
    drawDot(lastX, lastY);
}, { passive: false });

canvas.addEventListener('touchmove', (e) => {
    e.preventDefault();
    if (!isDrawing) return;
    const rect = canvas.getBoundingClientRect();
    const touch = e.touches[0];
    const x = (touch.clientX - rect.left) * (canvas.width / rect.width);
    const y = (touch.clientY - rect.top) * (canvas.height / rect.height);
    drawLine(lastX, lastY, x, y);
    lastX = x;
    lastY = y;
}, { passive: false });

canvas.addEventListener('touchend', () => { isDrawing = false; updatePreview(); });

// Draw a single dot (for clicks without movement)
function drawDot(x, y) {
    const r = parseInt(brushSlider.value) / 2;
    ctx.fillStyle = '#e0e0e0';
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fill();
}

// Draw a line segment between two points
function drawLine(x1, y1, x2, y2) {
    ctx.strokeStyle = '#e0e0e0';
    ctx.lineWidth = parseInt(brushSlider.value);
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
}

// ===================================================================
// Clear the canvas
// ===================================================================

function clearCanvas() {
    initCanvas();
    document.getElementById('prediction-display').innerHTML =
        '<div class="placeholder-text">Draw a digit and click Predict</div>';
    buildEmptyChart();
}

// ===================================================================
// Toggle the 28x28 grid overlay
// ===================================================================

function toggleGrid() {
    gridVisible = !gridVisible;
    const btn = document.getElementById('grid-btn');
    btn.classList.toggle('active', gridVisible);
    drawGrid();
}

function drawGrid() {
    gridCtx.clearRect(0, 0, gridCanvas.width, gridCanvas.height);
    if (!gridVisible) return;

    // Each cell is 280/28 = 10 pixels
    const step = 280 / 28;
    gridCtx.strokeStyle = 'rgba(255, 255, 255, 0.12)';
    gridCtx.lineWidth = 0.5;

    for (let i = 1; i < 28; i++) {
        const pos = i * step;
        // Vertical line
        gridCtx.beginPath();
        gridCtx.moveTo(pos, 0);
        gridCtx.lineTo(pos, 280);
        gridCtx.stroke();
        // Horizontal line
        gridCtx.beginPath();
        gridCtx.moveTo(0, pos);
        gridCtx.lineTo(280, pos);
        gridCtx.stroke();
    }
}

// ===================================================================
// Update the 28x28 preview
// ===================================================================

function updatePreview() {
    // Draw the main canvas scaled down to 28x28
    previewCtx.imageSmoothingEnabled = true;
    previewCtx.imageSmoothingQuality = 'medium';
    previewCtx.drawImage(canvas, 0, 0, 28, 28);
}

// ===================================================================
// Extract the 28x28 pixel data from the canvas
// ===================================================================

function getPixelData() {
    // Use a hidden 28x28 canvas for downsampling — the browser's
    // built-in image scaling handles anti-aliasing for us.
    const small = document.createElement('canvas');
    small.width = 28;
    small.height = 28;
    const sctx = small.getContext('2d');

    // Enable smoothing for better downsampling quality
    sctx.imageSmoothingEnabled = true;
    sctx.imageSmoothingQuality = 'medium';

    // Draw the 280x280 canvas onto the 28x28 canvas
    sctx.drawImage(canvas, 0, 0, 28, 28);

    // Read the pixel data: a flat array of [R, G, B, A, R, G, B, A, ...]
    const imageData = sctx.getImageData(0, 0, 28, 28).data;

    // Convert to a 784-element array of grayscale values in [0, 1].
    // We use the red channel since the drawing is monochrome (R=G=B).
    const pixels = new Float32Array(784);
    for (let i = 0; i < 784; i++) {
        // imageData[i*4] is the red channel of pixel i
        pixels[i] = imageData[i * 4] / 255.0;
    }

    return Array.from(pixels);
}

// ===================================================================
// Send the pixel data to the server for prediction
// ===================================================================

async function predict() {
    updatePreview();

    const pixels = getPixelData();

    // Check if the canvas is (nearly) empty
    const sum = pixels.reduce((a, b) => a + b, 0);
    if (sum < 1.0) {
        document.getElementById('prediction-display').innerHTML =
            '<div class="placeholder-text">Canvas is empty — draw something first!</div>';
        return;
    }

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ pixels: pixels })
        });

        if (!response.ok) {
            throw new Error(`Server returned ${response.status}`);
        }

        const result = await response.json();
        displayResult(result);
    } catch (err) {
        document.getElementById('prediction-display').innerHTML =
            `<div class="placeholder-text" style="color:#ef5350;">
                Error: ${err.message}
            </div>`;
    }
}

// ===================================================================
// Display the prediction result
// ===================================================================

function displayResult(result) {
    // Update the big digit display
    const display = document.getElementById('prediction-display');
    display.innerHTML = `
        <div class="predicted-digit">${result.digit}</div>
        <div class="confidence-text">${(result.confidence * 100).toFixed(1)}% confidence</div>
    `;

    // Update the probability bar chart
    const chart = document.getElementById('chart');
    chart.innerHTML = '';

    const probs = result.probabilities;
    const maxProb = Math.max(...probs);

    for (let i = 0; i < 10; i++) {
        const isTop = (i === result.digit);
        const pct = (probs[i] * 100).toFixed(1);
        const barWidth = (probs[i] / Math.max(maxProb, 0.01)) * 100;

        const row = document.createElement('div');
        row.className = 'bar-row' + (isTop ? ' highlight' : '');
        row.innerHTML = `
            <span class="bar-label">${i}</span>
            <div class="bar-track">
                <div class="bar-fill" style="width: ${barWidth}%"></div>
            </div>
            <span class="bar-value">${pct}%</span>
        `;
        chart.appendChild(row);
    }
}

// Build an empty chart on page load
function buildEmptyChart() {
    const chart = document.getElementById('chart');
    chart.innerHTML = '';
    for (let i = 0; i < 10; i++) {
        const row = document.createElement('div');
        row.className = 'bar-row';
        row.innerHTML = `
            <span class="bar-label">${i}</span>
            <div class="bar-track">
                <div class="bar-fill" style="width: 0%"></div>
            </div>
            <span class="bar-value">—</span>
        `;
        chart.appendChild(row);
    }
}
buildEmptyChart();
</script>
</body>
</html>"""


# =========================================================================
# HTTP Request Handler
# =========================================================================

class MNISTHandler(BaseHTTPRequestHandler):
    """
    Handle HTTP requests for the MNIST prediction server.

    Routes:
        GET  /          → serve the HTML drawing page
        POST /predict   → accept pixel data, return JSON prediction
    """

    # Reference to the loaded network — set once at server startup.
    # Using a class variable means all request handler instances share
    # the same network (which is what we want — one model, many requests).
    network = None

    def do_GET(self):
        """
        Serve the HTML page for any GET request.

        A real web server would route different paths to different handlers,
        but for this demo a single page is all we need.
        """
        if self.path == "/" or self.path == "/index.html":
            # Send the HTML page
            self._send_html(HTML_PAGE)
        else:
            # For any unknown path, redirect to /
            self.send_response(302)
            self.send_header("Location", "/")
            self.end_headers()

    def do_POST(self):
        """
        Handle POST /predict — run the neural network on the submitted data.

        Expects a JSON body with either:
          - {"pixels": [0.0, 0.1, ..., 0.0]}  — 784 float values in [0, 1]
          - {"image_base64": "..."}             — base64-encoded grayscale image

        Returns JSON:
          {"digit": 7, "confidence": 0.98, "probabilities": [...]}
        """
        if self.path != "/predict":
            self._send_error(404, "Not found. POST to /predict.")
            return

        # --- Read the request body ---
        # Content-Length tells us how many bytes the client sent
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            self._send_error(400, "Empty request body.")
            return

        raw_body = self.rfile.read(content_length)

        # --- Parse JSON ---
        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            self._send_error(400, f"Invalid JSON: {e}")
            return

        # --- Extract pixel data ---
        try:
            pixels = self._extract_pixels(body)
        except ValueError as e:
            self._send_error(400, str(e))
            return

        # --- Run prediction ---
        digit, confidence, probabilities = predict_digit(self.network, pixels)

        # Log to console so we can see predictions in real-time
        print(f"  Prediction: {digit}  (confidence: {confidence:.1%})")

        # --- Return JSON response ---
        result = {
            "digit": digit,
            "confidence": round(float(confidence), 4),
            "probabilities": [round(float(p), 4) for p in probabilities],
        }
        self._send_json(result)

    def _extract_pixels(self, body):
        """
        Extract a 784-element pixel array from the request body.

        Supports two formats:
          1. {"pixels": [...]}       — direct array of 784 floats
          2. {"image_base64": "..."}  — base64-encoded raw bytes (784 uint8)
        """
        if "pixels" in body:
            pixels = np.array(body["pixels"], dtype=np.float32)
            if pixels.shape != (784,):
                raise ValueError(
                    f"Expected 784 pixel values, got {pixels.shape[0]}. "
                    f"Send a flattened 28×28 image."
                )
            return pixels

        if "image_base64" in body:
            # Decode base64 string to raw bytes, then to numpy array
            raw_bytes = base64.b64decode(body["image_base64"])
            pixels = np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.float32)
            if pixels.shape[0] == 784:
                return pixels / 255.0
            elif pixels.shape[0] == 784 * 4:
                # RGBA data — take every 4th byte (the red channel)
                return pixels[::4] / 255.0
            else:
                raise ValueError(
                    f"Base64 image has {pixels.shape[0]} bytes, "
                    f"expected 784 (grayscale) or 3136 (RGBA)."
                )

        raise ValueError(
            "Request must contain 'pixels' (array of 784 floats) "
            "or 'image_base64' (base64-encoded bytes)."
        )

    # --- Helper methods for sending responses ---

    def _send_html(self, html):
        """Send an HTML response with status 200."""
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj):
        """Send a JSON response with status 200."""
        body = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        # Allow requests from any origin (needed if testing from a
        # different port or domain)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, code, message):
        """Send a JSON error response."""
        body = json.dumps({"error": message}).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        """Override default log format for cleaner console output."""
        # Only log non-200 responses to reduce noise
        # (predictions are logged in do_POST with more detail)
        if len(args) >= 2 and "200" not in str(args[1]):
            print(f"  [{self.address_string()}] {format % args}")


# =========================================================================
# Server startup
# =========================================================================

def run_server(host="0.0.0.0", port=8000, model_path=None):
    """
    Start the MNIST prediction server.

    Parameters
    ----------
    host : str
        Bind address. "0.0.0.0" makes the server accessible from other
        machines on the network; "127.0.0.1" restricts to localhost only.
    port : int
        TCP port to listen on.
    model_path : str, optional
        Path to the saved .npz model file. Defaults to the standard
        location in 06_deploy/saved_models/mnist_model.npz.
    """
    # --- Load the trained model ---
    print("\n── Loading model ──")
    try:
        network = load_model(model_path)
    except FileNotFoundError:
        print("  No saved model found — using a random (untrained) network.")
        print("  Train a model and run save_model() to get real predictions.\n")
        network = NeuralNetwork([784, 128, 64, 10], seed=42)

    # Share the network with all request handlers via the class variable
    MNISTHandler.network = network

    # --- Start the HTTP server ---
    server = HTTPServer((host, port), MNISTHandler)
    print(f"\n{'=' * 50}")
    print(f"  MNIST Prediction Server")
    print(f"  http://localhost:{port}")
    print(f"{'=' * 50}")
    print(f"  Draw a digit and click Predict!")
    print(f"  Press Ctrl+C to stop.\n")

    try:
        # serve_forever() blocks until interrupted
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n\n  Server stopped.")
        server.server_close()


# =========================================================================
# Entrypoint
# =========================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  MNIST Prediction Server — Starting")
    print("=" * 60)
    run_server()
