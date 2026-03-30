# `server.py` — Minimal HTTP Prediction Server

## What this file does

This module turns our trained neural network into a web application. It starts an HTTP server that serves a drawing canvas in the browser, accepts digit drawings from the user, runs them through the neural network, and returns predictions — all without any web framework. Just Python's built-in `http.server` module and some HTML/CSS/JavaScript.

This is the "deployment" step: taking a trained model and making it accessible to anyone with a web browser.

---

## Key concepts

| Concept | Why it matters |
|---|---|
| **HTTP server** | A program that listens on a network port, accepts HTTP requests (GET, POST, etc.), and sends back responses. Every website you visit is served by an HTTP server. |
| **`http.server`** | Python's stdlib HTTP server. It's basic but sufficient for demos. Production servers use frameworks like Flask or FastAPI, but understanding the raw protocol first makes those frameworks less magical. |
| **GET vs POST** | GET requests retrieve data (loading the HTML page). POST requests send data to the server (submitting pixel data for prediction). |
| **JSON** | JavaScript Object Notation — a lightweight text format for structured data. Both the browser and the server speak JSON: the browser sends `{"pixels": [...]}` and the server responds with `{"digit": 7, "confidence": 0.98}`. |
| **HTML5 Canvas** | A drawable surface in the browser. JavaScript can draw lines, shapes, and images on it, and read back the pixel data as an array — which is exactly what we need to capture hand-drawn digits. |
| **Content-Type** | An HTTP header that tells the receiver what format the data is in. `text/html` for web pages, `application/json` for JSON data. Without it, the browser wouldn't know how to interpret the response. |
| **Base64 encoding** | A way to encode binary data (like raw pixel bytes) as printable ASCII text. Useful for sending images over JSON, which only supports text. |

---

## Architecture

```
┌──────────────────────────────────────────────────────┐
│  Browser (Client)                                    │
│  ┌────────────────────────────────────────────────┐  │
│  │  HTML page with:                               │  │
│  │  • 280×280 drawing canvas                      │  │
│  │  • JavaScript for mouse/touch events           │  │
│  │  • "Predict" button                            │  │
│  │  • Probability bar chart                       │  │
│  └───────────────────┬────────────────────────────┘  │
│                      │                               │
│           GET /      │    POST /predict               │
│           (page)     │    (pixel data as JSON)        │
└──────────────────────┼───────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────┐
│  Python HTTP Server (MNISTHandler)                   │
│  ┌────────────────────────────────────────────────┐  │
│  │  do_GET()   → return HTML_PAGE string          │  │
│  │  do_POST()  → parse JSON                       │  │
│  │             → extract 784 pixel values          │  │
│  │             → predict_digit(network, pixels)    │  │
│  │             → return JSON response              │  │
│  └───────────────────┬────────────────────────────┘  │
│                      │                               │
│                      ▼                               │
│  ┌────────────────────────────────────────────────┐  │
│  │  NeuralNetwork.forward()                       │  │
│  │  → softmax probabilities → argmax → digit      │  │
│  └────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────┘
```

---

## Code walkthrough

### The HTML page (embedded in Python)

The entire web interface is a single HTML string stored in the `HTML_PAGE` variable. This avoids needing separate files or a template engine. The page contains:

1. **CSS** — dark theme styling for the canvas, buttons, and probability chart
2. **HTML** — the canvas element, control buttons, and result display area
3. **JavaScript** — mouse/touch event handlers, canvas-to-pixel-array conversion, and fetch API calls

### The drawing canvas

```javascript
canvas.addEventListener('mousemove', (e) => {
    if (!isDrawing) return;
    const x = (e.clientX - rect.left) * (canvas.width / rect.width);
    const y = (e.clientY - rect.top) * (canvas.height / rect.height);
    drawLine(lastX, lastY, x, y);
});
```

The canvas is 280×280 pixels (10× the 28×28 MNIST size). Mouse coordinates are translated from screen space to canvas space using the canvas's bounding rect. We track `lastX`/`lastY` to draw smooth lines between mouse positions.

### Downsampling to 28×28

```javascript
function getPixelData() {
    const small = document.createElement('canvas');
    small.width = 28;
    small.height = 28;
    const sctx = small.getContext('2d');
    sctx.drawImage(canvas, 0, 0, 28, 28);

    const imageData = sctx.getImageData(0, 0, 28, 28).data;
    const pixels = new Float32Array(784);
    for (let i = 0; i < 784; i++) {
        pixels[i] = imageData[i * 4] / 255.0;
    }
    return Array.from(pixels);
}
```

We create a hidden 28×28 canvas and draw the 280×280 canvas onto it. The browser's built-in image scaling handles the downsampling (with anti-aliasing). Then `getImageData()` gives us the raw RGBA pixel values, and we extract just the red channel (since the drawing is monochrome) normalised to [0, 1].

### Sending the prediction request

```javascript
const response = await fetch('/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ pixels: pixels })
});
const result = await response.json();
```

The `fetch` API sends a POST request with the 784 pixel values as a JSON array. The server processes it and returns `{"digit": 7, "confidence": 0.98, "probabilities": [...]}`.

### The HTTP handler (`MNISTHandler`)

```python
class MNISTHandler(BaseHTTPRequestHandler):
    network = None  # shared across all requests

    def do_GET(self):
        self._send_html(HTML_PAGE)

    def do_POST(self):
        raw_body = self.rfile.read(content_length)
        body = json.loads(raw_body)
        pixels = self._extract_pixels(body)
        digit, confidence, probabilities = predict_digit(self.network, pixels)
        self._send_json({"digit": digit, ...})
```

`BaseHTTPRequestHandler` calls `do_GET()` for GET requests and `do_POST()` for POST requests. We read the request body from `self.rfile`, parse the JSON, run the prediction, and send back the result.

The neural network is stored as a **class variable** (`MNISTHandler.network`) rather than an instance variable because Python creates a new handler instance for every request. A class variable is shared across all instances, so the model is loaded once and reused.

### Model loading at startup

```python
def run_server(host="0.0.0.0", port=8000):
    network = load_model()
    MNISTHandler.network = network
    server = HTTPServer((host, port), MNISTHandler)
    server.serve_forever()
```

The model is loaded once when the server starts, not on every request. Loading from disk takes ~100ms, but inference takes <1ms, so this one-time cost is negligible.

---

## How HTTP works (simplified)

When you type `http://localhost:8000` in your browser:

1. **TCP connection**: the browser opens a network connection to port 8000
2. **HTTP request**: the browser sends a text message like:
   ```
   GET / HTTP/1.1
   Host: localhost:8000
   ```
3. **Server processing**: our `do_GET()` method runs and prepares the HTML
4. **HTTP response**: the server sends back:
   ```
   HTTP/1.1 200 OK
   Content-Type: text/html
   Content-Length: 12345

   <!DOCTYPE html>...
   ```
5. **Rendering**: the browser parses the HTML, applies CSS, and runs the JavaScript

When you click "Predict", steps 1-5 repeat but with a POST request containing the pixel data, and the response is JSON instead of HTML.

---

## Common mistakes

### 1. Forgetting `Content-Length`

```python
# WRONG — browser may hang waiting for more data
self.send_response(200)
self.end_headers()
self.wfile.write(body)

# RIGHT — tell the browser exactly how many bytes to expect
self.send_response(200)
self.send_header("Content-Length", str(len(body)))
self.end_headers()
self.wfile.write(body)
```

Without `Content-Length`, the browser doesn't know when the response is complete and may wait indefinitely or display partial content.

### 2. Reading the wrong number of body bytes

```python
# WRONG — reads a fixed amount, may miss data or block
body = self.rfile.read(1024)

# RIGHT — use Content-Length to read exactly the right amount
length = int(self.headers.get("Content-Length", 0))
body = self.rfile.read(length)
```

HTTP request bodies can be any size. The `Content-Length` header tells us exactly how many bytes the client sent.

### 3. Sending bytes when the client expects a string (or vice versa)

```python
# WRONG — json.dumps returns a string, but wfile.write expects bytes
self.wfile.write(json.dumps(result))  # TypeError!

# RIGHT — encode to bytes first
self.wfile.write(json.dumps(result).encode("utf-8"))
```

HTTP deals in raw bytes. Python 3 strings are Unicode, not bytes. Always `.encode("utf-8")` before writing to the network.

### 4. Canvas coordinate mismatch

```javascript
// WRONG — uses raw mouse coordinates (wrong if canvas is CSS-scaled)
const x = e.clientX;

// RIGHT — account for the canvas's position and CSS scaling
const rect = canvas.getBoundingClientRect();
const x = (e.clientX - rect.left) * (canvas.width / rect.width);
```

If the canvas's CSS display size differs from its internal pixel resolution (e.g., a 280px canvas displayed at 300px), raw mouse coordinates will be off. The `getBoundingClientRect()` correction handles this.

### 5. Not handling CORS

```python
# If your frontend is served from a different origin (e.g., file:// or
# another port), the browser blocks the request unless the server
# sends this header:
self.send_header("Access-Control-Allow-Origin", "*")
```

This isn't needed when the HTML and API are served from the same server (same origin), but it becomes essential if you ever serve the frontend separately.

---

## Try this

1. **Add a confidence threshold.** Modify the JavaScript to show "Uncertain" instead of a digit when confidence is below 50%. This teaches the concept of model confidence thresholds used in production systems.

2. **Add a prediction history.** Store the last 10 predictions in a JavaScript array and display them as small thumbnails below the canvas. This gives a sense of the model's accuracy across different inputs.

3. **Try drawing ambiguous digits.** Draw a `4` that looks like a `9`, or a `1` that looks like a `7`. Look at the probability distribution — does the second-highest class make sense? This builds intuition about what the network learns.

4. **Add keyboard shortcuts.** Make `C` clear the canvas, `Enter` trigger prediction, and `G` toggle the grid. This is a small UX improvement that teaches DOM event handling.

5. **Benchmark latency.** Add `console.time("predict")` / `console.timeEnd("predict")` around the fetch call to measure round-trip time. On localhost, it should be under 50ms — fast enough to feel instant.
