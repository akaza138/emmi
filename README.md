# Emmi — Live Handwriting Recognition

Emmi is a full-stack handwriting recognition web app built with **FastAPI**, **SQLite**, and a zero-dependency **vanilla JS/SVG** frontend. It recognizes **digits (`0–9`)**, **alphabets (`A–Z`, `a–t`)**, **math symbols (`+ − × ÷ = ( ) < > √ π ∑ ∫`)**, and **multi-character math formulas & expressions**.

## Features
- **Single Glyph Mode (`Draw`)**: 28×28 canvas normalization and a trained `784 → 192 → 60` ReLU/Softmax neural network run live in your browser, with scope filters (`All`, `Digits`, `Alphabet`, `Math Symbols`).
- **Math / Formula Mode (`Draw`)**: Draw full expressions (like `2 + 3 = 5` or `A + B`) on the pad to segment glyphs, produce expression + LaTeX output, and inspect any symbol's live activations in the SVG network.
- **Dynamic SVG Network Visualizer**: Shows `INPUT · 784`, `HIDDEN · 192`, and `OUTPUT · 60` (dynamically rendering the top 10 live candidates), with `Show weights`, `Show activations`, and `Slow motion`.
- **Upload Analyzer (`Notes`, `Math formula`, `Diagram`)**: Upload PNG/JPG/PDF files through a pluggable server `EmmiModelAdapter` (`POST /api/upload/analyze`).
- **History & Dataset Export**: Save glyphs, formulas, and upload analyses to SQLite, relabel samples with any character/expression, and export labeled datasets as **JSON** or **CSV**.

## Quick Start

```powershell
python -m pip install -r requirements.txt
python run.py
```

Open `http://127.0.0.1:8000` in your browser.

## Connecting Your Own Neural Network

### 1. Live Browser Draw Weights (Any Class Vocabulary)
Export your weights and `labels` list into `static/model/glyph_weights.json`:
```json
{
  "meta": {
    "name": "My Multi-Class Net",
    "architecture": "784 -> 192 (ReLU) -> 60 (Softmax)",
    "val_accuracy": 0.98
  },
  "labels": ["0", "1", "...", "A", "+", "∑"],
  "categories": ["digit", "digit", "...", "alphabet", "symbol", "symbol"],
  "w1": [[...784 floats...], ...],
  "b1": [...],
  "w2": [[...hidden floats...], ...],
  "b2": [...]
}
```
To re-run Emmi's built-in 60-class trainer:
```powershell
python -m app.ml.train_glyphs
```

### 2. Server Adapter (`Notes`, `Math`, `Diagram`, `Formula`, & `Glyph`)
1. Copy `app/ml/custom_model_template.py` to `app/ml/custom_model.py`.
2. Implement `CustomEmmiModel(EmmiModelAdapter)` (`predict_digit`, `predict_formula`, `analyze_upload`).
3. Restart `python run.py` — Emmi automatically detects `CustomEmmiModel` (or set `EMMI_MODEL_MODULE=your.module`).

### 3. Your Colab notebook's networks
`app/ml/custom_model.py` connects the notebook's trained models. Put the notebook's files in `models/`
(see `models/README.md`): either the PyTorch checkpoints (`*.pt`, for local use with
`pip install -r requirements-ml.txt`) or the ONNX exports (`*.onnx`, what the hosted site uses).
Turn checkpoints into ONNX with:
```powershell
python -m app.ml.notebook_nets
```
Glyphs go to the CharCNN, Notes uploads to the CRNN, and formulas (Draw pad and Math uploads) to Im2LaTeX.
Anything missing, plus math symbols and diagrams, stays on the built-in MLP.

## Deploying for free (Render)
The site ships **without PyTorch**: `requirements-deploy.txt` runs the networks through ONNX Runtime
(about 230 MB of memory in testing, under Render's 512 MB free limit).

1. Make sure `models/` holds the `.onnx` files and `formula_vocab.json` (the `.pt` files are git-ignored).
2. Push the folder to a GitHub repo. GitHub Actions runs the tests on every push.
3. On Render: **New → Blueprint**, pick the repo. `render.yaml` sets everything up, including a random
   `EMMI_ADMIN_TOKEN`.
4. Optional, to keep history across restarts: create a free Postgres on Neon or Supabase and paste its
   URL as `DATABASE_URL`. Without it, history resets whenever the free server sleeps or redeploys.
5. To edit or delete saved history on the live site, open it once as `https://<your-site>/?admin=<EMMI_ADMIN_TOKEN>`.

What to expect on the free tier: the server sleeps after 15 minutes idle and takes about a minute to wake
(the page shows a "waking up" note); formulas use greedy decoding (`EMMI_FORMULA_BEAM=1`) to stay fast;
uploads, formula reads and saves are rate-limited per visitor (`EMMI_RATE_*`).
`Dockerfile` works for other hosts that run containers.

## Running Tests

```powershell
pytest -v tests
```
