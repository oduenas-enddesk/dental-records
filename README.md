# Dental Segmentation

Dental tooth **semantic segmentation** using the checkpoint published in the [Rukhsar9684/dental-segmentation-api](https://huggingface.co/spaces/Rukhsar9684/dental-segmentation-api) Hugging Face Space, but with the inference code actually wired to the model's true architecture, so you get real per-pixel masks instead of mock detections.

Segments 5 classes on dental images: **Molars, Premolars, Canines, Incisors, Filling** (plus background).

After a one-time setup, the entire app — UI, server, and model — runs **fully offline on your machine**. No image data ever leaves localhost, which makes it suitable for clinical environments where patient images cannot be sent to a third-party API. See [Offline use](#offline-use) below for details.

## What it accepts

- **2D X-rays** (panoramic / periapical): JPG, PNG, WEBP
- **Intraoral photos / scans**: JPG, PNG, WEBP
- **Single DICOM files**: `.dcm` (one slice; auto windowed to 8-bit)

> Full 3D **CBCT volumes** are intentionally not supported. This 2D model isn't trained for them and slicing a 3D volume into 2D segmentations gives misleading results. Use a CBCT-native model (e.g., nnU-Net) for real CBCT segmentation.

### Sample data for testing

If you don't have a dental X-ray to try, the **Teeth Segmentation on Dental X-ray Images** dataset on Kaggle works well end-to-end with this app — same modality (panoramic 2D X-rays) the upstream model was trained against:

<https://www.kaggle.com/datasets/humansintheloop/teeth-segmentation-on-dental-x-ray-images?resource=download>

Download the archive, extract it, and drop any single `.jpg` / `.png` from the `d2/img/` folder onto the upload area. The annotated overlay and per-class counts will appear in the Analysis panel.

## Run it

### Prerequisites

- Python 3.10+ (3.11 recommended) on `PATH`
- ~2 GB free disk space (model + dependencies)

### macOS / Linux

```bash
cd dental-segmentation
./run.sh
```

If `run.sh` is not yet executable: `chmod +x run.sh`.

That script:
1. Creates a `.venv/` if it doesn't exist
2. Installs `requirements.txt`
3. Starts the FastAPI server on **http://localhost:7860**

Open <http://localhost:7860> in your browser.

### Windows

You can use either the batch script or the PowerShell script — both do the same thing. Make sure Python 3.10+ is installed from <https://www.python.org/downloads/windows/> with the "Add Python to PATH" option checked.

**Option A — Command Prompt (cmd.exe):**

```bat
cd dental-segmentation
run.bat
```

You can also just double-click `run.bat` in Explorer.

**Option B — PowerShell:**

```powershell
cd dental-segmentation
.\run.ps1
```

If PowerShell blocks the script with a security message, allow the current user to run local scripts once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

**Option C — manual setup (any shell on Windows):**

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn app:app --host 0.0.0.0 --port 7860
```

Both scripts:
1. Create a `.venv\` folder if it doesn't exist
2. Install `requirements.txt`
3. Start the FastAPI server on **http://localhost:7860**

Open <http://localhost:7860> in your browser.

> **Note on PyTorch on Windows:** `pip install torch` from `requirements.txt` installs the CPU build. If you have an NVIDIA GPU and want CUDA acceleration, replace the `torch` line in `requirements.txt` with the CUDA wheel matching your driver, see <https://pytorch.org/get-started/locally/>. The app auto-detects CUDA at startup.

### First-run model download (~614 MB)

On the very first request that needs the model, the server automatically downloads `best_model.pth` from the Hugging Face Space into `./models/`. This happens once and is cached. Until the file is present, the server runs in **demo mode** (mock detections) so you can preview the UI immediately.

To pre-download manually:

macOS / Linux:

```bash
.venv/bin/python -c "from app import ensure_model; ensure_model()"
```

Windows:

```powershell
.venv\Scripts\python -c "from app import ensure_model; ensure_model()"
```

### Hardware

- **CPU** is the default and works on every platform.
- **MPS** (Apple Silicon GPU) is auto-detected on macOS; falls back to CPU if an op is unsupported.
- **CUDA** is auto-detected on Linux/Windows if you have an NVIDIA GPU and installed the CUDA build of PyTorch (see the note in the Windows section).

## Offline use

Once the initial setup is complete, this app runs **fully offline** — no data ever leaves your machine, and the network can be disconnected entirely. This is intentional, so the app can be used in clinical environments where patient images cannot be sent to a third-party API.

### What needs internet (one-time only)

You only need internet during the **first run**, for two things:

1. `pip install -r requirements.txt` — pulls Python packages from PyPI into `.venv/`. (~1.5 GB)
2. The first inference request — downloads `best_model.pth` from Hugging Face into `./models/`. (~614 MB)

You can pre-stage both of these on a connected machine and then move the entire `dental-segmentation/` folder (including `.venv/` and `models/best_model.pth`) to an air-gapped machine.

### What runs fully offline

After those two downloads, every subsequent run is local-only:

- **Model checkpoint** is read from `./models/best_model.pth`. The app explicitly checks `if MODEL_PATH.exists()` and skips the Hugging Face download — so once the file is on disk, no network call is ever made for it again.
- **Model architecture** is built with `encoder_weights=None`. This tells `segmentation-models-pytorch` *not* to fetch ImageNet pretrained weights from the internet — the architecture starts empty and is filled in entirely from the local `.pth` file.
- **The web UI** (`static/index.html`) uses only system fonts (`-apple-system`, `Segoe UI`, `Roboto`) and inline JavaScript/CSS. There are no Google Fonts, no CDNs, no external `<script>` or `<link>` tags. The browser fetches nothing outside `localhost:7860`.
- **All Python dependencies** (FastAPI, PyTorch, PIL, pydicom, scipy, etc.) are already installed into `.venv/` and don't make outbound calls at runtime.
- **Inference** is pure local PyTorch on CPU / MPS / CUDA.

### How to verify

After running once with internet, you can confirm offline operation by:

```bash
# macOS / Linux
sudo ifconfig en0 down       # or just turn off Wi-Fi
./run.sh                     # server still starts; uploads still work
```

```powershell
# Windows
# Disable your network adapter from Settings or:
netsh interface set interface "Wi-Fi" admin=disable
.\run.bat
```

You'll see the model load from `./models/best_model.pth` and the UI come up at <http://localhost:7860> exactly as before.

## API

The same FastAPI app exposes a programmatic endpoint:

```bash
curl -X POST http://localhost:7860/segment \
  -F "file=@/path/to/xray.jpg" | jq .
```

Response:

```json
{
  "annotated_image": "data:image/png;base64,...",
  "detections": [
    {"label": "Molars", "confidence": 0.91, "bbox": [x1, y1, x2, y2]}
  ],
  "summary": {"Molars": 4, "Premolars": 4, "Canines": 2, "Incisors": 4, "Fillings": 1},
  "inference_ms": 812,
  "device": "mps",
  "input_kind": "image",
  "is_demo": false
}
```

## Layout

```
dental-segmentation/
├── app.py              FastAPI app + inference + auto-download
├── static/index.html   Drag-and-drop UI
├── requirements.txt    Python deps
├── run.sh              venv + install + start (macOS / Linux)
├── run.bat             venv + install + start (Windows, cmd)
├── run.ps1             venv + install + start (Windows, PowerShell)
└── models/             best_model.pth lands here (gitignored)
```
