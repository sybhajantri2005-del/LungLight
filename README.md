# Chest X-ray Multimodal Assistant

CPU-first hackathon scaffold for chest X-ray screening with:

- FastAPI backend
- DenseNet-121 ONNX inference
- Grad-CAM explainability
- Safe Groq-powered patient chat
- React + Vite frontend

## Project structure

- `backend/main.py`: FastAPI API with `/predict`, `/chat`, and `/health`
- `backend/model.py`: ONNX model loading, preprocessing, inference, thresholding
- `backend/gradcam.py`: Grad-CAM overlay generation
- `frontend/App.jsx`: Upload UI, results panel, overlay toggle, chatbot
- `models/densenet.onnx`: Expected ONNX classifier path
- `models/densenet_gradcam.pt`: Optional PyTorch checkpoint for meaningful Grad-CAM

## Important note about Grad-CAM

The prediction path uses ONNX for fast CPU inference. Grad-CAM requires a PyTorch DenseNet-121 model with matching weights, so this scaffold expects:

- `models/densenet.onnx` for inference
- `models/densenet_gradcam.pt` for explainability

If either model file is missing, the app returns a clear notice and stays usable for demo purposes.

## Local setup

### 1. Backend

Install Python 3.10 or newer, then:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Set `GROQ_API_KEY` in your shell or `.env` loader of choice.

Run the API:

```powershell
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend

Install Node.js 18 or newer, then:

```powershell
npm install
npm run dev
```

The frontend runs at `http://localhost:5173`.

## Docker

Build:

```powershell
docker build -t chest-xray-assistant .
```

Run:

```powershell
docker run --rm -p 8000:8000 -e GROQ_API_KEY=your_key_here chest-xray-assistant
```

## API overview

### `POST /predict`

Form-data:

- `file`: chest X-ray image

Response:

- `predictions`: 14-label probabilities, confidence values, thresholds, detection flags
- `heatmap_base64`: PNG Grad-CAM overlay as base64
- `model_ready`
- `model_notice`
- `gradcam_notice`

### `POST /chat`

JSON:

```json
{
  "message": "What does this result mean?",
  "diagnosis_context": []
}
```

The chatbot is constrained to:

- never make a definitive diagnosis
- always recommend consulting a licensed physician
- explain results in plain language
- include disclaimers in every response

## Next upgrade ideas

- add `python-dotenv` for local env loading
- add threshold config via JSON file
- export results as PDF
- add test images and smoke tests
