import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from groq import Groq
from pydantic import BaseModel, Field

from backend.gradcam import ChestXrayGradCAM
from backend.model import ChestXrayPredictor


logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger(__name__)

SAFETY_SYSTEM_PROMPT = """
You are a chest X-ray patient education assistant.
Never make a definitive diagnosis.
Always recommend consulting a licensed physician.
Explain predictions in plain terms using the provided disease confidences.
Do not claim certainty, do not prescribe treatment, and do not tell the patient they do or do not have a disease.
If the user reports severe symptoms or distress, advise urgent in-person medical evaluation or emergency care.
Keep responses concise, supportive, and understandable to a non-clinician.
Do not repeat the same disclaimer in every reply if it has already been clearly stated earlier in the conversation.
""".strip()


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    diagnosis_context: Optional[List[Dict[str, Any]]] = None
    chat_history: Optional[List[Dict[str, str]]] = None


class ChatResponse(BaseModel):
    response: str
    model_notice: Optional[str] = None


app = FastAPI(
    title="Chest X-ray Multimodal Assistant",
    version="1.0.0",
    description="CPU-friendly chest X-ray classifier with Grad-CAM and safe patient chat.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = ChestXrayPredictor(model_path="models/densenet.onnx")
gradcam = ChestXrayGradCAM()
FRONTEND_DIST = Path("frontend_dist")


def _build_chat_prompt(message: str, diagnosis_context: Optional[List[Dict[str, Any]]]) -> str:
    ranked_predictions = sorted(
        diagnosis_context or [],
        key=lambda item: float(item.get("probability", 0)),
        reverse=True,
    )
    top_predictions = ranked_predictions[:5]

    context_lines = []
    for item in top_predictions:
        label = item.get("label", "Unknown")
        confidence = item.get("confidence", 0)
        detected = item.get("detected", False)
        context_lines.append(f"- {label}: {confidence}% confidence, flagged={detected}")

    context_text = "\n".join(context_lines) if context_lines else "No prediction context provided."
    return (
        "User question:\n"
        f"{message}\n\n"
        "Most relevant model predictions:\n"
        f"{context_text}\n\n"
        "Instructions:\n"
        "- Answer the user's exact question first.\n"
        "- Use the prediction context only when it is relevant to the question.\n"
        "- If asked about medicines, treatment, or urgency, explain that you cannot prescribe or confirm a condition.\n"
        "- If the user asks a general question, do not repeat the same disease explanation unless it is clearly relevant.\n"
        "- Keep the answer short, plain-language, and supportive.\n"
        "- Recommend consulting a licensed physician, but avoid repeating the same disclaimer wording every time.\n"
    )


@app.get("/health")
def healthcheck() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_ready": predictor.is_ready,
        "model_notice": predictor.model_notice,
        "gradcam_notice": gradcam.notice,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    try:
        result = predictor.predict(image_bytes)
        heatmap_base64 = gradcam.generate(result["processed_image"], result["input_tensor"])
    except Exception as exc:
        LOGGER.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

    return {
        "predictions": result["predictions"],
        "heatmap_base64": heatmap_base64,
        "model_ready": result["model_ready"],
        "model_notice": result["model_notice"],
        "gradcam_notice": gradcam.notice,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return ChatResponse(
            response=(
                "Disclaimer: I cannot provide a diagnosis. The chat assistant is not configured yet because the "
                "GROQ_API_KEY environment variable is missing. Please consult a licensed physician for medical guidance."
            ),
            model_notice="Groq API key missing.",
        )

    try:
        client = Groq(api_key=api_key)
        messages = [
            {
                "role": "system",
                "content": SAFETY_SYSTEM_PROMPT,
            }
        ]

        for item in request.chat_history or []:
            role = item.get("role")
            content = (item.get("content") or "").strip()
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

        messages.append(
            {
                "role": "user",
                "content": _build_chat_prompt(
                    message=request.message,
                    diagnosis_context=request.diagnosis_context,
                ),
            }
        )

        completion = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=0.5,
            messages=messages,
            max_tokens=350,
        )
        text = (completion.choices[0].message.content or "").strip()
        if not text:
            raise ValueError("Empty response from Groq API")
        return ChatResponse(response=text)
    except Exception as exc:
        LOGGER.exception("Chat failed")
        raise HTTPException(status_code=500, detail=f"Chat failed: {exc}") from exc


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/", include_in_schema=False)
    def serve_frontend() -> FileResponse:
        return FileResponse(FRONTEND_DIST / "index.html")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_frontend_routes(full_path: str) -> FileResponse:
        candidate = FRONTEND_DIST / full_path
        if candidate.exists() and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")
