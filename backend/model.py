import logging
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image


LOGGER = logging.getLogger(__name__)

DISEASE_LABELS: List[str] = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]

TORCHXRAYVISION_LABELS: List[str] = [
    "Atelectasis",
    "Consolidation",
    "Infiltration",
    "Pneumothorax",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Effusion",
    "Pneumonia",
    "Pleural_Thickening",
    "Cardiomegaly",
    "Nodule",
    "Mass",
    "Hernia",
    "Lung Lesion",
    "Fracture",
    "Lung Opacity",
    "Enlarged Cardiomediastinum",
]

LABEL_INDEX_MAP: Dict[str, int] = {
    label: TORCHXRAYVISION_LABELS.index(label) for label in DISEASE_LABELS
}

DEFAULT_THRESHOLDS: Dict[str, float] = {
    "Atelectasis": 0.35,
    "Cardiomegaly": 0.30,
    "Consolidation": 0.35,
    "Edema": 0.30,
    "Effusion": 0.35,
    "Emphysema": 0.30,
    "Fibrosis": 0.30,
    "Hernia": 0.20,
    "Infiltration": 0.35,
    "Mass": 0.30,
    "Nodule": 0.30,
    "Pleural_Thickening": 0.30,
    "Pneumonia": 0.35,
    "Pneumothorax": 0.25,
}

class ChestXrayPredictor:
    def __init__(self, model_path: str = "models/densenet.onnx") -> None:
        self.model_path = Path(model_path)
        self.session = None
        self.input_name = None
        self.output_name = None
        self.model_notice = None
        self.thresholds = DEFAULT_THRESHOLDS.copy()
        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.exists():
            self.model_notice = (
                f"ONNX model not found at '{self.model_path}'. "
                "Predictions are placeholder values until a trained DenseNet-121 ONNX model is added."
            )
            LOGGER.warning(self.model_notice)
            return

        providers = ["CPUExecutionProvider"]
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=session_options,
            providers=providers,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        LOGGER.info("Loaded ONNX model from %s", self.model_path)

    @property
    def is_ready(self) -> bool:
        return self.session is not None

    def preprocess_image(self, image_bytes: bytes) -> Tuple[np.ndarray, Image.Image]:
        image = Image.open(BytesIO(image_bytes)).convert("L")
        image = image.resize((224, 224))

        image_array = np.asarray(image).astype(np.float32)
        image_array = (2.0 * (image_array / 255.0) - 1.0) * 1024.0
        image_array = np.expand_dims(image_array, axis=0)
        image_array = np.expand_dims(image_array, axis=0).astype(np.float32)

        return image_array, image

    def _sigmoid(self, logits: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-logits))

    def _placeholder_predictions(self) -> np.ndarray:
        return np.full((len(TORCHXRAYVISION_LABELS),), 0.05, dtype=np.float32)

    def predict(self, image_bytes: bytes) -> Dict[str, object]:
        input_tensor, processed_image = self.preprocess_image(image_bytes)

        if self.session is None:
            probabilities = self._placeholder_predictions()
        else:
            raw_output = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
            raw_output = np.asarray(raw_output, dtype=np.float32).reshape(-1)
            probabilities = self._sigmoid(raw_output)

        predictions = []
        for label in DISEASE_LABELS:
            probability = probabilities[LABEL_INDEX_MAP[label]]
            probability_value = float(probability)
            threshold = self.thresholds[label]
            predictions.append(
                {
                    "label": label,
                    "probability": round(probability_value, 4),
                    "confidence": round(probability_value * 100.0, 2),
                    "threshold": threshold,
                    "detected": probability_value >= threshold,
                }
            )

        return {
            "predictions": predictions,
            "model_ready": self.is_ready,
            "model_notice": self.model_notice,
            "processed_image": processed_image,
            "input_tensor": input_tensor,
        }
