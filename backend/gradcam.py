import base64
import logging
from io import BytesIO
from typing import Optional

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


LOGGER = logging.getLogger(__name__)


class ChestXrayGradCAM:
    def __init__(self) -> None:
        self.model = self._build_model()
        self.target_layers = [self.model.features.denseblock4.denselayer16.conv2]
        self.notice: Optional[str] = None

    def _build_model(self) -> torch.nn.Module:
        try:
            import torchxrayvision as xrv

            original_load = torch.load

            def unsafe_compatible_load(*args, **kwargs):
                return original_load(*args, **({**kwargs, "weights_only": False}))

            torch.load = unsafe_compatible_load
            try:
                model = xrv.models.DenseNet(weights="nih")
            finally:
                torch.load = original_load

            model.eval()
            return model
        except Exception as exc:
            self.notice = (
                "TorchXRayVision NIH weights could not be loaded for Grad-CAM. "
                "A placeholder untrained model will be used, so the heatmap is not clinically meaningful."
            )
            LOGGER.warning("%s Error: %s", self.notice, exc)
            from torchvision import models

            fallback = models.densenet121(weights=None)
            fallback.features.conv0 = torch.nn.Conv2d(
                1,
                fallback.features.conv0.out_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            )
            fallback.classifier = torch.nn.Linear(fallback.classifier.in_features, 18)
            fallback.eval()
            return fallback

    def generate(self, processed_image: Image.Image, input_tensor: np.ndarray) -> str:
        rgb_image = np.asarray(processed_image.convert("RGB")).astype(np.float32) / 255.0
        tensor = torch.from_numpy(input_tensor)

        with GradCAM(model=self.model, target_layers=self.target_layers) as cam:
            grayscale_cam = cam(input_tensor=tensor)[0]
            visualization = show_cam_on_image(rgb_image, grayscale_cam, use_rgb=True)

        output = Image.fromarray(visualization)
        buffer = BytesIO()
        output.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
