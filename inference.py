import os
import uuid
from typing import Optional

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from data.dataloader import IMAGENET_MEAN, IMAGENET_STD, extract_frequency_features_from_bgr
from models.cnn_model import ModelManager


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(_, __, output):
            self.activations = output

        def backward_hook(_, grad_input, grad_output):
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, image_tensor, freq_tensor):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image_tensor, freq_tensor)
        score = logits.squeeze()
        score.backward(retain_graph=True)

        grads = self.gradients.detach()
        acts = self.activations.detach()

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam


class DeepfakeInferenceEngine:
    def __init__(self, model_path: str = "models/deepfake_cnn_hybrid.pt") -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.checkpoint = ModelManager.load_checkpoint(model_path, device=self.device)
        default_threshold = self.checkpoint.get("real_threshold", 0.70)
        self.real_threshold = float(os.getenv("DEEPFAKE_REAL_THRESHOLD", str(default_threshold)))
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        self.grad_cam = GradCAM(self.model, self.model.target_layer)

    def predict_image(self, image_path: str, gradcam_dir: Optional[str] = None) -> dict:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Input image does not exist: {image_path}")

        bgr = cv2.imread(image_path)
        if bgr is None:
            raise ValueError(f"Invalid or unreadable image file: {image_path}")

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)
        pil_image_flipped = pil_image.transpose(Image.FLIP_LEFT_RIGHT)

        image_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        image_tensor_flipped = self.transform(pil_image_flipped).unsqueeze(0).to(self.device)
        freq_np = extract_frequency_features_from_bgr(bgr)
        freq_tensor = torch.tensor(freq_np, dtype=torch.float32).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.enable_grad():
            logits = self.model(image_tensor, freq_tensor)
            logits_flipped = self.model(image_tensor_flipped, freq_tensor)
            prob_real = 0.5 * (torch.sigmoid(logits).item() + torch.sigmoid(logits_flipped).item())

        prediction = "Real" if prob_real >= self.real_threshold else "Fake"
        confidence = prob_real if prediction == "Real" else 1.0 - prob_real

        gradcam_path = None
        if gradcam_dir is not None:
            os.makedirs(gradcam_dir, exist_ok=True)
            cam = self.grad_cam.generate(image_tensor, freq_tensor)
            heatmap = cv2.resize(cam, (bgr.shape[1], bgr.shape[0]))
            heatmap = np.uint8(255 * heatmap)
            heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
            overlay = cv2.addWeighted(bgr, 0.6, heatmap, 0.4, 0)

            gradcam_name = f"gradcam_{uuid.uuid4().hex}.jpg"
            gradcam_path = os.path.join(gradcam_dir, gradcam_name)
            cv2.imwrite(gradcam_path, overlay)

        return {
            "prediction": prediction,
            "confidence": float(confidence),
            "prob_real": float(prob_real),
            "prob_fake": float(1.0 - prob_real),
            "real_threshold": float(self.real_threshold),
            "gradcam_path": gradcam_path,
        }


def predict_image(image_path: str, model_path: str = "models/deepfake_cnn_hybrid.pt") -> dict:
    engine = DeepfakeInferenceEngine(model_path=model_path)
    return engine.predict_image(image_path=image_path)
