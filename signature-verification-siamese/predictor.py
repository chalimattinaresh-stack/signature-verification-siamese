from __future__ import annotations

from pathlib import Path

import torch

from data_utils import tensor_from_image
from model import SiameseSignatureNet


class PredictionError(Exception):
    pass


class SignaturePredictor:
    def __init__(self, model_path: Path, threshold: float = 0.5) -> None:
        self.model_path = model_path
        self.threshold = threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_loaded = False
        self.image_height = 155
        self.image_width = 220
        self.model = SiameseSignatureNet().to(self.device)
        self._load_model()

    def _load_model(self) -> None:
        if not self.model_path.exists():
            self.model.eval()
            return

        checkpoint = torch.load(self.model_path, map_location=self.device)
        embedding_dim = checkpoint.get("embedding_dim", 128)
        self.image_height = checkpoint.get("image_height", 155)
        self.image_width = checkpoint.get("image_width", 220)
        self.model = SiameseSignatureNet(embedding_dim=embedding_dim).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.model_loaded = True

    def predict(self, reference_path: Path, test_path: Path) -> dict:
        try:
            image_size = (self.image_height, self.image_width)
            image_a = tensor_from_image(reference_path, image_size).unsqueeze(0).to(self.device)
            image_b = tensor_from_image(test_path, image_size).unsqueeze(0).to(self.device)
        except Exception as exc:
            raise PredictionError(str(exc)) from exc

        with torch.no_grad():
            logits, cosine = self.model(image_a, image_b)
            probability = torch.sigmoid(logits).item()
            cosine_similarity = ((cosine.item() + 1.0) / 2.0) * 100.0

        is_genuine = probability >= self.threshold
        return {
            "decision": "Genuine" if is_genuine else "Forged",
            "verdict_class": "genuine" if is_genuine else "forged",
            "similarity_percentage": round(probability * 100.0, 2),
            "cosine_percentage": round(cosine_similarity, 2),
            "threshold_percentage": round(self.threshold * 100.0, 2),
            "summary": (
                "The trained Siamese CNN predicts the pair belongs to the same signer."
                if is_genuine
                else "The trained Siamese CNN predicts the pair does not match strongly enough."
            ),
            "model_status": "Loaded trained model" if self.model_loaded else "Model file not found",
        }
