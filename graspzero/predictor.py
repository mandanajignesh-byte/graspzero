# predictor.py — main user-facing class
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from huggingface_hub import hf_hub_download
from .model import GraspZeroModel

WEIGHTS_REPO = "Jignesh2619/graspzero"
WEIGHTS_FILE = "graspzero_weights.pt"

class GraspPredictor:
    def __init__(self, device=None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print("Loading GraspZero model...")
        weights_path = hf_hub_download(
            repo_id=WEIGHTS_REPO,
            filename=WEIGHTS_FILE
        )
        self.model = GraspZeroModel()
        ckpt = torch.load(weights_path, map_location="cpu")
        state = ckpt["model"] if "model" in ckpt else ckpt
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)
        print(f"Ready on {self.device}")

        self.transform = transforms.Compose([
            transforms.Resize((518, 518)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def predict(self, image):
        """
        Args:
            image: file path (str) or PIL Image or numpy array
        Returns:
            dict with keys:
              grasp_x, grasp_y  — pixel coords in original image space
              confidence        — float 0-1
              mask              — numpy array (H, W) probability map
        """
        # Load image
        if isinstance(image, str):
            img = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            img = Image.fromarray(image).convert("RGB")
        else:
            img = image.convert("RGB")

        orig_w, orig_h = img.size

        # Inference
        x = self.transform(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            pred  = self.model(x)
            mask  = torch.sigmoid(pred).squeeze().cpu().numpy()

        # Resize mask back to original image size
        mask = np.array(
            Image.fromarray((mask * 255).astype(np.uint8))
            .resize((orig_w, orig_h))
        ) / 255.0

        # Grasp point = center of mass of high-confidence region
        confidence = float(mask.max())
        if confidence > 0.3:
            high = mask > (confidence * 0.7)
            ys, xs = np.where(high)
            grasp_x = int(xs.mean())
            grasp_y = int(ys.mean())
        else:
            grasp_x = orig_w // 2
            grasp_y = orig_h // 2

        return {
            "grasp_x":    grasp_x,
            "grasp_y":    grasp_y,
            "confidence": confidence,
            "mask":       mask
        }