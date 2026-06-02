import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import io
import time
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from pathlib import Path

from src.models.architecture import get_model

CHECKPOINT  = Path("models/checkpoints/efficientnet_b3_phase2_best.pth")
IMAGE_SIZE  = 300   # Phase 2: EfficientNet-B3 native resolution

_model       = None
_class_names = None
_device      = None

def _load_once():
    global _model, _class_names, _device
    if _model is not None:
        return

    _device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt         = torch.load(CHECKPOINT, map_location="cpu")
    model_name   = ckpt.get("model_name", "efficientnet_b3")
    _class_names = ckpt["class_names"]

    _model = get_model(model_name, num_classes=len(_class_names))
    _model.load_state_dict(ckpt["model_state"])
    _model.to(_device)
    _model.eval()

_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE + 32),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

def predict_bytes(image_bytes: bytes) -> dict:
    """
    Accepts raw image bytes, returns prediction dict.
    Called by both FastAPI and Streamlit.
    """
    _load_once()
    t0 = time.perf_counter()

    img    = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = _transform(img).unsqueeze(0).to(_device)

    with torch.no_grad():
        probs = F.softmax(_model(tensor), dim=1)[0].cpu()

    idx        = probs.argmax().item()
    label      = _class_names[idx]
    confidence = probs[idx].item() * 100.0
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return {
        "label":        label,
        "confidence":   round(confidence, 2),
        "probabilities": {c: round(probs[i].item() * 100, 2) for i, c in enumerate(_class_names)},
        "processing_ms": round(elapsed_ms, 1),
    }
