import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from models.architecture import get_model

CHECKPOINT  = Path("models/checkpoints/efficientnet_b3_phase2_best.pth")
TEST_DIR    = Path("data/Phase2_Dataset/test")
IMAGE_SIZE  = 300   # Phase 2: EfficientNet-B3 native resolution
BATCH_SIZE  = 32

def load_model(ckpt_path):
    ckpt    = torch.load(ckpt_path, map_location="cpu")
    model_name  = ckpt.get("model_name", "efficientnet_b3")
    class_names = ckpt["class_names"]

    model = get_model(model_name, num_classes=len(class_names))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, class_names

def evaluate():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🖥  Device: {device}")

    model, class_names = load_model(CHECKPOINT)
    model = model.to(device)

    tf = transforms.Compose([
        transforms.Resize(IMAGE_SIZE + 32),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    test_ds     = datasets.ImageFolder(TEST_DIR, transform=tf)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    all_preds, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            preds  = model(inputs).argmax(dim=1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())

    print("\n── Classification Report ────────────────────────────")
    print(classification_report(all_labels, all_preds, target_names=class_names))

    cm  = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=class_names, yticklabels=class_names,
                cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Phase 2 Confusion Matrix (96% model)")
    out = Path("models/checkpoints/confusion_matrix_phase2.png")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    print(f"✅ Confusion matrix saved → {out}")

if __name__ == "__main__":
    evaluate()
