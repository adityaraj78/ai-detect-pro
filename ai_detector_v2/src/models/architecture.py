import torch
import torch.nn as nn
from torchvision import models

def build_efficientnet_b3(num_classes: int = 2, dropout: float = 0.4) -> nn.Module:
    """
    EfficientNet-B3 fine-tuned for binary AI-face detection.
    - Pre-trained on ImageNet1k
    - Custom classification head with Dropout
    - All layers unfrozen for full fine-tuning
    """
    model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)

    # Unfreeze all layers for full fine-tuning
    for param in model.parameters():
        param.requires_grad = True

    # Replace classifier head
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout, inplace=True),
        nn.Linear(in_features, num_classes),
    )

    return model


def build_convnext_tiny(num_classes: int = 2, dropout: float = 0.4) -> nn.Module:
    """
    ConvNeXt-Tiny — highest accuracy option for production.
    """
    model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)

    for param in model.parameters():
        param.requires_grad = True

    in_features = model.classifier[2].in_features
    model.classifier[2] = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes),
    )

    return model


def get_model(name: str = "efficientnet_b3", num_classes: int = 2) -> nn.Module:
    registry = {
        "efficientnet_b3": build_efficientnet_b3,
        "convnext_tiny":   build_convnext_tiny,
    }
    if name not in registry:
        raise ValueError(f"Unknown model '{name}'. Choose from: {list(registry)}")
    return registry[name](num_classes=num_classes)


if __name__ == "__main__":
    # Quick sanity check
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model  = get_model("efficientnet_b3").to(device)
    dummy  = torch.randn(2, 3, 224, 224).to(device)
    out    = model(dummy)
    print(f"✅ EfficientNet-B3 output shape: {out.shape}")   # (2, 2)
    total  = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"   Total parameters: {total:.1f}M")
