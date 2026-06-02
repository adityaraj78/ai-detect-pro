import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
from tqdm import tqdm

from models.architecture import get_model

# ── Config ────────────────────────────────────────────────────────────────────
DATA_DIR        = Path("data/Final_Dataset")
CHECKPOINT_DIR  = Path("models/checkpoints")
MODEL_NAME      = "efficientnet_b3"          # or "convnext_tiny"
BATCH_SIZE      = 32
NUM_EPOCHS      = 20
LR_HEAD         = 1e-3                        # head layers
LR_BACKBONE     = 1e-5                        # backbone (slower)
WEIGHT_DECAY    = 1e-4
LABEL_SMOOTHING = 0.1
PATIENCE        = 5                           # early stopping
IMAGE_SIZE      = 224
NUM_CLASSES     = 2
SEED            = 42

torch.manual_seed(SEED)

# ── Transforms ────────────────────────────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
    transforms.RandomGrayscale(p=0.2),
    transforms.ToTensor(),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize(IMAGE_SIZE + 32),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# ── Weighted sampler for class imbalance ──────────────────────────────────────
def make_weighted_sampler(dataset):
    from collections import Counter
    from torch.utils.data import WeightedRandomSampler
    counts  = Counter(dataset.targets)
    weights = [1.0 / counts[t] for t in dataset.targets]
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

# ── Training loop ─────────────────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, device, phase):
    is_train = phase == "train"
    model.train() if is_train else model.eval()

    running_loss, running_correct = 0.0, 0
    pbar = tqdm(loader, desc=f"  {phase:5s}", leave=False)

    with torch.set_grad_enabled(is_train):
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)
            if is_train:
                optimizer.zero_grad()
            outputs = model(inputs)
            loss    = criterion(outputs, labels)
            if is_train:
                loss.backward()
                optimizer.step()

            preds           = outputs.argmax(dim=1)
            running_loss   += loss.item() * inputs.size(0)
            running_correct += (preds == labels).sum().item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

    n    = len(loader.dataset)
    return running_loss / n, running_correct / n

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🖥  Device : {device}")
    print(f"🏗  Model  : {MODEL_NAME}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # Datasets
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA_DIR / "val",   transform=val_tf)
    class_names = train_ds.classes
    print(f"📦 Classes : {class_names}")
    print(f"   Train: {len(train_ds)} | Val: {len(val_ds)}\n")

    sampler     = make_weighted_sampler(train_ds)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,  num_workers=4, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=False)

    # Model
    model = get_model(MODEL_NAME, NUM_CLASSES).to(device)

    # Differential learning rates: backbone vs head
    head_params     = list(model.classifier.parameters())
    head_ids        = set(id(p) for p in head_params)
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": LR_BACKBONE},
        {"params": head_params,     "lr": LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-7)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    # Training
    best_val_acc, no_improve = 0.0, 0
    print("─" * 60)
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f"Epoch {epoch:02d}/{NUM_EPOCHS}")
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, "train")
        val_loss,   val_acc   = run_epoch(model, val_loader,   criterion, None,      device, "val")
        scheduler.step()

        print(f"  Train → loss: {train_loss:.4f}  acc: {train_acc:.4f}")
        print(f"  Val   → loss: {val_loss:.4f}  acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve   = 0
            ckpt = CHECKPOINT_DIR / f"{MODEL_NAME}_best.pth"
            torch.save({
                "epoch":       epoch,
                "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                "val_acc":     val_acc,
                "val_loss":    val_loss,
                "class_names": class_names,
                "model_name":  MODEL_NAME,
            }, ckpt)
            print(f"  ✅ New best saved → {ckpt}  (val_acc={best_val_acc:.4f})")
        else:
            no_improve += 1
            print(f"  ⏳ No improvement ({no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print("  🛑 Early stopping triggered.")
                break
        print("─" * 60)

    print(f"\n🏁 Training complete. Best val acc: {best_val_acc:.4f}")

if __name__ == "__main__":
    main()
