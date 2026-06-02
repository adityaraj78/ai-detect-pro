"""
Phase 2 Training — GenImage Multi-Generator
============================================
Fine-tunes the Phase 1 EfficientNet-B3 checkpoint on the Phase 2
GenImage dataset (Midjourney + Stable Diffusion, 20K images).

Key upgrades from train.py (Phase 1):
  • Resolution: 300×300 (EfficientNet-B3 native)
  • Transfer Learning: loads Phase 1 best checkpoint
  • Layer Freezing: blocks 0-4 frozen, blocks 5-7 + head trainable
  • Stronger augmentations: JPEG compression, heavier blur
  • Lower learning rates to preserve Phase 1 knowledge
"""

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
DATA_DIR          = Path("data/Phase2_Dataset")
CHECKPOINT_DIR    = Path("models/checkpoints")
PHASE1_CKPT       = CHECKPOINT_DIR / "efficientnet_b3_best.pth"
MODEL_NAME        = "efficientnet_b3"
BATCH_SIZE        = 16                        # Reduced for 300×300 (more VRAM needed)
NUM_EPOCHS        = 30                        # More epochs for larger dataset
LR_HEAD           = 5e-4                      # Lower than Phase 1 to preserve knowledge
LR_BACKBONE       = 5e-6                      # Very gentle backbone fine-tuning
WEIGHT_DECAY      = 1e-4
LABEL_SMOOTHING   = 0.1
PATIENCE          = 7                         # More patience for larger dataset
IMAGE_SIZE        = 300                       # EfficientNet-B3 native resolution
NUM_CLASSES       = 2
SEED              = 42
FREEZE_BLOCKS     = 5                         # Freeze blocks 0..4, train blocks 5..7

torch.manual_seed(SEED)

# ── Transforms (Upgraded for Phase 2) ─────────────────────────────────────────
train_tf = transforms.Compose([
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.7, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.08),
    transforms.RandomAffine(degrees=15, translate=(0.08, 0.08)),
    transforms.RandomGrayscale(p=0.15),
    transforms.ToTensor(),
    transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.5)),
    transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),       # Random patch occlusion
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

# ── Layer freezing ────────────────────────────────────────────────────────────
def freeze_backbone(model, num_blocks_to_freeze: int):
    """
    Freeze the first `num_blocks_to_freeze` feature blocks of EfficientNet.
    EfficientNet-B3 has blocks indexed 0..7 inside model.features.
    We freeze 0..4 and keep 5..7 + classifier trainable.
    """
    frozen_count = 0
    trainable_count = 0

    for i, block in enumerate(model.features):
        if i < num_blocks_to_freeze:
            for param in block.parameters():
                param.requires_grad = False
                frozen_count += param.numel()
        else:
            for param in block.parameters():
                param.requires_grad = True
                trainable_count += param.numel()

    # Classifier is always trainable
    for param in model.classifier.parameters():
        param.requires_grad = True
        trainable_count += param.numel()

    print(f"   Frozen params   : {frozen_count / 1e6:.1f}M (blocks 0..{num_blocks_to_freeze - 1})")
    print(f"   Trainable params: {trainable_count / 1e6:.1f}M (blocks {num_blocks_to_freeze}..7 + head)")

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

    n = len(loader.dataset)
    return running_loss / n, running_correct / n

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"🖥  Device : {device}")
    print(f"🏗  Model  : {MODEL_NAME}")
    print(f"📐 Resolution : {IMAGE_SIZE}×{IMAGE_SIZE}")
    print(f"📦 Batch Size : {BATCH_SIZE}")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Datasets ──────────────────────────────────────────────────
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA_DIR / "val",   transform=val_tf)
    class_names = train_ds.classes
    print(f"📦 Classes : {class_names}")
    print(f"   Train: {len(train_ds):,} | Val: {len(val_ds):,}\n")

    sampler      = make_weighted_sampler(train_ds)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=4, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=4, pin_memory=False)

    # ── Model with Transfer Learning ─────────────────────────────
    model = get_model(MODEL_NAME, NUM_CLASSES)

    if PHASE1_CKPT.exists():
        print(f"🔄 Loading Phase 1 checkpoint: {PHASE1_CKPT}")
        ckpt = torch.load(PHASE1_CKPT, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        p1_acc = ckpt.get("val_acc", "?")
        print(f"   Phase 1 val_acc was: {p1_acc}")
        print("   ✅ Warm-starting from Phase 1 weights!\n")
    else:
        print("⚠️  Phase 1 checkpoint not found — training from ImageNet pretrained.\n")

    # ── Freeze early blocks ──────────────────────────────────────
    print(f"🧊 Freezing blocks 0..{FREEZE_BLOCKS - 1}:")
    freeze_backbone(model, FREEZE_BLOCKS)

    model = model.to(device)

    # ── Optimizer (only trainable params) ─────────────────────────
    head_params     = list(model.classifier.parameters())
    head_ids        = set(id(p) for p in head_params)
    backbone_params = [p for p in model.parameters()
                       if id(p) not in head_ids and p.requires_grad]

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": LR_BACKBONE},
        {"params": head_params,     "lr": LR_HEAD},
    ], weight_decay=WEIGHT_DECAY)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-7)
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    # ── Training ──────────────────────────────────────────────────
    best_val_acc, no_improve = 0.0, 0
    save_name = f"{MODEL_NAME}_phase2_best.pth"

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
            ckpt_path = CHECKPOINT_DIR / save_name
            torch.save({
                "epoch":       epoch,
                "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                "val_acc":     val_acc,
                "val_loss":    val_loss,
                "class_names": class_names,
                "model_name":  MODEL_NAME,
                "phase":       2,
                "image_size":  IMAGE_SIZE,
            }, ckpt_path)
            print(f"  ✅ New best saved → {ckpt_path}  (val_acc={best_val_acc:.4f})")
        else:
            no_improve += 1
            print(f"  ⏳ No improvement ({no_improve}/{PATIENCE})")
            if no_improve >= PATIENCE:
                print("  🛑 Early stopping triggered.")
                break
        print("─" * 60)

    print(f"\n🏁 Phase 2 Training complete. Best val acc: {best_val_acc:.4f}")
    print(f"   Checkpoint: models/checkpoints/{save_name}")
    print(f"\n   Next: python src/evaluation/evaluate.py")

if __name__ == "__main__":
    main()
