"""
Training Progress Monitor
Run this in a separate terminal to watch live training progress.
"""
import torch, time, os, subprocess
from pathlib import Path

CKPT = Path("models/checkpoints/efficientnet_b3_phase2_best.pth")

def is_training_running():
    result = subprocess.run(["pgrep", "-f", "train_v2.py"], capture_output=True, text=True)
    return result.returncode == 0

def clear(): os.system("clear")

print("👀 Watching training progress... (Ctrl+C to stop)\n")

while True:
    clear()
    now = time.strftime("%H:%M:%S")

    if CKPT.exists():
        ckpt = torch.load(CKPT, map_location="cpu")
        best_epoch = ckpt["epoch"]
        best_acc   = ckpt["val_acc"] * 100
        best_loss  = ckpt["val_loss"]

        print("=" * 45)
        print("  🔥 Phase 2 Training — Live Monitor")
        print("=" * 45)
        print(f"  ⏱  Time        : {now}")
        print(f"  ✅ Best Epoch  : {best_epoch} / 30")
        print(f"  🎯 Best Val Acc: {best_acc:.2f}%")
        print(f"  📉 Best Val Loss:{best_loss:.4f}")

        # Progress bar
        pct = int((best_epoch / 30) * 30)
        bar = "█" * pct + "░" * (30 - pct)
        print(f"\n  [{bar}] {best_epoch}/30 epochs")

        if is_training_running():
            print(f"\n  🟢 Status: TRAINING IN PROGRESS...")
            print(f"     Phase 1 was 78.75% → Now: {best_acc:.2f}% (+{best_acc-78.75:.2f}%)")
        else:
            print(f"\n  🏁 Status: TRAINING COMPLETE!")
            print(f"     Final best accuracy: {best_acc:.2f}%")
    else:
        print(f"[{now}] Checkpoint not found yet, waiting...")

    print("\n  (Refreshing every 30 sec — Ctrl+C to exit)")
    time.sleep(30)
