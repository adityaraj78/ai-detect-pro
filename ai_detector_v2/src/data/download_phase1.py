import os
import shutil
import random
from pathlib import Path
from tqdm import tqdm
from PIL import Image

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_SLUG   = "xhlulu/140k-real-and-fake-faces"
RAW_DIR        = Path("data/raw/140k_faces")
FINAL_DIR      = Path("data/Final_Dataset")
IMAGES_PER_CLASS = 2000          # 2K per class for pipeline test
SPLIT          = (0.80, 0.10, 0.10)   # train / val / test
IMAGE_SIZE     = (224, 224)
SEED           = 42

# ── Helpers ───────────────────────────────────────────────────────────────────
def setup_kaggle():
    """Verifies kaggle credentials and imports the API."""
    cred = Path.home() / ".kaggle" / "kaggle.json"
    if not cred.exists():
        raise FileNotFoundError(
            "kaggle.json not found!\n"
            "Go to kaggle.com/settings → Create New Token → move file to ~/.kaggle/kaggle.json"
        )
    cred.chmod(0o600)
    print("✅ Kaggle credentials verified.")

def download_via_api(dataset_slug: str, dest: Path):
    """Uses kaggle Python API directly — no PATH dependency."""
    from kaggle import api
    api.authenticate()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"⬇️  Downloading {dataset_slug} via Kaggle Python API...")
    api.dataset_download_files(dataset_slug, path=str(dest), unzip=True, quiet=False, force=True)
    print("✅ Download and extraction complete.")

def download_dataset():
    # Check if already downloaded
    candidates = [RAW_DIR / "real_vs_fake", RAW_DIR / "train", RAW_DIR / "Test"]
    if any(p.exists() for p in candidates):
        print(f"✅ Raw data already exists at {RAW_DIR}, skipping download.")
        return
    download_via_api(DATASET_SLUG, RAW_DIR)

def collect_images(source_dir: Path, label: str):
    """Recursively grabs all jpg/png files from a directory."""
    exts = {".jpg", ".jpeg", ".png"}
    files = [p for p in source_dir.rglob("*") if p.suffix.lower() in exts]
    print(f"   Found {len(files)} images in {source_dir}")
    return files

def process_and_split(files: list, label: str):
    """Resize, shuffle, then distribute into train/val/test."""
    random.seed(SEED)
    random.shuffle(files)
    files = files[:IMAGES_PER_CLASS]   # cap to desired count

    n_train = int(len(files) * SPLIT[0])
    n_val   = int(len(files) * SPLIT[1])

    splits = {
        "train": files[:n_train],
        "val":   files[n_train : n_train + n_val],
        "test":  files[n_train + n_val :],
    }

    for split_name, split_files in splits.items():
        dest = FINAL_DIR / split_name / label
        dest.mkdir(parents=True, exist_ok=True)
        print(f"   Writing {len(split_files)} images → {dest}")
        for i, src in enumerate(tqdm(split_files, desc=f"{label}/{split_name}", leave=False)):
            try:
                img = Image.open(src).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
                img.save(dest / f"{label.lower()}_{split_name}_{i:04d}.jpg", "JPEG", quality=95)
            except Exception as e:
                tqdm.write(f"⚠️  Skipping {src.name}: {e}")

def verify():
    print("\n── Dataset Verification ─────────────────────────────")
    total = 0
    for split in ("train", "val", "test"):
        for label in ("REAL", "FAKE"):
            folder = FINAL_DIR / split / label
            count  = len(list(folder.glob("*.jpg")))
            total += count
            print(f"  {split:5s}/{label}: {count:>5d} images")
    print(f"  {'TOTAL':>10s}: {total:>5d} images")
    print("─────────────────────────────────────────────────────\n")

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  Phase 1 — 140k Real & Fake Faces (Pipeline Test)")
    print("=" * 55)

    setup_kaggle()
    download_dataset()

    # Locate the unpacked folders (kaggle unzips to real_vs_fake/train/real & /fake)
    base = RAW_DIR / "real_vs_fake" / "train"
    real_src = base / "real"
    fake_src = base / "fake"

    if not real_src.exists() or not fake_src.exists():
        # Try alternate layout
        real_src = next(RAW_DIR.rglob("real"), None)
        fake_src = next(RAW_DIR.rglob("fake"), None)

    if not real_src or not fake_src:
        raise RuntimeError(f"Could not locate real/fake folders inside {RAW_DIR}. Check the extracted structure.")

    print(f"\n📁 REAL source: {real_src}")
    print(f"📁 FAKE source: {fake_src}\n")

    real_files = collect_images(real_src, "REAL")
    fake_files = collect_images(fake_src, "FAKE")

    print("\n🔄 Processing REAL images...")
    process_and_split(real_files, "REAL")

    print("\n🔄 Processing FAKE images...")
    process_and_split(fake_files, "FAKE")

    verify()
    print("✅ Phase 1 complete! Ready for training.\n")

if __name__ == "__main__":
    main()
