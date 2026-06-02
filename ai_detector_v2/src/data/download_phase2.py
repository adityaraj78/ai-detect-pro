
"""
Phase 2 — AI Generated Images vs Real Images (Multi-Generator)
================================================================
Downloads a curated 60K dataset containing:
  FAKE: Stable Diffusion (10K) + Midjourney (10K) + DALL-E (10K)
  REAL: Pexels + Unsplash + WikiArt (30K)

Filters for ≥256px resolution, then resizes to 300×300
for EfficientNet-B3 native input.

Target: 10,000 REAL + 10,000 FAKE = 20,000 total images
Split:  80% train / 10% val / 10% test
"""

import os
import random
import shutil
from pathlib import Path
from tqdm import tqdm
from PIL import Image

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_SLUG       = "manjilkarki/deepfake-and-real-images"
RAW_DIR            = Path("data/raw/phase2")
FINAL_DIR          = Path("data/Phase2_Dataset")
IMAGES_PER_CLASS   = 10_000        # 10K REAL + 10K FAKE = 20K total
MIN_RESOLUTION     = 256           # Minimum acceptable resolution
IMAGE_SIZE         = (300, 300)    # EfficientNet-B3 native resolution
SPLIT              = (0.80, 0.10, 0.10)
SEED               = 42
VALID_EXTS         = {".jpg", ".jpeg", ".png", ".webp"}

# ── Helpers ───────────────────────────────────────────────────────────────────

def setup_kaggle():
    """Verifies kaggle credentials exist."""
    cred = Path.home() / ".kaggle" / "kaggle.json"
    if not cred.exists():
        raise FileNotFoundError(
            "kaggle.json not found!\n"
            "Go to kaggle.com/settings → Create New Token → move to ~/.kaggle/kaggle.json"
        )
    cred.chmod(0o600)
    print("✅ Kaggle credentials verified.")


def download_via_api(dataset_slug: str, dest: Path):
    """Downloads & extracts a Kaggle dataset using the Python API."""
    from kaggle import api
    api.authenticate()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"\n⬇️  Downloading {dataset_slug}...")
    print("   (This is ~2 GB, should take 5-8 min...)\n")
    api.dataset_download_files(dataset_slug, path=str(dest), unzip=True, quiet=False, force=False)
    print(f"✅ Download and extraction complete.")


def find_images_recursive(base: Path) -> list:
    """Recursively find all image files."""
    return [p for p in base.rglob("*") if p.suffix.lower() in VALID_EXTS and p.is_file()]


def discover_structure(raw_dir: Path):
    """
    Auto-discover REAL and FAKE folders from the downloaded dataset.
    Looks for common patterns: 'real'/'fake', 'Real'/'Fake', 'nature'/'ai', etc.
    """
    real_dirs = []
    fake_dirs = []

    for d in sorted(raw_dir.rglob("*")):
        if not d.is_dir():
            continue
        name_lower = d.name.lower()
        # Check for FAKE indicators
        if name_lower in ("fake", "ai", "ai_generated", "synthetic", "generated", "fakes", "deepfake"):
            fake_dirs.append(d)
        # Check for REAL indicators
        elif name_lower in ("real", "nature", "real_images", "authentic", "reals", "original"):
            real_dirs.append(d)

    return real_dirs, fake_dirs


def filter_valid_images(files: list, min_px: int) -> list:
    """Keep only images where min(width, height) >= min_px and are valid."""
    passed = []
    skipped = 0
    for f in tqdm(files, desc="🔍 Filtering", leave=False):
        try:
            with Image.open(f) as img:
                img.verify()  # Check if image is valid
            with Image.open(f) as img:
                w, h = img.size
                if min(w, h) >= min_px:
                    passed.append(f)
                else:
                    skipped += 1
        except Exception:
            skipped += 1
    print(f"   ✅ {len(passed):,} passed (≥{min_px}px) | ⏭ {skipped:,} skipped/corrupt")
    return passed


def process_and_split(files: list, label: str, max_count: int):
    """Resize to 300×300, shuffle, then split into train/val/test."""
    random.seed(SEED)
    random.shuffle(files)
    files = files[:max_count]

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
        print(f"   Writing {len(split_files):,} images → {dest}")
        for i, src in enumerate(tqdm(split_files, desc=f"{label}/{split_name}", leave=False)):
            try:
                img = Image.open(src).convert("RGB").resize(IMAGE_SIZE, Image.Resampling.LANCZOS)
                img.save(dest / f"{label.lower()}_{split_name}_{i:05d}.jpg", "JPEG", quality=95)
            except Exception as e:
                tqdm.write(f"⚠️  Skipping {src.name}: {e}")


def verify():
    """Print final dataset statistics."""
    print("\n── Phase 2 Dataset Verification ─────────────────────")
    total = 0
    for split in ("train", "val", "test"):
        for label in ("REAL", "FAKE"):
            folder = FINAL_DIR / split / label
            if folder.exists():
                count  = len(list(folder.glob("*.jpg")))
                total += count
                print(f"  {split:5s}/{label}: {count:>6,} images")
            else:
                print(f"  {split:5s}/{label}:      0 images ⚠️")
    print(f"  {'TOTAL':>10s}: {total:>6,} images")
    print("─────────────────────────────────────────────────────\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  Phase 2 — Multi-Generator AI Detection Dataset")
    print("  Sources: Stable Diffusion + Midjourney + DALL-E")
    print("=" * 60)
    print(f"  Target  : {IMAGES_PER_CLASS:,} REAL + {IMAGES_PER_CLASS:,} FAKE = {IMAGES_PER_CLASS*2:,}")
    print(f"  Min Res : ≥{MIN_RESOLUTION}px")
    print(f"  Output  : {IMAGE_SIZE[0]}×{IMAGE_SIZE[1]} → {FINAL_DIR}")
    print("=" * 60)

    setup_kaggle()

    # ── Step 1: Download ──────────────────────────────────────────
    print("\n📦 Step 1/4: Downloading dataset from Kaggle...")
    if any(RAW_DIR.rglob("*.jpg")) or any(RAW_DIR.rglob("*.png")):
        print(f"   ⏭  Data already exists at {RAW_DIR}, skipping download.")
    else:
        download_via_api(DATASET_SLUG, RAW_DIR)

    # ── Step 2: Discover structure ────────────────────────────────
    print("\n📂 Step 2/4: Discovering folder structure...")

    # List top-level structure for debugging
    for item in sorted(RAW_DIR.iterdir()):
        if item.is_dir():
            sub_count = sum(1 for _ in item.rglob("*") if _.is_file())
            print(f"   📁 {item.name}/ ({sub_count:,} files)")
        else:
            print(f"   📄 {item.name}")

    real_dirs, fake_dirs = discover_structure(RAW_DIR)

    if not real_dirs and not fake_dirs:
        # Fallback: manually scan all images and let user decide
        print("\n   ⚠️  Could not auto-detect real/fake folders.")
        print("   Listing all directories for manual inspection:")
        for d in sorted(RAW_DIR.rglob("*")):
            if d.is_dir() and any(d.iterdir()):
                count = sum(1 for f in d.rglob("*") if f.is_file())
                print(f"      {d.relative_to(RAW_DIR)} → {count:,} files")
        raise RuntimeError("Please check the folder structure and update the script.")

    print(f"\n   Found REAL dirs: {[str(d.relative_to(RAW_DIR)) for d in real_dirs]}")
    print(f"   Found FAKE dirs: {[str(d.relative_to(RAW_DIR)) for d in fake_dirs]}")

    # Collect all images
    real_files = []
    for d in real_dirs:
        imgs = find_images_recursive(d)
        print(f"   REAL: {d.relative_to(RAW_DIR)} → {len(imgs):,} images")
        real_files.extend(imgs)

    fake_files = []
    for d in fake_dirs:
        imgs = find_images_recursive(d)
        print(f"   FAKE: {d.relative_to(RAW_DIR)} → {len(imgs):,} images")
        fake_files.extend(imgs)

    print(f"\n   Total REAL candidates: {len(real_files):,}")
    print(f"   Total FAKE candidates: {len(fake_files):,}")

    # ── Step 3: Filter valid images ───────────────────────────────
    print(f"\n🔍 Step 3/4: Filtering for valid images (≥{MIN_RESOLUTION}px)...")
    print("   Filtering REAL images...")
    real_valid = filter_valid_images(real_files, MIN_RESOLUTION)
    print("   Filtering FAKE images...")
    fake_valid = filter_valid_images(fake_files, MIN_RESOLUTION)

    print(f"\n   After filtering:")
    print(f"   REAL (valid): {len(real_valid):,}")
    print(f"   FAKE (valid): {len(fake_valid):,}")

    actual_real = min(len(real_valid), IMAGES_PER_CLASS)
    actual_fake = min(len(fake_valid), IMAGES_PER_CLASS)

    if len(real_valid) < IMAGES_PER_CLASS:
        print(f"   ⚠️  Only {len(real_valid):,} REAL available → using all")
    if len(fake_valid) < IMAGES_PER_CLASS:
        print(f"   ⚠️  Only {len(fake_valid):,} FAKE available → using all")

    # ── Step 4: Process and split ─────────────────────────────────
    print(f"\n🔄 Step 4/4: Resizing to {IMAGE_SIZE[0]}×{IMAGE_SIZE[1]} and splitting...")

    print(f"\n   Processing REAL images ({actual_real:,})...")
    process_and_split(real_valid, "REAL", actual_real)

    print(f"\n   Processing FAKE images ({actual_fake:,})...")
    process_and_split(fake_valid, "FAKE", actual_fake)

    verify()
    print("✅ Phase 2 complete! Ready for training.\n")
    print("Next step:")
    print("  python src/models/train_v2.py")


if __name__ == "__main__":
    main()
