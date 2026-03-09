#!/usr/bin/env python3
"""
=========================================================================
  PCSIR Cannabis Seed - OFFLINE DATA AUGMENTATION
  Creates physically augmented images in dataset_augmented/ folder
  Then trains YOLOv8x-cls on the expanded dataset
=========================================================================

Usage:
    python train_yolov8x_100epochs_augmented.py
"""

import sys
import os
import shutil
import random
import time

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# =========================================================================
# SECTION 1: GPU CHECK
# =========================================================================
print("=" * 70)
print("  Checking GPU connection...")
print("=" * 70)

try:
    import torch
except ImportError:
    print("[ERROR] PyTorch not installed!")
    sys.exit(1)

if torch.cuda.is_available():
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"  [OK] GPU: {gpu_name} ({gpu_memory:.1f} GB)")
    print(f"  [OK] CUDA: {torch.version.cuda} | PyTorch: {torch.__version__}")
    os.system("nvidia-smi")
else:
    print("[ERROR] NO GPU!")
    sys.exit(1)

try:
    from ultralytics import YOLO
    import ultralytics
    print(f"  [OK] Ultralytics: {ultralytics.__version__}")
except ImportError:
    print("[ERROR] Ultralytics not installed!")
    sys.exit(1)

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps
from pathlib import Path

try:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score,
        f1_score, classification_report
    )
except ImportError:
    print("[ERROR] scikit-learn not installed! Run: pip install scikit-learn")
    sys.exit(1)


# =========================================================================
# SECTION 2: CONFIGURATION
# =========================================================================

# --- Paths ---
SOURCE_DATASET   = "dataset_prepared"             # Original dataset
AUG_DATASET      = "dataset_augmented"             # New augmented dataset folder
AUGMENT_FACTOR   = 10                              # Each training image -> 10 augmented copies
                                                   # 481 original x 10 = ~4810 augmented + 481 original = ~5291 total

# --- Model ---
MODEL            = "yolov8x-cls.pt"               # Pre-trained YOLOv8 extra-large

# --- Training ---
EPOCHS           = 100
IMG_SIZE         = 224
BATCH_SIZE       = 16                              # Safe for RTX 4060
PATIENCE         = 30
WORKERS          = 0                               # 0 for Windows
OPTIMIZER        = "auto"
LR0              = 0.01

# --- Output ---
PROJECT          = "runs"
RUN_NAME         = "cannabis_yolov8x_100ep_offline_aug"

print(f"""
{'=' * 70}
  Configuration
{'=' * 70}
  Source Dataset   : {SOURCE_DATASET}
  Augmented Dataset: {AUG_DATASET}
  Augment Factor   : {AUGMENT_FACTOR}x (each image -> {AUGMENT_FACTOR} augmented copies)
  Model            : {MODEL}
  Epochs           : {EPOCHS}
  Batch Size       : {BATCH_SIZE}
  Image Size       : {IMG_SIZE}
{'=' * 70}
""")


# =========================================================================
# SECTION 3: AUGMENTATION FUNCTIONS
# =========================================================================

def augment_image(img, aug_index):
    """
    Apply a random combination of augmentations to a PIL image.
    Each aug_index produces a different transformation.
    """
    # Start with a copy
    augmented = img.copy()

    # Ensure RGB
    if augmented.mode != 'RGB':
        augmented = augmented.convert('RGB')

    w, h = augmented.size

    # --- 1. Random Rotation (always apply, different angles) ---
    angle = random.uniform(-30, 30)
    augmented = augmented.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=(0, 0, 0))

    # --- 2. Random Horizontal Flip (60% chance) ---
    if random.random() < 0.6:
        augmented = ImageOps.mirror(augmented)

    # --- 3. Random Vertical Flip (30% chance) ---
    if random.random() < 0.3:
        augmented = ImageOps.flip(augmented)

    # --- 4. Random Brightness (70% chance) ---
    if random.random() < 0.7:
        factor = random.uniform(0.6, 1.4)
        augmented = ImageEnhance.Brightness(augmented).enhance(factor)

    # --- 5. Random Contrast (70% chance) ---
    if random.random() < 0.7:
        factor = random.uniform(0.6, 1.4)
        augmented = ImageEnhance.Contrast(augmented).enhance(factor)

    # --- 6. Random Saturation (60% chance) ---
    if random.random() < 0.6:
        factor = random.uniform(0.5, 1.5)
        augmented = ImageEnhance.Color(augmented).enhance(factor)

    # --- 7. Random Sharpness (50% chance) ---
    if random.random() < 0.5:
        factor = random.uniform(0.5, 2.0)
        augmented = ImageEnhance.Sharpness(augmented).enhance(factor)

    # --- 8. Random Crop + Resize (60% chance) ---
    if random.random() < 0.6:
        crop_ratio = random.uniform(0.7, 0.95)
        new_w = int(w * crop_ratio)
        new_h = int(h * crop_ratio)
        left = random.randint(0, w - new_w)
        top = random.randint(0, h - new_h)
        augmented = augmented.crop((left, top, left + new_w, top + new_h))
        augmented = augmented.resize((w, h), Image.BILINEAR)

    # --- 9. Random Gaussian Blur (30% chance) ---
    if random.random() < 0.3:
        radius = random.uniform(0.5, 1.5)
        augmented = augmented.filter(ImageFilter.GaussianBlur(radius=radius))

    # --- 10. Random Noise (20% chance) ---
    if random.random() < 0.2:
        arr = np.array(augmented).astype(np.float32)
        noise = np.random.normal(0, random.uniform(5, 15), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        augmented = Image.fromarray(arr)

    # --- 11. Random Perspective (20% chance) ---
    if random.random() < 0.2:
        coeffs = [random.uniform(-0.05, 0.05) for _ in range(8)]
        try:
            augmented = augmented.transform((w, h), Image.PERSPECTIVE, coeffs, Image.BILINEAR)
        except Exception:
            pass  # Skip if transform fails

    # --- 12. Random Grayscale (10% chance) ---
    if random.random() < 0.1:
        augmented = ImageOps.grayscale(augmented).convert('RGB')

    return augmented


# =========================================================================
# SECTION 4: CREATE AUGMENTED DATASET
# =========================================================================

if __name__ == "__main__":

    print("=" * 70)
    print("  STEP 1: Creating Augmented Dataset")
    print("=" * 70)

    source_abs = os.path.abspath(SOURCE_DATASET)
    aug_abs = os.path.abspath(AUG_DATASET)

    # Remove old augmented dataset if exists
    if os.path.exists(aug_abs):
        print(f"  Removing old augmented dataset: {aug_abs}")
        shutil.rmtree(aug_abs)

    total_original = 0
    total_augmented = 0

    for split in ["train", "val", "test"]:
        src_split = os.path.join(source_abs, split)
        dst_split = os.path.join(aug_abs, split)

        if not os.path.isdir(src_split):
            print(f"  [SKIP] {split}/ not found")
            continue

        classes = sorted([d for d in os.listdir(src_split)
                         if os.path.isdir(os.path.join(src_split, d))])

        print(f"\n  --- {split.upper()} ({len(classes)} classes) ---")

        for cls_name in classes:
            src_cls = os.path.join(src_split, cls_name)
            dst_cls = os.path.join(dst_split, cls_name)
            os.makedirs(dst_cls, exist_ok=True)

            images = [f for f in os.listdir(src_cls)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]

            # Copy original images
            for img_name in images:
                src_path = os.path.join(src_cls, img_name)
                dst_path = os.path.join(dst_cls, img_name)
                shutil.copy2(src_path, dst_path)
                total_original += 1

            # Only augment TRAINING set
            if split == "train":
                aug_count = 0
                for img_name in images:
                    src_path = os.path.join(src_cls, img_name)
                    try:
                        img = Image.open(src_path)
                        if img.mode != 'RGB':
                            img = img.convert('RGB')
                    except Exception as e:
                        print(f"    [WARN] Cannot open {img_name}: {e}")
                        continue

                    # Create AUGMENT_FACTOR augmented copies
                    name_base = os.path.splitext(img_name)[0]
                    for i in range(AUGMENT_FACTOR):
                        aug_img = augment_image(img, i)
                        aug_name = f"{name_base}_aug{i+1:02d}.jpg"
                        aug_path = os.path.join(dst_cls, aug_name)
                        aug_img.save(aug_path, "JPEG", quality=95)
                        aug_count += 1
                        total_augmented += 1

                total_cls = len(images) + aug_count
                print(f"    {cls_name:40s}: {len(images):3d} orig + {aug_count:4d} aug = {total_cls:5d} total")
            else:
                # Val and test: just copy, no augmentation
                print(f"    {cls_name:40s}: {len(images):3d} (copied, no augmentation)")

    # Count final dataset
    print(f"\n{'=' * 70}")
    print(f"  Augmentation Complete!")
    print(f"{'=' * 70}")

    final_counts = {}
    for split in ["train", "val", "test"]:
        split_dir = os.path.join(aug_abs, split)
        if os.path.isdir(split_dir):
            count = sum(
                len([f for f in os.listdir(os.path.join(split_dir, c))
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))])
                for c in os.listdir(split_dir)
                if os.path.isdir(os.path.join(split_dir, c))
            )
            final_counts[split] = count
            print(f"  {split:5s}: {count:5d} images")

    print(f"\n  Original training images : 481")
    print(f"  Augmented copies created : {total_augmented}")
    print(f"  Total training images now: {final_counts.get('train', 0)}")
    print(f"  Augmentation factor      : {AUGMENT_FACTOR}x")
    print(f"  Val/Test                 : unchanged (copied as-is)")
    print(f"\n  Augmented dataset saved to: {aug_abs}")


    # =====================================================================
    # SECTION 5: TRAIN ON AUGMENTED DATASET
    # =====================================================================

    print(f"\n{'=' * 70}")
    print(f"  STEP 2: Training YOLOv8x-cls on Augmented Dataset")
    print(f"{'=' * 70}")
    print(f"  Model  : {MODEL}")
    print(f"  Dataset: {AUG_DATASET} ({final_counts.get('train', 0)} train images)")
    print(f"  Epochs : {EPOCHS}")
    print()

    model = YOLO(MODEL)

    results = model.train(
        data=AUG_DATASET,                     # Train on augmented dataset!
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        project=PROJECT,
        name=RUN_NAME,
        patience=PATIENCE,
        device=0,
        workers=WORKERS,
        optimizer=OPTIMIZER,
        lr0=LR0,
        lrf=0.01,
        pretrained=True,
        verbose=True,
        save=True,
        save_period=-1,
        plots=True,
        exist_ok=True,
        amp=True,
        deterministic=True,
        seed=42,

        # Still use online augmentation ON TOP of offline augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,
        erasing=0.4,
        auto_augment="randaugment",
        degrees=0.0,
        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.0,
    )


    # =====================================================================
    # SECTION 6: TRAINING RESULTS
    # =====================================================================

    print(f"\n{'=' * 70}")
    print("  TRAINING COMPLETE")
    print(f"{'=' * 70}")

    run_dir = os.path.join(PROJECT, RUN_NAME)
    best_pt = os.path.join(run_dir, "weights", "best.pt")
    last_pt = os.path.join(run_dir, "weights", "last.pt")

    print(f"  Best Weights : {os.path.abspath(best_pt)}")
    print(f"  Last Weights : {os.path.abspath(last_pt)}")
    print(f"  Results CSV  : {os.path.abspath(os.path.join(run_dir, 'results.csv'))}")

    # Print training summary
    try:
        import pandas as pd
        results_csv = os.path.join(run_dir, "results.csv")
        if os.path.exists(results_csv):
            df = pd.read_csv(results_csv)
            df.columns = df.columns.str.strip()
            acc_cols = [c for c in df.columns if 'accuracy_top1' in c.lower()]
            if acc_cols:
                best_acc = df[acc_cols[0]].max()
                best_ep = df[acc_cols[0]].idxmax() + 1
                final_acc = df.iloc[-1][acc_cols[0]]
                print(f"  Best Val Accuracy : {best_acc*100:.2f}% (epoch {best_ep})")
                print(f"  Final Val Accuracy: {final_acc*100:.2f}%")
    except Exception:
        pass


    # =====================================================================
    # SECTION 7: TEST SET EVALUATION
    # =====================================================================

    print(f"\n{'=' * 70}")
    print("  Evaluating on TEST SET (46 images)...")
    print(f"{'=' * 70}")

    best_model = YOLO(best_pt)

    # Test on ORIGINAL test set (not augmented — we want fair evaluation)
    test_dir = os.path.join(os.path.abspath(SOURCE_DATASET), "test")
    class_names = sorted([d for d in os.listdir(test_dir)
                          if os.path.isdir(os.path.join(test_dir, d))])

    y_true = []
    y_pred = []
    total_time = 0

    for ci, cls_name in enumerate(class_names):
        cls_dir = os.path.join(test_dir, cls_name)
        images = [f for f in os.listdir(cls_dir)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))]
        for img_name in images:
            img_path = os.path.join(cls_dir, img_name)
            t0 = time.time()
            result = best_model.predict(source=img_path, imgsz=IMG_SIZE, verbose=False, device=0)
            t1 = time.time()
            total_time += (t1 - t0)
            y_true.append(ci)
            y_pred.append(result[0].probs.top1)

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n_images = len(y_true)

    # Metrics
    accuracy      = accuracy_score(y_true, y_pred)
    prec_macro    = precision_score(y_true, y_pred, average='macro', zero_division=0)
    prec_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec_macro     = recall_score(y_true, y_pred, average='macro', zero_division=0)
    rec_weighted  = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_macro      = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_weighted   = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    fps           = n_images / total_time if total_time > 0 else 0

    print(f"""
{'=' * 70}
  TEST SET RESULTS ({n_images} images, {len(class_names)} classes)
{'=' * 70}

  +---------------------------+-----------+-----------+
  | Metric                    |   Macro   | Weighted  |
  +---------------------------+-----------+-----------+
  | Accuracy                  |  {accuracy*100:6.2f}%  |  {accuracy*100:6.2f}%  |
  | Precision                 |  {prec_macro*100:6.2f}%  |  {prec_weighted*100:6.2f}%  |
  | Recall                    |  {rec_macro*100:6.2f}%  |  {rec_weighted*100:6.2f}%  |
  | F1-Score                  |  {f1_macro*100:6.2f}%  |  {f1_weighted*100:6.2f}%  |
  +---------------------------+-----------+-----------+

  Inference Speed: {fps:.1f} FPS
""")

    # Per-class report
    report = classification_report(y_true, y_pred, target_names=class_names,
                                   digits=4, zero_division=0)
    print("  Per-Class Report:")
    print(report)

    # Save report
    report_path = os.path.join(run_dir, "test_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"Model: {MODEL}\n")
        f.write(f"Training Data: {AUG_DATASET} ({final_counts.get('train',0)} images)\n")
        f.write(f"Test Data: {SOURCE_DATASET}/test ({n_images} images)\n\n")
        f.write(f"Accuracy: {accuracy*100:.2f}%\n")
        f.write(f"Precision (Macro): {prec_macro*100:.2f}%\n")
        f.write(f"Precision (Weighted): {prec_weighted*100:.2f}%\n")
        f.write(f"Recall (Macro): {rec_macro*100:.2f}%\n")
        f.write(f"Recall (Weighted): {rec_weighted*100:.2f}%\n")
        f.write(f"F1-Score (Macro): {f1_macro*100:.2f}%\n")
        f.write(f"F1-Score (Weighted): {f1_weighted*100:.2f}%\n\n")
        f.write(report)

    print(f"  Report saved: {os.path.abspath(report_path)}")


    # =====================================================================
    # SECTION 8: OUTPUT PATHS
    # =====================================================================

    abs_run = os.path.abspath(run_dir)
    print(f"""
{'=' * 70}
  OUTPUT FILES
{'=' * 70}
  Best Weights      : {os.path.join(abs_run, 'weights', 'best.pt')}
  Last Weights      : {os.path.join(abs_run, 'weights', 'last.pt')}
  Results CSV       : {os.path.join(abs_run, 'results.csv')}
  Confusion Matrix  : {os.path.join(abs_run, 'confusion_matrix.png')}
  Normalized CM     : {os.path.join(abs_run, 'confusion_matrix_normalized.png')}
  Training Plots    : {os.path.join(abs_run, 'results.png')}
  Test Report       : {os.path.join(abs_run, 'test_report.txt')}
  Augmented Dataset : {aug_abs}

{'=' * 70}
  NEXT STEPS
{'=' * 70}
  Evaluate later : yolo classify val model={best_pt} data={SOURCE_DATASET} split=test
  Resume training: yolo classify train model={last_pt} data={AUG_DATASET} epochs=50 resume=True
  Predict image  : yolo classify predict model={best_pt} source=path/to/image.jpg
  Export ONNX    : yolo export model={best_pt} format=onnx

{'=' * 70}
  Done!
{'=' * 70}
""")
