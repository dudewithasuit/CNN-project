import os
from pathlib import Path
import random
import shutil
import zipfile

print("Starting ASL pipeline... (importing libraries)", flush=True)

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# =======================
# CONFIG (EDIT THIS PART)
# =======================

MODE = "all"  # "all", "prepare", "train", "eval", or "webcam"

# For training: folders like data/train/A, data/train/B, ...
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"

# For evaluation on the teacher's secret dataset (ImageFolder style)
# Example structure: secret_eval/A, secret_eval/B, ...
EVAL_DIR = "data/secret_eval"  # change this when you get it

# Classes you want to recognize (order matters)
CLASSES = ["A", "B", "C", "D", "E"]  # add 0–9 later if you want

IMG_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 1e-3
SEED = 42

CHECKPOINT_PATH = "asl_cnn_simple.pt"

# Webcam ROI (region of interest) box size as fraction of frame.
# The webcam demo will classify only this center box.
ROI_FRAC = 0.6


# =======================
# UTILS
# =======================


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(train: bool):
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(12),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15),
                transforms.ToTensor(),
                transforms.RandomErasing(p=0.35, scale=(0.02, 0.12), ratio=(0.3, 3.3), value="random"),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize((IMG_SIZE, IMG_SIZE)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )


# =======================
# MODEL (SIMPLE CNN)
# =======================


class SimpleASLCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        # Input: 3 x IMG_SIZE x IMG_SIZE
        self.conv_layers = nn.Sequential(
            # ~1M-parameter model (aiming just under 1,000,000)
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16 x (IMG_SIZE/2) x (IMG_SIZE/2)
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        # For IMG_SIZE=64, after 3 pools: 64 -> 32 -> 16 -> 8
        flattened = 64 * (IMG_SIZE // 8) * (IMG_SIZE // 8)

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened, 236),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(236, num_classes),
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =======================
# METRICS (ACCURACY + F1)
# =======================


def confusion_matrix(y_true, y_pred, num_classes: int):
    cm = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    for t, p in zip(y_true, y_pred):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t][p] += 1
    return cm


def accuracy_and_macro_f1(cm):
    num_classes = len(cm)
    total = sum(sum(row) for row in cm)
    correct = sum(cm[i][i] for i in range(num_classes))
    acc = correct / total if total > 0 else 0.0

    f1s = []
    for c in range(num_classes):
        tp = cm[c][c]
        fp = sum(cm[i][c] for i in range(num_classes) if i != c)
        fn = sum(cm[c][j] for j in range(num_classes) if j != c)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)

    macro_f1 = sum(f1s) / num_classes if num_classes > 0 else 0.0
    return acc, macro_f1


def prepare_from_teachable():
    """
    Take zipped Teachable Machine exports like:
      data/A-samples.zip, data/B-samples.zip, ...
    and create:
      data/train/A, data/val/A, ...
    with an 80/20 split.
    """
    set_seed(SEED)
    data_dir = Path("data")
    train_root = data_dir / "train"
    val_root = data_dir / "val"

    # Reset old splits so you can re-run safely
    if train_root.exists():
        shutil.rmtree(train_root)
    if val_root.exists():
        shutil.rmtree(val_root)
    train_root.mkdir(parents=True, exist_ok=True)
    val_root.mkdir(parents=True, exist_ok=True)

    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for cls in CLASSES:
        # Try a few common zip name patterns
        candidates = [
            data_dir / f"{cls}-samples.zip",
            data_dir / f"{cls}_samples.zip",
            data_dir / f"{cls.lower()}-samples.zip",
            data_dir / f"{cls.lower()}_samples.zip",
        ]
        zip_path = None
        for c in candidates:
            if c.exists():
                zip_path = c
                break
        if zip_path is None:
            print(f"Warning: no zip found for class {cls} (looked for A-samples.zip etc.)")
            continue

        tmp_dir = data_dir / f"{cls}_all"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        print(f"Extracting {zip_path}...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_dir)

        # Collect all images inside this zip
        imgs = [p for p in tmp_dir.rglob("*") if p.is_file() and p.suffix.lower() in img_exts]
        if not imgs:
            print(f"Warning: no images found inside {zip_path}")
            shutil.rmtree(tmp_dir)
            continue

        random.shuffle(imgs)
        split_idx = max(1, int(0.8 * len(imgs)))

        train_cls_dir = train_root / cls
        val_cls_dir = val_root / cls
        train_cls_dir.mkdir(parents=True, exist_ok=True)
        val_cls_dir.mkdir(parents=True, exist_ok=True)

        for i, p in enumerate(imgs):
            target_root = train_cls_dir if i < split_idx else val_cls_dir
            dst = target_root / p.name
            shutil.copy2(p, dst)

        shutil.rmtree(tmp_dir)
        print(f"Class {cls}: {split_idx} train, {len(imgs) - split_idx} val")

    print("Done preparing data. You should now have:")
    print(" - data/train/A..E")
    print(" - data/val/A..E")


# =======================
# TRAINING
# =======================


def train():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    train_tf = build_transforms(train=True)
    val_tf = build_transforms(train=False)

    train_ds = datasets.ImageFolder(TRAIN_DIR, transform=train_tf)
    val_ds = datasets.ImageFolder(VAL_DIR, transform=val_tf)

    # Force class order to match CLASSES list
    missing_train = [c for c in CLASSES if c not in train_ds.class_to_idx]
    missing_val = [c for c in CLASSES if c not in val_ds.class_to_idx]
    if missing_train:
        raise SystemExit(f"Missing classes in TRAIN_DIR: {missing_train}")
    if missing_val:
        raise SystemExit(f"Missing classes in VAL_DIR: {missing_val}")

    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    train_ds.samples = [(p, class_to_idx[train_ds.classes[y]]) for (p, y) in train_ds.samples]
    val_ds.samples = [(p, class_to_idx[val_ds.classes[y]]) for (p, y) in val_ds.samples]

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = SimpleASLCNN(num_classes=len(CLASSES)).to(device)
    n_params = count_parameters(model)
    print(f"Number of trainable parameters: {n_params}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    final_acc = 0.0
    final_f1 = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for batch_idx, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            if batch_idx % 50 == 0:
                avg_so_far = running_loss / (batch_idx * BATCH_SIZE)
                print(f"  Epoch {epoch}/{EPOCHS} - batch {batch_idx}/{len(train_loader)} - loss so far: {avg_so_far:.4f}", flush=True)

        avg_loss = running_loss / len(train_loader.dataset)

        # Validation
        model.eval()
        all_true = []
        all_pred = []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                all_true.extend(labels.cpu().tolist())
                all_pred.extend(preds.cpu().tolist())

        cm = confusion_matrix(all_true, all_pred, num_classes=len(CLASSES))
        acc, f1 = accuracy_and_macro_f1(cm)

        final_acc, final_f1 = acc, f1
        print(f"Epoch {epoch}/{EPOCHS} - train loss: {avg_loss:.4f} - val acc: {acc:.4f} - val F1: {f1:.4f}")

    torch.save(
        {
            "model_state": model.state_dict(),
            "classes": CLASSES,
            "img_size": IMG_SIZE,
        },
        CHECKPOINT_PATH,
    )
    print(f"Training done. Model saved to {CHECKPOINT_PATH}")
    print()
    print("===== FINAL VALIDATION METRICS =====")
    print(f"Top-1 Accuracy: {final_acc:.4f}")
    print(f"Macro F1:       {final_f1:.4f}")
    print(f"Total parameters: {n_params}")


# =======================
# EVALUATION ON A FOLDER
# =======================


def evaluate_on_folder():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
    model = SimpleASLCNN(num_classes=len(CLASSES))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    tf = build_transforms(train=False)
    ds = datasets.ImageFolder(EVAL_DIR, transform=tf)

    missing = [c for c in CLASSES if c not in ds.class_to_idx]
    if missing:
        raise SystemExit(f"Missing classes in EVAL_DIR: {missing}")

    class_to_idx = {c: i for i, c in enumerate(CLASSES)}
    ds.samples = [(p, class_to_idx[ds.classes[y]]) for (p, y) in ds.samples]

    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    all_true = []
    all_pred = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())

    cm = confusion_matrix(all_true, all_pred, num_classes=len(CLASSES))
    acc, f1 = accuracy_and_macro_f1(cm)

    print("Evaluation results on", EVAL_DIR)
    print("Accuracy:", acc)
    print("Macro F1:", f1)


# =======================
# WEBCAM DEMO
# =======================


def preprocess_frame(frame_bgr):
    # center ROI crop (box) then resize
    h, w = frame_bgr.shape[:2]
    side = int(min(h, w) * ROI_FRAC)
    side = max(20, min(side, min(h, w)))
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = frame_bgr[y0 : y0 + side, x0 : x0 + side]

    resized = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    # to tensor with same normalization as training
    arr = rgb.astype("float32") / 255.0
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


def webcam_demo():
    if not Path(CHECKPOINT_PATH).exists():
        print(f"Checkpoint {CHECKPOINT_PATH} not found. Train the model first.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu")
    model = SimpleASLCNN(num_classes=len(CLASSES))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam (try a different camera index).")
        return

    print("Webcam running. Press 'q' to quit.")

    # simple temporal smoothing over last N frames
    smooth_buffer = []
    smooth_len = 10

    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # mirror for easier use

            # Draw ROI box (what the model is actually seeing)
            h, w = frame.shape[:2]
            side = int(min(h, w) * ROI_FRAC)
            side = max(20, min(side, min(h, w)))
            y0 = (h - side) // 2
            x0 = (w - side) // 2
            cv2.rectangle(frame, (x0, y0), (x0 + side, y0 + side), (0, 255, 0), 2)

            x = preprocess_frame(frame).to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

            smooth_buffer.append(probs)
            if len(smooth_buffer) > smooth_len:
                smooth_buffer.pop(0)
            avg_probs = np.mean(smooth_buffer, axis=0)

            # Build text lines with percentages (from smoothed probs)
            top = np.argsort(avg_probs)[::-1]
            lines = []
            for idx in top[:5]:  # show all 5 classes (or fewer if you add digits)
                cls_name = CLASSES[idx]
                pct = avg_probs[idx] * 100.0
                lines.append(f"{cls_name}: {pct:5.1f}%")

            y0 = 30
            for i, text in enumerate(lines):
                y = y0 + i * 25
                cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow("ASL webcam predictions", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


# =======================
# MAIN
# =======================


if __name__ == "__main__":
    if MODE == "all":
        prepare_from_teachable()
        train()
        webcam_demo()
    elif MODE == "prepare":
        prepare_from_teachable()
    elif MODE == "train":
        train()
    elif MODE == "eval":
        evaluate_on_folder()
    elif MODE == "webcam":
        webcam_demo()
    else:
        print("Unknown MODE. Use 'train' or 'eval'.")

