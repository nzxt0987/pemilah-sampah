import os
import json
import time
import copy
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
import onnx
import onnxruntime as ort
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DATASET_DIR = r"C:\xampp\htdocs\dataset-sampah-organik-anorganik"
BASE_DIR = r"C:\xampp\htdocs\pemilah-sampah"
ML_DIR = os.path.join(BASE_DIR, "ml")
FINAL_MODEL_PATH = os.path.join(ML_DIR, "waste_classifier.onnx")
METRICS_PATH = os.path.join(ML_DIR, "model_metrics.json")
CKPT_PATH = os.path.join(ML_DIR, "mobilenetv3_best.pt")

CLASS_NAMES = ["organik", "anorganik"]
VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def collect_dataset():
    samples = []
    counts = {}
    for label_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(DATASET_DIR, cls_name)
        files = [
            os.path.join(cls_dir, f)
            for f in sorted(os.listdir(cls_dir))
            if f.lower().endswith(VALID_EXTS)
        ]
        counts[cls_name] = len(files)
        for p in files:
            samples.append((p, label_idx))
    return samples, counts


class WasteDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        with Image.open(path) as img:
            img = img.convert("RGB")
            tensor = self.transform(img)
        return tensor, label


class WasteClassifierNet(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        logits = self.backbone(x)
        return torch.softmax(logits, dim=1)


def build_model():
    weights = models.MobileNet_V3_Large_Weights.DEFAULT
    net = models.mobilenet_v3_large(weights=weights)
    in_feats = net.classifier[3].in_features
    net.classifier[2] = nn.Dropout(p=0.3, inplace=True)
    net.classifier[3] = nn.Linear(in_feats, 2)

    # Freeze early low-level edge layers; fine-tune high-level semantic blocks + classifier
    for idx, child in enumerate(net.features.children()):
        if idx < 13:
            for p in child.parameters():
                p.requires_grad = False
    return net


def evaluate(model, loader, device):
    model.eval()
    all_probs = []
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_preds.append(preds)
            all_targets.append(y.numpy())
    probs = np.concatenate(all_probs)
    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    acc = accuracy_score(targets, preds)
    return acc, probs, preds, targets


def export_onnx(model):
    model.eval()
    wrapped = WasteClassifierNet(model).cpu().eval()
    dummy = torch.randn(1, 3, 224, 224, dtype=torch.float32)
    tmp_path = FINAL_MODEL_PATH + ".tmp"
    torch.onnx.export(
        wrapped,
        dummy,
        tmp_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["probabilities"],
        dynamic_axes={"input": {0: "batch_size"}, "probabilities": {0: "batch_size"}},
        dynamo=False,
    )
    # Ensure all weights are embedded into a single self-contained ONNX file
    m = onnx.load(tmp_path)
    onnx.checker.check_model(m)
    onnx.save_model(m, FINAL_MODEL_PATH, save_as_external_data=False)
    if os.path.exists(tmp_path):
        os.remove(tmp_path)
    print(f"Exported fine-tuned ONNX model to {FINAL_MODEL_PATH} ({os.path.getsize(FINAL_MODEL_PATH)/1e6:.2f} MB)")


def main():
    t0 = time.time()
    torch.set_num_threads(12)
    device = torch.device("cpu")

    samples, counts = collect_dataset()
    print(f"Dataset counts: {counts} (total={len(samples)})")

    train_items, val_items = train_test_split(
        samples,
        test_size=0.2,
        random_state=42,
        stratify=[s[1] for s in samples],
    )
    print(f"Split -> train: {len(train_items)}, val: {len(val_items)}")

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.35, 1.0), ratio=(0.75, 1.33)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.RandomPerspective(distortion_scale=0.15, p=0.2),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.05),
        transforms.RandomGrayscale(p=0.08),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
    ])

    train_ds = WasteDataset(train_items, train_tf)
    val_ds = WasteDataset(val_items, val_tf)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    model = build_model().to(device)

    # Class-balanced weights to remove 13,966 vs 11,111 prior bias toward organik
    w_org = 1.0
    w_anorg = counts["organik"] / max(1, counts["anorganik"])
    class_weights = torch.tensor([w_org, w_anorg], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("classifier")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("classifier")]

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": 2e-4, "weight_decay": 1e-4},
        {"params": head_params, "lr": 1e-3, "weight_decay": 1e-4},
    ])
    epochs = 2
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_acc = 0.0
    best_state = None
    best_stats = None

    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        running_loss = 0.0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if step % 100 == 0 or step == len(train_loader):
                print(f"Epoch {epoch}/{epochs} [{step}/{len(train_loader)}] loss={running_loss/step:.4f} ({time.time()-ep_t0:.1f}s)")

        scheduler.step()
        val_acc, val_probs, val_preds, val_targets = evaluate(model, val_loader, device)
        print(f"--> Epoch {epoch} Val Accuracy: {val_acc:.4f} (epoch time {time.time()-ep_t0:.1f}s)")

        if val_acc > best_acc:
            best_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            best_stats = (val_probs, val_preds, val_targets)
            torch.save(best_state, CKPT_PATH)

    model.load_state_dict(best_state)
    val_probs, val_preds, y_val = best_stats

    acc = accuracy_score(y_val, val_preds)
    f1_macro = f1_score(y_val, val_preds, average="macro")
    f1_weighted = f1_score(y_val, val_preds, average="weighted")
    f1_each = f1_score(y_val, val_preds, average=None)
    prec = precision_score(y_val, val_preds, average=None)
    rec = recall_score(y_val, val_preds, average=None)
    cm = confusion_matrix(y_val, val_preds).tolist()
    roc_auc = roc_auc_score(y_val, val_probs)
    mse_prob = brier_score_loss(y_val, val_probs)

    print("\n=== Final Fine-Tuned MobileNetV3-Large Report ===")
    print(classification_report(y_val, val_preds, target_names=CLASS_NAMES, digits=4))
    print("Confusion matrix:", cm)

    export_onnx(model)

    # Verify ONNX model on sample dataset images and uploaded cardboard image
    sess = ort.InferenceSession(FINAL_MODEL_PATH, providers=["CPUExecutionProvider"])
    test_imgs = [
        samples[0][0],
        samples[-1][0],
        os.path.join(BASE_DIR, "uploads", "scan_20261129_103516_55d45ce3.jpg"),
    ]
    for tp in test_imgs:
        if os.path.isfile(tp):
            with Image.open(tp) as im:
                arr = val_tf(im.convert("RGB")).unsqueeze(0).numpy().astype(np.float32)
            probs = sess.run(None, {"input": arr})[0][0]
            print(f"Verify {os.path.basename(tp)} -> org={probs[0]:.4f}, anorg={probs[1]:.4f}")

    metrics = {
        "model_name": "Fine-Tuned MobileNetV3-Large (Augmented)",
        "backbone": "MobileNetV3-Large (ONNX opset 13)",
        "dataset_path": DATASET_DIR,
        "total_organik": counts["organik"],
        "total_anorganik": counts["anorganik"],
        "train_samples": int(len(train_items)),
        "val_samples": int(len(val_items)),
        "accuracy": round(float(acc), 4),
        "precision_organik": round(float(prec[0]), 4),
        "recall_organik": round(float(rec[0]), 4),
        "f1_organik": round(float(f1_each[0]), 4),
        "precision_anorganik": round(float(prec[1]), 4),
        "recall_anorganik": round(float(rec[1]), 4),
        "f1_anorganik": round(float(f1_each[1]), 4),
        "precision_macro": round(float(np.mean(prec)), 4),
        "recall_macro": round(float(np.mean(rec)), 4),
        "f1_macro": round(float(f1_macro), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "specificity_organik": round(float(rec[1]), 4),
        "specificity_anorganik": round(float(rec[0]), 4),
        "roc_auc": round(float(roc_auc), 4),
        "mse_prob": round(float(mse_prob), 4),
        "confusion_matrix": cm,
        "classes": CLASS_NAMES,
        "training_seconds": round(time.time() - t0, 2),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
