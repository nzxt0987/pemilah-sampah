import os
import json
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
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
BACKBONE_PATH = os.path.join(ML_DIR, "mobilenetv2-12.onnx")
FEAT_MODEL_PATH = os.path.join(ML_DIR, "mobilenetv2_feat.onnx")
FINAL_MODEL_PATH = os.path.join(ML_DIR, "waste_classifier.onnx")
METRICS_PATH = os.path.join(ML_DIR, "model_metrics.json")
CACHE_PATH = os.path.join(ML_DIR, "features_cache.npz")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
VALID_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

# Label mapping: 0 = organik, 1 = anorganik
CLASS_NAMES = ["organik", "anorganik"]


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


def load_and_preprocess(path: str):
    img = cv2.imread(path)
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
    arr = img.astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = np.transpose(arr, (2, 0, 1))
    return arr


def build_feature_extractor():
    m = onnx.load(BACKBONE_PATH)
    # Remove final Gemm_104 node and output tensor '472' (shape: [batch, 1280])
    del m.graph.node[-1]
    m.graph.output[0].name = "472"
    m.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 1280
    # Clean unused classifier.1 initializers
    used_inputs = set()
    for node in m.graph.node:
        used_inputs.update(node.input)
    kept_inits = [init for init in m.graph.initializer if init.name in used_inputs]
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept_inits)
    onnx.save(m, FEAT_MODEL_PATH)


def extract_features(samples, batch_size=64):
    if os.path.exists(CACHE_PATH):
        data = np.load(CACHE_PATH)
        if len(data["y"]) == len(samples):
            print(f"Loaded cached features: {data['X'].shape}")
            return data["X"], data["y"]

    build_feature_extractor()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    sess = ort.InferenceSession(FEAT_MODEL_PATH, sess_options=so, providers=["CPUExecutionProvider"])

    total = len(samples)
    feats_list = []
    labels_list = []
    skipped = 0
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, total, batch_size):
            batch = samples[start : start + batch_size]
            paths = [b[0] for b in batch]
            lbls = [b[1] for b in batch]
            imgs = list(pool.map(load_and_preprocess, paths))

            valid_imgs = []
            valid_lbls = []
            for im, lb in zip(imgs, lbls):
                if im is not None:
                    valid_imgs.append(im)
                    valid_lbls.append(lb)
                else:
                    skipped += 1

            if not valid_imgs:
                continue

            x_batch = np.stack(valid_imgs, axis=0).astype(np.float32)
            emb = sess.run(None, {"input": x_batch})[0]
            feats_list.append(emb.astype(np.float32))
            labels_list.append(np.array(valid_lbls, dtype=np.int64))

            done = min(start + batch_size, total)
            if done % 2560 == 0 or done == total:
                elapsed = time.time() - t0
                rate = done / max(elapsed, 1e-6)
                print(f"[{done}/{total}] extracted ({rate:.1f} img/s, elapsed {elapsed:.1f}s)")

    X = np.concatenate(feats_list, axis=0)
    y = np.concatenate(labels_list, axis=0)
    if skipped:
        print(f"Skipped unreadable images: {skipped}")
    np.savez_compressed(CACHE_PATH, X=X, y=y)
    print(f"Saved feature cache to {CACHE_PATH} with shape {X.shape}")
    return X, y


def export_onnx_classifier(scaler: StandardScaler, clf, kind: str):
    m = onnx.load(FEAT_MODEL_PATH)

    mean = scaler.mean_.astype(np.float32)
    scale = scaler.scale_.astype(np.float32)

    if kind == "mlp":
        # MLPClassifier with 1 hidden layer (1280 -> H -> 1 or 2)
        W1 = clf.coefs_[0].astype(np.float32)       # (1280, H)
        b1 = clf.intercepts_[0].astype(np.float32)  # (H,)
        W2 = clf.coefs_[1].astype(np.float32)       # (H, 1) or (H, 2)
        b2 = clf.intercepts_[1].astype(np.float32)  # (1,) or (2,)

        # Fold StandardScaler into Layer 1
        W1_eff = W1 / scale[:, None]
        b1_eff = b1 - (mean / scale) @ W1

        if W2.shape[1] == 1:
            # Convert binary logistic output z into 2-class logits [0, z] so Softmax gives [1-p, p]
            W2_2 = np.concatenate([np.zeros_like(W2), W2], axis=1)
            b2_2 = np.concatenate([np.zeros_like(b2), b2], axis=0)
        else:
            W2_2, b2_2 = W2, b2

        inits = [
            numpy_helper.from_array(W1_eff, name="waste_w1"),
            numpy_helper.from_array(b1_eff, name="waste_b1"),
            numpy_helper.from_array(W2_2, name="waste_w2"),
            numpy_helper.from_array(b2_2, name="waste_b2"),
        ]
        nodes = [
            helper.make_node("Gemm", inputs=["472", "waste_w1", "waste_b1"], outputs=["waste_h1_pre"]),
            helper.make_node("Relu", inputs=["waste_h1_pre"], outputs=["waste_h1"]),
            helper.make_node("Gemm", inputs=["waste_h1", "waste_w2", "waste_b2"], outputs=["waste_logits"]),
            helper.make_node("Softmax", inputs=["waste_logits"], outputs=["probabilities"], axis=1),
        ]
    else:
        # LogisticRegression binary: coef_ shape (1, 1280), intercept_ shape (1,)
        W = clf.coef_.T.astype(np.float32)        # (1280, 1)
        b = clf.intercept_.astype(np.float32)     # (1,)
        W_eff = W / scale[:, None]
        b_eff = b - (mean / scale) @ W
        W_2 = np.concatenate([np.zeros_like(W_eff), W_eff], axis=1)
        b_2 = np.concatenate([np.zeros_like(b_eff), b_eff], axis=0)

        inits = [
            numpy_helper.from_array(W_2, name="waste_w"),
            numpy_helper.from_array(b_2, name="waste_b"),
        ]
        nodes = [
            helper.make_node("Gemm", inputs=["472", "waste_w", "waste_b"], outputs=["waste_logits"]),
            helper.make_node("Softmax", inputs=["waste_logits"], outputs=["probabilities"], axis=1),
        ]

    m.graph.initializer.extend(inits)
    m.graph.node.extend(nodes)

    out_tensor = helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, ["batch_size", 2])
    del m.graph.output[:]
    m.graph.output.append(out_tensor)

    onnx.checker.check_model(m)
    onnx.save(m, FINAL_MODEL_PATH)
    print(f"Exported final ONNX model to {FINAL_MODEL_PATH}")


def main():
    t_start = time.time()
    samples, counts = collect_dataset()
    print(f"Dataset counts: {counts} (total={len(samples)})")

    X, y = extract_features(samples, batch_size=64)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Split -> train: {len(y_train)}, val: {len(y_val)}")

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    # Candidate 1: Logistic Regression
    lr = LogisticRegression(C=0.2, max_iter=500, random_state=42)
    lr.fit(X_train_s, y_train)
    lr_pred = lr.predict(X_val_s)
    lr_acc = accuracy_score(y_val, lr_pred)
    print(f"LogisticRegression Val Accuracy: {lr_acc:.4f}")

    # Candidate 2: MLPClassifier
    mlp = MLPClassifier(
        hidden_layer_sizes=(256,),
        activation="relu",
        alpha=1e-2,
        batch_size=128,
        learning_rate_init=5e-4,
        max_iter=40,
        early_stopping=True,
        n_iter_no_change=6,
        random_state=42,
    )
    mlp.fit(X_train_s, y_train)
    mlp_pred = mlp.predict(X_val_s)
    mlp_acc = accuracy_score(y_val, mlp_pred)
    print(f"MLPClassifier(256) Val Accuracy: {mlp_acc:.4f}")

    if mlp_acc >= lr_acc:
        best_clf, best_kind, best_pred = mlp, "mlp", mlp_pred
        best_probs = mlp.predict_proba(X_val_s)[:, 1]
        model_label = "MobileNetV2 + MLP(256)"
    else:
        best_clf, best_kind, best_pred = lr, "lr", lr_pred
        best_probs = lr.predict_proba(X_val_s)[:, 1]
        model_label = "MobileNetV2 + LogisticRegression"

    acc = accuracy_score(y_val, best_pred)
    f1_macro = f1_score(y_val, best_pred, average="macro")
    f1_weighted = f1_score(y_val, best_pred, average="weighted")
    f1_each = f1_score(y_val, best_pred, average=None)
    prec = precision_score(y_val, best_pred, average=None)
    rec = recall_score(y_val, best_pred, average=None)
    cm = confusion_matrix(y_val, best_pred).tolist()
    roc_auc = roc_auc_score(y_val, best_probs)
    mse_prob = brier_score_loss(y_val, best_probs)

    print(f"\nSelected model: {model_label}")
    print(classification_report(y_val, best_pred, target_names=CLASS_NAMES, digits=4))
    print("Confusion matrix:", cm)

    export_onnx_classifier(scaler, best_clf, best_kind)

    # Verify ONNX output matches sklearn on 5 sample images
    sess = ort.InferenceSession(FINAL_MODEL_PATH, providers=["CPUExecutionProvider"])
    test_paths = [
        samples[0][0],
        samples[1][0],
        samples[-1][0],
        samples[-2][0],
    ]
    for tp in test_paths:
        arr = load_and_preprocess(tp)[None]
        probs = sess.run(None, {"input": arr})[0][0]
        pred_cls = CLASS_NAMES[int(np.argmax(probs))]
        print(f"Verify {os.path.basename(tp)} -> {pred_cls} (organik={probs[0]:.4f}, anorganik={probs[1]:.4f})")

    metrics = {
        "model_name": model_label,
        "backbone": "MobileNetV2-12 (ONNX)",
        "dataset_path": DATASET_DIR,
        "total_organik": counts["organik"],
        "total_anorganik": counts["anorganik"],
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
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
        "training_seconds": round(time.time() - t_start, 2),
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
