import sys
import os
import json
import time
import numpy as np
import cv2
import onnxruntime as ort

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "waste_classifier.onnx")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASS_NAMES = ["organik", "anorganik"]


def preprocess_crop(rgb_img: np.ndarray) -> np.ndarray:
    resized = cv2.resize(rgb_img, (224, 224), interpolation=cv2.INTER_LINEAR)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return np.transpose(arr, (2, 0, 1)).astype(np.float32)


def build_tta_batch(rgb_img: np.ndarray) -> np.ndarray:
    h, w = rgb_img.shape[:2]
    crops = [
        rgb_img,
        rgb_img[int(h * 0.175):int(h * 0.825), int(w * 0.175):int(w * 0.825)],
        rgb_img[int(h * 0.28):int(h * 0.94), int(w * 0.15):int(w * 0.85)],
        rgb_img[int(h * 0.175):int(h * 0.825), 0:int(w * 0.65)],
        rgb_img[int(h * 0.175):int(h * 0.825), int(w * 0.35):w],
    ]
    batch = [preprocess_crop(c if c.size > 0 else rgb_img) for c in crops]
    return np.stack(batch, axis=0).astype(np.float32)


def predict_image(image_path: str) -> dict:
    t0 = time.perf_counter()
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot read image: {image_path}")

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    x_batch = build_tta_batch(rgb)

    sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    probs_all = sess.run(None, {"input": x_batch})[0]
    weights = np.array([0.32, 0.24, 0.20, 0.12, 0.12], dtype=np.float32)[:, None]
    probs = (probs_all * weights).sum(axis=0)

    prob_organik = float(probs[0])
    prob_anorganik = float(probs[1])
    idx = 0 if prob_organik >= prob_anorganik else 1
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    return {
        "ok": True,
        "predicted_label": CLASS_NAMES[idx],
        "confidence": round(max(prob_organik, prob_anorganik), 4),
        "prob_organik": round(prob_organik, 4),
        "prob_anorganik": round(prob_anorganik, 4),
        "inference_ms": elapsed_ms,
        "engine": "python_onnx_tta",
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(json.dumps({"ok": False, "error": "Usage: predict.py <image_path>"}))
        sys.exit(1)
    try:
        res = predict_image(sys.argv[1])
        print(json.dumps(res))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        sys.exit(1)
