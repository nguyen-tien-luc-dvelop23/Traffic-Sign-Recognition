import argparse
import json
import numpy as np
import tensorflow as tf
from preprocess import preprocess_file_bytes

def load_labels(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return {int(k): v for k, v in d.items()}

def infer_size_from_model(model):
    ishape = model.input_shape
    if isinstance(ishape, list):
        ishape = ishape[0]
    h = ishape[1] if len(ishape) > 1 else 32
    w = ishape[2] if len(ishape) > 2 else 32
    c = ishape[3] if len(ishape) > 3 else 3
    return (h, w, c)

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--image_path", required=True)
    ap.add_argument("--labels_path", default="labels_gtsrb.json")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--no_tta", action="store_true")
    ap.add_argument("--conf_thresh", type=float, default=0.35)
    ap.add_argument("--remap_path", default=None)  # remap nhãn (tuỳ chọn)
    args = ap.parse_args()

    print(f"Loading model from {args.model_path} ...")
    model = tf.keras.models.load_model(args.model_path, compile=False)
    ih, iw, ic = infer_size_from_model(model)

    with open(args.image_path, "rb") as f:
        file_bytes = f.read()
    X, _ = preprocess_file_bytes(file_bytes, (ih, iw), tta_five_crop=(not args.no_tta))

    y = model.predict(X, verbose=0)            # [N,C]
    probs_each = np.apply_along_axis(softmax, 1, y)
    probs = probs_each.mean(axis=0)            # TTA trung bình

    pred_idx_model = int(np.argmax(probs))
    pred_conf = float(probs[pred_idx_model])

    inv_remap = None
    if args.remap_path:
        with open(args.remap_path, "r", encoding="utf-8") as f:
            remap = json.load(f)               # {"label_chuan":"model_index"}
        inv_remap = {int(v): int(k) for k, v in remap.items()}

    mapped_idx = inv_remap.get(pred_idx_model, pred_idx_model) if inv_remap else pred_idx_model
    labels = load_labels(args.labels_path)
    pred_name = labels.get(mapped_idx, f"Class {mapped_idx}")

    if pred_conf < args.conf_thresh:
        print(f"Low-confidence ({pred_conf:.3f}). Possibly blur/out-of-distribution.")
    print(f"Predicted: {pred_name} (class {mapped_idx})  [model_idx={pred_idx_model}]  conf={pred_conf:.4f}")

    topk = min(args.topk, probs.shape[0])
    idxs = np.argsort(probs)[-topk:][::-1]
    print("Top-{}:".format(topk))
    for i_model in idxs:
        i_label = inv_remap.get(int(i_model), int(i_model)) if inv_remap else int(i_model)
        name = labels.get(i_label, f"Class {i_label}")
        print(f"- {name} (model_idx {int(i_model)} → label {i_label}): {probs[i_model]:.4f}")

if __name__ == "__main__":
    main()
