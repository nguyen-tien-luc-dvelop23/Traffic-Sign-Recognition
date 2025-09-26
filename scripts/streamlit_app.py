import os
import json
import numpy as np
import streamlit as st
import tensorflow as tf
import cv2
from typing import Tuple
from preprocess import preprocess_file_bytes

DEFAULT_MODEL_PATH = os.path.join("models", "best_model.h5")
DEFAULT_LABELS_PATH = "labels_gtsrb.json"
DEFAULT_REMAP_PATH = "remap.json"  # optional

st.set_page_config(page_title="Nhận dạng biển báo GTSRB", layout="wide")
st.title("🚦 Nhận dạng biển báo (GTSRB)")

def load_labels(path: str):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return {int(k): v for k, v in d.items()}

def infer_size_from_model(model) -> Tuple[int, int, int]:
    ishape = model.input_shape
    if isinstance(ishape, list):
        ishape = ishape[0]
    h = ishape[1] if len(ishape) > 1 else 32
    w = ishape[2] if len(ishape) > 2 else 32
    c = ishape[3] if len(ishape) > 3 else 3
    return (h, w, c)

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)

def entropy(p: np.ndarray) -> float:
    q = np.clip(p, 1e-9, 1.0)
    return float(-(q*np.log(q)).sum())

@st.cache_resource(show_spinner=False)
def load_model_cached(model_path: str):
    return tf.keras.models.load_model(model_path, compile=False)

# ===== Sidebar =====
st.sidebar.header("⚙️ Cấu hình")
model_path = st.sidebar.text_input("Đường dẫn model (.h5)", DEFAULT_MODEL_PATH)
labels_path = st.sidebar.text_input("Đường dẫn labels (.json)", DEFAULT_LABELS_PATH)
remap_path = st.sidebar.text_input("Đường dẫn remap (.json) (tuỳ chọn)", DEFAULT_REMAP_PATH)

# Tiền xử lý
tta_5crop = st.sidebar.checkbox("TTA 5-crop", value=True)
tta_rotate = st.sidebar.checkbox("TTA xoay (±6°, ±12°)", value=True)
use_hsv = st.sidebar.checkbox("Crop theo màu (HSV, khuyến nghị)", value=True)
use_circle = st.sidebar.checkbox("Crop vòng tròn (Hough)", value=False)
use_clahe = st.sidebar.checkbox("Tăng tương phản (CLAHE)", value=True)
use_gamma = st.sidebar.checkbox("Gamma correction", value=True)
gamma_value = st.sidebar.slider("Gamma", 0.6, 2.2, 1.2, 0.05)
use_denoise = st.sidebar.checkbox("Khử nhiễu nhẹ (bilateral)", value=True)

# Tham số HSV (nếu cần tinh chỉnh)
st.sidebar.subheader("🎯 Tham số HSV (đỏ/trắng)")
red_s_min = st.sidebar.slider("Đỏ: S min", 0, 255, 80, 1)
red_v_min = st.sidebar.slider("Đỏ: V min", 0, 255, 80, 1)
white_s_max = st.sidebar.slider("Trắng: S max", 0, 255, 60, 1)
white_v_min = st.sidebar.slider("Trắng: V min", 0, 255, 180, 1)

# Hiển thị & ngưỡng
preview_px = st.sidebar.slider("Kích thước hiển thị (px)", 256, 1024, 480, 16)
topk = st.sidebar.number_input("Top-K hiển thị", min_value=1, max_value=43, value=5, step=1)
conf_thresh = st.sidebar.slider("Ngưỡng tự tin (Unknown)", 0.0, 0.9, 0.35, 0.01)
entropy_thresh = st.sidebar.slider("Ngưỡng entropy (Unknown)", 0.0, 5.0, 3.2, 0.1)
reload_button = st.sidebar.button("Nạp / tải lại model")

# ===== Model =====
if not os.path.isfile(model_path):
    st.error(f"❌ Không tìm thấy model: {model_path}")
    st.stop()

if reload_button:
    load_model_cached.clear()

with st.spinner("Đang nạp model..."):
    model = load_model_cached(model_path)

labels = load_labels(labels_path) if os.path.isfile(labels_path) else None
inv_remap = None
if os.path.isfile(remap_path):
    with open(remap_path, "r", encoding="utf-8") as f:
        remap = json.load(f)                      # {"label_chuan":"model_index"}
    inv_remap = {int(v): int(k) for k, v in remap.items()}
    st.info(f"Đã nạp remap: {remap_path}")

ih, iw, ic = infer_size_from_model(model)
st.success(f"✅ Model: `{model_path}` — Input: ({ih},{iw},{ic})")

uploaded = st.file_uploader("Tải ảnh biển báo (JPG/PNG)", type=["jpg", "jpeg", "png"])

def _bytes_to_rgb(file_bytes: bytes):
    arr = np.frombuffer(file_bytes, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

if uploaded is not None:
    file_bytes = uploaded.getvalue()

    # preview nhỏ
    rgb = _bytes_to_rgb(file_bytes)
    if rgb is not None:
        H, W = rgb.shape[:2]
        scale = preview_px / max(H, W)
        new_size = (max(1, int(W*scale)), max(1, int(H*scale)))
        preview = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)
        st.image(preview, caption="Ảnh đã chọn", width='content')
    else:
        st.warning("Ảnh không hợp lệ.")

    if st.button("Dự đoán"):
        try:
            angles = [-12, -6, 0, 6, 12] if tta_rotate else []
            X, _ = preprocess_file_bytes(
                file_bytes,
                (ih, iw),
                use_clahe=use_clahe,
                use_gamma=use_gamma,
                gamma_value=gamma_value,
                use_denoise=use_denoise,
                tta_five_crop=tta_5crop,
                use_circle_crop=use_circle and not use_hsv,  # ưu tiên HSV
                use_hsv_crop=use_hsv,
                tta_rotate_angles=angles,
                hsv_params=(red_s_min, red_v_min, white_s_max, white_v_min),
            )
            y = model.predict(X, verbose=0)       # [N,C]
            probs_each = np.apply_along_axis(softmax, 1, y)
            probs = probs_each.mean(axis=0)       # TTA trung bình

            pred_idx_model = int(np.argmax(probs))
            mapped_idx = inv_remap.get(pred_idx_model, pred_idx_model) if inv_remap else pred_idx_model
            pred_conf = float(probs[pred_idx_model])
            H_entropy = entropy(probs)

            # Quyết định Unknown
            is_unknown = (pred_conf < conf_thresh) or (H_entropy > entropy_thresh)

            if is_unknown:
                st.warning(f"⚠️ Cảnh bảo : pred = {pred_conf:.3f}, entropy={H_entropy:.2f}). "
                           f"Hệ thống đang là quá trình thử nghiệm có thể dự báo sai lệch 20-30%"
                           f"By - Nguyễn Tiến Lực")
            else:
                pred_name = labels.get(mapped_idx, f"Class {mapped_idx}") if labels else f"Class {mapped_idx}"
                st.success(f"Kết quả: **{pred_name}** (class {mapped_idx}) — conf={pred_conf:.4f} "
                           f"[model_idx={pred_idx_model}, H={H_entropy:.2f}]")

            k = int(min(topk, probs.shape[0]))
            idxs_model = np.argsort(probs)[-k:][::-1]
            st.subheader(f"Top-{k} dự đoán")
            for i_model in idxs_model:
                i_label = inv_remap.get(int(i_model), int(i_model)) if inv_remap else int(i_model)
                name = labels.get(i_label, f"Class {i_label}") if labels else f"Class {i_label}"
                st.write(f"- {name} (model_idx {int(i_model)} → label {i_label}): {probs[i_model]:.4f}")
        except Exception as e:
            st.error(f"❌ Lỗi dự đoán: {e}")
