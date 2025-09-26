import os, json, glob, random
import numpy as np
import tensorflow as tf
from typing import Dict, Tuple
from preprocess import preprocess_file_path

def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)

def infer_size(model) -> Tuple[int,int,int]:
    ishape = model.input_shape
    if isinstance(ishape, list): ishape = ishape[0]
    h = ishape[1] if len(ishape) > 1 else 32
    w = ishape[2] if len(ishape) > 2 else 32
    c = ishape[3] if len(ishape) > 3 else 3
    return (h, w, c)

def build_vote_matrix(
    data_dir: str,
    model,
    ih: int, iw: int,
    samples_per_class: int = 10,
) -> np.ndarray:
    """
    Trả về M: [num_labels, num_model_idx] = số phiếu (argmax) model trả về cho mỗi label chuẩn.
    """
    # liệt kê nhãn chuẩn
    class_dirs = [d for d in sorted(glob.glob(os.path.join(data_dir, "*"))) if os.path.isdir(d)]
    labels = [int(os.path.basename(d)) for d in class_dirs if os.path.basename(d).isdigit()]
    labels = sorted(labels)
    num_out = int(model.output_shape[-1]) if hasattr(model, "output_shape") else 43
    M = np.zeros((max(labels)+1, num_out), dtype=np.int32)

    for cid in labels:
        folder = os.path.join(data_dir, str(cid))
        files = []
        for ext in ("*.png","*.jpg","*.jpeg","*.ppm","*.bmp"):
            files.extend(glob.glob(os.path.join(folder, ext)))
        if not files:
            print(f"[warn] no files in {folder}, skip")
            continue
        random.shuffle(files)
        pick = files[:samples_per_class]
        for fp in pick:
            try:
                X, _ = preprocess_file_path(
                    fp, (ih, iw),
                    use_clahe=True, use_gamma=True, gamma_value=1.2,
                    use_denoise=True, tta_five_crop=False, use_hsv_crop=True
                )
                y = model.predict(X, verbose=0)  # [1,C]
                y = y[0] if y.ndim == 2 else y
                probs = softmax(y)
                k = int(np.argmax(probs))
                M[cid, k] += 1
            except Exception as e:
                print(f"[skip] {fp} -> {e}")
    return M

def greedy_one_to_one_assignment(M: np.ndarray) -> Dict[int,int]:
    """
    Tìm ánh xạ 1-1 tối đa phiếu bằng cách chọn phần tử lớn nhất còn lại,
    gán (row -> col), rồi loại bỏ row & col đó. (Tham lam, nhanh, đủ tốt)
    Trả về dict: label_chuan -> model_idx
    """
    M = M.copy()
    num_rows, num_cols = M.shape
    rows_left = set(range(num_rows))
    cols_left = set(range(num_cols))
    mapping: Dict[int,int] = {}

    while rows_left and cols_left:
        # tìm ô có phiếu lớn nhất trong phần con chưa gán
        best_val = -1
        best_rc = None
        for r in rows_left:
            # bỏ qua hàng toàn 0 để nhanh
            if not M[r].any():
                continue
            c = int(np.argmax(M[r]))
            val = int(M[r, c])
            # nếu c đã bị lấy rồi, ta tìm c tốt nhất hợp lệ
            if c not in cols_left:
                # chọn c hợp lệ có điểm cao nhất
                valid_cols = [cc for cc in np.argsort(M[r])[::-1] if cc in cols_left]
                if valid_cols:
                    c = int(valid_cols[0])
                    val = int(M[r, c])
                else:
                    continue
            if val > best_val:
                best_val = val
                best_rc = (r, c)
        if best_rc is None:
            break
        r, c = best_rc
        mapping[r] = c
        rows_left.remove(r)
        cols_left.remove(c)

    # Điền nốt hàng/cột còn thiếu (identity hoặc cột còn trống)
    # để đảm bảo đủ khóa cho tất cả hàng.
    # Lưu ý: chỉ thêm nếu hàng chưa có mapping.
    for r in range(num_rows):
        if r not in mapping:
            # chọn cột còn lại bất kỳ
            if cols_left:
                c = cols_left.pop()
                mapping[r] = c
            else:
                # fallback: ánh xạ chính nó nếu trong range
                mapping[r] = min(r, num_cols-1)
    return mapping

def main(
    data_dir="data/Train",
    model_path="models/best_model.h5",
    out_path="remap.json",
    samples_per_class=10,
):
    print(f"Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path, compile=False)
    ih, iw, _ = infer_size(model)

    # 1) Gom phiếu
    M = build_vote_matrix(data_dir, model, ih, iw, samples_per_class)
    # 2) Tìm ánh xạ 1-1 tốt nhất theo điểm (greedy)
    mapping = greedy_one_to_one_assignment(M)

    # In vài dòng gợi ý để bạn kiểm
    for cid in sorted(mapping.keys()):
        # Top3 model_idx được vote nhiều nhất cho hàng cid
        row = M[cid]
        if row.sum() == 0:
            print(f"class {cid:02d} -> (no votes) -> mapped {mapping[cid]}")
        else:
            top_idx = list(np.argsort(row)[-3:][::-1])
            top_str = ", ".join([f"{i}:{int(row[i])}" for i in top_idx])
            print(f"class {cid:02d} -> model_idx {mapping[cid]}   (top votes {top_str})")

    # Lưu theo dạng {"label_chuan":"model_idx"}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({str(k): int(v) for k, v in mapping.items()}, f, ensure_ascii=False, indent=2)
    print(f"Saved remap to {out_path}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/Train")
    ap.add_argument("--model_path", default="models/best_model.h5")
    ap.add_argument("--out_path", default="remap.json")
    ap.add_argument("--samples_per_class", type=int, default=10)
    args = ap.parse_args()
    main(args.data_dir, args.model_path, args.out_path, args.samples_per_class)
