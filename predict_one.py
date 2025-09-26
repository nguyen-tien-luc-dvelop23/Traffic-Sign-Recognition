import os
import numpy as np
import tensorflow as tf
import cv2
import argparse

LABELS = {
    0: "Giới hạn tốc độ (20 km/h)",
    1: "Giới hạn tốc độ (30 km/h)",
    2: "Giới hạn tốc độ (50 km/h)",
    3: "Giới hạn tốc độ (60 km/h)",
    4: "Giới hạn tốc độ (70 km/h)",
    5: "Giới hạn tốc độ (80 km/h)",
    6: "Hết giới hạn tốc độ (80 km/h)",
    7: "Giới hạn tốc độ (100 km/h)",
    8: "Giới hạn tốc độ (120 km/h)",
    9: "Cấm vượt",
    10: "Cấm vượt (xe > 3.5 tấn)",
    11: "Ưu tiên ở giao cắt kế tiếp",
    12: "Đường ưu tiên",
    13: "Nhường đường",
    14: "Dừng lại (STOP)",
    15: "Cấm mọi phương tiện",
    16: "Cấm xe > 3.5 tấn",
    17: "Cấm vào (cấm chiều)",
    18: "Cảnh báo chung",
    19: "Nguy hiểm: cua trái",
    20: "Nguy hiểm: cua phải",
    21: "Nguy hiểm: cua kép",
    22: "Đường gồ ghề",
    23: "Đường trơn trượt",
    24: "Đường hẹp bên phải",
    25: "Đang thi công",
    26: "Đèn tín hiệu phía trước",
    27: "Người đi bộ cắt ngang",
    28: "Trẻ em qua đường",
    29: "Xe đạp cắt ngang",
    30: "Cảnh báo băng giá/tuyết",
    31: "Thú rừng cắt ngang",
    32: "Hết mọi giới hạn tốc độ & vượt",
    33: "Rẽ phải phía trước",
    34: "Rẽ trái phía trước",
    35: "Đi thẳng",
    36: "Đi thẳng hoặc rẽ phải",
    37: "Đi thẳng hoặc rẽ trái",
    38: "Đi bên phải (Keep right)",
    39: "Đi bên trái (Keep left)",
    40: "Vòng xuyến bắt buộc",
    41: "Hết cấm vượt",
    42: "Hết cấm vượt (xe > 3.5 tấn)"
}

def preprocess_image(path, size=(30, 30), use_bgr=True):
    img = cv2.imread(path, cv2.IMREAD_COLOR)  # BGR
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    if not use_bgr:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    arr = img.astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def run(args):
    model_path = os.path.join(args.model_dir, "best_model.h5")
    print("----------- Starting Inference -----------")
    print(f"Model: {model_path}")
    print(f"Image: {args.image_path}")

    model = tf.keras.models.load_model(model_path)
    x = preprocess_image(args.image_path, size=(30, 30), use_bgr=True)

    probs = model.predict(x, verbose=0)[0]
    pred_id = int(np.argmax(probs))
    pred_conf = float(probs[pred_id])

    label = LABELS.get(pred_id, f"Class {pred_id}")
    print(f"Predicted: {label}  (id={pred_id}, confidence={pred_conf:.4f})")

    top5_idx = np.argsort(-probs)[:5]
    print("\nTop-5:")
    for i, idx in enumerate(top5_idx, 1):
        name = LABELS.get(int(idx), f"Class {int(idx)}")
        print(f"{i}. {name:30s} — {probs[idx]:.4f}")

    print("----------- Inference Complete -----------")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--image_path", type=str, required=True)
    args = parser.parse_args()
    run(args)
