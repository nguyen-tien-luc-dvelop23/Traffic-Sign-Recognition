import cv2
import numpy as np
from typing import Tuple, List

# ================= Helpers =================
def to_rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

def auto_square_pad(img, pad_value=(0, 0, 0)):
    h, w = img.shape[:2]
    if h == w:
        return img
    side = max(h, w)
    top = (side - h) // 2
    bottom = side - h - top
    left = (side - w) // 2
    right = side - w - left
    return cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value)

def clahe_rgb(img_rgb, clip_limit=2.0, tile_grid_size=(8, 8)):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)

def gamma_correct(img_rgb, gamma=1.2):
    inv = 1.0 / max(gamma, 1e-6)
    table = np.array([(i/255.0)**inv * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(img_rgb, table)

def denoise(img_rgb):
    # Nếu rỗng → trả nguyên (tránh crash OpenCV)
    if img_rgb is None or img_rgb.size == 0:
        return img_rgb
    return cv2.bilateralFilter(img_rgb, d=5, sigmaColor=50, sigmaSpace=50)

def resize_norm(img_rgb, target_hw: Tuple[int, int]):
    h, w = target_hw
    img_resized = cv2.resize(img_rgb, (w, h), interpolation=cv2.INTER_CUBIC)
    arr = img_resized.astype("float32") / 255.0
    return arr

def _five_crops_square(img_rgb, out_hw: Tuple[int, int]) -> List[np.ndarray]:
    H, W = img_rgb.shape[:2]
    side = max(4, min(H, W))  # tránh side=0
    centers = [
        (0, 0),
        (0, max(0, W - side)),
        (max(0, H - side), 0),
        (max(0, H - side), max(0, W - side)),
        (max(0, H//2 - side//2), max(0, W//2 - side//2)),
    ]
    crops = []
    for y, x in centers:
        crop = img_rgb[y:y+side, x:x+side]
        if crop is None or crop.size == 0:
            crop = img_rgb
        crops.append(resize_norm(crop, out_hw))
    return crops

# =============== HSV Red/White Crop (Contour BBOX) ===============
def hsv_contour_bbox_crop(
    img_rgb,
    red_s_min=80, red_v_min=70,
    white_s_max=60, white_v_min=180,
    margin_ratio=0.10
):
    """
    Tạo mask đỏ (viền) + trắng (nền), lấy contour lớn nhất rồi CẮT THEO BOUNDING BOX.
    Cách này hoạt động tốt cho cả tam giác, tròn, vuông.
    """
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)

    # Đỏ gồm 2 dải hue
    lower_red1 = np.array([0,   red_s_min, red_v_min], dtype=np.uint8)
    upper_red1 = np.array([10,  255,       255],       dtype=np.uint8)
    lower_red2 = np.array([170, red_s_min, red_v_min], dtype=np.uint8)
    upper_red2 = np.array([180, 255,       255],       dtype=np.uint8)
    mask_red = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)

    # Trắng: S thấp, V cao
    lower_white = np.array([0,   0,          white_v_min], dtype=np.uint8)
    upper_white = np.array([179, white_s_max, 255],        dtype=np.uint8)
    mask_white = cv2.inRange(hsv, lower_white, upper_white)

    mask = cv2.morphologyEx(mask_red | mask_white, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8), iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_rgb

    cnt = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(cnt)
    if w < 5 or h < 5:
        return img_rgb

    H, W = img_rgb.shape[:2]
    m_w = int(w * margin_ratio)
    m_h = int(h * margin_ratio)
    x1 = max(0, x - m_w); y1 = max(0, y - m_h)
    x2 = min(W, x + w + m_w); y2 = min(H, y + h + m_h)
    if x2 <= x1 or y2 <= y1:
        return img_rgb

    crop = img_rgb[y1:y2, x1:x2]
    if crop is None or crop.size == 0:
        return img_rgb
    return auto_square_pad(crop)

# =============== Rotation TTA ===============
def rotate_image_keep_size(img_rgb, angle_deg):
    H, W = img_rgb.shape[:2]
    center = (W/2, H/2)
    M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return cv2.warpAffine(img_rgb, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def rotation_tta_stack(img_rgb, target_hw: Tuple[int,int], angles: List[float]):
    arrs = []
    for a in angles:
        rot = rotate_image_keep_size(img_rgb, a)
        arrs.append(resize_norm(rot, target_hw))
    return np.stack(arrs, axis=0)  # [K,H,W,3]

# ============== Main Pipeline =============
def preprocess_file_bytes(
    file_bytes: bytes,
    target_hw: Tuple[int, int],
    use_clahe: bool = True,
    use_gamma: bool = True,
    gamma_value: float = 1.2,
    use_denoise: bool = True,
    tta_five_crop: bool = True,
    use_circle_crop: bool = False,          # KHÔNG dùng mặc định
    use_hsv_crop: bool = True,              # DÙNG contour bbox theo màu (mặc định)
    tta_rotate_angles: List[float] = None,  # ví dụ [-12,-6,0,6,12]
    hsv_params: Tuple[int,int,int,int] = (80,70,60,180),  # red_s_min, red_v_min, white_s_max, white_v_min
):
    data = np.frombuffer(file_bytes, np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Không đọc được ảnh. Hãy dùng JPG/PNG hợp lệ.")
    rgb = to_rgb(bgr)

    # 1) Crop theo màu (contour bbox) — phù hợp cả tam giác
    if use_hsv_crop:
        rs, rv, ws, wv = hsv_params
        rgb = hsv_contour_bbox_crop(rgb, red_s_min=rs, red_v_min=rv, white_s_max=ws, white_v_min=wv)

    # 2) căn vuông
    rgb = auto_square_pad(rgb)

    # 3) enhancement
    if use_denoise:
        rgb = denoise(rgb)
    if use_clahe:
        rgb = clahe_rgb(rgb, clip_limit=2.0, tile_grid_size=(8, 8))
    if use_gamma:
        rgb = gamma_correct(rgb, gamma=gamma_value)

    # 4) TTA
    X_rot = rotation_tta_stack(rgb, target_hw, tta_rotate_angles) if (tta_rotate_angles and len(tta_rotate_angles)>0) else None
    X_crop = np.stack(_five_crops_square(rgb, target_hw), axis=0) if tta_five_crop else None

    if X_rot is not None and X_crop is not None:
        X = np.concatenate([X_rot, X_crop], axis=0)
    elif X_rot is not None:
        X = X_rot
    elif X_crop is not None:
        X = X_crop
    else:
        X = np.expand_dims(resize_norm(rgb, target_hw), axis=0)

    return X, rgb

def preprocess_file_path(file_path: str, target_hw: Tuple[int, int], **kwargs):
    with open(file_path, "rb") as f:
        b = f.read()
    return preprocess_file_bytes(b, target_hw, **kwargs)
