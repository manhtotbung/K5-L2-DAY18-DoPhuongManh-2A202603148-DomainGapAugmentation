"""Augmentation tạo thêm ảnh: đổi màu, ánh sáng, nhiễu, đổi phong cách, dán vật thể.

Học viên được phép đọc và thêm phép biến đổi mới. Nếu phép mới làm đổi vị trí vật thể thì phải sửa
cả box. Lật, xoay, thu phóng, mosaic, mixup, cutmix dùng mục "augment" trong file cấu hình.
"""
import io
import math
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# Tên: (nhỏ nhất, lớn nhất)
OFFLINE = {
    "copies": (0, 2),         # số bản biến đổi thêm cho mỗi ảnh gốc
    "brightness": (0, 0.8),   # đổi độ sáng ± tỉ lệ này
    "contrast": (0, 0.8),
    "saturation": (0, 1),
    "grayscale": (0, 1),      # xác suất chuyển ảnh xám
    "gamma": (0, 1),          # gamma trong khoảng 1 ± giá trị này
    "blur": (0, 3),           # bán kính Gaussian lớn nhất (pixel)
    "noise": (0, 40),         # độ lệch chuẩn nhiễu lớn nhất (thang 0–255)
    "jpeg": (0, 90),          # giảm chất lượng JPEG tối đa từ 95
    "paste_car": (0, 8),      # dán thêm 1..N ô tô cắt từ simulator vào mỗi bản sao
    "paste_person": (0, 6),   # dán thêm 0..N người (hoặc 1..N khi bật smart_paste)
    "smart_paste": (0, 1),    # 1 = khớp độ sáng vùng nền, mở rộng dải kích thước người và mô phỏng che vùng đầu
}
STYLES = ("hist", "fda", "hist_synth")


def histogram_match(source, target):
    """Đổi phân bố màu từng kênh của source cho giống target."""
    result = np.empty_like(source)
    for channel in range(3):
        values, inverse, counts = np.unique(source[..., channel], return_inverse=True, return_counts=True)
        target_values, target_counts = np.unique(target[..., channel], return_counts=True)
        mapped = np.interp(np.cumsum(counts) / source[..., channel].size,
                           np.cumsum(target_counts) / target[..., channel].size, target_values)
        result[..., channel] = mapped[inverse].reshape(source.shape[:2])
    return result


def fda(source, target, beta=0.01):
    """Fourier Domain Adaptation: thay biên độ tần số thấp của source bằng của target."""
    source_freq = np.fft.fft2(source.astype(np.float32), axes=(0, 1))
    target_freq = np.fft.fft2(target.astype(np.float32), axes=(0, 1))
    amplitude = np.fft.fftshift(np.abs(source_freq), axes=(0, 1))
    target_amplitude = np.fft.fftshift(np.abs(target_freq), axes=(0, 1))
    height, width = source.shape[:2]
    size = max(1, int(min(height, width) * beta))
    center_y, center_x = height // 2, width // 2
    window = (slice(center_y - size, center_y + size + 1), slice(center_x - size, center_x + size + 1))
    amplitude[window] = target_amplitude[window]
    mixed = np.fft.ifftshift(amplitude, axes=(0, 1)) * np.exp(1j * np.angle(source_freq))
    return np.clip(np.real(np.fft.ifft2(mixed, axes=(0, 1))), 0, 255).astype(np.uint8)


def transform(image, options, rng):
    jitter = lambda key: 1 + rng.uniform(-options.get(key, 0), options.get(key, 0))
    image = ImageEnhance.Brightness(image).enhance(jitter("brightness"))
    image = ImageEnhance.Contrast(image).enhance(jitter("contrast"))
    image = ImageEnhance.Color(image).enhance(jitter("saturation"))
    if rng.random() < options.get("grayscale", 0):
        image = image.convert("L").convert("RGB")
    if options.get("gamma"):
        gamma = max(0.2, jitter("gamma"))
        image = image.point([round(255 * (v / 255) ** gamma) for v in range(256)] * 3)
    if options.get("blur"):
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0, options["blur"])))
    if options.get("noise"):
        noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(0, options["noise"]),
                                                                  (image.height, image.width, 3))
        image = Image.fromarray(np.clip(np.asarray(image) + noise, 0, 255).astype(np.uint8))
    if options.get("jpeg"):
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=round(95 - rng.uniform(0, options["jpeg"])))
        image = Image.open(buffer).convert("RGB")
    return image


def overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def match_local_lighting(patch, image, box, rng):
    """Khớp một phần độ sáng/tương phản của vật thể cắt dán theo vùng nền xung quanh vị trí dán."""
    arr = np.asarray(patch, dtype=np.float32)
    alpha = arr[..., 3]
    mask = alpha > 40
    if not np.any(mask):
        return patch
    x1, y1, x2, y2 = box
    pad_x, pad_y = max(8, (x2 - x1) // 2), max(8, (y2 - y1) // 3)
    bg = np.asarray(image.crop((max(0, x1 - pad_x), max(0, y1 - pad_y),
                                min(image.width, x2 + pad_x), min(image.height, y2 + pad_y))), dtype=np.float32)
    if bg.size == 0:
        return patch
    fg_lum = float(arr[..., :3][mask].mean())
    bg_lum = float(bg.mean())
    if fg_lum > 1.0:
        ratio = max(0.45, min(1.45, (bg_lum / fg_lum) ** 0.55 * rng.uniform(0.88, 1.12)))
        arr[..., :3] = np.clip(arr[..., :3] * ratio, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def paste_objects(image, boxes, bank, options, rng):
    """Dán vật thể đã cắt sẵn (data/objects) ở cỡ nhỏ đến gần, đặt theo phối cảnh đường.

    Chân trời giả định ở y = 148 trên ảnh 480×300: vật càng cao (càng gần) thì đáy càng thấp.
    Khi bật smart_paste=1: khớp độ sáng theo vùng nền, mở rộng kích thước người tới 135px,
    tăng xác suất ghép cặp người đi bộ gần nhau và mô phỏng che/làm mờ vùng đầu (tương tự ô ẩn danh).
    """
    smart = bool(options.get("smart_paste", 0))
    new = []
    n_car = rng.randint(1, max(1, int(options.get("paste_car", 0)))) if options.get("paste_car") else 0
    if options.get("paste_person"):
        low_p = 1 if smart else 0
        n_person = rng.randint(low_p, max(low_p, int(options.get("paste_person", 0))))
    else:
        n_person = 0
    p_low, p_high = (18, 135) if smart else (24, 80)
    plan = (("car", 1, n_car, 13, 60, 0.9),
            ("person", 0, n_person, p_low, p_high, 0.55))
    for name, label, amount, low, high, drop in plan:
        last_person_box = None
        for _ in range(amount):
            patch = Image.open(rng.choice(bank[name])).convert("RGBA")
            height = math.exp(rng.uniform(math.log(low), math.log(high)))
            width = min(200, max(4, height * patch.width / patch.height))
            if smart and name == "person" and last_person_box is not None and rng.random() < 0.35:
                # Thỉnh thoảng dán người thứ hai đứng gần người trước (nhóm đi bộ trên vỉa hè/vạch sang đường)
                side = rng.choice((-1, 1))
                lx1, ly1, lx2, ly2 = last_person_box
                height = max(low, min(high, (ly2 - ly1) * rng.uniform(0.85, 1.15)))
                width = min(200, max(4, height * patch.width / patch.height))
                left = (lx2 + rng.uniform(0, 6)) if side > 0 else (lx1 - width - rng.uniform(0, 6))
                left = max(0.0, min(image.width - width, left))
                bottom = max(height + 1, min(image.height - 1, ly2 + rng.uniform(-5, 5)))
            else:
                left = rng.uniform(0, image.width - width)
                p_drop = (0.72 if height > 80 else drop) if (smart and name == "person") else drop
                bottom = min(image.height - 1, 148 + p_drop * height + rng.uniform(-4, 10))
            box = [round(left), round(bottom - height), round(left + width), round(bottom)]
            box[0] = max(0, min(image.width - 2, box[0]))
            box[1] = max(0, min(image.height - 2, box[1]))
            box[2] = max(box[0] + 1, min(image.width, box[2]))
            box[3] = max(box[1] + 1, min(image.height, box[3]))
            size = (box[2] - box[0], box[3] - box[1])
            if size[0] < 6 or size[0] * size[1] < 144:
                continue
            # không che quá 30% vật thể đã có; khi bật smart_paste cũng tránh dán vật nhỏ đè lên thân xe/người lớn
            box_area = size[0] * size[1]
            if any(overlap(box, b) > (0.25 * min((b[2] - b[0]) * (b[3] - b[1]), box_area) if smart
                                      else 0.3 * (b[2] - b[0]) * (b[3] - b[1])) for _, b in boxes + new):
                continue
            if rng.random() < 0.5:
                patch = patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            patch = patch.resize(size, Image.Resampling.LANCZOS)
            if smart:
                patch = match_local_lighting(patch, image, box, rng)
            new.append((label, box))
            if name == "person":
                last_person_box = box
            image.paste(patch, box[:2], patch.getchannel("A").filter(ImageFilter.GaussianBlur(0.6)))
            if smart and name == "person" and size[1] >= 42 and rng.random() < 0.30:
                # Mô phỏng ô che mờ vùng đầu (tương tự cơ chế ẩn danh khuôn mặt trong tập ảnh đường thật)
                head_h = max(6, round(size[1] * rng.uniform(0.14, 0.22)))
                head_crop = image.crop((box[0], box[1], box[2], min(image.height, box[1] + head_h)))
                mean_rgb = tuple(int(v) for v in np.asarray(head_crop).reshape(-1, 3).mean(axis=0))
                image.paste(Image.new("RGB", head_crop.size, mean_rgb), (box[0], box[1]))
    return image, boxes + new


def read_boxes(path, size):
    boxes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            label, cx, cy, w, h = map(float, line.split())
            boxes.append((int(label), [(cx - w / 2) * size[0], (cy - h / 2) * size[1],
                                       (cx + w / 2) * size[0], (cy + h / 2) * size[1]]))
    return boxes


def label_path(image_path):
    """data/images/<tập>/x.jpg → data/labels/<tập>/x.txt; datasets/<tên>/images/x.jpg → datasets/<tên>/labels/x.txt."""
    if image_path.parent.name == "images":
        return image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
    return image_path.parents[2] / "labels" / image_path.parent.name / f"{image_path.stem}.txt"


def build_copies(files, root, output, options, seed):
    """Ghi bản sao vào output/images và output/labels. Trả về đường dẫn ảnh, theo từng lượt copies."""
    (output / "images").mkdir(parents=True, exist_ok=True)
    (output / "labels").mkdir(exist_ok=True)
    # Đổi phong cách mượn màu từ ảnh train thật. Không bao giờ lấy từ tập test.
    references = sorted((root / "data/images/real_train").glob("*.jpg"))
    bank = {name: sorted((root / "data/objects" / name).glob("*.png")) for name in ("car", "person")}
    style = options.get("style")
    paths = []
    for copy in range(int(options.get("copies", 0))):
        for path in files:
            rng = random.Random(f"{seed}:{copy}:{path.stem}")
            image = Image.open(path).convert("RGB")
            boxes = read_boxes(label_path(path), image.size)
            if style:
                is_synth = "synth" in path.parts
                if style != "hist_synth" or is_synth:
                    reference = Image.open(rng.choice(references)).convert("RGB").resize(image.size)
                    method = fda if style == "fda" else histogram_match
                    image = Image.fromarray(method(np.asarray(image), np.asarray(reference)))
            if options.get("paste_car") or options.get("paste_person"):
                image, boxes = paste_objects(image, boxes, bank, options, rng)
            image = transform(image, options, rng)
            stem = f"{path.stem}_c{copy + 1}"
            image.save(output / "images" / f"{stem}.jpg", quality=88)
            width, height = image.size
            (output / "labels" / f"{stem}.txt").write_text("".join(
                f"{label} {(b[0] + b[2]) / 2 / width:.6f} {(b[1] + b[3]) / 2 / height:.6f} "
                f"{(b[2] - b[0]) / width:.6f} {(b[3] - b[1]) / height:.6f}\n" for label, b in boxes), encoding="utf-8")
            paths.append(output / "images" / f"{stem}.jpg")
    return paths
