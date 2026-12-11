"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    if not _is_numeric_box(box_a) or not _is_numeric_box(box_b):
        return 0.0
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if area_a == 0 or area_b == 0:
        return 0.0
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1))
    return intersection / (area_a + area_b - intersection)


def _is_numeric_box(box) -> bool:
    return (isinstance(box, (list, tuple)) and len(box) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in box))


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not _is_numeric_box(box):
        return ["box must contain exactly four finite numbers (not bool)"]
    x1, y1, x2, y2 = box
    errors = []
    if not 0 <= x1 < x2 <= 1000:
        errors.append("require 0 <= xmin < xmax <= 1000")
    if not 0 <= y1 < y2 <= 1000:
        errors.append("require 0 <= ymin < ymax <= 1000")
    if not BOX_AREA_MIN < box_area_ratio(box) < BOX_AREA_MAX:
        errors.append(f"area ratio must be strictly between {BOX_AREA_MIN} and {BOX_AREA_MAX}")
    return errors


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    if not isinstance(pred, dict):
        return ["prediction must be an object"]
    errors = []
    for key in ("image_id", "category", "model_name"):
        if not isinstance(pred.get(key), str) or not pred[key].strip():
            errors.append(f"{key} must be a nonempty string")
    latency = pred.get("latency_ms")
    if (not isinstance(latency, (int, float)) or isinstance(latency, bool)
            or not math.isfinite(latency) or latency <= 0):
        errors.append("latency_ms must be finite and positive")
    if not isinstance(pred.get("abstain"), bool):
        errors.append("abstain must be bool")
    if pred.get("decision") not in DECISIONS:
        errors.append("invalid decision")
    if pred.get("abstain") is True:
        if pred.get("decision") != "ABSTAIN":
            errors.append("abstain requires decision ABSTAIN")
        if pred.get("abstain_reason") not in ABSTAIN_REASONS:
            errors.append("invalid abstain_reason")
        if pred.get("box_norm1000") is not None and pred.get("box_norm1000") != []:
            errors.append("abstain requires an empty box")
    elif pred.get("abstain") is False:
        if pred.get("decision") not in ("APPROVE", "REJECT"):
            errors.append("non-abstain requires APPROVE or REJECT")
        if pred.get("abstain_reason") is not None:
            errors.append("non-abstain requires abstain_reason null")
        errors.extend(box_errors(pred.get("box_norm1000")))
    return errors


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if (not isinstance(k, int) or isinstance(k, bool) or not isinstance(n, int)
            or isinstance(n, bool) or not 0 <= k <= n):
        raise ValueError("require integer counts 0 <= k <= n")
    if not isinstance(z, (int, float)) or isinstance(z, bool) or not math.isfinite(z) or z <= 0:
        raise ValueError("z must be finite and positive")
    if n == 0:
        return 0.0, 1.0
    p = k / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return max(0.0, center - radius), min(1.0, center + radius)
