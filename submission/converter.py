"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Đo từ endpoint Qwen3-VL thật; xem convention_probe.json và các trace probe.
# Các giá trị hợp lệ: norm1000 / relative01 / absolute_pixels; xyxy / yxyx.
INFERRED_SCALE = "norm1000"
INFERRED_ORDER = "xyxy"


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    from lab25.probe import convert_with

    if INFERRED_SCALE is None or INFERRED_ORDER is None:
        raise ValueError("Chưa đo convention: chạy probe, rồi điền INFERRED_SCALE và INFERRED_ORDER.")
    return convert_with(raw_box, img_w, img_h, INFERRED_SCALE, INFERRED_ORDER)
