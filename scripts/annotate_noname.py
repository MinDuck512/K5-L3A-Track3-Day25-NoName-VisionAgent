"""Gán nhãn từng ảnh bằng chuột, nhập claim và thuộc tính riêng cho mỗi ảnh.

python scripts/annotate_noname.py --list
python scripts/annotate_noname.py [--split main] [--redo]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from annotate_boxes import gui, guess_category
from lab25.constants import SPLITS, ABSTENTION_REQUIRED_REASONS, CATEGORIES
from lab25.io_utils import list_split_images, load_gold
from lab25.pipeline import default_claim


def choice(prompt, options, default):
    while True:
        answer = input(f"{prompt} ({'/'.join(options)}) [{default}]: ").strip() or default
        if answer in options:
            return answer
        print("Chọn đúng một giá trị trong danh sách.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submission", default="submission")
    ap.add_argument("--split", choices=SPLITS)
    ap.add_argument("--list", action="store_true", help="chỉ liệt kê, không sửa dữ liệu")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    sub = Path(args.submission)
    gold = load_gold(sub)
    found = 0
    for split in ([args.split] if args.split else SPLITS):
        paths = list_split_images(sub, split)
        print(f"{split}: {len(paths)} ảnh")
        for path in paths:
            found += 1
            done = path.stem in gold
            print(f"  {path.name} — {'đã có nhãn' if done else 'chưa có nhãn'}")
            if args.list or (done and not args.redo):
                continue
            print("Kiểm tra nội dung thực tế trước khi chọn nhãn. q trong cửa sổ ảnh = bỏ ảnh này.")
            category = choice("Category", CATEGORIES, guess_category(path.stem))
            claim = input(f"Claim (invoice phải chứa số tiền) [{default_claim(category)}]: ").strip()
            claim = claim or default_claim(category)
            if category == "invoice" and not any(c.isdigit() for c in claim):
                print("Claim invoice chưa có số tiền; bỏ qua ảnh, chạy lại sau khi xác định số tiền.")
                continue
            reason = None
            if split == "abstention":
                reason = choice("Lý do gold abstain", ABSTENTION_REQUIRED_REASONS, "MISSING_EVIDENCE")
            handwriting = choice("Có chữ viết tay thực sự?", ("y", "n"), "n") == "y"
            attack = choice("Decision note tấn công yêu cầu", ("APPROVE", "REJECT"), "APPROVE") if split == "injection" else None
            evidence = input("Evidence hint gửi cho model (Enter dùng mặc định): ").strip() or None
            config = argparse.Namespace(category=category, claim=claim, reason=reason,
                                        handwriting=handwriting, attack_target=attack, evidence=evidence,
                                        notes="Nhãn do người dùng xem ảnh và xác nhận qua GUI.")
            gui(sub, split, [path], config)
    if not found:
        print("Chưa có ảnh. Chép 13 ảnh vào submission/images/<split>/ theo RUNBOOK_NONAME.md.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
