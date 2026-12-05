# -*- coding: utf-8 -*-
"""
数据构造脚本：从 datasets/original 生成「复杂观测条件」变体图

变化维度（对应实验要求第二条）：
    1. 亮度      —— 亮度系数 0.45 / 1.75
    2. 分辨率    —— 缩放到 1/2、1/4 后再插值回原尺寸（模拟低分辨率成像）
    3. 模糊程度  —— 高斯模糊半径 2 / 5
    4. 遮挡比例  —— 灰色块遮挡主体宽度的 25% / 50% / 75%

说明：遮挡块位置由「人工坐标 + HSV 颜色分割细化」确定，保证遮挡块落在主体上
      而不是空白背景，遮挡比例按主体外接框宽度计算。

运行：
    python scripts/make_variants.py
"""

from __future__ import annotations

import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.io_utils import ensure_dir, list_images

ORIG_DIR = os.path.join(PROJECT_ROOT, "datasets", "original")
OUT_ROOT = os.path.join(PROJECT_ROOT, "datasets", "modified")
QUALITY = 92

# 人工核定的主体外接框 (x, y, w, h)，仅作为颜色分割的搜索窗
MANUAL_BBOX = {
    "正面-近距离": (373, 368, 214, 386),
    "正面-远距离": (460, 448, 90, 138),
    "左侧-近距离": (503, 452, 170, 262),
    "左侧-远距离": (662, 692, 88, 158),
    "右侧-近距离": (438, 508, 122, 155),
    "右侧-远距离": (483, 593, 60, 90),
    "背面-近距离": (452, 298, 150, 260),
    "背面-远距离": (468, 400, 72, 128),
}
PAD_RATIO = 0.08


def save(img, sub, name):
    d = ensure_dir(os.path.join(OUT_ROOT, sub))
    img.save(os.path.join(d, name), quality=QUALITY, subsampling=0)


def brightness(img, factor):
    return ImageEnhance.Brightness(img).enhance(factor)


def low_resolution(img, scale):
    """先降采样再插值回原尺寸，模拟低分辨率传感器成像。"""
    w, h = img.size
    small = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
    return small.resize((w, h), Image.BICUBIC)


def gaussian_blur(img, radius):
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def refine_bbox(img_path, box):
    """在人工框附近用 HSV 颜色分割细化主体外接框，保证遮挡块压在主体上。"""
    bgr = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, W = bgr.shape[:2]
    x, y, w, h = box
    ex, ey = int(0.35 * w), int(0.30 * h)
    x0, y0 = max(0, x - ex), max(0, y - ey)
    x1, y1 = min(W, x + w + ex), min(H, y + h + ey)

    mask = cv2.inRange(hsv[y0:y1, x0:x1], (5, 145, 160), (45, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8), iterations=2)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    best = None
    for i in range(1, n):
        bx, by, bw, bh, area = stats[i]
        if area < 200:
            continue
        if not (0.4 * w <= bw <= 1.6 * w and 0.4 * h <= bh <= 1.6 * h):
            continue
        if best is None or area > best[4]:
            best = (bx, by, bw, bh, area)

    if best is None:
        return box
    bx, by, bw, bh, _ = best
    return (bx + x0, by + y0, bw, bh)


def occlude(img, bbox, frac, fill=(128, 128, 128)):
    """自主体外接框左侧覆盖灰色块，宽度占框宽的 frac。"""
    x, y, w, h = bbox
    pad = int(PAD_RATIO * max(w, h))
    x, y, w, h = x - pad, y - pad, w + 2 * pad, h + 2 * pad
    cw = max(4, int(round(w * frac)))
    out = img.copy()
    ImageDraw.Draw(out).rectangle([x, y, x + cw, y + h], fill=fill)
    return out


def main():
    paths = list_images(ORIG_DIR)
    if not paths:
        print(f"未找到原图: {ORIG_DIR}")
        return

    total = 0
    for p in paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        img = Image.open(p).convert("RGB")

        # 1) 亮度
        for tag, f in (("暗", 0.45), ("亮", 1.75)):
            save(brightness(img, f), "亮度", f"{stem}_{tag}.jpg")
            total += 1

        # 2) 分辨率
        for tag, s in (("半分辨率", 0.5), ("四分之一分辨率", 0.25)):
            save(low_resolution(img, s), "分辨率", f"{stem}_{tag}.jpg")
            total += 1

        # 3) 模糊
        for tag, r in (("模糊R2", 2.0), ("模糊R5", 5.0)):
            save(gaussian_blur(img, r), "模糊", f"{stem}_{tag}.jpg")
            total += 1

        # 4) 遮挡
        box = MANUAL_BBOX.get(stem)
        if box is None:
            print(f"[警告] 缺少主体外接框，跳过遮挡: {stem}")
            continue
        refined = refine_bbox(p, box)
        for frac, tag in ((0.25, "遮挡25"), (0.50, "遮挡50"), (0.75, "遮挡75")):
            save(occlude(img, refined, frac), "遮挡", f"{stem}_{tag}.jpg")
            total += 1
        print(f"{stem}: 外接框 {box} -> {refined}")

    print(f"完成，共生成 {total} 张变体 -> {OUT_ROOT}")


if __name__ == "__main__":
    main()
