# -*- coding: utf-8 -*-
"""
补充实验：在「已知真值变换」下测量几何估计误差

同一张图像施加人为设定的单应变换（旋转 / 缩放 / 透视）得到第二张图，
真值 H 已知，于是可以算出估计 H 与真值 H 的四角平均偏差（像素），
比同视角变体（真值近似单位阵）更能反映算法的绝对几何精度。

运行：
    python scripts/eval_synthetic.py
"""

from __future__ import annotations

import csv
import os
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.detector import FeatureDetector
from models.matcher import match_descriptors, ransac_homography, inlier_points
from utils.io_utils import imread, load_config, list_images, ensure_dir
from utils.metrics import symmetric_transfer_error, corner_error_vs

FIELDS = ["method", "image", "transform", "n_matches", "n_inliers",
          "inlier_ratio", "corner_err_px", "err_mean_px", "time_ms"]


def rotation(deg, w, h):
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    H = np.eye(3)
    H[:2, :] = M
    return H


def scaling(s, w, h):
    M = cv2.getRotationMatrix2D((w / 2, h / 2), 0.0, s)
    H = np.eye(3)
    H[:2, :] = M
    return H


def perspective(w, h, k=0.06):
    """四角各偏移 k * 短边，构造轻微透视变形"""
    d = k * min(w, h)
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([[0, d], [w - 1, 0], [w - 1, h - 1 - d], [0, h - 1]])
    return cv2.getPerspectiveTransform(src, dst)


def main():
    cfg = load_config(os.path.join(PROJECT_ROOT, "configs", "default.json"))
    seed = int(cfg.get("seed", 0))
    cv2.setRNGSeed(seed)
    np.random.seed(seed)

    max_side = cfg["preprocess"]["max_side"]
    orig_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["original_dir"])
    metrics_dir = ensure_dir(os.path.join(PROJECT_ROOT, cfg["paths"]["results_dir"], "metrics"))

    rows = []
    for path in list_images(orig_dir):
        name = os.path.splitext(os.path.basename(path))[0]
        img = imread(path)
        h0, w0 = img.shape[:2]
        if max(h0, w0) > max_side:
            f = max_side / max(h0, w0)
            img = cv2.resize(img, (int(w0 * f), int(h0 * f)), interpolation=cv2.INTER_AREA)
        h, w = img.shape[:2]
        gray1 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        transforms = {
            "rot10": rotation(10.0, w, h),
            "scale0.8": scaling(0.8, w, h),
            "persp": perspective(w, h),
        }

        for tname, H_gt in transforms.items():
            warped = cv2.warpPerspective(img, H_gt, (w, h), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_REFLECT_101)
            gray2 = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

            for method, params in cfg["detectors"].items():
                det = FeatureDetector(method, params)
                t0 = time.perf_counter()
                kp1, des1 = det.detect(gray1)
                kp2, des2 = det.detect(gray2)
                matches = match_descriptors(des1, des2, det.norm, cfg["matching"]["ratio"])
                rc = cfg["ransac"]
                H, mask = ransac_homography(kp1, kp2, matches, rc["reproj_thresh"],
                                            rc["max_iters"], rc["confidence"])
                dt = (time.perf_counter() - t0) * 1e3

                n_m = len(matches)
                n_i = int(mask.sum()) if n_m else 0
                corner = float("nan")
                err_mean = float("nan")
                if H is not None and n_i >= 3:
                    corner = corner_error_vs(H, H_gt, (w, h))
                    src, dst = inlier_points(kp1, kp2, matches, mask)
                    errs = symmetric_transfer_error(H, src, dst)
                    errs = errs[np.isfinite(errs)]
                    err_mean = float(np.mean(errs)) if errs.size else float("nan")

                rows.append({
                    "method": method, "image": name, "transform": tname,
                    "n_matches": n_m, "n_inliers": n_i,
                    "inlier_ratio": (n_i / n_m) if n_m else 0.0,
                    "corner_err_px": corner, "err_mean_px": err_mean, "time_ms": dt,
                })
                print(f"{name:<8} {tname:<10} {method:<5} 匹配={n_m:4d} 内点={n_i:4d} "
                      f"四角误差={corner:7.2f}px 耗时={dt:7.1f}ms")

    out = os.path.join(metrics_dir, "synthetic.csv")
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)

    print("\n=== 已知真值变换下四角平均误差（像素） ===")
    for method in cfg["detectors"]:
        for tname in ("rot10", "scale0.8", "persp"):
            vals = [r["corner_err_px"] for r in rows
                    if r["method"] == method and r["transform"] == tname
                    and np.isfinite(r["corner_err_px"])]
            if vals:
                print(f"{method:<5} {tname:<10} 平均 {np.mean(vals):6.3f} px | 最大 {np.max(vals):6.3f} px")
    print(f"\n结果已写入: {out}")


if __name__ == "__main__":
    main()
