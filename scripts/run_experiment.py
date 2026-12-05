# -*- coding: utf-8 -*-
"""
实验3：复杂观测条件下的图像特征匹配 —— 主实验脚本

流程：同视角「原图 ↔ 变体图」配对 → SIFT / ORB 提取特征 → Lowe 比值检验匹配
      → RANSAC 估计单应矩阵并剔除误匹配 → 统计内点率 / 耗时 / 几何误差
输出：results/metrics/*.csv、results/figures/cases/*.png、results/logs/*.log

运行：
    python scripts/run_experiment.py --config configs/default.json
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import sys
import time
from datetime import datetime

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.detector import FeatureDetector
from models.matcher import match_descriptors, ransac_homography, inlier_points
from utils.io_utils import imread, imwrite, load_config, ensure_dir, list_images
from utils.metrics import symmetric_transfer_error, corner_error_vs
from utils.viz import draw_matches

CSV_FIELDS = [
    "method", "condition", "level", "ref", "test",
    "n_kp_ref", "n_kp_test", "n_matches", "n_inliers", "inlier_ratio",
    "err_mean_px", "err_median_px", "err_p95_px", "corner_err_px",
    "t_det_ms", "t_match_ms", "t_ransac_ms", "t_total_ms",
    "success", "H",
]


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def setup_logger(log_path):
    logger = logging.getLogger("exp3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def resize_max_side(img, max_side):
    """若长边超过 max_side 则等比缩放（保证 SIFT / ORB 在不同分辨率输入下公平对比）。"""
    h, w = img.shape[:2]
    long_side = max(h, w)
    if max_side and long_side > max_side:
        f = max_side / long_side
        img = cv2.resize(img, (int(round(w * f)), int(round(h * f))), interpolation=cv2.INTER_AREA)
    return img


def load_gray(path, max_side):
    img = imread(path, cv2.IMREAD_COLOR)
    img = resize_max_side(img, max_side)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img, gray


def build_pairs(cfg, logger):
    """构造 (原图, 变体图) 配对列表。变体文件名格式：<基准名>_<变化标签>.jpg"""
    orig_dir = os.path.join(PROJECT_ROOT, cfg["paths"]["original_dir"])
    mod_root = os.path.join(PROJECT_ROOT, cfg["paths"]["modified_root"])
    exts = tuple(cfg["data"]["exts"])

    originals = {}
    for p in list_images(orig_dir, exts):
        originals[os.path.splitext(os.path.basename(p))[0]] = p

    pairs = []
    for cond in cfg["data"]["conditions"]:
        for p in list_images(os.path.join(mod_root, cond), exts):
            stem = os.path.splitext(os.path.basename(p))[0]
            if "_" not in stem:
                logger.warning("跳过无法解析无变化标签的文件: %s", p)
                continue
            base, level = stem.rsplit("_", 1)
            ref = originals.get(base)
            if ref is None:
                logger.warning("缺少基准原图，跳过: %s", p)
                continue
            pairs.append({"condition": cond, "level": level, "base": base, "ref": ref, "test": p})
    return pairs


# --------------------------------------------------------------------------- #
# 单组配对评估
# --------------------------------------------------------------------------- #
def evaluate_pair(gray_ref, gray_test, detector, cfg):
    ratio = cfg["matching"]["ratio"]
    rc = cfg["ransac"]
    repeat = max(1, int(cfg["runtime"]["repeat"]))

    runs = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        kp1, des1 = detector.detect(gray_ref)
        kp2, des2 = detector.detect(gray_test)
        t1 = time.perf_counter()
        matches = match_descriptors(des1, des2, detector.norm, ratio)
        t2 = time.perf_counter()
        H, mask = ransac_homography(kp1, kp2, matches,
                                    rc["reproj_thresh"], rc["max_iters"], rc["confidence"])
        t3 = time.perf_counter()
        runs.append({
            "kp1": kp1, "kp2": kp2, "matches": matches, "H": H, "mask": mask,
            "n_kp1": 0 if kp1 is None else len(kp1),
            "n_kp2": 0 if kp2 is None else len(kp2),
            "t_det": t1 - t0, "t_match": t2 - t1, "t_ransac": t3 - t2, "t_total": t3 - t0,
        })

    # 用时序中位数的一次作为代表结果（RANSAC 的随机性也会带来耗时波动）
    runs.sort(key=lambda r: r["t_total"])
    rep = runs[len(runs) // 2]

    n_matches = len(rep["matches"])
    n_inliers = int(rep["mask"].sum()) if n_matches else 0
    inlier_ratio = (n_inliers / n_matches) if n_matches else 0.0

    err_mean = err_median = err_p95 = float("nan")
    corner_err = float("nan")
    if rep["H"] is not None and n_inliers >= 3:
        src, dst = inlier_points(rep["kp1"], rep["kp2"], rep["matches"], rep["mask"])
        errs = symmetric_transfer_error(rep["H"], src, dst)
        errs = errs[np.isfinite(errs)]
        if errs.size:
            err_mean = float(np.mean(errs))
            err_median = float(np.median(errs))
            err_p95 = float(np.percentile(errs, 95))
        h, w = gray_test.shape[:2]
        corner_err = corner_error_vs(rep["H"], np.eye(3), (w, h))

    success = bool(rep["H"] is not None and n_inliers >= int(rc["min_inliers"]))

    return {
        "n_kp_ref": rep["n_kp1"], "n_kp_test": rep["n_kp2"],
        "n_matches": n_matches, "n_inliers": n_inliers, "inlier_ratio": inlier_ratio,
        "err_mean_px": err_mean, "err_median_px": err_median, "err_p95_px": err_p95,
        "corner_err_px": corner_err,
        "t_det_ms": rep["t_det"] * 1e3, "t_match_ms": rep["t_match"] * 1e3,
        "t_ransac_ms": rep["t_ransac"] * 1e3, "t_total_ms": rep["t_total"] * 1e3,
        "success": success,
        "H": "" if rep["H"] is None else " ".join(f"{v:.6f}" for v in rep["H"].ravel()),
    }


def save_case_figure(pair, method, cfg, out_path, max_side, max_draw=60):
    """重新跑一遍并保存匹配可视化图（用于报告中的成功 / 失败案例）。"""
    det = FeatureDetector(method, cfg["detectors"][method])
    img1, gray1 = load_gray(pair["ref"], max_side)
    img2, gray2 = load_gray(pair["test"], max_side)

    kp1, des1 = det.detect(gray1)
    kp2, des2 = det.detect(gray2)
    matches = match_descriptors(des1, des2, det.norm, cfg["matching"]["ratio"])
    rc = cfg["ransac"]
    H, mask = ransac_homography(kp1, kp2, matches,
                                rc["reproj_thresh"], rc["max_iters"], rc["confidence"])

    vis = draw_matches(img1, kp1, img2, kp2, matches, mask, max_draw=max_draw)
    h, w = vis.shape[:2]
    if w > 1600:
        vis = cv2.resize(vis, (1600, int(round(h * 1600 / w))), interpolation=cv2.INTER_AREA)
    imwrite(out_path, vis)
    return len(matches), int(np.sum(mask)) if len(matches) else 0


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #
def aggregate(rows, keys):
    """按给定键分组求均值。"""
    groups = {}
    for r in rows:
        k = tuple(r[x] for x in keys)
        groups.setdefault(k, []).append(r)

    def mean(vals):
        v = [x for x in vals if x is not None and np.isfinite(x)]
        return float(np.mean(v)) if v else float("nan")

    out = []
    for k, rs in sorted(groups.items()):
        rec = dict(zip(keys, k))
        rec["n_pairs"] = len(rs)
        rec["mean_matches"] = mean([r["n_matches"] for r in rs])
        rec["mean_inliers"] = mean([r["n_inliers"] for r in rs])
        rec["mean_inlier_ratio"] = mean([r["inlier_ratio"] for r in rs])
        rec["mean_err_px"] = mean([r["err_mean_px"] for r in rs])
        rec["mean_corner_err_px"] = mean([r["corner_err_px"] for r in rs])
        rec["mean_time_ms"] = mean([r["t_total_ms"] for r in rs])
        rec["success_rate"] = mean([1.0 if r["success"] else 0.0 for r in rs])
        out.append(rec)
    return out


def write_csv(path, rows, fields=None):
    ensure_dir(os.path.dirname(path))
    fields = fields or list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="实验3：复杂观测条件下的图像特征匹配")
    parser.add_argument("--config", default=os.path.join(PROJECT_ROOT, "configs", "default.json"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 0))
    cv2.setRNGSeed(seed)
    np.random.seed(seed)

    results_dir = ensure_dir(os.path.join(PROJECT_ROOT, cfg["paths"]["results_dir"]))
    metrics_dir = ensure_dir(os.path.join(results_dir, "metrics"))
    figures_dir = ensure_dir(os.path.join(results_dir, "figures"))
    cases_dir = ensure_dir(os.path.join(figures_dir, "cases"))
    logs_dir = ensure_dir(os.path.join(results_dir, "logs"))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    logger = setup_logger(os.path.join(logs_dir, f"run_{stamp}.log"))
    logger.info("=" * 72)
    logger.info("实验3 开始 | 配置文件: %s | 随机种子: %d", args.config, seed)
    logger.info("Python %s | OpenCV %s | NumPy %s | 平台 %s",
                platform.python_version(), cv2.__version__, np.__version__,
                platform.platform())

    pairs = build_pairs(cfg, logger)
    methods = list(cfg["detectors"].keys())
    logger.info("配对数量: %d | 方法: %s", len(pairs), methods)
    if not pairs:
        logger.error("未找到任何配对，请检查 datasets/ 目录结构。")
        return

    max_side = cfg["preprocess"]["max_side"]
    rows = []
    for i, pair in enumerate(pairs, 1):
        _, gray_ref = load_gray(pair["ref"], max_side)
        _, gray_test = load_gray(pair["test"], max_side)
        for method in methods:
            det = FeatureDetector(method, cfg["detectors"][method])
            m = evaluate_pair(gray_ref, gray_test, det, cfg)
            row = {
                "method": method,
                "condition": pair["condition"],
                "level": pair["level"],
                "ref": os.path.relpath(pair["ref"], PROJECT_ROOT),
                "test": os.path.relpath(pair["test"], PROJECT_ROOT),
            }
            row.update(m)
            rows.append(row)
            logger.info("[%3d/%3d] %-5s %-4s %-12s 匹配=%4d 内点=%4d 内点率=%.3f 耗时=%7.1fms %s",
                        i, len(pairs), method, pair["condition"], pair["level"],
                        m["n_matches"], m["n_inliers"], m["inlier_ratio"], m["t_total_ms"],
                        "成功" if m["success"] else "失败")

    write_csv(os.path.join(metrics_dir, "metrics.csv"), rows, CSV_FIELDS)

    by_cond = aggregate(rows, ["method", "condition"])
    write_csv(os.path.join(metrics_dir, "summary_by_condition.csv"), by_cond)

    by_level = aggregate(rows, ["method", "condition", "level"])
    write_csv(os.path.join(metrics_dir, "summary_by_level.csv"), by_level)

    # ------------------------- 成功 / 失败案例图 ------------------------- #
    if cfg["visualization"]["enabled"]:
        shown = 0
        for cond in cfg["data"]["conditions"]:
            for method in methods:
                rs = [r for r in rows if r["condition"] == cond and r["method"] == method]
                if not rs:
                    continue
                best = max(rs, key=lambda r: r["n_inliers"])
                worst = min(rs, key=lambda r: r["n_inliers"])
                for tag, r in (("best", best), ("worst", worst)):
                    pair = next(p for p in pairs if p["test"].endswith(os.path.basename(r["test"])))
                    name = f"{method}_{cond}_{tag}_{r['level']}.png"
                    n_m, n_i = save_case_figure(pair, method, cfg,
                                                os.path.join(cases_dir, name),
                                                max_side, cfg["visualization"]["max_draw"])
                    logger.info("案例图: %s (匹配=%d 内点=%d)", name, n_m, n_i)
                    shown += 1
        logger.info("共保存案例图 %d 张 -> %s", shown, cases_dir)

    # ------------------------------ 运行信息 ------------------------------ #
    info = {
        "timestamp": stamp,
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "seed": seed,
        "config": os.path.relpath(args.config, PROJECT_ROOT),
        "command": "python scripts/run_experiment.py --config configs/default.json",
        "n_pairs": len(pairs),
        "methods": methods,
    }
    with open(os.path.join(metrics_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    logger.info("-" * 72)
    for rec in by_cond:
        logger.info("%-5s %-4s | 配对=%2d 平均内点率=%.3f 平均误差=%6.2fpx 平均耗时=%7.1fms 成功率=%.2f",
                    rec["method"], rec["condition"], rec["n_pairs"],
                    rec["mean_inlier_ratio"], rec["mean_err_px"],
                    rec["mean_time_ms"], rec["success_rate"])
    logger.info("结果已写入: %s", metrics_dir)


if __name__ == "__main__":
    main()
