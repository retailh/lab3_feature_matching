# -*- coding: utf-8 -*-
"""匹配质量与几何估计误差指标。"""

from __future__ import annotations

import numpy as np


def normalize_h(H):
    H = np.asarray(H, dtype=np.float64)
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def project(H, pts):
    """用单应矩阵 H 投影二维点，pts: (N,2) -> (N,2)"""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    p = np.hstack([pts, ones]) @ H.T
    w = p[:, 2:3].copy()
    w[np.abs(w) < 1e-12] = 1e-12
    return p[:, :2] / w


def symmetric_transfer_error(H, pts_src, pts_dst):
    """对称传递误差（像素）：正向 + 反向平均，衡量单应估计的拟合精度。"""
    H = normalize_h(H)
    try:
        H_inv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return np.full(len(pts_src), np.inf)
    e1 = np.linalg.norm(project(H, pts_src) - np.asarray(pts_dst), axis=1)
    e2 = np.linalg.norm(project(H_inv, pts_dst) - np.asarray(pts_src), axis=1)
    return 0.5 * (e1 + e2)


def corner_error_vs(H, H_gt, size):
    """图像四角在估计 H 与真值 H_gt 下的平均位移（像素），衡量几何估计误差。"""
    w, h = size
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    a = project(normalize_h(H), corners)
    b = project(normalize_h(H_gt), corners)
    return float(np.mean(np.linalg.norm(a - b, axis=1)))


def summarize(values):
    """返回 mean / median / p95 统计量，自动忽略 NaN 与 inf。"""
    v = np.asarray(list(values), dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "p95": float("nan")}
    return {
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "p95": float(np.percentile(v, 95)),
    }
