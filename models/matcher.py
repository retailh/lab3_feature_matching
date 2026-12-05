# -*- coding: utf-8 -*-
"""算法与模型：描述子匹配 + RANSAC 鲁棒单应估计。"""

from __future__ import annotations

import cv2
import numpy as np


def match_descriptors(des1, des2, norm, ratio=0.75):
    """最近邻 + Lowe 比值检验。

    对图1的每个描述子，在图2中找最近与次近两个邻居；
    仅当 最近距离 / 次近距离 < ratio 时才保留，用于剔除歧义匹配。
    """
    if des1 is None or des2 is None:
        return []
    if len(des1) < 2 or len(des2) < 2:
        return []

    bf = cv2.BFMatcher(norm, crossCheck=False)
    knn = bf.knnMatch(des1, des2, k=2)

    good = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance:
            good.append(m)
    return good


def ransac_homography(kp1, kp2, matches, reproj_thresh=3.0,
                      max_iters=5000, confidence=0.995):
    """用 RANSAC 估计单应矩阵，返回 (H, 内点掩码)。"""
    if len(matches) < 4:
        return None, np.zeros(len(matches), dtype=bool)

    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(
        src, dst, cv2.RANSAC, reproj_thresh,
        maxIters=max_iters, confidence=confidence)

    if H is None or mask is None:
        return None, np.zeros(len(matches), dtype=bool)
    return H, mask.ravel().astype(bool)


def inlier_points(kp1, kp2, matches, mask):
    """取出内点对应的源/目标坐标，用于误差评估。"""
    src, dst = [], []
    for m, keep in zip(matches, mask):
        if keep:
            src.append(kp1[m.queryIdx].pt)
            dst.append(kp2[m.trainIdx].pt)
    return np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
