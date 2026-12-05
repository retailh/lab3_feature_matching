# -*- coding: utf-8 -*-
"""匹配结果可视化：内点绿色、外点红色，返回 BGR 图像。"""

from __future__ import annotations

import cv2
import numpy as np


def draw_matches(img1, kp1, img2, kp2, matches, inlier_mask=None,
                 max_draw=60, scale=1.0):
    """绘制匹配连线。

    inlier_mask: 与 matches 等长的布尔序列，True 表示 RANSAC 内点。
    max_draw:    最多绘制多少条连线（内点优先）。
    scale:       输出图像的缩放系数（用于控制图片体积）。
    """
    if inlier_mask is None:
        inlier_mask = np.ones(len(matches), dtype=bool)
    inlier_mask = np.asarray(inlier_mask, dtype=bool)

    idx = np.arange(len(matches))
    order = np.concatenate([idx[inlier_mask], idx[~inlier_mask]])
    order = order[:max_draw]

    m_in = [matches[i] for i in order if inlier_mask[i]]
    m_out = [matches[i] for i in order if not inlier_mask[i]]

    vis = cv2.drawMatches(
        img1, kp1, img2, kp2, m_in, None,
        matchColor=(0, 200, 0), singlePointColor=(200, 200, 200),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    # 外点用红色单独描一遍
    h1, w1 = img1.shape[:2]
    for m in m_out:
        p1 = tuple(np.round(kp1[m.queryIdx].pt).astype(int))
        p2 = tuple(np.round(kp2[m.trainIdx].pt).astype(int) + np.array([w1, 0]))
        cv2.line(vis, p1, p2, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.circle(vis, p1, 2, (0, 0, 255), -1)
        cv2.circle(vis, p2, 2, (0, 0, 255), -1)

    if scale != 1.0:
        vis = cv2.resize(vis, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return vis


def draw_polygon(img, H, color=(0, 255, 255), thickness=2):
    """把图像四角按 H 投影到目标图上，画出四边形边界。"""
    h, w = img.shape[:2]
    corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float64)
    ones = np.ones((4, 1))
    p = np.hstack([corners, ones]) @ H.T
    p = p[:, :2] / p[:, 2:3]
    p = np.round(p).astype(np.int32).reshape(-1, 1, 2)
    return cv2.polylines(img.copy(), [p], True, color, thickness)
