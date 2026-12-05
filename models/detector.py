# -*- coding: utf-8 -*-
"""算法与模型：SIFT / ORB 特征提取器的统一封装。"""

from __future__ import annotations

import cv2


class FeatureDetector:
    """把 SIFT 与 ORB 封装成同一接口，便于在实验脚本里互换。"""

    SUPPORTED = ("SIFT", "ORB")

    def __init__(self, name, params=None):
        self.name = str(name).upper()
        if self.name not in self.SUPPORTED:
            raise ValueError(f"不支持的特征提取器: {name}（可选 {self.SUPPORTED}）")
        params = dict(params or {})

        if self.name == "SIFT":
            self.detector = cv2.SIFT_create(**params)
            self.norm = cv2.NORM_L2          # SIFT 描述子为浮点向量，用 L2 距离
        else:
            self.detector = cv2.ORB_create(**params)
            self.norm = cv2.NORM_HAMMING     # ORB 描述子为二进制串，用汉明距离

    def detect(self, gray):
        """返回 (keypoints, descriptors)。"""
        return self.detector.detectAndCompute(gray, None)

    def __repr__(self):
        return f"FeatureDetector(name={self.name}, norm={self.norm})"
