# -*- coding: utf-8 -*-
"""公共 I/O 工具：中文路径图像读写、配置加载、目录与文件枚举。"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    """读取图像，兼容中文/空格路径（cv2.imread 在 Windows 下不支持非 ASCII 路径）。"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(f"无法读取图像文件: {path}")
    img = cv2.imdecode(data, flags)
    if img is None:
        raise ValueError(f"图像解码失败: {path}")
    return img


def imwrite(path, img):
    """保存图像，兼容中文路径。"""
    path = str(path)
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise IOError(f"图像编码失败: {path}")
    buf.tofile(path)


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path


def list_images(directory, exts=(".jpg", ".jpeg", ".png", ".bmp")):
    """按文件名排序返回目录下的图像路径列表。"""
    if not os.path.isdir(directory):
        return []
    names = sorted(os.listdir(directory))
    out = []
    for name in names:
        if os.path.splitext(name)[1].lower() in exts:
            out.append(os.path.join(directory, name))
    return out
