# -*- coding: utf-8 -*-
"""
结果可视化与汇总表生成

读取 results/metrics/*.csv，输出：
    results/figures/fig1_inlier_ratio.png     各观测条件下的匹配内点率
    results/figures/fig2_runtime.png          各观测条件下的平均耗时
    results/figures/fig3_geo_error.png        各观测条件下的几何估计误差
    results/figures/fig4_level_curves.png     内点率随扰动强度的变化
    results/figures/fig5_synthetic.png        已知真值变换下的四角误差
    results/figures/fig6_cases_<method>.png   成功 / 失败案例
    results/metrics/summary.md                汇总表（可直接抄进报告）

运行：
    python scripts/make_figures.py
"""

from __future__ import annotations

import csv
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from utils.io_utils import ensure_dir

# 中文字体（Windows 自带微软雅黑）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CONDITIONS = ["亮度", "分辨率", "模糊", "遮挡"]
METHODS = ["SIFT", "ORB"]
COLORS = {"SIFT": "#2f6fb3", "ORB": "#e07b39"}
LEVEL_ORDER = {
    "亮度": ["暗", "亮"],
    "分辨率": ["半分辨率", "四分之一分辨率"],
    "模糊": ["模糊R2", "模糊R5"],
    "遮挡": ["遮挡25", "遮挡50", "遮挡75"],
}


def read_csv(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def to_float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def grouped_bars(ax, rows, metric, ylabel, title, logy=False):
    x = np.arange(len(CONDITIONS))
    width = 0.36
    for i, method in enumerate(METHODS):
        vals = []
        for cond in CONDITIONS:
            rs = [r for r in rows if r["method"] == method and r["condition"] == cond]
            vals.append(np.mean([to_float(r[metric]) for r in rs]) if rs else np.nan)
        bars = ax.bar(x + (i - 0.5) * width, vals, width, label=method,
                      color=COLORS[method], alpha=0.9)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(CONDITIONS)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if logy:
        ax.set_yscale("log")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)


def fig_cases(method, cases_dir, out_path, rows):
    """每个条件取内点最多 / 最少的案例各一张，2×4 排版。"""
    files = sorted(os.listdir(cases_dir))
    picks = []
    for cond in CONDITIONS:
        best = [f for f in files if f.startswith(f"{method}_{cond}_best") ]
        worst = [f for f in files if f.startswith(f"{method}_{cond}_worst")]
        if not best or not worst:
            continue
        picks.append((cond, best[0], worst[0]))

    if not picks:
        return False

    n = len(picks)
    fig, axes = plt.subplots(n, 2, figsize=(13, 3.2 * n))
    if n == 1:
        axes = np.array([axes])
    for row, (cond, best, worst) in enumerate(picks):
        for col, (tag, fname) in enumerate((("最佳案例", best), ("最差案例", worst))):
            img = cv2.imdecode(np.fromfile(os.path.join(cases_dir, fname), dtype=np.uint8),
                               cv2.IMREAD_COLOR)
            axes[row, col].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[row, col].set_title(f"{cond} · {tag}\n{fname}", fontsize=9)
            axes[row, col].axis("off")
    fig.suptitle(f"{method}：每个条件下内点最多 / 最少的匹配结果（绿=内点，红=被 RANSAC 剔除的外点）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return True


def main():
    metrics_dir = os.path.join(PROJECT_ROOT, "results", "metrics")
    figures_dir = ensure_dir(os.path.join(PROJECT_ROOT, "results", "figures"))
    cases_dir = os.path.join(figures_dir, "cases")

    by_cond = read_csv(os.path.join(metrics_dir, "summary_by_condition.csv"))
    by_level = read_csv(os.path.join(metrics_dir, "summary_by_level.csv"))

    # ---- 图1 内点率 ----
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bars(ax, by_cond, "mean_inlier_ratio", "匹配内点率", "各观测条件下的匹配内点率")
    fig.tight_layout(); fig.savefig(os.path.join(figures_dir, "fig1_inlier_ratio.png"), dpi=150)
    plt.close(fig)

    # ---- 图2 耗时 ----
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bars(ax, by_cond, "mean_time_ms", "平均耗时 (ms)", "各观测条件下的匹配耗时（对数坐标）", logy=True)
    fig.tight_layout(); fig.savefig(os.path.join(figures_dir, "fig2_runtime.png"), dpi=150)
    plt.close(fig)

    # ---- 图3 几何误差 ----
    fig, ax = plt.subplots(figsize=(7, 4))
    grouped_bars(ax, by_cond, "mean_err_px", "内点平均传递误差 (px)",
                 "各观测条件下的几何估计误差（对数坐标）", logy=True)
    fig.tight_layout(); fig.savefig(os.path.join(figures_dir, "fig3_geo_error.png"), dpi=150)
    plt.close(fig)

    # ---- 图4 随扰动强度变化 ----
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, cond in zip(axes.ravel(), CONDITIONS):
        levels = LEVEL_ORDER[cond]
        for method in METHODS:
            ys = []
            for lv in levels:
                rs = [r for r in by_level if r["method"] == method
                      and r["condition"] == cond and r["level"] == lv]
                ys.append(to_float(rs[0]["mean_inlier_ratio"]) if rs else np.nan)
            ax.plot(range(len(levels)), ys, "o-", label=method, color=COLORS[method])
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels(levels)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("匹配内点率")
        ax.set_title(cond)
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("内点率随扰动强度的变化", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(figures_dir, "fig4_level_curves.png"), dpi=150)
    plt.close(fig)

    # ---- 图5 已知真值变换 ----
    synth_path = os.path.join(metrics_dir, "synthetic.csv")
    if os.path.exists(synth_path):
        synth = read_csv(synth_path)
        tnames = ["rot10", "scale0.8", "persp"]
        labels = ["旋转 10°", "缩放 0.8", "透视"]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        x = np.arange(len(tnames))
        width = 0.36
        for i, method in enumerate(METHODS):
            vals = [np.nanmean([to_float(r["corner_err_px"]) for r in synth
                                if r["method"] == method and r["transform"] == t]) for t in tnames]
            bars = ax.bar(x + (i - 0.5) * width, vals, width, label=method, color=COLORS[method])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center",
                        va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("四角平均误差 (px)")
        ax.set_title("已知真值变换下的几何估计误差")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(figures_dir, "fig5_synthetic.png"), dpi=150)
        plt.close(fig)

    # ---- 图6 案例 ----
    for method in METHODS:
        fig_cases(method, cases_dir, os.path.join(figures_dir, f"fig6_cases_{method}.png"), None)

    # ---- summary.md ----
    lines = ["# 实验3 结果汇总\n", "## 一、按观测条件（4 类条件、72 组配对）\n",
             "| 方法 | 条件 | 配对数 | 平均匹配数 | 平均内点数 | 内点率 | 传递误差(px) | 平均耗时(ms) | 成功率 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in by_cond:
        lines.append("| {method} | {condition} | {n_pairs} | {mean_matches:.0f} | {mean_inliers:.0f} | "
                     "{mean_inlier_ratio:.3f} | {mean_err_px:.2f} | {mean_time_ms:.1f} | {success_rate:.2f} |".format(
                         method=r["method"], condition=r["condition"], n_pairs=r["n_pairs"],
                         mean_matches=to_float(r["mean_matches"]),
                         mean_inliers=to_float(r["mean_inliers"]),
                         mean_inlier_ratio=to_float(r["mean_inlier_ratio"]),
                         mean_err_px=to_float(r["mean_err_px"]),
                         mean_time_ms=to_float(r["mean_time_ms"]),
                         success_rate=to_float(r["success_rate"])))

    lines += ["\n## 二、按扰动强度\n",
              "| 方法 | 条件 | 强度 | 平均匹配数 | 平均内点数 | 内点率 | 传递误差(px) | 四角误差(px) | 耗时(ms) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in by_level:
        lines.append("| {method} | {condition} | {level} | {mean_matches:.0f} | {mean_inliers:.0f} | "
                     "{mean_inlier_ratio:.3f} | {mean_err_px:.2f} | {mean_corner_err_px:.2f} | {mean_time_ms:.1f} |".format(
                         method=r["method"], condition=r["condition"], level=r["level"],
                         mean_matches=to_float(r["mean_matches"]),
                         mean_inliers=to_float(r["mean_inliers"]),
                         mean_inlier_ratio=to_float(r["mean_inlier_ratio"]),
                         mean_err_px=to_float(r["mean_err_px"]),
                         mean_corner_err_px=to_float(r["mean_corner_err_px"]),
                         mean_time_ms=to_float(r["mean_time_ms"])))

    if os.path.exists(synth_path):
        lines += ["\n## 三、已知真值变换下的四角误差（像素）\n",
                  "| 方法 | 变换 | 平均 | 最大 |", "|---|---|---|---|"]
        for method in METHODS:
            for t, label in zip(["rot10", "scale0.8", "persp"], ["旋转10°", "缩放0.8", "透视"]):
                vals = [to_float(r["corner_err_px"]) for r in synth
                        if r["method"] == method and r["transform"] == t
                        and np.isfinite(to_float(r["corner_err_px"]))]
                if vals:
                    lines.append(f"| {method} | {label} | {np.mean(vals):.3f} | {np.max(vals):.3f} |")

    with open(os.path.join(metrics_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print("图表与汇总已生成 ->", figures_dir)
    print("汇总表 ->", os.path.join(metrics_dir, "summary.md"))


if __name__ == "__main__":
    main()
