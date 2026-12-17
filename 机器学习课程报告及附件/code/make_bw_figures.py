#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
黑白版实验图生成器（版本2 专用）。

只读取已保存的 accuracy_results.json 与原始 training_curve.png，
重新绘制纯灰阶图：
  - 柱状图：不同深浅的灰 + 不同阴影线（hatch）区分策略；
  - 折线图：同一黑色下用不同虚线样式、线宽、标记区分策略；
  - 训练曲线：原图转灰度并强化为黑线。

不修改任何原有图片文件，输出到 results/*_bw.png。
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

BASE = Path(__file__).resolve().parents[1]
RESULTS = BASE / "results"

# 全局强制灰阶，不使用任何彩色
plt.rcParams.update({
    "text.color": "black",
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "DejaVu Sans",
})

NAMES = ["vanilla", "top_prob", "top_margin", "caad", "cmad", "mrv"]
ZH_NAMES = ["Vanilla\n(random)", "Top-prob", "Top-margin", "CAAD\n(rank)",
            "CMAD\n(ours)", "MRV\n(ours)"]

# 柱状图：灰阶深浅 + 阴影线
BAR_GRAY = ["#ffffff", "#dddddd", "#bbbbbb", "#999999", "#777777", "#444444"]
BAR_HATCH = ["", "///", "\\\\\\", "xxx", "...", "---"]

# 折线图：同色（黑）下用线型 + 线宽 + 标记区分
LINE_STYLE = {
    "vanilla":    {"ls": ":",  "lw": 1.2, "marker": "o"},
    "top_prob":   {"ls": "--", "lw": 1.6, "marker": "s"},
    "top_margin": {"ls": "-",  "lw": 2.8, "marker": "^"},
    "caad":       {"ls": "-.", "lw": 1.8, "marker": "D"},
    "cmad":       {"ls": "--", "lw": 2.4, "marker": "*"},
    "mrv":        {"ls": "-",  "lw": 3.2, "marker": "x"},
}
LINE_GRAY = {
    "vanilla": "#666666", "top_prob": "#333333", "top_margin": "#000000",
    "caad": "#555555", "cmad": "#222222", "mrv": "#000000",
}


def main():
    data = json.loads((RESULTS / "accuracy_results.json").read_text(encoding="utf-8"))
    by_clues = data["results_by_clues"]
    clues = sorted((int(k) for k in by_clues), reverse=True)
    clue_keys = [str(c) for c in clues]

    # ---------- 图1：各策略准确率对比（灰阶 + 阴影线） ----------
    vals = [by_clues[clue_keys[0]][s]["exact_acc"] * 100 for s in NAMES]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(ZH_NAMES, vals, color=BAR_GRAY, edgecolor="black",
                  linewidth=1.2, hatch=BAR_HATCH)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=10, color="black")
    ax.axhline(6.88, ls="--", lw=1.2, color="#444444")
    ax.axhline(89.49, ls="-.", lw=2.0, color="#000000")
    ax.set_ylabel("Sudoku exact-solve accuracy (%)")
    ax.set_title(f"Token ordering strategies (clues={clues[0]})")
    ax.set_ylim(0, 108)
    ax.grid(axis="y", color="#cccccc", alpha=0.6)
    fig.tight_layout()
    out = RESULTS / "accuracy_comparison_bw.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)

    # ---------- 图2：难度—准确率曲线（线型 + 线宽） ----------
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for s in NAMES:
        ys = [by_clues[k][s]["exact_acc"] * 100 for k in clue_keys]
        st = LINE_STYLE[s]
        ax.plot(clues, ys, marker=st["marker"], color=LINE_GRAY[s],
                linestyle=st["ls"], linewidth=st["lw"], markersize=7,
                markeredgecolor="black", label=s)
    ax.invert_xaxis()
    ax.set_xlabel("Number of clues (fewer → harder)")
    ax.set_ylabel("Exact-solve accuracy (%)")
    ax.set_title("Robustness to puzzle difficulty")
    leg = ax.legend(loc="lower left", fontsize=9, frameon=True)
    leg.get_frame().set_edgecolor("black")
    leg.get_frame().set_facecolor("white")
    ax.grid(color="#cccccc", alpha=0.6)
    fig.tight_layout()
    out = RESULTS / "difficulty_curve_bw.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("saved", out)

    # ---------- 图3：训练曲线（单序列，转灰度并加深） ----------
    src = RESULTS / "training_curve.png"
    if src.exists():
        img = Image.open(src).convert("L")
        # 非白像素一律压到黑色，保证纯黑白灰阶
        img = img.point(lambda p: 0 if p < 200 else 255)
        out = RESULTS / "training_curve_bw.png"
        img.save(out)
        print("saved", out)


if __name__ == "__main__":
    main()
