#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
=============================================================================
机器学期末报告 · 论文复现主程序
Paper: "Train for the Worst, Plan for the Best: Understanding Token
        Ordering in Masked Diffusions" (ICML 2025 Outstanding Paper)
       Jaeyeon Kim, Kulin Shah, Vasilis Kontonis, Sham Kakade, Sitan Chen

本文件复现论文第 4 节的核心结论：
  * 掩码扩散模型 (MDM) 以「顺序无关」目标训练，可读任意掩码子问题；
  * vanilla MDM 推理随机决定解掩码顺序，会碰到模型不擅长的难子问题；
  * 自适应顺序策略 (Top-prob / Top-prob-margin) 无需重新训练，
    只需在推理时按置信度选择下一个位置，即可大幅提升求解准确率。
并额外实现本报告提出的改进点 CAAD（约束感知自适应解码）。

运行（CPU 即可，无需 GPU）：
    python reproduce_mdm_sudoku.py --epochs 30 --n-train 12000 --n-test 200

依赖：torch, numpy, matplotlib
输出：results/ 下的 accuracy_results.json、accuracy_comparison.png、
      training_curve.png、agent_logs/run_log.txt
=============================================================================
"""

import os
import json
import time
import math
import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# 0. 全局配置
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "课程报告附件" / "results"
LOG_DIR = ROOT / "课程报告附件" / "agent_logs"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

VOCAB = 10          # 0 = [MASK], 1..9 = 数字
SEQ_LEN = 81        # 9x9 Sudoku
MASK_ID = 0

BASE_SOLUTION = np.array([
    [5, 3, 4, 6, 7, 8, 9, 1, 2],
    [6, 7, 2, 1, 9, 5, 3, 4, 8],
    [1, 9, 8, 3, 4, 2, 5, 6, 7],
    [8, 5, 9, 7, 6, 1, 4, 2, 3],
    [4, 2, 6, 8, 5, 3, 7, 9, 1],
    [7, 1, 3, 9, 2, 4, 8, 5, 6],
    [9, 6, 1, 5, 3, 7, 2, 8, 4],
    [2, 8, 7, 4, 1, 9, 6, 3, 5],
    [3, 4, 5, 2, 8, 6, 1, 7, 9],
], dtype=np.int64).reshape(-1)   # shape (81,)


# ----------------------------------------------------------------------------
# 1. 数据生成：从基准解经随机变换得到大量合法终盘
#    变换包括：数字重映射、带内行交换、带间交换、列交换、转置
# ----------------------------------------------------------------------------
def random_solution(rng):
    g = BASE_SOLUTION.reshape(9, 9).copy()
    perm = rng.permutation(9) + 1                    # 1..9 重映射
    g = perm[g - 1]
    rows = np.concatenate([rng.permutation(3) + b * 3 for b in range(3)])
    cols = np.concatenate([rng.permutation(3) + b * 3 for b in range(3)])
    g = g[rows][:, cols]
    if rng.random() < 0.5:
        g = g.T
    return g.reshape(-1)


def make_batch(n, rng, min_clues=20, max_clues=60):
    """生成 n 个 (终盘, 随机掩码序列, 掩码位置) 训练样本。"""
    sols, xs, targets, masks = [], [], [], []
    for _ in range(n):
        sol = random_solution(rng)
        # 随机噪声调度 t ∈ (0,1)：每格以概率 t 被掩码
        t = rng.uniform(0.15, 0.85)
        mask = (rng.random(SEQ_LEN) < t)
        if mask.sum() == 0:
            mask[rng.integers(SEQ_LEN)] = True
        x = sol.copy()
        x[mask] = MASK_ID
        sols.append(sol)
        xs.append(x)
        targets.append(sol)
        masks.append(mask)
    return (torch.tensor(np.stack(sols)), torch.tensor(np.stack(xs)),
            torch.tensor(np.stack(targets)), torch.tensor(np.stack(masks)))


def make_test_puzzles(n, rng, clues=45):
    """生成 n 道测试题：保留 clues 个提示数，其余置为 [MASK]。"""
    puzzles, solutions = [], []
    for _ in range(n):
        sol = random_solution(rng)
        keep = rng.choice(SEQ_LEN, size=clues, replace=False)
        x = np.full(SEQ_LEN, MASK_ID, dtype=np.int64)
        x[keep] = sol[keep]
        puzzles.append(x)
        solutions.append(sol)
    return torch.tensor(np.stack(puzzles)), torch.tensor(np.stack(solutions))


# ----------------------------------------------------------------------------
# 2. 模型：小型双向 Transformer（对应论文的时间嵌入无关去噪网络 p_θ）
# ----------------------------------------------------------------------------
class SmallMDM(nn.Module):
    def __init__(self, d_model=128, nhead=4, nlayer=4, dim_ff=256):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, d_model)
        self.pos = nn.Embedding(SEQ_LEN, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=0.0, activation="gelu", batch_first=True,
            norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=nlayer)
        self.head = nn.Linear(d_model, VOCAB)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        pos = torch.arange(SEQ_LEN, device=x.device)
        h = self.tok(x) + self.pos(pos)
        h = self.enc(h)          # 无 causal mask —— 顺序无关
        return self.head(h)      # (B, 81, 10)


# ----------------------------------------------------------------------------
# 3. 训练：顺序无关去噪目标（简化版 score-entropy loss）
#    L_θ = E_{x0, t} Σ_{i: x_t^i = MASK} -log p_θ(x0^i | x_t)
# ----------------------------------------------------------------------------
def train(model, n_train, epochs, batch_size, lr, seed, log):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    losses = []
    model.train()
    t0 = time.time()
    steps_per_epoch = max(1, n_train // batch_size)
    for ep in range(epochs):
        ep_loss = 0.0
        for _ in range(steps_per_epoch):
            sol, x, target, mask = make_batch(batch_size, rng)
            logits = model(x)
            loss = F.cross_entropy(
                logits[mask].reshape(-1, VOCAB),
                target[mask].reshape(-1),
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item()
        sched.step()
        avg = ep_loss / steps_per_epoch
        losses.append(avg)
        msg = f"[train] epoch {ep+1:3d}/{epochs}  loss {avg:.4f}  elapsed {time.time()-t0:.1f}s"
        print(msg, flush=True)
        log.write(msg + "\n")
    return losses


# ----------------------------------------------------------------------------
# 4. 解码策略
# ----------------------------------------------------------------------------
@torch.no_grad()
def decode_one(model, puzzle, strategy, rng, temperature=0.0, lam=0.5):
    """
    单道题的自回归式（逐步解掩码）推理。
    puzzle: (81,) 含 [MASK]
    strategy ∈ {vanilla, top_prob, top_margin, caad}
    caad 为本报告改进：约束感知打分（模型 margin + 行列宫候选数）
    每步填 1 格，共填到无 MASK 或 81 步。
    """
    x = puzzle.clone().unsqueeze(0)
    logits = model(x)                       # (1,81,10)
    probs = F.softmax(logits, dim=-1)[0]    # (81,10)
    for _ in range(SEQ_LEN):
        masked = (x[0] == MASK_ID).nonzero(as_tuple=True)[0]
        if len(masked) == 0:
            break
        # cmad 改进：用约束屏蔽后的分布计算分数与取值
        if strategy in ("cmad", "mrv"):
            eff_probs = _mask_invalid(x[0], logits[0])
            pm = eff_probs[masked]
        else:
            pm = probs[masked]
        sorted_p, _ = torch.sort(pm, dim=-1, descending=True)
        max_p = sorted_p[:, 0]
        margin = sorted_p[:, 0] - sorted_p[:, 1]

        if strategy == "vanilla":
            scores = torch.rand(len(masked)).to(x.device)
        elif strategy == "top_prob":
            scores = max_p
        elif strategy == "top_margin":
            scores = margin
        elif strategy == "caad":
            # 约束感知排序：模型 margin + 行列宫候选数（轻量打分器）
            cand = _candidate_counts(x[0].cpu().numpy(), masked.cpu().numpy())
            cscore = 1.0 - (cand - 1) / 8.0
            scores = lam * margin.cpu() + (1 - lam) * torch.tensor(cscore)
            scores = scores.to(x.device)
        elif strategy == "cmad":
            # 本报告改进：约束屏蔽 + margin 排序
            scores = margin
        elif strategy == "mrv":
            # 本报告改进 2：MRV 约束优先排序（候选数最少者优先）
            cand = _candidate_counts(x[0].cpu().numpy(), masked.cpu().numpy())
            scores = torch.tensor(-cand, dtype=torch.float32)
        else:
            raise ValueError(strategy)

        pick = masked[torch.argmax(scores)]
        use_probs = eff_probs if strategy in ("cmad", "mrv") else probs
        if temperature > 0:
            distro = F.softmax(use_probs[pick] / temperature, dim=-1)
            val = torch.multinomial(distro, 1).item()
        else:
            val = int(use_probs[pick].argmax().item())
        x[0, pick] = val
        # 重新前向（位置确定后上下文变化）
        logits = model(x)
        probs = F.softmax(logits, dim=-1)[0]
    return x[0]


def _mask_invalid(grid, logits):
    """约束屏蔽：把每个位置在行/列/宫中已出现数字对应的 logits 置为 -inf。"""
    g = grid.cpu().numpy().reshape(9, 9)
    out = logits.clone()
    for i in range(SEQ_LEN):
        if grid[i].item() != MASK_ID:
            continue
        r, c = divmod(i, 9)
        used = set(g[r].tolist()) | set(g[:, c].tolist()) | \
               set(g[(r // 3) * 3:(r // 3) * 3 + 3,
                     (c // 3) * 3:(c // 3) * 3 + 3].reshape(-1).tolist())
        used.discard(MASK_ID)
        for v in used:
            out[i, v] = -1e9
    return F.softmax(out, dim=-1)


def _candidate_counts(grid, masked_idx):
    """对若干掩码位置，返回基于当前已填数字的行/列/宫合法候选数。"""
    g = grid.reshape(9, 9)
    out = []
    for idx in masked_idx:
        r, c = divmod(int(idx), 9)
        used = set(g[r].tolist()) | set(g[:, c].tolist()) | \
               set(g[(r // 3) * 3:(r // 3) * 3 + 3,
                     (c // 3) * 3:(c // 3) * 3 + 3].reshape(-1).tolist())
        used.discard(MASK_ID)
        out.append(10 - len(used))
    return np.array(out, dtype=np.float32)


@torch.no_grad()
def evaluate(model, puzzles, solutions, strategies, seed, batch_size=16,
             temperature=0.0):
    """返回 {strategy: (exact_acc, cell_acc, per_puzzle_correct_list)}。"""
    model.eval()
    res = {}
    for st in strategies:
        correct, cell_hits, total = 0, 0, 0
        rng = np.random.default_rng(seed)
        for i in range(0, len(puzzles), batch_size):
            pb = puzzles[i:i + batch_size]
            sb = solutions[i:i + batch_size]
            for p, s in zip(pb, sb):
                out = decode_one(model, p, st, rng, temperature=temperature)
                hit = int((out == s).sum().item())
                cell_hits += hit
                total += SEQ_LEN
                if hit == SEQ_LEN:
                    correct += 1
        res[st] = {
            "exact_acc": correct / len(puzzles),
            "cell_acc": cell_hits / total,
            "n_correct": correct,
        }
    return res


# ----------------------------------------------------------------------------
# 5. 主流程
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--n-train", type=int, default=6000)
    ap.add_argument("--n-test", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--nlayer", type=int, default=3)
    ap.add_argument("--clues", type=int, default=50)
    ap.add_argument("--eval-clues", type=str, default="",
                    help="逗号分隔的多个提示数，如 50,45,40,35")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--load-model", type=str, default="",
                    help="加载已训练模型（跳过训练）")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    logpath = LOG_DIR / "run_log.txt"
    with open(logpath, "w", encoding="utf-8") as log:
        log.write(f"args: {vars(args)}\n")
        log.write(f"torch {torch.__version__}, cuda={torch.cuda.is_available()}\n\n")

        model = SmallMDM(d_model=args.d_model, nlayer=args.nlayer)
        ckpt_path = RESULTS_DIR / "mdm_sudoku.pt"
        if args.load_model:
            model.load_state_dict(torch.load(args.load_model, map_location="cpu"))
            msg = f"已加载模型: {args.load_model}"
        else:
            msg = "新模型（从头训练）"
        nparam = sum(p.numel() for p in model.parameters())
        print(msg, flush=True)
        log.write(msg + "\n")
        print(f"模型参数量: {nparam:,}", flush=True)
        log.write(f"模型参数量: {nparam:,}\n")

        if not args.skip_train and not args.load_model:
            losses = train(model, args.n_train, args.epochs, args.batch_size,
                           args.lr, args.seed, log)
            torch.save(model.state_dict(), ckpt_path)
            # 保存训练曲线
            plt.figure(figsize=(6, 4))
            plt.plot(range(1, len(losses) + 1), losses, color="#1f77b4")
            plt.xlabel("Epoch")
            plt.ylabel("Masked-token CE loss")
            plt.title("MDM training curve (Sudoku)")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(RESULTS_DIR / "training_curve.png", dpi=150)
            plt.close()

        clue_list = ([int(c) for c in args.eval_clues.split(",") if c.strip()]
                     if args.eval_clues else [args.clues])

        strategies = ["vanilla", "top_prob", "top_margin", "caad", "cmad", "mrv"]
        all_results = {}
        main_res = None
        for ci, clues in enumerate(clue_list):
            rng = np.random.default_rng(args.seed + 1000 + ci)
            puzzles, solutions = make_test_puzzles(args.n_test, rng, clues)
            res = evaluate(model, puzzles, solutions, strategies, args.seed + 7,
                           temperature=args.temperature)
            all_results[str(clues)] = res
            if ci == 0:
                main_res = res

            print(f"\n=== 复现结果 (clues={clues}, n={len(puzzles)}) ===")
            log.write(f"\n=== 复现结果 (clues={clues}, n={len(puzzles)}) ===\n")
            for st in strategies:
                line = (f"{st:12s}  exact={res[st]['exact_acc']*100:6.2f}%  "
                        f"cell={res[st]['cell_acc']*100:6.2f}%  "
                        f"({res[st]['n_correct']}/{len(puzzles)})")
                print(line, flush=True)
                log.write(line + "\n")

        # 保存 JSON
        with open(RESULTS_DIR / "accuracy_results.json", "w", encoding="utf-8") as f:
            json.dump({
                "config": vars(args),
                "n_params": nparam,
                "results_by_clues": all_results,
                "paper_reference": {
                    "ARM (w/o ordering)": 9.73,
                    "ARM (with ordering)": 87.18,
                    "MDM (vanilla)": 6.88,
                    "MDM (Top probability)": 18.51,
                    "MDM (Top prob. margin)": 89.49,
                },
            }, f, ensure_ascii=False, indent=2)

        # 主柱状图
        names = ["vanilla", "top_prob", "top_margin", "caad", "cmad", "mrv"]
        zh_names = ["Vanilla\n(random)", "Top-prob", "Top-margin", "CAAD\n(rank)", "CMAD\n(ours)", "MRV\n(ours)"]
        vals = [main_res[s]["exact_acc"] * 100 for s in names]
        colors = ["#999999", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        plt.figure(figsize=(7.5, 5))
        bars = plt.bar(zh_names, vals, color=colors)
        for b, v in zip(bars, vals):
            plt.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}%",
                     ha="center", va="bottom", fontsize=11)
        plt.axhline(6.88, ls="--", lw=1, color="#999999", alpha=0.8)
        plt.axhline(89.49, ls="--", lw=1, color="#2ca02c", alpha=0.8)
        plt.ylabel("Sudoku exact-solve accuracy (%)")
        plt.title(f"Token ordering strategies (clues={clue_list[0]})")
        plt.ylim(0, 108)
        plt.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / "accuracy_comparison.png", dpi=150)
        plt.close()

        # 难度曲线
        if len(clue_list) > 1:
            plt.figure(figsize=(7.5, 5))
            styles = {"vanilla": ("o", "#999999"), "top_prob": ("s", "#ff7f0e"),
                      "top_margin": ("^", "#2ca02c"), "caad": ("D", "#d62728"),
                      "cmad": ("*", "#9467bd"),
                      "mrv": ("x", "#8c564b")}
            for st in strategies:
                ys = [all_results[str(c)][st]["exact_acc"] * 100 for c in clue_list]
                mk, col = styles[st]
                plt.plot(clue_list, ys, marker=mk, color=col, label=st, lw=2)
            plt.gca().invert_xaxis()
            plt.xlabel("Number of clues (fewer → harder)")
            plt.ylabel("Exact-solve accuracy (%)")
            plt.title("Robustness to puzzle difficulty")
            plt.legend()
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(RESULTS_DIR / "difficulty_curve.png", dpi=150)
            plt.close()

        print(f"\n结果已保存到 {RESULTS_DIR}")


if __name__ == "__main__":
    main()
