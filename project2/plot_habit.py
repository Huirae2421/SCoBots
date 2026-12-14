"""
plot_habit.py — 최종 보고서 그림 (추가 확장 실험과 점수 비교)

  fig3_scores_AB.png      : 그림 3. 환경 변경에 따른 A, B의 점수 (재현, 값은 results/hackatari/hackatari_eval.md)
  fig5_offset.png         : 그림 5. base 게임에서 받아친 위치 (습관 유무별 오프셋 분포, 모델별 끝 치기 비율)
  fig6_edge_training.png  : 그림 6. 학습 중 끝 치기 비율 (B·D·D2 9개 실행)
  fig7_scores_agents.png  : 그림 7. 에이전트별 base / LazyEnemy 점수 (B·C·D·D2: e3, E: e12)
막대 = 3시드 평균, 세로선 = 시드별 최소~최대.

실행 (저장소 루트):  python project2/plot_habit.py      → project2/results/hackatari/habit/figs/
"""
import json, glob, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
R = "project2/results/hackatari"
OUT = f"{R}/habit/figs/"; os.makedirs(OUT, exist_ok=True)
HB, NO, GR = "#c0392b", "#2f6eb5", "#9ca3af"
HABIT = {("D", 32), ("D2", 0), ("D2", 16), ("B", 16), ("B", 32), ("C", 16), ("C", 32)}
EK = dict(ecolor="#333333", elinewidth=0.8, capsize=2.5, capthick=0.8, zorder=3)
lines = lambda f: [json.loads(l) for l in open(f)]

def offs(r):
    S = np.array(r.get("segs") or [], float); h = S[:, 4] == 1
    return S[h, 2] - S[h, 3]

def rng(v):
    m = np.mean(v); return m, [[m - min(v)], [max(v) - m]]

# ---- 그림 3: 재현 (A·B × base/NoEnemy/LazyEnemy, 20판, 평가 시드 84)
envs = ["base", "NoEnemy", "LazyEnemy"]
A = [[17.10, 16.20, 19.40], [-21.00, -21.00, -21.00], [-21.00, -20.35, -20.15]]
Bv = [[17.80, 19.35, 19.40], [17.80, 19.35, 19.40], [17.15, 2.40, 5.40]]
fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=300); x = np.arange(3); w = 0.36
for off, data, col, lab in ((-w / 2, A, "#9aa5b1", "A (all objects)"), (w / 2, Bv, "#2f6db5", "B (enemy removed)")):
    for i, d in enumerate(data):
        m, e = rng(d)
        ax.bar(x[i] + off, m, w, color=col, label=lab if i == 0 else None, zorder=2)
        ax.errorbar(x[i] + off, m, yerr=e, fmt="none", **EK)
        if m >= 0: ax.text(x[i] + off, max(d) + 1.0, "%.2f" % m, ha="center", fontsize=6.5)
        else: ax.text(x[i] + off, m / 2, "%.2f" % m, ha="center", va="center", fontsize=6.5, color="white")
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(x); ax.set_xticklabels(envs); ax.set_ylabel("Score (20 episodes)"); ax.set_ylim(-23, 23)
ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
ax.grid(axis="y", alpha=0.3, zorder=0)
fig.tight_layout(); fig.savefig(OUT + "fig3_scores_AB.png"); plt.close(fig)

# ---- 그림 5: 받아친 위치 (best 12개, base, 평가 시드 84, 10판)
best = {}
for f in sorted(glob.glob(f"{R}/diag_ckpt/e4_*_seed*.jsonl")) + sorted(glob.glob(f"{R}/diag_ckpt/e3_D*_seed*.jsonl")):
    for r in lines(f):
        if r["cond"] == "base" and r["ckpt"] == "best": best[(r["agent"], r["seed"])] = offs(r)
assert len(best) == 12
fig, (a, b) = plt.subplots(1, 2, figsize=(6, 3), gridspec_kw={"width_ratios": [1.2, 1]}, dpi=300)
bins = np.arange(-20, 23, 2)
for grp, col, lab in ((False, NO, "no habit (5 agents)"), (True, HB, "habit (7 agents)")):
    xs = np.concatenate([v for k, v in best.items() if (k in HABIT) == grp])
    h, _ = np.histogram(np.clip(xs, -20, 21.9), bins=bins); h = h / len(xs)
    a.bar(bins[:-1] + 1 + (0.45 if grp else -0.45), h, width=0.85, color=col, label=lab, zorder=3)
a.axvspan(14, 22, color="#999999", alpha=0.12, zorder=1); a.text(18, 0.245, "edge hit\n(>= 14)", ha="center", va="top", fontsize=7)
a.set_ylim(0, 0.25); a.set_xlabel("Offset at return (ball y - paddle y)"); a.set_ylabel("Share of returned balls")
a.grid(axis="y", color="#e5e5e5", zorder=0); a.legend(frameon=False, loc="upper left", fontsize=7)
order = sorted(best, key=lambda k: (best[k] >= 14).mean())
nm = lambda k: f"{k[0]}{k[1]}" if k[0] != "D2" else f"D2-{k[1]}"
vals = [(best[k] >= 14).mean() for k in order]; y = np.arange(len(order))
b.barh(y, vals, color=[HB if k in HABIT else NO for k in order], height=0.7, zorder=3)
for yi, v in zip(y, vals): b.text(v + 0.01, yi, f"{v:.0%}", va="center", fontsize=7)
b.set_yticks(y); b.set_yticklabels([nm(k) for k in order], fontsize=7); b.set_xlim(0, 0.72)
b.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); b.set_xlabel("Edge-hit ratio (offset >= 14)")
b.grid(axis="x", color="#e5e5e5", zorder=0)
fig.tight_layout(); fig.savefig(OUT + "fig5_offset.png"); plt.close(fig)

# ---- 그림 6: 학습 중 끝 치기 비율 (base, 10판)
fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300)
for f in sorted(glob.glob(f"{R}/habit/ckpt_*_seed*.jsonl")):
    rs = [r for r in lines(f) if r["ckpt"] != "best"]
    pts = sorted((float(r["ckpt"]), (offs(r) >= 14).mean()) for r in rs)
    k = (rs[0]["agent"], rs[0]["seed"])
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=HB if k in HABIT else NO, lw=1, marker="o", ms=2, zorder=3)
ax.axvspan(1.5, 4.5, color="#999999", alpha=0.12, zorder=0)
ax.set_xlim(0.5, 20.5); ax.set_ylim(0, 0.72); ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20])
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_xlabel("Training steps (M)"); ax.set_ylabel("Edge-hit ratio"); ax.grid(axis="y", color="#e5e5e5", zorder=0)
ax.legend(handles=[Line2D([], [], color=HB, lw=1, marker="o", ms=2, label="habit (5 runs)"),
                   Line2D([], [], color=NO, lw=1, marker="o", ms=2, label="no habit (4 runs)")],
          frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.15))
fig.tight_layout(); fig.savefig(OUT + "fig6_edge_training.png"); plt.close(fig)

# ---- 그림 7: 에이전트별 base / LazyEnemy (best, 평가 시드 84, 20판)
D = {}
for ag in ("B", "C", "D", "D2", "E"):
    tag = "e12" if ag == "E" else "e3"
    bs, lz = [], []
    for s in (0, 16, 32):
        C = {r["cond"]: r for r in lines(f"{R}/diag_ckpt/{tag}_{ag}_seed{s}.jsonl") if r["ckpt"] == "best"}
        bs.append(np.mean(C["base"]["scores"])); lz.append(np.mean(C["Lazy"]["scores"]))
    D[ag] = (bs, lz)
    print(ag, "base", [f"{v:.2f}" for v in bs], "Lazy", [f"{v:.2f}" for v in lz], f"Lazy 평균 {np.mean(lz):.2f}")
fig, ax = plt.subplots(figsize=(3.4, 2.4), dpi=300); x = np.arange(5); w = 0.36
for i, (k, (bs, lz)) in enumerate(D.items()):
    for off, v, c in ((-w / 2, bs, GR), (w / 2, lz, NO)):
        m, e = rng(v)
        ax.bar(i + off, m, width=w, color=c, zorder=2)
        ax.errorbar(i + off, m, yerr=e, fmt="none", **EK)
ax.set_xticks(x); ax.set_xticklabels(list(D)); ax.set_ylim(0, 22.5); ax.set_ylabel("Score (20 episodes)")
ax.grid(axis="y", color="#e5e5e5", zorder=0)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GR), plt.Rectangle((0, 0), 1, 1, color=NO)], labels=["base", "LazyEnemy"],
          frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.13))
fig.tight_layout(); fig.savefig(OUT + "fig7_scores_agents.png"); plt.close(fig)
print("saved:", OUT)
