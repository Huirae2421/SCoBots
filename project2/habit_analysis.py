"""
habit_analysis.py — 추가 확장 실험(E12) 분석: 습관 유무에 따른 행동 비교, 끝 치기 공 막기 판정, E 확인

입력 (저장소에 커밋된 원자료)
  results/hackatari/diag_ckpt/e4_{B,C}_seed*.jsonl, e3_{D,D2}_seed*.jsonl : best 12개 base 평가 (평가 시드 84, 10판)
  results/hackatari/diag_ckpt/e12_E_seed*.jsonl                           : E best (평가 시드 84, 20판)
  results/hackatari/habit/block_*.jsonl   : 막기 시험 (base / BlockEdge / BlockRand, 20판)
  results/hackatari/habit/block50_*.jsonl : 습관 없는 5개에 무작위 50% 막기 (20판)
  results/hackatari/habit/pair_B_*.jsonl  : B 3시드 base 10판, 받아친 위치와 적 결과를 공마다 짝지은 기록
  results/hackatari/habit/ckpt_*.jsonl    : B·D·D2 체크포인트별 base 기록 (e1·sel 원자료에서 base만 뽑음)
출력: results/hackatari/habit/habit_summary.md

실행 (저장소 루트):  python project2/habit_analysis.py
"""
import json, glob, os
import numpy as np

R = "project2/results/hackatari"
H = f"{R}/habit"
HABIT = {("B", 16), ("B", 32), ("C", 16), ("C", 32), ("D", 32), ("D2", 0), ("D2", 16)}  # Ⅳ장(8.3절) 득점용 공 습관
EDGE = 14            # 끝 치기: 받아친 오프셋 14 이상 (패들 아래쪽 끝 부근)
UPPER = -1           # 참고: 위쪽 끝 부근 (오프셋 -1 이하)
out = []
w = out.append
nm = lambda a, s: f"{a}{s}" if a != "D2" else f"D2-{s}"

def lines(f):
    return [json.loads(l) for l in open(f)]

def hits(r):
    """받아친 공: (오프셋, 들어온 공 |dx|, |dy|, 받아친 높이 공 y)"""
    S = np.array(r["segs"], float); h = S[:, 4] == 1
    return S[h, 2] - S[h, 3], S, h

def best12():
    B = {}
    for f in sorted(glob.glob(f"{R}/diag_ckpt/e4_*_seed*.jsonl")) + sorted(glob.glob(f"{R}/diag_ckpt/e3_D*_seed*.jsonl")):
        for r in lines(f):
            if r["cond"] == "base" and r["ckpt"] == "best":
                B[(r["agent"], r["seed"])] = r
    assert len(B) == 12, len(B)
    return B

B = best12()
w("# 추가 확장 실험(E12) 분석 결과\n")
w("자동 생성: `python project2/habit_analysis.py`. 습관 = Ⅳ장(EXTENSION_RESULTS 8.3절)의 득점용 공 습관 7개.\n")

# ---- 1. 행동 지표 8개 (보고서 표 10)
F = {}
for k, r in B.items():
    off, S, h = hits(r)
    E = np.array(r["esegs"], float)
    F[k] = {
        "들어오는 공의 가로 속도 (|dx| 최빈값 평균)": S[h, 0].mean(),
        "들어오는 공의 세로 속도 (|dy| 최빈값 평균)": S[h, 1].mean(),
        "받아친 높이 (공 y, RAM)": S[h, 2].mean(),
        "필드 아래쪽 절반에서 받아친 비율 (공 y >= 128)": (S[h, 2] >= 128).mean(),
        "내가 받아낸 비율": h.mean(),
        "한 판에 받아친 공 수": h.sum() / r["episodes"],
        "오프셋 평균": off.mean(),
        "끝 치기 비율 (오프셋 14 이상)": (off >= EDGE).mean(),
    }
w("\n## 1. 습관 유무에 따른 행동 지표 (best 12개, base, 평가 시드 84, 10판) — 보고서 표 10\n")
w("| 지표 | 습관 있음 (7개) | 습관 없음 (5개) | 두 무리 |\n|---|---|---|---|")
for key in next(iter(F.values())):
    a = [F[k][key] for k in F if k in HABIT]; b = [F[k][key] for k in F if k not in HABIT]
    sep = max(a) < min(b) or min(a) > max(b)
    w(f"| {key} | {min(a):.2f}~{max(a):.2f} | {min(b):.2f}~{max(b):.2f} | {'나뉨' if sep else '겹침'} |")

# ---- 2. 모델별 받아친 위치
w("\n## 2. 모델별 받아친 위치 (같은 기록) — 보고서 그림 5\n")
w("오프셋 = 받아치기 직전 스텝의 (공 y − 내 패들 y). OCAtari 좌표로 환산하면 약 −3이 패들 위쪽 끝, 약 6.5가 가운데, 약 16이 아래쪽 끝이다.\n")
w("| 모델 | 습관 | 가장 많은 오프셋 | 평균 | 끝 치기(≥14) | 위쪽 끝 부근(≤−1) | −14 이하 |\n|---|---|---|---|---|---|---|")
EDGE_SHARE = {}
for k in sorted(B, key=lambda k: (k[0], k[1])):
    off, _, _ = hits(B[k]); v, c = np.unique(np.round(off), return_counts=True)
    EDGE_SHARE[k] = (off >= EDGE).mean()
    w(f"| {nm(*k)} | {'있음' if k in HABIT else '없음'} | {v[c.argmax()]:.0f} | {off.mean():.1f} | {(off >= EDGE).mean():.2f} | {(off <= UPPER).mean():.2f} | {(off <= -14).mean():.3f} |")

# ---- 3. 끝 치기 공의 결과 (B 3시드, 공마다 짝지은 기록)
w("\n## 3. 끝 치기 공을 base 적이 받아낸 비율 (B 3시드, base, 10판) — 보고서 Ⅴ.1 (4)\n")
w("| 모델 | 받아친 공 수 | 끝 치기 비율 | 적이 받아낸 비율: 끝 치기 공 | 나머지 공 |\n|---|---|---|---|---|")
for f in sorted(glob.glob(f"{H}/pair_B_seed*.jsonl")):
    for r in lines(f):
        E = np.array(r["esegs"], float); E = E[E[:, 4] != -999]
        e = E[:, 4] >= EDGE
        w(f"| B{r['seed']} | {len(E)} | {e.mean():.2f} | {E[e, 5].mean():.2f} (n={e.sum()}) | {E[~e, 5].mean():.2f} |")

# ---- 4. 막기 시험 (보고서 표 11)
w("\n## 4. 끝 치기 공 막기 시험 (best 12개, base, 평가 시드 84, 20판) — 보고서 표 11\n")
w("판정 기준(실행 전 고정): 막기 동작 확인(막기 대상 공을 적이 0.9 이상 받아냄) 후, 끝 치기 막기가 base보다 5점 이상, 무작위 막기보다 3점 이상 낮으면 '끝 치기에 기댐'.")
w("무작위 막기 확률 = 그 모델의 끝 치기 비율(2절 값).\n")
w("| 모델 | 습관 | 끝 치기 비율 | base | 무작위 막기 | 끝 치기 막기 | 끝 치기 − base | 끝 치기 − 무작위 | 막기 대상 적 받기 | 판정 |\n|---|---|---|---|---|---|---|---|---|---|")
drops = {}
for a in ("B", "C", "D", "D2"):
    for s in (0, 16, 32):
        C = {r["cond"]: r for r in lines(f"{H}/block_{a}_seed{s}.jsonl")}
        sc = {c: np.mean(C[c]["scores"]) for c in C}
        E = np.array(C["BlockEdge"]["esegs"], float); E = E[E[:, 4] != -999]
        mech = E[E[:, 4] >= EDGE, 5].mean()
        d1, d2 = sc["BlockEdge"] - sc["base"], sc["BlockEdge"] - sc["BlockRand"]
        ok = "판정 불가" if mech < 0.9 else ("끝 치기에 기댐" if d1 <= -5 and d2 <= -3 else "기대지 않음")
        drops[(a, s)] = sc["base"] - sc["BlockRand"]
        w(f"| {nm(a, s)} | {'있음' if (a, s) in HABIT else '없음'} | {EDGE_SHARE[(a, s)]:.2f} | {sc['base']:.2f} | {sc['BlockRand']:.2f} | {sc['BlockEdge']:.2f} | {d1:+.2f} | {d2:+.2f} | {mech:.2f} | {ok} |")
hb = [v for k, v in drops.items() if k in HABIT]
w(f"\n습관 7개의 무작위 막기 하락: {min(hb):.2f}~{max(hb):.2f}점")

# ---- 5. 습관 없는 5개에 무작위 50% 막기
w("\n## 5. 습관 없는 5개에 무작위 50% 막기 (20판) — 대조 확인\n")
w("| 모델 | base | 무작위 50% 막기 | 하락 |\n|---|---|---|---|")
for f in sorted(glob.glob(f"{H}/block50_*_seed*.jsonl")):
    r = lines(f)[0]; a, s = r["agent"], r["seed"]
    base = np.mean({q["cond"]: q for q in lines(f"{H}/block_{a}_seed{s}.jsonl")}["base"]["scores"])
    w(f"| {nm(a, s)} | {base:.2f} | {np.mean(r['scores']):.2f} | {base - np.mean(r['scores']):.2f} |")

# ---- 6. 위쪽 끝 / 아래쪽 끝, 필드 위치별 (참고)
w("\n## 6. (참고) 받아친 위치 × 필드 위치별 적 받기 비율 (막기 시험 base 기록 합산)\n")
w("| 무리 | 위쪽 끝(≤−1) · 필드 위쪽 | 위쪽 끝 · 필드 아래쪽 | 아래쪽 끝(≥14) · 필드 위쪽 | 아래쪽 끝 · 필드 아래쪽 | 가운데(0~13) |\n|---|---|---|---|---|---|")
for grp in (True, False):
    Es = []
    for a in ("B", "C", "D", "D2"):
        for s in (0, 16, 32):
            if ((a, s) in HABIT) != grp: continue
            r = {q["cond"]: q for q in lines(f"{H}/block_{a}_seed{s}.jsonl")}["base"]
            E = np.array(r["esegs"], float); Es.append(E[E[:, 4] != -999])
    E = np.concatenate(Es); off, c, top = E[:, 4], E[:, 5], E[:, 3] < 128
    cell = lambda m: f"{c[m].mean():.2f} (n={m.sum()})"
    w(f"| {'습관 7개' if grp else '습관 없음 5개'} | {cell((off <= UPPER) & top)} | {cell((off <= UPPER) & ~top)} | {cell((off >= EDGE) & top)} | {cell((off >= EDGE) & ~top)} | {cell((off >= 0) & (off < EDGE))} |")

# ---- 7. 학습 중 끝 치기 비율 (보고서 그림 6)
w("\n## 7. 학습 중 끝 치기 비율 (base, 10판; 평가 시드 B 84 / D·D2 42) — 보고서 그림 6\n")
w("| 실행 | 습관 | 1M | 2M | 3M | 4M | 5M | 10M | 20M |\n|---|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(f"{H}/ckpt_*_seed*.jsonl")):
    rs = [r for r in lines(f) if r["ckpt"] != "best"]
    pts = {float(r["ckpt"]): (hits(r)[0] >= EDGE).mean() for r in rs}
    a, s = rs[0]["agent"], rs[0]["seed"]
    w(f"| {nm(a, s)} | {'있음' if (a, s) in HABIT else '없음'} | " + " | ".join(f"{pts[c]:.2f}" if c in pts else "-" for c in (1, 2, 3, 4, 5, 10, 20)) + " |")

# ---- 8. E
w("\n## 8. 에이전트 E (best, base, 평가 시드 84, 20판) — 보고서 표 12\n")
w("| 시드 | 가장 많은 오프셋 | 평균 | 끝 치기(≥14) | 10~14 | 위쪽 끝 부근(≤−1) | base | LazyEnemy |\n|---|---|---|---|---|---|---|---|")
for s in (0, 16, 32):
    C = {r["cond"]: r for r in lines(f"{R}/diag_ckpt/e12_E_seed{s}.jsonl")}
    off, _, _ = hits(C["base"]); v, c = np.unique(np.round(off), return_counts=True)
    w(f"| {s} | {v[c.argmax()]:.0f} | {off.mean():.1f} | {(off >= EDGE).mean():.2f} | {((off >= 10) & (off < 14)).mean():.2f} | {(off <= UPPER).mean():.2f} | {np.mean(C['base']['scores']):.2f} | {np.mean(C['Lazy']['scores']):.2f} |")

open(f"{H}/habit_summary.md", "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
