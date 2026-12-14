"""E 판정 (EXTENSION_RESULTS.md 10.3절 기준): 시드마다 ① best 끝 치기 비율 < 0.15 ② base >= 17 ③ Lazy >= 13."""
import json, glob, os
import numpy as np
D = "project2/results/hackatari/diag_ckpt"
def edge(r):
    S = np.array(r.get("segs") or [], float)
    if not len(S): return float("nan")
    h = S[:, 4] == 1; off = S[h, 2] - S[h, 3]
    return float((off >= 14).mean())
print("== E 판정 ==")
for s in (0, 16, 32):
    f = f"{D}/e12_E_seed{s}.jsonl"
    if not os.path.exists(f): print(f"E seed{s}: 결과 없음"); continue
    R = {json.loads(l)["cond"]: json.loads(l) for l in open(f)}
    b, z = R.get("base"), R.get("Lazy")
    eb, sb, sz = edge(b), np.mean(b["scores"]), np.mean(z["scores"])
    ok = [eb < 0.15, sb >= 17, sz >= 13]
    print(f"E seed{s}: 끝치기 {eb:.2f} {'O' if ok[0] else 'X'} | base {sb:.2f} {'O' if ok[1] else 'X'} | Lazy {sz:.2f} {'O' if ok[2] else 'X'}")
    fc = f"{D}/e12c_E_seed{s}.jsonl"
    if os.path.exists(fc):
        pts = sorted((float(json.loads(l)["ckpt"]), edge(json.loads(l)), np.mean(json.loads(l)["scores"])) for l in open(fc))
        print("   체크포인트 끝치기/base: " + "  ".join(f"{c:g}M {e:.2f}/{sc:.1f}" for c, e, sc in pts))
