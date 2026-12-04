#!/usr/bin/env python3
"""Paired scene-cluster CI between two lite_fused_perscene npz files (ok-grids per scene, columns = w grid).
usage: pairwise_lite.py A.npz B.npz   -> A − B for acoustic (w=1 column) and fused at B's macro-best w."""
import sys, numpy as np
A, B = (dict(np.load(p)) for p in sys.argv[1:3]); scenes = sorted(set(A) & set(B)); rng = np.random.default_rng(0)
def ci(d): b = d[rng.integers(0, len(d), (20000, len(d)))].mean(1); return float(np.quantile(b, .025)), float(np.quantile(b, .975))
jB = int(np.argmax(np.mean([B[s].mean(0) for s in scenes], 0))); W = np.round(np.arange(0, 1.0001, 0.05), 2)
da = np.array([A[s][:, -1].mean() - B[s][:, -1].mean() for s in scenes]); df = np.array([A[s][:, jB].mean() - B[s][:, jB].mean() for s in scenes])
print(f"scenes {len(scenes)} | acoustic Δ {da.mean()*100:+.2f} [{ci(da)[0]*100:+.2f},{ci(da)[1]*100:+.2f}] improved {(da>0).sum()}/{len(da)} | fused@B-best-w={W[jB]} Δ {df.mean()*100:+.2f} [{ci(df)[0]*100:+.2f},{ci(df)[1]*100:+.2f}] improved {(df>0).sum()}/{len(df)}")
