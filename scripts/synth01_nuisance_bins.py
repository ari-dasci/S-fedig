"""Nuisance sensitivity of synth01 models: P(prediction = shape) per quintile of each randomised nuisance latent
(ID-range images never trained on, tuned round, 5 seeds). Needs results/synth01/latents from synth01_latents.py run."""

import sys

import numpy as np

sys.argv = ["x"]
sys.path.insert(0, "scripts")
import synth01_latents as L  # noqa: E402

d = L.dataset_latents("data/synth01/blender_shapes.npz", "data/synth01_raw/latents.csv")
names = [str(e) for e in d["env_names"]]
# ID-range images never trained on: train holdouts + test_flip + test_neutral (no nuisance shift)
ev = (d["split"] != "train") & (d["env"] != names.index("test_shift"))
print("images", ev.sum())
meths = ["fedig", "vrex", "fedavg", "fedsr"]
res = {}
for m in meths:
    acc = []
    for s in range(5):
        z = np.load(f"results/synth01/latents/{m}_seed{s}.npz")
        k = list(z["steps"]).index(int(z["tuned_round"]))
        pred = (z["margins"][k][: int(z["n_data"])] > 0).astype(int)
        r = {}
        base = np.mean(pred[ev] == d["shape"][ev])
        for n in L.NUISANCES:
            v = d[n][ev]
            q = np.quantile(v, [0, 0.2, 0.4, 0.6, 0.8, 1])
            b = np.clip(np.searchsorted(q, v, side="right") - 1, 0, 4)
            ag = [np.mean(pred[ev][b == i] == d["shape"][ev][b == i]) for i in range(5)]  # follows shape
            sp = [np.mean(pred[ev][b == i]) for i in range(5)]  # predicts sphere
            r[n] = (max(ag) - min(ag), max(sp) - min(sp), ag[0], ag[-1], sp[0], sp[-1])
        # shift env
        sh = d["env"] == names.index("test_shift")
        r["_shift"] = (np.mean(pred[sh] == d["shape"][sh]), np.mean(pred[sh]), base, np.mean(pred[ev]))
        acc.append(r)
    res[m] = {n: np.mean([a[n] for a in acc], 0) for n in acc[0]}
print("\nspread across quintiles of P(prediction = shape), percentage points  [lowest->highest quintile]")
print(f"{'nuisance':13s}" + "".join(f"{m:>22s}" for m in meths))
for n in L.NUISANCES:
    print(f"{n:13s}" + "".join(f"{res[m][n][0] * 100:7.1f} [{res[m][n][2]:.2f}->{res[m][n][3]:.2f}]" for m in meths))
print("\nspread of P(predict sphere) across quintiles, pp  [lowest->highest]")
for n in L.NUISANCES:
    print(f"{n:13s}" + "".join(f"{res[m][n][1] * 100:7.1f} [{res[m][n][4]:.2f}->{res[m][n][5]:.2f}]" for m in meths))
print("\nP(pred=shape) ID / test_shift ; P(pred sphere) ID / test_shift")
for m in meths:
    a = res[m]["_shift"]
    print(f"{m:7s} {a[2]:.2f} / {a[0]:.2f} ; {a[3]:.2f} / {a[1]:.2f}")
print("\nlight_energy / bg_jitter quintiles: P(pred=shape), mean over seeds")
for n in ("light_energy", "bg_jitter", "light_az"):
    v = d[n][ev]
    q = np.quantile(v, [0, 0.2, 0.4, 0.6, 0.8, 1])
    b = np.clip(np.searchsorted(q, v, side="right") - 1, 0, 4)
    print(n, "bins", np.round(q, 2))
    for m in meths:
        rows = []
        for s in range(5):
            z = np.load(f"results/synth01/latents/{m}_seed{s}.npz")
            k = list(z["steps"]).index(int(z["tuned_round"]))
            pred = (z["margins"][k][: int(z["n_data"])] > 0).astype(int)[ev]
            rows.append([np.mean(pred[b == i] == d["shape"][ev][b == i]) for i in range(5)])
        print(f"  {m:7s}", np.round(np.mean(rows, 0), 3), "seed sd", np.round(np.std(rows, 0).mean(), 3))
