"""Prueft den Lauf aus dem Video: freier Fall, Beruehrungen in der Luft, Drehung, Eindringtiefe, Stoerversuche.

    python circus_check.py flight (vorher circus_video.py --sim solo und duo)        |  python circus_check.py noise VON BIS
"""
import pickle
import sys

import mujoco
import numpy as np

import circus_run as R
import circus_show as S

if sys.argv[1] == "noise":
    a, b = int(sys.argv[2]), int(sys.argv[3]); r = [S.play("duo", noise=i)[1] for i in range(a, b)]; print(f"Stoerung {a}..{b - 1}: beide im Korb", sum(all(l["in"] for l in e["lanes"]) for e in r), "/", len(r), "| fremde Beruehrungen", sum(e["touch"] for e in r), "| kleinster Abstand %.2f m" % min(e["near"] for e in r)); sys.exit()
for mode in ("solo", "duo"):
    with open(f"renders/circus/{mode}.pkl", "rb") as f:
        e = pickle.load(f)
    m, _ = S.bare(mode, e["h"]); d = mujoco.MjData(m); Q = e["Q"]
    for i, k in enumerate("ab"):
        l = e["lanes"][i]
        if l["tin"] is None:
            continue
        tb = m.body(k + "_F_trunk_base").id; duck = {b for b in range(m.nbody) if m.body_rootid[b] == m.body_rootid[tb]}; Z, X, N, rot, pen = [], [], 0, 0., 0.; A = range(int((l["tout"] + .06) / R.DT), int((l["tin"] - .04) / R.DT)); old = None
        for n in range(int(l["ts"] / R.DT), len(Q)):
            d.qpos[:] = Q[n]; mujoco.mj_forward(m, d); c = d.subtree_com[tb]; ax = d.xmat[tb].reshape(3, 3)[:, 0]; w = np.arctan2(ax[2], ax[0]); hit = [d.contact[j].dist for j in range(d.ncon) if len({int(m.geom_bodyid[g]) for g in d.contact[j].geom} & duck) == 1]
            if n in A:
                Z.append(c[2]); X.append(c[0]); N += len(hit)
            if n < int(l["tin"] / R.DT) and old is not None:
                rot += (w - old + np.pi) % (2 * np.pi) - np.pi
            old = w; pen = min([pen] + hit)
        t = np.arange(len(Z)) * R.DT; print(f"{mode} Ente {k}: Fall {2 * np.polyfit(t, Z, 2)[0]:.2f} m/s2, quer {2 * np.polyfit(t, X, 2)[0]:.2f}, Beruehrungen im Flug {N}, Rumpfdrehung {abs(np.degrees(rot)):.0f} Grad, Flug {l['tin'] - l['tout']:.2f} s, tiefstes Eindringen {-1000 * pen:.0f} mm")
