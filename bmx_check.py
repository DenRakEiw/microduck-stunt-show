"""Gegenprobe zum Backflip: Zeitschritt, freier Fall, Beruehrungen im Flug, Drehung, Landung, Weiterfahrt."""
import json
import math
import sys
from multiprocessing import Pool

import mujoco
import numpy as np

import bmx_land as L

F = json.load(open("assets/bmx/flip.json")); GEO = tuple(F["geo"])


def one(a):
    div, seed = a; R = L.ride(GEO, None, T=.02)[2]; m = R.S.m; m.opt.timestep = .002 / div; st = mujoco.mj_step; log = []

    def step(mm, d, n=1):
        st(mm, d, n * div); mujoco.mj_subtreeVel(mm, d); w = [mm.geom(g).name for c in d.contact for g in c.geom]; log.append((d.time, *d.subtree_com[0], *d.subtree_linvel[0], any(x.startswith(("anlauf", "landung", "floor")) for x in w), any(x.startswith(("anlauf", "landung", "floor")) and not y.startswith("bmx_tire") for c in d.contact for x, y in ((mm.geom(c.geom[0]).name, mm.geom(c.geom[1]).name), (mm.geom(c.geom[1]).name, mm.geom(c.geom[0]).name)))))
    mujoco.mj_step = step; o = R.run(4., L.control(F["p"], R.S), seed); mujoco.mj_step = st; m.opt.timestep = .002; v = L.verdict(o); Z = np.array(log, float); return a, v, Z, o


if __name__ == "__main__":
    J = [(1, None), (2, None), (4, None)] + [(1, 5000 + i) for i in range(60)] + [(2, 6000 + i) for i in range(20)]
    with Pool(15) as p:
        X = p.map(one, J, chunksize=1)
    for a, v, Z, o in X[:3]:
        k = np.where(o[:, 11] > 0)[0][0] * .02 + .02; i = np.where(Z[:, 0] > k)[0][0]; e = i + int(np.argmax(Z[i:, 7] > 0)); g = np.polyfit(Z[i:e, 0], Z[i:e, 6], 1)[0]
        print("Zeitschritt %.4f:" % (.002 / a[0]), "gestanden" if v[0] else "Sturz", "Drehung %.0f Grad, Ende v %.1f m/s Neigung %.0f x %.1f y %.2f" % v[1:], "| Flug %.2f s, Weite %.2f m, Fallbeschleunigung %.2f, nur Reifen am Boden: %s" % (Z[e, 0] - Z[i, 0], Z[e, 1] - Z[i, 1], g, not Z[:, 8].any()))
    print("mit Stoerungen: %d/60 gestanden; halber Zeitschritt: %d/20" % (sum(x[1][0] for x in X[3:63]), sum(x[1][0] for x in X[63:])))
    good = [x for x in X if x[1][0] and x[0][0] == 1]; good.sort(key=lambda x: abs(x[1][3]) + 10 * abs(x[1][5]) + 200 * (1 - x[3][:, 17].min())); print("sauberste Seeds", [(x[0][1], round(math.degrees(math.acos(x[3][60:, 17].min())), 1), round(x[1][5], 2)) for x in good[:8]])
