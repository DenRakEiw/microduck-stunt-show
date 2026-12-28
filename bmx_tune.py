"""Lenkregler fuer verschiedene Tempi per CPU-Suche: Kopfwinkel aus Kippwinkel, Kipprate, Lenkung, Gierrate, Richtung, Spur."""
import json
import math
import sys
from multiprocessing import Pool

import mujoco
import numpy as np

import bmx_ride as B

S = None; SC = np.array([1., .15, 1., .05, .1, .3, .3])


def feats(S):
    s = S.state(); d = S.d; X = d.xmat[S.id[""]].reshape(3, 3); w = X @ d.qvel[S.vb + 3:S.vb + 6]
    return s, np.array([s["roll"], s["rate"], s["steer"], d.qvel[S.m.joint("bmx_steer").dofadr[0]], w[2], s["yaw"], s["pos"][1]])


def trial(a):
    global S
    k, v, push, seed = a; S = S or B.Sim(); S.m.opt.integrator = 3; S.reset(v); d, m = S.d, S.m; r = np.random.default_rng(seed); p = push * r.choice([-1, 1]); c = 0.
    for j in (S.vb, m.jnt_dofadr[S.trunk]):
        d.qvel[j + 3] += p; d.qvel[j + 1] -= p * d.qpos[(S.jb if j == S.vb else S.a) + 2]
    for i in range(150):
        s, f = feats(S)
        if abs(s["roll"]) > .7:
            return 100 + (150 - i)
        c += 20 * s["roll"] ** 2 + 2 * s["pos"][1] ** 2 + s["yaw"] ** 2; f = f + r.normal(0, [.005, .03, .003, .05, .03, .005, .003]); d.ctrl[S.act["head_yaw"]] = np.clip((k * SC) @ f, -.7, .7); mujoco.mj_step(m, d, 10)
    return c


def search(v, pool, gens=22, lam=22, seed=0):
    n = 7; r = np.random.default_rng(seed); x = np.array([4 / v ** 2, 2 / v ** 2 / .15, 0, 0, 0, -.3, -.3]); C = np.eye(n) * .5; sig = .6; mu = lam // 2; w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); best = (1e9, x)
    for g in range(gens):                                                               # einfache CMA (Rang-mu)
        L = np.linalg.cholesky(C + 1e-9 * np.eye(n)); Y = (L @ r.normal(size=(n, lam))).T; X = x + sig * Y; J = [(k, v, p, 10 * g + q) for k in X for q, p in enumerate((.3, .8, 1.2))]; F = np.array(pool.map(trial, J, chunksize=3)).reshape(lam, 3).sum(1); o = np.argsort(F)[:mu]; x = x + sig * (w @ Y[o]); C = .75 * C + .25 * sum(a * np.outer(y, y) for a, y in zip(w, Y[o])); sig *= .97
        if F[o[0]] < best[0]:
            best = (F[o[0]], X[o[0]])
    return x


if __name__ == "__main__":
    v = float(sys.argv[1])
    with Pool(5) as p:
        k = search(v, p); T = {q: "%d/10" % sum(c < 100 for c in p.map(trial, [(k, v, q, 9000 + i) for i in range(10)])) for q in (0., .3, .8, 1.5)}
    print("v", v, "k", np.round(k, 3).tolist(), "steht 3 s nach Stoss:", T); json.dump(k.tolist(), open(f"renders/bmx/k_{v}.json", "w"))
