"""Einfacher Balance-Regler fuer die Schanze (kein neuronales Netz).

Haltung (Huefte/Knie/Knoechel/Nacken) als Stuetzstellen entlang der Bahn plus
Rueckfuehrung von Neigungsfehler und Drehrate. Die Parameter sucht eine kleine
CMA-ES auf der CPU. Zweck: zeigen, dass der Stunt physikalisch fahrbar ist,
und eine Referenz fuer spaeteres Training liefern.

    python stunt_reflex.py --gens 80 --workers 8 --out renders/stunt/reflex.npz
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import time

import mujoco
import numpy as np

import stunt_track as S

CTRL_DT = 0.02
JN = ("hip_pitch", "knee", "ankle")
NK = 10
NP = NK * 5 + 14        # Stuetzstellen (Huefte, Knie, Knoechel, Nacken, Soll-Neigung) + 3x4 Verstaerkungen
                        # (Anlauf, Luft, Landung) + 2 fuer die Seitenbalance
SCALE = np.concatenate([np.full(NK * 3, 0.35), np.full(NK, 0.3), np.full(NK, 0.15), np.full(12, 0.6), np.full(2, 0.3)])
_W = {}


def setup(tr=None):
    try:                        # Suche soll andere Arbeit am Rechner nicht stoeren
        import psutil
        psutil.Process().nice(getattr(psutil, 'BELOW_NORMAL_PRIORITY_CLASS', 10))
    except Exception:
        pass
    tr = tr or S.Track()
    m = S.bare_spec(tr).compile()
    a, b = tr.inrun_profile(), tr.landing_profile()
    act = {m.actuator(i).name: i for i in range(m.nu)}
    x0 = tr.start_x
    knots = np.array([x0, x0 * .7, x0 * .4, x0 * .15, 0.0, 0.45, 0.8, 1.15, 1.5, b[-2][0] + 0.5])
    wheels = set(S.wheel_geoms(m))
    for g in range(m.ngeom):    # nur Raeder kollidieren: schneller, Sturz wird ueber Hoehe/Neigung erkannt
        if m.geom_bodyid[g] and g not in wheels:
            m.geom_contype[g] = m.geom_conaffinity[g] = 0
    _W.update(tr=tr, m=m, a=a, b=b, act=act, knots=knots, trunk=m.body("trunk_base").id)
    return m


def slope(x):
    a, b = _W["a"], _W["b"]
    def s(p, x):
        i = int(np.clip(np.searchsorted(p[:, 0], x) - 1, 0, len(p) - 2))
        return math.atan2(p[i + 1][1] - p[i][1], p[i + 1][0] - p[i][0])
    if x <= 0:
        return s(a, x)
    if x >= b[0][0]:
        return s(b, x)
    t = x / b[0][0]
    return (1 - t) * s(a, -1e-3) + t * s(b, b[0][0] + 1e-3)


def rollout(p, vx=0.6, yaw=0.0, dy=0.0, seconds=3.6, record=False):
    m, tr, act, kn = _W["m"], _W["tr"], _W["act"], _W["knots"]
    p = np.asarray(p) * SCALE
    K = p[:NK * 5].reshape(5, NK)
    G = p[NK * 5:]
    d = S.make_data(m, tr)
    d.qpos[1] += dy
    d.qpos[3:7] = S.arena.qmul(S.arena.qz(yaw), d.qpos[3:7])
    a0 = slope(d.qpos[0])
    d.qvel[0], d.qvel[2] = vx * math.cos(a0), vx * math.sin(a0)
    u0 = d.ctrl.copy()
    sub = int(round(CTRL_DT / m.opt.timestep))
    n = int(seconds / CTRL_DT)
    x_end = tr.landing_profile()[-1][0] - 0.25
    Q, cost, best = [], 0.0, d.qpos[0]
    x0 = d.qpos[0]
    alive = True
    for k in range(n):
        R = d.xmat[_W["trunk"]].reshape(3, 3)
        x = d.qpos[0]
        nose = math.atan2(R[2, 0], math.hypot(R[0, 0], R[1, 0]))    # + = Nase hoch
        air = 1.0 if 0.02 < x < tr.gap - 0.02 else 0.0
        h = [np.interp(x, kn, K[i]) for i in range(5)]
        err = nose - slope(x) - h[4]
        rate = -d.qvel[4]
        g = G[4:8] if air else (G[:4] if x < 0.1 else G[8:12])
        dh = h[0] + g[0] * err + 0.15 * g[1] * rate
        da = h[2] + g[2] * err + 0.15 * g[3] * rate
        u = u0.copy()
        for i, v in zip(JN, (dh, h[1], da)):
            v = float(np.clip(v, -1.2, 1.2))
            u[act["left_" + i]] += v
            u[act["right_" + i]] -= v
        roll = math.atan2(R[2, 1], R[2, 2])                     # + = rechte Seite tief
        dr = float(np.clip(G[12] * roll + 0.15 * G[13] * d.qvel[3], -0.3, 0.3))
        u[act["left_hip_roll"]] += dr
        u[act["right_hip_roll"]] += dr
        u[act["neck_pitch"]] += h[3]
        d.ctrl[:] = u
        for _ in range(sub):
            mujoco.mj_step(m, d)
        if record:
            Q.append(d.qpos.copy())
        up = R[2, 2] * math.cos(slope(x)) + R[2, 0] * math.sin(slope(x))
        cost += (min(abs(err), 1.0) + 0.05 * min(abs(rate), 8)) * CTRL_DT
        ground = np.interp(x, _W["a"][:, 0], _W["a"][:, 1]) if x <= 0 else np.interp(x, _W["b"][:, 0], _W["b"][:, 1])
        h0 = d.qpos[2] - ground
        best = max(best, d.qpos[0])
        if up < 0.45 or h0 < 0.055 or abs(d.qpos[1]) > 0.3:
            alive = False
            break
        if x > x_end:
            break
    score = (min(best, x_end) - x0) - 0.15 * cost + (1.0 if alive and best > x_end else 0.0)
    if alive and best > x_end:      # am Ende aufrecht und ruhig
        score += 0.5 * math.exp(-4 * abs(nose)) + 0.3 * math.exp(-abs(rate))
    out = dict(score=score, x=best, ok=alive and best > x_end, t=(k + 1) * CTRL_DT)
    if record:
        out["Q"] = np.array(Q)
    return out


CASES = ((0.0, 0.0, 0.0), (0.1, 0.01, 0.0), (0.05, -0.01, 0.01))


def fitness_nominal(p):
    """Nur die Standardfahrt: schneller, zeigt die Machbarkeit."""
    return -rollout(p, *CASES[0])["score"] + 0.001 * float(np.sum(np.square(p)))


def fitness(p):
    r = [rollout(p, *c)["score"] for c in CASES]
    return -(0.6 * np.mean(r) + 0.4 * min(r)) + 0.002 * float(np.sum(np.square(p)))


def cma_es(f_map, x, sigma, gens, lam, rng, log=print, save=None):
    """Kompakte CMA-ES (Hansen-Standardwerte)."""
    n = len(x); mu = lam // 2
    w = np.log(mu + .5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); mue = 1 / (w ** 2).sum()
    cc = (4 + mue / n) / (n + 4 + 2 * mue / n); cs = (mue + 2) / (n + mue + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mue); cmu = min(1 - c1, 2 * (mue - 2 + 1 / mue) / ((n + 2) ** 2 + mue))
    ds = 1 + 2 * max(0, math.sqrt((mue - 1) / (n + 1)) - 1) + cs
    chi = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    C, pc, ps = np.eye(n), np.zeros(n), np.zeros(n)
    bx, bf = x.copy(), 1e9
    for g in range(gens):
        D, B = np.linalg.eigh(C); D = np.sqrt(np.maximum(D, 1e-12))
        Y = (rng.standard_normal((lam, n)) * D) @ B.T
        X = x + sigma * Y
        F = np.array(f_map(X)); o = np.argsort(F)
        if F[o[0]] < bf:
            bf, bx = F[o[0]], X[o[0]].copy()
            if save:
                np.savez(save, p=bx, f=bf)
        yw = w @ Y[o[:mu]]; x = x + sigma * yw
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mue) * (B @ ((B.T @ yw) / D))
        hs = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * (g + 1))) < (1.4 + 2 / (n + 1)) * chi
        pc = (1 - cc) * pc + hs * math.sqrt(cc * (2 - cc) * mue) * yw
        C = (1 - c1 - cmu) * C + c1 * np.outer(pc, pc) + cmu * (Y[o[:mu]].T * w) @ Y[o[:mu]]
        sigma *= math.exp((cs / ds) * (np.linalg.norm(ps) / chi - 1))
        if g % 10 == 0 or g == gens - 1:
            log(f"gen {g:3d} best {-bf:.3f} median {-np.median(F):.3f} sigma {sigma:.3f}", flush=True)
    return bx, bf


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=80)
    ap.add_argument("--lam", type=int, default=48)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None)
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--nominal", action="store_true", help="nur eine Fahrt statt aller Startvarianten")
    ap.add_argument("--out", default="renders/stunt/reflex.npz")
    a = ap.parse_args()
    x0 = np.load(a.init)["p"] if a.init else np.concatenate([np.zeros(NP - 14), np.array([-3, -1, -6, -1] * 3) / 0.6, np.zeros(2)])
    t0 = time.time()
    with mp.Pool(a.workers, initializer=setup) as pool:
        p, f = cma_es(lambda X: pool.map(fitness_nominal if a.nominal else fitness, list(X), chunksize=2), x0, a.sigma or (0.15 if a.init else 0.4),
                      a.gens, a.lam, np.random.default_rng(a.seed), save=a.out)
    setup()
    for c in CASES:
        r = rollout(p, *c)
        print(c, {k: (round(v, 3) if not isinstance(v, bool) else v) for k, v in r.items()})
    np.savez(a.out, p=p, f=f)
    print("saved", a.out, f"{time.time() - t0:.0f} s")
