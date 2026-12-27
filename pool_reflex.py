"""Pool-Lauf mit Reflex-Regler (kein neuronales Netz, nur CPU).

Brett -> Becken -> rechte Wand hoch -> rueckwaerts zurueck ins Becken. Haltung als
Stuetzstellen ueber den zurueckgelegten Weg plus Rueckfuehrung von Neigung und
Drehrate; die Parameter sucht die CMA-ES aus stunt_reflex.py.

    python pool_reflex.py --gens 60 --workers 6 --out renders/pool/reflex.npz
"""
from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import time

import mujoco
import numpy as np

import pool_arena as A
import pool_track as PT
import stunt_track as S
from stunt_reflex import cma_es

CTRL_DT = 0.02
JN = ("hip_pitch", "knee", "ankle")
NK = 14
NP = NK * 5 + 16
SCALE = np.concatenate([np.full(NK * 3, 0.35), np.full(NK, 0.3), np.full(NK, 0.15), np.full(12, 0.6), np.full(4, 0.3)])
CASES = ((0.4, 0.0, 0.0), (0.45, 0.01, 0.003), (0.35, -0.01, -0.003))
_W = {}


def path(pool):
    """Fahrlinie in der Ebene y = 0: Brett, Boden, rechte Wand, gedachte Verlaengerung nach oben."""
    b = pool.board_profile()
    a = np.linspace(math.pi / 2, 0, 41)
    wall = np.stack([pool.a - pool.w[0] * (1 - np.cos(a)), -pool.depth * np.sin(a)], 1)
    P = np.vstack([b, wall, [[pool.a, 0.6]]])
    Q = [P[0]]
    for p, q in zip(P, P[1:]):                       # gleichmaessig fein
        n = max(1, int(np.linalg.norm(q - p) / 0.01))
        Q += [p + (q - p) * (i + 1) / n for i in range(n)]
    Q = np.array(Q)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    th = np.unwrap(np.arctan2(np.gradient(Q[:, 1]), np.gradient(Q[:, 0])))
    k = 3
    th = np.convolve(np.pad(th, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), mode="valid")
    return Q, s, th


def setup(full=False, z=None):
    try:
        import psutil
        psutil.Process().nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
    except Exception:
        pass
    pool = PT.Pool(board_z=z) if z else PT.Pool()
    spec, _ = A.bare_spec(pool)
    if not full:                                     # Suche: nur der Streifen unter der Fahrlinie, nur Raeder kollidieren
        for g in list(spec.geoms):
            n = g.name
            if n.startswith(("deck_", "kicker_", "runin_", "grind_")) or (n.startswith("rim_") and 4 < int(n[4:]) < pool.n_s - 5):
                spec.delete(g)
            elif n.startswith("pool_") and n != "pool_floor" and 4 < int(n.split("_")[2]) < pool.n_s - 5:
                spec.delete(g)
    m = spec.compile()
    wheels = S.wheel_geoms(m)
    if not full:
        for g in range(m.ngeom):
            if m.geom_bodyid[g] and g not in wheels:
                m.geom_contype[g] = m.geom_conaffinity[g] = 0
    P, s, th = path(pool)
    rim = float(s[np.argmax((P[:, 0] > 1.5) & (P[:, 1] >= -1e-9))])
    s0 = float(np.interp(pool.board_profile()[1][0] - 0.12, P[:200, 0], s[:200]))
    flat = float(s[np.argmax(P[:, 0] >= pool.a - pool.w[0])])
    dip = float(s[np.argmax(P[:, 0] >= pool.board_profile()[-1][0])])
    up = [s0, s0 + .25, s0 + .55, s0 + .9, dip - .25, dip, (dip + flat) / 2, flat, flat + .25, flat + .5, rim]
    knots = np.array(up + [rim + .35, rim + .8, rim + 1.6]) - s0
    _W.update(pool=pool, m=m, P=P, s=s, th=th, s0=s0, rim=rim, flat=flat, dip=dip, knots=knots, wheels=wheels,
              act={m.actuator(i).name: i for i in range(m.nu)}, trunk=m.body("trunk_base").id,
              dof={n: m.jnt_dofadr[m.actuator_trnid[m.actuator(n).id, 0]] for n in ("left_hip_yaw",)})
    return m


def rollout(p, v0=0.4, yaw=0.0, dy=0.0, seconds=3.4, record=False):
    W = _W
    m, act, kn = W["m"], W["act"], W["knots"]
    p = np.asarray(p) * SCALE
    K, G = p[:NK * 5].reshape(5, NK), p[NK * 5:]
    d = A.make_data(m, W["pool"], float(np.interp(W["s0"], W["s"], W["P"][:, 0])))
    d.qpos[1] += dy
    d.qpos[3:7] = A.qmul(A.qz(yaw), d.qpos[3:7])
    d.qvel[0] = v0
    for w in W["wheels"]:
        b = m.geom_bodyid[w]
        d.qvel[m.jnt_dofadr[m.body_jntadr[b]]] = v0 / 0.015 * (1 if (d.xmat[b].reshape(3, 3) @ m.jnt_axis[m.body_jntadr[b]])[1] > 0 else -1)
    u0 = d.ctrl.copy()
    sub = int(round(CTRL_DT / m.opt.timestep))
    i0 = int(np.argmin(np.abs(W["s"] - W["s0"])))
    trav, turned, smax, zmax, cost = 0.0, False, W["s0"], -1.0, 0.0
    Q, why = [], "Zeit um"
    n = int(seconds / CTRL_DT)
    goal = (W["rim"] - W["s0"]) + 1.7
    for k in range(n):
        c = d.geom_xpos[W["wheels"]].mean(0)
        lo, hi = max(0, i0 - 25), min(len(W["s"]), i0 + 26)
        i0 = lo + int(np.argmin((W["P"][lo:hi, 0] - c[0]) ** 2 + (W["P"][lo:hi, 1] - c[2]) ** 2))
        s, th = W["s"][i0], W["th"][i0]
        smax = max(smax, s)
        if smax - s > 0.04 and smax > W["flat"]:
            turned = True
        trav = (smax - W["s0"]) + ((smax - s) if turned else 0.0)
        prog = trav if not turned else (W["rim"] - W["s0"]) + (smax - s)
        R = d.xmat[W["trunk"]].reshape(3, 3)
        nose = math.atan2(R[2, 0], R[0, 0])
        h = [np.interp(prog, kn, K[i]) for i in range(5)]
        err = math.atan2(math.sin(nose - th - h[4]), math.cos(nose - th - h[4]))
        rate = -float(d.qvel[4])
        g = G[:4] if s < W["dip"] else (G[4:8] if not turned else G[8:12])
        vals = (h[0] + g[0] * err + 0.15 * g[1] * rate, h[1], h[2] + g[2] * err + 0.15 * g[3] * rate)
        u = u0.copy()
        for i, v in zip(JN, vals):
            v = float(np.clip(v, -1.3, 1.3))
            u[act["left_" + i]] += v; u[act["right_" + i]] -= v
        roll = math.atan2(R[2, 1], R[2, 2]) if abs(R[2, 2]) > .3 else math.asin(np.clip(-R[1, 2], -1, 1))
        dr = float(np.clip(G[12] * roll + 0.15 * G[13] * d.qvel[3], -0.3, 0.3))
        u[act["left_hip_roll"]] += dr; u[act["right_hip_roll"]] += dr
        head = math.asin(np.clip(R[1, 0], -1, 1))                       # Seitenabweichung ueber die Fussstellung
        dw = float(np.clip((G[14] * head + 3 * G[15] * d.qpos[1]) * (-1 if turned else 1), -0.3, 0.3))
        u[act["left_hip_yaw"]] += dw; u[act["right_hip_yaw"]] += dw
        u[act["neck_pitch"]] += h[3]
        d.ctrl[:] = u
        for _ in range(sub):
            mujoco.mj_step(m, d)
        if record:
            Q.append(d.qpos.copy())
        nrm = np.array([-math.sin(th), 0, math.cos(th)])
        up, h0 = float(R[:, 2] @ nrm), float((d.qpos[:3] - [W["P"][i0, 0], 0, W["P"][i0, 1]]) @ nrm)
        cost += (min(abs(err), 1.0) + 0.05 * min(abs(rate), 8)) * CTRL_DT
        zmax = max(zmax, float(c[2]))
        if up < 0.4 or h0 < 0.055 or abs(d.qpos[1]) > 0.35:
            why = "gekippt"
            break
        if turned and trav > (smax - W["s0"]) + 1.7:
            why = "Ziel"
            break
    ok = why == "Ziel"
    score = trav - 0.12 * cost + (0.8 * (zmax + PT.Pool.depth) if smax > W["flat"] else 0) + (1.0 if ok else 0)
    out = dict(score=score, trav=trav, zmax=zmax, turned=turned, ok=ok, why=why, x=float(d.qpos[0]), t=(k + 1) * CTRL_DT)
    if record:
        out["Q"] = np.array(Q)
    return out


def fit1(p):
    return -rollout(p, *CASES[0])["score"] + 0.001 * float(np.sum(np.square(p)))


def fit3(p):
    r = [rollout(p, *c)["score"] for c in CASES]
    return -(0.6 * np.mean(r) + 0.4 * min(r)) + 0.001 * float(np.sum(np.square(p)))


def show(p, full=False, z=None):
    setup(full, z)
    for c in CASES:
        r = rollout(p, *c)
        print("  voll" if full else "  schnell", c, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=60)
    ap.add_argument("--lam", type=int, default=48)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", default=None)
    ap.add_argument("--sigma", type=float, default=None)
    ap.add_argument("--z", type=float, default=None, help="Bretthoehe ueber dem Beckenrand")
    ap.add_argument("--three", action="store_true", help="drei Startvarianten statt einer")
    ap.add_argument("--out", default="renders/pool/reflex.npz")
    a = ap.parse_args()
    x0 = np.load(a.init)["p"] if a.init else np.concatenate([np.zeros(NK * 5), np.array([-3, -1, -6, -1] * 3) / 0.6, np.zeros(4)])
    t0 = time.time()
    with mp.Pool(a.workers, initializer=setup, initargs=(False, a.z)) as pool:
        p, f = cma_es(lambda X: pool.map(fit3 if a.three else fit1, list(X), chunksize=2), x0, a.sigma or (0.12 if a.init else 0.4),
                      a.gens, a.lam, np.random.default_rng(a.seed), save=a.out)
    np.savez(a.out, p=p, f=f, z=a.z or PT.Pool.board_z)
    print("saved", a.out, f"{time.time() - t0:.0f} s")
    show(p, False, a.z); show(p, True, a.z)
