"""Zweite Stufe zum Pool-Lauf: nur die Wand (hoch, Umkehrpunkt, rueckwaerts runter).

Der Anlauf stammt aus pool_reflex.py und wird im vollen Modell einmal gefahren. Ab
kurz vor der Wand uebernimmt ein zweiter, feiner aufgeloester Reflex-Regler, den die
CMA-ES von diesem Zustand aus sucht. Rueckweg zaehlt nur mit Rollen an der Wand.

    python pool_wall.py scan
    python pool_wall.py search renders/pool/low0.npz 0.06 0.4 --out renders/pool/wall0.npz
"""
import argparse
import math
import multiprocessing as mp
import time

import mujoco
import numpy as np

import pool_reflex as R
from stunt_reflex import cma_es

UP = np.array([-0.35, -0.1, 0.1, 0.25, 0.4, 0.55, 0.72])          # Weg ab Wandfuss
BACK = np.array([0.0, 0.08, 0.2, 0.35, 0.55, 0.8, 1.2, 1.7])       # Weg ab Umkehrpunkt
NU, NB = len(UP), len(BACK)
NW = 5 * (NU + NB) + 8 + 6
SW = np.concatenate([np.full(5 * (NU + NB), 0.3), np.full(8, 0.6), np.full(6, 0.3)])
_S = {}


def drive(p, w, v0, snap=None, seconds=5.0, record=False, stop_at_wall=False):
    W = R._W; m, act = W["m"], W["act"]
    p = np.asarray(p) * R.SCALE; K, G = p[:R.NK * 5].reshape(5, R.NK), p[R.NK * 5:]
    if w is not None:
        w = np.asarray(w) * SW
        KU, KB = w[:5 * NU].reshape(5, NU), w[5 * NU:5 * (NU + NB)].reshape(5, NB); H = w[5 * (NU + NB):]
    d = R.A.make_data(m, W["pool"], float(np.interp(W["s0"], W["s"], W["P"][:, 0])))
    u0 = d.ctrl.copy()
    start = W["flat"] - 0.35
    if snap is None:
        d.qvel[0] = v0
        for g in W["wheels"]:
            b = m.geom_bodyid[g]; j = m.body_jntadr[b]
            d.qvel[m.jnt_dofadr[j]] = v0 / 0.015 * (1 if (d.xmat[b].reshape(3, 3) @ m.jnt_axis[j])[1] > 0 else -1)
        i0, smax, k0 = int(np.argmin(np.abs(W["s"] - W["s0"]))), W["s0"], 0
    else:
        st, i0, smax, k0 = snap
        mujoco.mj_setState(m, d, st, mujoco.mjtState.mjSTATE_INTEGRATION); mujoco.mj_forward(m, d)
        mujoco.mj_setState(m, d, st, mujoco.mjtState.mjSTATE_INTEGRATION)
    turned, best, good, Q, why = False, 0.0, 0.0, [], "Zeit um"
    blend, high = None, 0.0
    for k in range(k0, int(seconds / R.CTRL_DT)):
        c = d.geom_xpos[W["wheels"]].mean(0)
        lo, hi = max(0, i0 - 25), min(len(W["s"]), i0 + 26)
        i0 = lo + int(np.argmin((W["P"][lo:hi, 0] - c[0]) ** 2 + (W["P"][lo:hi, 1] - c[2]) ** 2))
        s, th = W["s"][i0], W["th"][i0]
        if stop_at_wall and s >= start:
            st = np.zeros(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
            mujoco.mj_getState(m, d, st, mujoco.mjtState.mjSTATE_INTEGRATION)
            return (st, i0, smax, k), d
        smax = max(smax, s)
        if smax > W["flat"] and smax - s > 0.015:
            turned = True
        RM = d.xmat[W["trunk"]].reshape(3, 3)
        nose = math.atan2(RM[2, 0], RM[0, 0]); rate = -float(d.qvel[4])
        base = [np.interp(smax - W["s0"], W["knots"], K[i]) for i in range(5)]
        if w is None or s < start and not turned:
            h, g = base, (G[:4] if s < W["dip"] else G[4:8])
        else:
            if blend is None:
                blend = [np.interp(start - W["s0"], W["knots"], K[i]) for i in range(5)]
            x, kn, KK = (smax - s, BACK, KB) if turned else (s - W["flat"], UP, KU)
            h = [blend[i] + np.interp(x, kn, KK[i]) for i in range(5)]
            g = G[4:8] + (H[4:8] if turned else H[:4])
        e = nose - th - h[4]; err = math.atan2(math.sin(e), math.cos(e))
        vals = (h[0] + g[0] * err + 0.15 * g[1] * rate, h[1], h[2] + g[2] * err + 0.15 * g[3] * rate)
        u = u0.copy()
        for i, v in zip(R.JN, vals):
            v = float(np.clip(v, -1.3, 1.3)); u[act["left_" + i]] += v; u[act["right_" + i]] -= v
        gs = G[12:16] + (H[8:12] if w is not None and s >= start else 0)
        roll = math.asin(np.clip(-RM[1, 2], -1, 1))
        dr = float(np.clip(-gs[0] * roll + 0.15 * gs[1] * d.qvel[3], -0.3, 0.3)) if w is not None and s >= start else \
            float(np.clip(gs[0] * math.atan2(RM[2, 1], RM[2, 2]) + 0.15 * gs[1] * d.qvel[3], -0.3, 0.3))
        u[act["left_hip_roll"]] += dr; u[act["right_hip_roll"]] += dr
        head = math.asin(np.clip(RM[1, 0], -1, 1))
        dw = float(np.clip((gs[2] * head + 3 * gs[3] * d.qpos[1]) * (-1 if turned else 1), -0.3, 0.3))
        u[act["left_hip_yaw"]] += dw; u[act["right_hip_yaw"]] += dw
        u[act["neck_pitch"]] += h[3]; d.ctrl[:] = u
        for _ in range(int(round(R.CTRL_DT / m.opt.timestep))):
            mujoco.mj_step(m, d)
        if record:
            Q.append(d.qpos.copy())
        nrm = np.array([-math.sin(th), 0, math.cos(th)]); off = d.qpos[:3] - [W["P"][i0, 0], 0, W["P"][i0, 1]]
        up, h0 = float(RM[:, 2] @ nrm), float(off @ nrm)
        gap = float((d.geom_xpos[W["wheels"]].mean(0) - [W["P"][i0, 0], 0, W["P"][i0, 1]]) @ nrm) - 0.015
        if s >= start:
            good += (max(0.0, up) * (gap < 0.03) * math.exp(-0.02 * rate * rate) * math.exp(-2 * abs(roll) - 2 * abs(d.qpos[1]))) * R.CTRL_DT
        if s > W["flat"]:                                  # Raeder ueber dem Beckenrand (z = 0)
            high = max(high, float(d.geom_xpos[W["wheels"]][:, 2].mean()) - 0.015)
        if turned and gap < 0.05 and up > 0.55:
            best = max(best, smax - s)
        if up < 0.3 or h0 < 0.05 or abs(d.qpos[1]) > 0.4:
            why = "gekippt"; break
        if turned and smax - s > 1.9:
            why = "Ziel"; break
    r = dict(score=2 * min(best, 1.9) + 2 * good + (1.5 if why == "Ziel" else 0) + 12 * min(high, 0.4) * ((0.35 + 0.65 * min(best, 1)) if turned else 0.2),
             hoch=high, back=best, wand=smax - W["flat"], turned=turned, why=why, y=float(d.qpos[1]), t=(k + 1) * R.CTRL_DT)
    if record:
        r["Q"] = np.array(Q)
    return r


def full(p, w, v0, seconds=5.0):
    """Ganze Fahrt am Stueck: Anfahrt, dann ab demselben Simulationszustand die Wand."""
    snap, _ = drive(p, None, v0, stop_at_wall=True)
    a = drive(p, None, v0, seconds=snap[3] * R.CTRL_DT + 1e-9, record=True)
    b = drive(p, w, 0, snap, seconds=seconds, record=True)
    b["Q"] = np.vstack([a["Q"], b["Q"]])
    return b


def init(p, z, snap):
    R.setup(True, z); _S.update(p=p, snap=snap)


def fit(w):
    return -drive(_S["p"], w, 0, _S["snap"])["score"] + 0.002 * float(np.sum(np.square(w)))


def scan(job):
    f, z, v0 = job
    p = np.load(f)["p"]
    if R._W.get("zz") != z:
        R.setup(True, z); R._W["zz"] = z
    r = drive(p, None, v0, stop_at_wall=True)
    if isinstance(r, dict):
        return 9.0, job, None
    d = r[1]; M = d.xmat[R._W["trunk"]].reshape(3, 3)
    q = [d.qpos[1], d.qvel[1], M[1, 0], M[1, 2], M[2, 0], d.qvel[4], d.qvel[0]]
    return abs(q[0]) + .5 * abs(q[1]) + abs(q[2]) + abs(q[3]) + .5 * abs(q[4]) + .05 * abs(q[5]), job, np.round(q, 2).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode"); ap.add_argument("npz", nargs="?"); ap.add_argument("z", type=float, nargs="?"); ap.add_argument("v0", type=float, nargs="?")
    ap.add_argument("--gens", type=int, default=60); ap.add_argument("--lam", type=int, default=40); ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--sigma", type=float, default=0.4); ap.add_argument("--init"); ap.add_argument("--out")
    a = ap.parse_args(); t0 = time.time()
    if a.mode == "scan":
        J = [(f"renders/pool/{f}.npz", z, v) for z in (0.03, 0.06, 0.09) for f in ("low0", "low1", "r0", "r1") for v in (.3, .35, .4, .45, .5)]
        with mp.Pool(8) as P:
            for r in sorted(P.map(scan, J, chunksize=3), key=lambda r: r[0])[:12]:
                print(round(r[0], 3), *r[1:])
    else:
        p = np.load(a.npz)["p"]; R.setup(True, a.z); snap = drive(p, None, a.v0, stop_at_wall=True)[0]
        w0 = np.load(a.init)["w"] if a.init else np.zeros(NW)
        print("Start", {k: v for k, v in drive(p, w0, 0, snap).items()})
        with mp.Pool(a.workers, initializer=init, initargs=(p, a.z, snap)) as P:
            w, f = cma_es(lambda X: P.map(fit, list(X), chunksize=2), w0, a.sigma, a.gens, a.lam, np.random.default_rng(a.seed))
        np.savez(a.out, p=p, w=w, z=a.z, v0=a.v0, f=f)
        print("ab Wand ", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in drive(p, w, 0, snap).items()})
        print("komplett", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in full(p, w, a.v0).items() if k != 'Q'}, f"{time.time() - t0:.0f} s")
