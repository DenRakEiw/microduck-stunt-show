"""Piraten-Zirkus "The Flying Quacks": Korb-Flug nur mit Kontakten, CPU-Suche, kein Netz, kein Kleber.

Eine Winde schaukelt Korb A in mehreren Schwuengen auf (die Ente sitzt lose drin), beim letzten Schwung rastet ein Anschlag ein,
die Ente fliegt heraus und Korb B (Schaumboden) wird im richtigen Moment von der Bremse gelassen.
    python circus_run.py --seed 0 --out x.npz [--init y.npz]     # Suche
"""
import argparse
import math
import multiprocessing as mp
import time

import mujoco
import numpy as np

import basket_check as B
from stunt_reflex import cma_es

L, DT, K, LIP, BACK, STATE = B.L, .02, 7, .04, math.radians(72), mujoco.mjtState.mjSTATE_INTEGRATION; W = {}
G, RC = 9.81, B.L - .05


def pump(th, w, E=1 - math.cos(BACK)):
    """Windenmoment beim Aufschaukeln: schiebt mit der Bewegung, bis die Pendelenergie fuer BACK reicht."""
    e = E - (w * w * RC / (2 * G) + 1 - math.cos(th)); return float(np.clip(260 * e, -30, 30) * np.tanh(4 * w + (.6 if abs(w) < .02 and abs(th) < .02 else 0)))


def setup(fmax=.6):
    B.setup(LIP, fmax); W.update(B.W); m = W["m"]; d = mujoco.MjData(m); d.qpos[:] = W["q"]; j = W["jA"]; m.jnt_range[j.id] = [-2.2, 2.2]; q, v = j.qposadr[0], j.dofadr[0]; Q = []; d.ctrl[:] = B.ctrl(B.CROUCH); old = 0.
    d.qpos[W["jB"].qposadr[0]] = 0; m.body_pos[W["bB"]] = [9, 0, 0]
    for _ in range(int(20 / DT)):
        Q.append(d.qpos.copy())
        for _ in range(10):
            d.qfrc_applied[v] = pump(d.qpos[q], d.qvel[v]); mujoco.mj_step(m, d)
        if old > 0 >= d.qvel[v] and d.qpos[q] > BACK - math.radians(3):                       # hinterer Umkehrpunkt erreicht
            break
        old = d.qvel[v]
    s = np.zeros(mujoco.mj_stateSize(m, STATE)); mujoco.mj_getState(m, d, s, STATE); W.update(st=s, pre=np.array(Q), t0=d.time, back=math.degrees(d.qpos[q]))


def split(p):
    return dict(tau=70 + 25 * p[0], stop=math.radians(np.clip(35 + 10 * p[1], 15, 75)), D=3.3 + .4 * p[2], dz=-.25 + .25 * p[3], aB=math.radians(np.clip(40 + 15 * p[4], 0, 95)), tB=1.15 + .2 * p[5]), p[6:].reshape(5, K) * .5


def dim(): return 6 + 5 * K


def knots(): return np.linspace(.55, 2.05, K)


def pose_at(P, t): return B.ctrl(np.clip(B.CROUCH + [np.interp(t, knots(), P[c]) for c in range(5)], -B.LIM, B.LIM))


def sim(p, T=3.4, record=False, noise=None):
    """Ab dem hinteren Umkehrpunkt (t = 0)."""
    m = W["m"]; h, P = split(np.asarray(p, float)); d = mujoco.MjData(m); m.jnt_range[W["jA"].id] = [-h["stop"], 2.2]; m.body_pos[W["bB"]] = [h["D"], 0, h["dz"]]; mujoco.mj_setState(m, d, W["st"], STATE); t0 = W["t0"]
    if noise is not None:
        g = np.random.default_rng(noise).uniform(-1, 1, 3); h["tau"] *= 1 + .01 * g[0]; h["tB"] += .003 * g[1]; h["aB"] += math.radians(.5) * g[2]
    qA, vA, qB, vB = W["jA"].qposadr[0], W["jA"].dofadr[0], W["jB"].qposadr[0], W["jB"].dofadr[0]; d.qpos[qB], d.qvel[vB] = h["aB"], 0; mujoco.mj_forward(m, d)
    tb, bars = W["tb"], (m.body("barA").id, W["bB"]); un = ph = rot = r0 = vin = 0.; best = gap = 9.; tin = tout = ts = None; inn = n = hit = 0; Q = [d.qpos.copy()]; X = d.xmat[tb].reshape(3, 3); ph = math.atan2(X[0, 2], X[2, 2]); hx, hy, H = B.B_IN; lost = False
    for _ in range(int(T / DT)):
        d.ctrl[:] = pose_at(P, d.time - t0)
        for _ in range(10):
            t = d.time - t0; d.qfrc_applied[vA] = -h["tau"] if ts is None and d.qpos[qA] > -h["stop"] + .02 else 0.                # Winde zieht nach vorn bis zum Anschlag
            if ts is None and d.qpos[qA] <= -h["stop"] + .02:
                ts = t
            if t < h["tB"]:
                d.qpos[qB], d.qvel[vB] = h["aB"], 0
            mujoco.mj_step(m, d)
            if tout is not None and tin is None and t > tout + .06:
                hit += any(m.geom_bodyid[g] in bars for k in range(d.ncon) for g in d.contact[k].geom)
        t = d.time - t0
        if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            return dict(J=50., ok=False, h=h, Q=Q)
        X = d.xmat[tb].reshape(3, 3); x = math.atan2(X[0, 2], X[2, 2]); un += (x - ph + math.pi) % (2 * math.pi) - math.pi; ph = x; c = d.subtree_com[tb]; lA = d.xmat[bars[0]].reshape(3, 3).T @ c
        if tout is None and (lA[2] > -L + B.A_IN[2] + .05 or lA[0] > B.A_IN[0] + .03):
            tout, r0 = t, un; e1, e2 = [d.xpos[b] - L * d.xmat[b].reshape(3, 3)[:, 2] for b in bars]; gap = float(np.linalg.norm(e1 - e2)) - .38; lost = ts is None
        l = d.xmat[bars[1]].reshape(3, 3).T @ (c - d.xpos[bars[1]]) + [0, 0, L]; inside = abs(l[0]) < hx and abs(l[1]) < hy and -.01 < l[2] < H
        if tin is None and tout is not None:
            e = float(np.linalg.norm(np.maximum(np.abs(l - [0, 0, .20]) - [.08, .08, .05], 0)))
            if e < best or inside:
                best, rot = min(best, e), un - r0
            if inside:
                tin = t; vv = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, tb, vv, 0); vin = float(np.linalg.norm(vv[3:] - np.cross([0, d.qvel[vB], 0], c - d.xpos[bars[1]])))
        if tin is not None:
            n += 1; inn += inside
        if record:
            Q.append(d.qpos.copy())
    J = 6. + 2 * (ts is None) if tout is None else 3 * best + 1.5 * max(0., 17.5 - abs(rot)) / 17.5 + (3 if tin is None else 2.5 * (1 - inn / n) + .5 * (not inside) + .06 * vin)
    J += 2. * max(0., 1.15 - gap) + .4 * min(hit, 5) / 5 + .1 * (hit > 0) + 2. * lost
    return dict(J=J, gap=gap, hit=hit, ok=bool(tin is not None and inside and inn == n), rot=math.degrees(rot), tout=tout, tin=tin, vin=vin, best=best, frac=inn / max(n, 1), h=h, P=P, Q=np.array(Q), ts=ts)


def cost(p): return .6 * sim(p, 2.8)["J"] + .4 * sim(p, 2.8, noise=int(abs(p[0]) * 1e6) % 1000)["J"] + .003 * float(np.sum(np.square(p)))


def tell(r): h = r["h"]; g = lambda x: "-" if x is None else "%.2f" % x; return f"J {r['J']:.2f} {'IM KORB' if r['ok'] else 'nein'} Anschlag {g(r.get('ts'))} raus {g(r.get('tout'))} rein {g(r.get('tin'))} Drehung {r.get('rot', 0):.0f} Grad, Tempo rein {r.get('vin', 0):.1f} m/s, Rest {100 * r.get('best', 9):.0f} cm, Luecke {r.get('gap', 9):.2f} m, Rand {r.get('hit', 0)} | Winde {h['tau']:.0f} Nm, Anschlag {math.degrees(h['stop']):.0f}, D {h['D']:.2f}, dz {h['dz']:.2f}, B {math.degrees(h['aB']):.0f} Grad ab {h['tB']:.2f} s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out"); ap.add_argument("--init"); ap.add_argument("--gens", type=int, default=42); ap.add_argument("--lam", type=int, default=28); ap.add_argument("--workers", type=int, default=5); ap.add_argument("--sigma", type=float, default=.6)
    a = ap.parse_args(); setup(); t0 = time.time(); x = np.load(a.init)["p"] if a.init else np.zeros(dim())
    with mp.Pool(a.workers, initializer=setup) as Po:
        x, _ = cma_es(lambda X: Po.map(cost, list(X), chunksize=1), x, a.sigma, a.gens, a.lam, np.random.default_rng(a.seed), log=lambda *q, **w: None)
    np.savez(a.out, p=x); print("seed", a.seed, tell(sim(x)), "Stoerung", sum(sim(x, noise=i)["ok"] for i in range(20)), "/ 20", f"{time.time() - t0:.0f} s", flush=True)
