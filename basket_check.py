"""Machbarkeit: Korb-Wechsel ohne Magnet. Ente sitzt lose im Korb A, Schaukel A schlaegt an einen Anschlag, Ente fliegt raus, Salto, landet in Korb B. Nur Kontakte.

    python basket_check.py --lip .06 --seed 0 --out x.npz [--init y.npz]
"""
import argparse
import math
import multiprocessing as mp
import time

import mujoco
import numpy as np

import stunt_track as S
from stunt_reflex import cma_es

CH = ("hip_pitch", "knee", "ankle", "neck_pitch", "head_pitch"); K, DT, L = 7, .02, 1.6
LIM = np.array([1.2, 1.2, 1.2, 1.9, .9]); CROUCH = np.array([0., 1.1, 1.1, -1.5, .35]); A_IN, B_IN = (.13, .11, .13), (.25, .20, .32); W = {}; NG = 4      # halbe Innenlaenge, halbe Innenbreite, Hoehe


def build(lip):
    spec = mujoco.MjSpec(); spec.option.timestep = .002; wb = spec.worldbody; BOX, CAP = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE
    for n, (hx, hy, h), front, col in (("A", A_IN, lip, [.9, .5, .2, 1]), ("B", B_IN, B_IN[2], [.2, .6, .9, .35])):
        b = wb.add_body(name="bar" + n); j = b.add_joint(name="bar" + n, type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0]); j.solref_limit = [.012, 1.]
        if n == "A":
            j.limited = mujoco.mjtLimited.mjLIMITED_TRUE; j.range = [-60, 200]
        t = .01 if n == "A" else .03; kw = dict(type=BOX, contype=3, conaffinity=3, rgba=col, friction=[.9, .005, .0001], solref=[.03, 1.] if n == "B" else [.01, 1.])
        b.add_geom(pos=[0, 0, -L - t], size=[hx + 2 * t, hy + 2 * t, t], mass=4., **kw)
        b.add_geom(pos=[hx + t, 0, -L + front / 2], size=[t, hy, front / 2], mass=.3, **kw); b.add_geom(pos=[-hx - t, 0, -L + h / 2], size=[t, hy, h / 2], mass=.3, **kw)
        for s in (-1, 1):
            b.add_geom(pos=[0, s * (hy + t), -L + h / 2], size=[hx + 2 * t, t, h / 2], mass=.3, **kw); b.add_geom(type=CAP, fromto=[0, s * (hy + t), 0, 0, s * (hy + t), -L + h], size=[.006, 0, 0], mass=.05, contype=0, conaffinity=0)
    s = S.roller_spec(); spec.attach(s, prefix="F_", frame=wb.add_frame()); wb.add_light(pos=[1.5, -4, 3], dir=[0, 1, -.6], diffuse=[.8] * 3); return spec


def setup(lip=.06, fmax=.6):
    try:
        import psutil
        psutil.Process().nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
    except Exception:
        pass
    m = build(lip).compile(); d = mujoco.MjData(m); q0, u0 = S.stand_pose(); one = S.roller_spec().compile(); m.actuator_forcerange[:] = [-fmax, fmax]
    fj = [i for i in range(m.njnt) if m.jnt_type[i] == 0][0]; a, v = m.jnt_qposadr[fj], m.jnt_dofadr[fj]; d.qpos[a:a + 7] = [-.02, 0, -L + .125, 1, 0, 0, 0]
    for i in range(1, one.njnt):
        d.qpos[m.joint("F_" + one.joint(i).name).qposadr[0]] = q0[one.jnt_qposadr[i]]
    act = {one.actuator(i).name: m.actuator("F_" + one.actuator(i).name).id for i in range(one.nu)}; W.update(m=m, a=a, v=v, u0=u0, act=act, tb=m.body("F_trunk_base").id, jA=m.joint("barA"), jB=m.joint("barB"), bB=m.body("barB").id, lip=lip)
    m.body_pos[W["bB"]] = [9, 0, 0]; d.ctrl[:] = ctrl(CROUCH)
    for _ in range(500):                                                                   # in Ruhe im haengenden Korb zurechtsetzen
        d.qpos[W["jA"].qposadr[0]] = 0; d.qvel[W["jA"].dofadr[0]] = 0; mujoco.mj_step(m, d)
    d.qvel[:] = 0; W["q"] = d.qpos.copy()


def ctrl(v):
    u = W["u0"].copy(); a = W["act"]
    for c, q in enumerate(CH[:3]):
        u[a["left_" + q]] += v[c]; u[a["right_" + q]] -= v[c]
    u[a["neck_pitch"]] += v[3]; u[a["head_pitch"]] += v[4]; return u


def split(p):
    return dict(amp=math.radians(105 + 12 * p[0]), stop=math.radians(np.clip(48 + 10 * p[1], 20, 80)), D=3.4 + .5 * p[2], dz=.0 + .3 * p[3], aB=math.radians(np.clip(60 + 15 * p[4], 0, 110)), tB=.75 + .2 * p[5]), p[6:].reshape(5, K) * .5


def dim(): return 6 + 5 * K


def sim(p, T=3.2, record=False, noise=None):
    m, a, v = W["m"], W["a"], W["v"]; h, P = split(np.asarray(p, float)); d = mujoco.MjData(m); d.qpos[:] = W["q"]
    if noise is not None:
        g = np.random.default_rng(noise).uniform(-1, 1, 3); h["amp"] += math.radians(.5) * g[0]; h["tB"] += .003 * g[1]; h["aB"] += math.radians(.5) * g[2]
    m.body_pos[W["bB"]] = [h["D"], 0, h["dz"]]; m.jnt_range[W["jA"].id] = [-h["stop"], 3.5]; R = L - .02; om = -math.sqrt(2 * 9.81 / R * (1 - math.cos(h["amp"])))
    d.qvel[W["jA"].dofadr[0]] = om; d.qvel[v:v + 3] = np.cross([0, om, 0], d.qpos[a:a + 3]); B = np.zeros(9); mujoco.mju_quat2Mat(B, d.qpos[a + 3:a + 7]); d.qvel[v + 3:v + 6] = B.reshape(3, 3).T @ [0, om, 0]
    qB, dB = W["jB"].qposadr[0], W["jB"].dofadr[0]; d.qpos[qB] = h["aB"]; tk = np.linspace(.15, 1.65, K); hx, hy, H = B_IN; mujoco.mj_forward(m, d); un = 0.; ph = 0.; best = 9.; tin = None; tout = None; hit = 0; gap = 9.; bars = (m.body("barA").id, W["bB"]); rot = 0.; inn = n = 0; Q = []; vin = 0.; peak = -9.; bz = 0.
    for _ in range(int(T / DT)):
        t = d.time; d.ctrl[:] = ctrl(np.clip(CROUCH + [np.interp(t, tk, P[c]) for c in range(5)], -LIM, LIM))
        for _ in range(10):
            if d.time < h["tB"]:                                                           # Bremse haelt Schaukel B
                d.qpos[qB] = h["aB"]; d.qvel[dB] = 0
            mujoco.mj_step(m, d)
            if tout is not None and tin is None and d.time > tout + .06:
                hit += any(m.geom_bodyid[g] in bars for k in range(d.ncon) for g in d.contact[k].geom)      # Beruehrung im Flug
        if not np.isfinite(d.qpos).all() or d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number:
            return dict(J=50., ok=False, h=h, Q=Q)
        X = d.xmat[W["tb"]].reshape(3, 3); x = math.atan2(X[0, 2], X[2, 2]); un += (x - ph + math.pi) % (2 * math.pi) - math.pi; ph = x; c = d.subtree_com[W["tb"]]; RA = d.xmat[m.body("barA").id].reshape(3, 3); lA = RA.T @ c
        if tout is None and (lA[2] > -L + A_IN[2] + .05 or lA[0] > A_IN[0] + .03):
            tout, r0 = d.time, un; e1, e2 = [d.xpos[b] - L * d.xmat[b].reshape(3, 3)[:, 2] for b in bars]; gap = float(np.linalg.norm(e1 - e2)) - .38      # freie Luecke zwischen den Koerben
        RB = d.xmat[W["bB"]].reshape(3, 3); l = RB.T @ (c - d.xpos[W["bB"]]) + [0, 0, L]; peak = max(peak, c[2]); inside = abs(l[0]) < hx and abs(l[1]) < hy and -.01 < l[2] < H
        if tin is None and tout is not None:
            e = float(np.linalg.norm(np.maximum(np.abs(l - [0, 0, .20]) - [.08, .08, .05], 0)))
            if e < best or inside:                                                         # Drehung bei der groessten Annaeherung
                best, rot = min(best, e), un - r0
            if inside:
                tin = d.time; vv = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, W["tb"], vv, 0); wB = np.array([0, d.qvel[dB], 0]); vin = float(np.linalg.norm(vv[3:] - np.cross(wB, c - d.xpos[W["bB"]])))
        if tin is not None:
            n += 1; inn += inside
        if record:
            Q.append(d.qpos.copy())
    J = 6. if tout is None else 3 * best + 1.2 * max(0., 5.8 - abs(rot)) / 5.8 + (3 if tin is None else 2.5 * (1 - inn / n) + .5 * (not inside) + .08 * vin)
    J += 2. * max(0., 1.05 - gap) + .4 * min(hit, 5) / 5 + .1 * (hit > 0)
    return dict(J=J, gap=gap, hit=hit, ok=bool(tin is not None and inside and inn == n), rot=math.degrees(rot), tout=tout, tin=tin, vin=vin, best=best, frac=inn / max(n, 1), peak=peak, h=h, Q=np.array(Q), up=float(X[2, 2]))


def cost(p): return .6 * sim(p, 2.6)["J"] + .4 * sim(p, 2.6, noise=int(abs(p[0]) * 1e6) % 1000)["J"] + .003 * float(np.sum(np.square(p)))


def tell(r): h = r["h"]; g = lambda x: "-" if x is None else "%.2f" % x; return f"J {r['J']:.2f} {'IM KORB' if r['ok'] else 'nein'} raus {g(r.get('tout'))} rein {g(r.get('tin'))} Drehung {r.get('rot', 0):.0f} Grad, Tempo rein {r.get('vin', 0):.1f} m/s, Rest {100 * r.get('best', 9):.0f} cm, drin {r.get('frac', 0):.0%}, Luecke {r.get('gap', 9):.2f} m, Randkontakt {r.get('hit', 0)} | Schwung {math.degrees(h['amp']):.0f}, Anschlag {math.degrees(h['stop']):.0f}, Abstand {h['D']:.2f} m, hoeher {h['dz']:.2f} m, B {math.degrees(h['aB']):.0f} Grad ab {h['tB']:.2f} s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--lip", type=float, default=.06); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out"); ap.add_argument("--init"); ap.add_argument("--gens", type=int, default=45); ap.add_argument("--lam", type=int, default=28); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--sigma", type=float, default=.6)
    a = ap.parse_args(); setup(a.lip); t0 = time.time(); x = np.load(a.init)["p"] if a.init else np.zeros(dim())
    with mp.Pool(a.workers, initializer=setup, initargs=(a.lip,)) as P:
        x, _ = cma_es(lambda X: P.map(cost, list(X), chunksize=1), x, a.sigma, a.gens, a.lam, np.random.default_rng(a.seed), log=lambda *q, **w: None, save=a.out + ".part.npz")
    np.savez(a.out, p=x, lip=a.lip); print("Rand", a.lip, "seed", a.seed, tell(sim(x)), f"{time.time() - t0:.0f} s", flush=True)
