"""Fahrt durch den Looping mit Reflex-Regler, ohne neuronales Netz. Suche per CMA-ES auf der CPU.

    python loop_ride.py A --out renders/loop/a0.npz                             # Rampe bis kurz vor den Looping
    python loop_ride.py B renders/loop/a0.npz --out renders/loop/b0.npz         # Looping und Auslauf
    python loop_ride.py show renders/loop/b0.npz
    python loop_ride.py test renders/loop/b0.npz --lam 40                       # leicht veraenderte Starts
"""
import argparse
import math
import multiprocessing as mp
import time

import mujoco
import numpy as np

import loop_track as L
import stunt_track as S
from grind_reflex import put
from stunt_reflex import cma_es

DT, STATE, V0, PRE, PIT = 0.02, mujoco.mjtState.mjSTATE_INTEGRATION, .35, .30, 1.1      # PIT: Popcorn beginnt so weit hinter dem Looping
CH = ("hip_pitch", "knee", "ankle", "neck_pitch")
NK, NG = dict(A=10, B=18), 10
_W = {}
_pose = S.stand_pose()                     # einmal laden statt bei jedem Start
S.stand_pose = lambda: (_pose[0].copy(), _pose[1].copy())


def scale(k): return np.concatenate([np.full(NK[k] * 4, .4), np.full(NG, .6)])
def dim(k): return NK[k] * 4 + NG


def shape(f): return L.Loop(**dict(zip(("v0", "g_low", "g_top", "ease"), map(float, f["lp"])))) if "lp" in f else None


def setup(lp=None):
    try:
        import psutil
        psutil.Process().nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
    except Exception:
        pass
    spec, lp = L.bare_spec(lp); m = spec.compile(); p = lp.path(); r = lp.ramp()
    _W.update(m=m, lp=lp, p=p, W=S.wheel_geoms(m), act={m.actuator(i).name: i for i in range(m.nu)}, tb=m.body("trunk_base").id, u0=S.stand_pose()[1],
              s0=p["s"][0] + .30, sl=p["s"][p["b"] - 1], end=p["s"][-1], pit=float(p["P"][p["b"] - 1][0]) + PIT)


class Flat:
    """Startplatz fuer stunt_track.make_data."""
    def height(self, x): r = _W["lp"].ramp(); return float(np.interp(x, r[:, 0], r[:, 1]))


def fresh(j=0):
    m = _W["m"]; d = S.make_data(m, Flat(), _W["lp"].ramp()[0][0] + .30); d.qvel[0] = V0
    if j:
        g = np.random.default_rng(j).uniform(-1, 1, 4); d.qpos[1] += .003 * g[0]; d.qpos[0] += .003 * g[1]; d.qvel[0] += .05 * g[2]
        d.qpos[3:7] = S.arena.qmul(S.arena.qz(.017 * g[3]), d.qpos[3:7])
    for g in _W["W"]:
        b = m.geom_bodyid[g]; a = m.body_jntadr[b]
        d.qvel[m.jnt_dofadr[a]] = V0 / .015 * (1 if (d.xmat[b].reshape(3, 3) @ m.jnt_axis[a])[1] > 0 else -1)
    mujoco.mj_forward(m, d); return d


def popcorn(d, h):
    """Popcorn, vereinfacht: zaehe Bremse auf den ganzen Koerper, dazu traegt es ihn."""
    u = np.clip((d.qpos[0] - _W["pit"]) / .25, 0, 1)
    if u > 0 and d.qpos[2] < .45:
        d.qvel[2] += h * 9.81 * u * np.clip((.19 - d.qpos[2]) / .04, 0, 1.6); d.qvel[:6] *= math.exp(-9. * u * h)


def grab(d):
    s = np.zeros(mujoco.mj_stateSize(_W["m"], STATE)); mujoco.mj_getState(_W["m"], d, s, STATE); return s


def locate(d, i):
    """Naechster Punkt der Mittellinie (nur in der Naehe des letzten suchen), Lage der Ente zur Bahn."""
    p = _W["p"]; c = d.geom_xpos[_W["W"]].mean(0); a = max(0, i - 6); b = min(len(p["s"]), i + 25)
    i = a + int(np.argmin(((p["P"][a:b] + .015 * p["N"][a:b] - c) ** 2).sum(1))); T, N = p["T"][i], p["N"][i]; B = np.cross(N, T)
    R = d.xmat[_W["tb"]].reshape(3, 3); f, u = R[:, 0], R[:, 2]; v = d.qvel[:3]; r = c - p["P"][i]; k = float(p["k"][i]); vt = float(v @ T)
    return i, dict(e=math.atan2(f @ N, f @ T), rate=-float(d.qvel[4]) - k * vt, roll=float(-(R[:, 1] @ N)), yaw=float(f @ B), y=float(r @ B), h=float(r @ N), up=float(u @ N), v=vt, vy=float(v @ B),
                   s=float(p["s"][i]) + float(r @ T), k=k, hb=float((d.qpos[:3] - p["P"][i]) @ N))


def run(kind, p, st=None, seconds=3.0, record=False, j=0, i0=0):
    m, act, u0 = _W["m"], _W["act"], _W["u0"]
    if st is None:
        d = fresh(j)
    else:
        d = mujoco.MjData(m); mujoco.mj_setState(m, d, st, STATE); mujoco.mj_forward(m, d); mujoco.mj_setState(m, d, st, STATE)
    p = np.asarray(p) * scale(kind); n = NK[kind]; K, G = p[:4 * n].reshape(4, n), p[4 * n:]; sub = int(round(DT / m.opt.timestep))
    s0, s1 = (_W["s0"], -PRE) if kind == "A" else (-PRE, _W["sl"] + .9); kn = np.linspace(0, 1, n); i, z = locate(d, i0)
    Q, LOG, why, cost, good = [], [], "Zeit um", 0., 0.
    for k in range(int(seconds / DT)):
        if kind == "A" and z["s"] >= -PRE:
            sc = 6 + .6 * z["v"] - 2 * abs(z["e"]) - .3 * abs(z["rate"]) - 5 * abs(z["y"]) - 2 * abs(z["yaw"]) - 2 * abs(z["roll"]) - .5 * abs(z["vy"]) - .35 * (abs(d.qvel[3]) + abs(d.qvel[5]))
            return dict(score=sc, why="ok", z=z, st=grab(d), i=i, k=k, Q=np.array(Q), LOG=LOG)
        u_ = (z["s"] - s0) / (s1 - s0); v = {c: float(np.interp(u_, kn, K[a])) for a, c in enumerate(CH)}
        g = np.array([-1.8, -.15, -3.6, -.15]) + G[:4] * [1, .15, 1, .15]
        v["hip_pitch"] += g[0] * z["e"] + g[1] * z["rate"]; v["ankle"] += g[2] * z["e"] + g[3] * z["rate"]
        v["hip_roll"] = G[4] * z["roll"] + .15 * G[5] * d.qvel[3]; v["hip_yaw"] = G[6] * z["yaw"] + 3 * G[7] * z["y"] + .3 * G[8] * z["vy"] + .1 * G[9] * d.qvel[5]; v["head_yaw"] = 0.
        u = u0.copy(); put(u, u0, act, v); d.ctrl[:] = u
        for _ in range(sub):
            mujoco.mj_step(m, d)
            if d.qpos[0] > _W["pit"]:
                popcorn(d, m.opt.timestep)
        if record:
            Q.append(d.qpos.copy())
        so = z["s"]; i, z = locate(d, i); LOG.append((z["s"], z["v"], z["e"], z["roll"], z["yaw"], z["y"], z["h"], z["hb"], z["up"]))
        cost += DT * (2 * z["e"] ** 2 + .02 * min(z["rate"] ** 2, 100) + 2 * z["roll"] ** 2 + 2 * z["yaw"] ** 2 + 20 * z["y"] ** 2 + 30 * max(0, z["h"] - .025))
        good += max(0., z["s"] - so) * max(0, z["up"])
        if z["s"] > _W["sl"] + PIT + .05:
            why = "durch"
            if not record:
                break
            continue
        if z["up"] < .45 or z["h"] > .12 or z["hb"] < .06 or abs(z["y"]) > .2:
            why = "gekippt" if z["up"] < .45 or z["hb"] < .06 else "abgehoben"; break
    sc = good - (1.0 if kind == "A" else 2.5 * cost) + (3 + 5 * z["up"] if why == "durch" else 0)
    return dict(score=float(sc), why=why, z=z, cost=cost, zeit=(k + 1) * DT, Q=np.array(Q), LOG=LOG)


def full(f, seconds=3., j=0):
    a = run("A", f["a"], record=True, j=j)
    if "b" not in f or a["why"] != "ok":
        return a
    b = run("B", f["b"], a["st"], seconds, True, i0=a["i"]); b["Q"] = np.vstack([a["Q"], b["Q"]]); b["LOG"] = a["LOG"] + b["LOG"]; return b


def initm(k, f, J, lp=None): setup(lp); _W.update(cache={}, mj=(k, f, J))


def costm(p):
    k, f, J = _W["mj"]; s = []
    for j in J:
        if k == "A":
            s.append(run("A", p, j=j)["score"]); continue
        if j not in _W["cache"]:
            _W["cache"][j] = run("A", f["a"], j=j)
        a = _W["cache"][j]; s.append(run("B", p, a["st"], 2.6, i0=a["i"])["score"] if a["why"] == "ok" else -3)
    return -(.7 * np.mean(s) + .3 * np.min(s)) + .002 * float(np.sum(np.square(p)))


def trial(a): r = full(a[0], j=a[1]); return r["why"], r["z"]["s"]
def fmt(r): return r["why"], round(r["score"], 2), {k: round(v, 3) for k, v in r["z"].items()}


def table(r, step=5):
    print("   s     v    nick  roll  gier    y     h    hb   up")
    for q in r["LOG"][::step]:
        print(f"{q[0]:6.2f} {q[1]:5.2f} {math.degrees(q[2]):6.0f} {math.degrees(q[3]):5.0f} {math.degrees(q[4]):5.0f} {q[5]:6.3f} {q[6]:.3f} {q[7]:.3f} {q[8]:5.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("a", nargs="?"); ap.add_argument("--gens", type=int, default=60); ap.add_argument("--lam", type=int, default=40)
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--sigma", type=float, default=.4); ap.add_argument("--init"); ap.add_argument("--out"); ap.add_argument("--starts", type=int, default=1); ap.add_argument("--loop", type=float, nargs=4, help="v0 g_unten g_oben Einlauf")
    a = ap.parse_args(); t0 = time.time(); f = dict(np.load(a.a)) if a.a else {}
    if a.loop:
        f["lp"] = np.array(a.loop)
    lp = shape(f); setup(lp)
    if a.mode == "show":
        r = full(f); table(r); print(fmt(r)); raise SystemExit
    if a.mode == "test":
        with mp.Pool(a.workers, initializer=setup, initargs=(lp,)) as P:
            R = P.map(trial, [(f, 1000 + j) for j in range(a.lam)])
        print(a.a, "durch", sum(w == "durch" for w, _ in R), "/", len(R), "ueber den Scheitel", sum(s > _W["sl"] * .55 for _, s in R)); raise SystemExit
    k = a.mode; x = np.load(a.init)[k.lower()] if a.init else np.zeros(dim(k))
    with mp.Pool(a.workers, initializer=initm, initargs=(k, f, range(a.starts), lp)) as P:
        x, c = cma_es(lambda X: P.map(costm, list(X), chunksize=1), x, a.sigma, a.gens, a.lam, np.random.default_rng(a.seed))
    f[k.lower()] = x; np.savez(a.out, **f); print(k, a.seed, fmt(full(f)), f"{time.time() - t0:.0f} s")
