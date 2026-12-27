"""Hochhaus-Sprung mit Reflex-Regler, ohne neuronales Netz: Anfahrt, Absprung, Flug, Landung, Schaumstoffgrube.

Drei Abschnitte, jeder beginnt exakt im Endzustand des vorigen; eine CMA-ES sucht sie nacheinander auf der CPU:
    python tower_jump.py A --out renders/tower/a0.npz
    python tower_jump.py B renders/tower/a0.npz --out renders/tower/b0.npz
    python tower_jump.py C renders/tower/b0.npz --out renders/tower/c0.npz
    python tower_jump.py show renders/tower/c0.npz
Ergebnis ist ein einstudierter Lauf von genau einem Start aus, keine robuste Faehigkeit.
"""
import argparse
import math
import multiprocessing as mp
import time

import mujoco
import numpy as np

import stunt_track as S
import tower_arena as T
from grind_reflex import put
from stunt_reflex import cma_es

DT, STATE = 0.02, mujoco.mjtState.mjSTATE_INTEGRATION
CH = ("hip_pitch", "knee", "ankle", "neck_pitch")
KN = dict(A=np.linspace(0, 1, 10), B=np.array([0, .08, .16, .24, .30, .36, .44, .54, .66, .78, .90, 1.05, 1.3]),
          C=np.array([0, .03, .06, .09, .12, .16, .21, .28, .37, .5, .7, 1.0]))
AMP = dict(A=.35, B=.45, C=.4)
NG = 14                              # Boden 4, Luft 2, Landung 4, Rollen 2, Gieren 2
PRE = 1.62                           # Abschnitt B beginnt so weit vor der Kante (vor der Senke)
V0, _W = 0.35, {}


def scale(k): return np.concatenate([np.full(len(KN[k]) * len(CH), AMP[k]), np.full(NG, .6)])
def dim(k): return len(KN[k]) * len(CH) + NG


def setup():
    try:
        import psutil
        psutil.Process().nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
    except Exception:
        pass
    spec, tr = T.bare_spec(); m = spec.compile()
    P = tr.inrun_profile(); Q = tr.landing_profile()
    X = np.arange(P[0][0], T.BX[1], .005)
    Z = np.where(X <= 0, np.interp(X, P[:, 0], P[:, 1]), np.interp(X, Q[:, 0], Q[:, 1]))
    th = np.gradient(Z, X); a, b = math.tan(math.radians(tr.kick_deg)), -math.tan(math.radians(tr.land_deg))
    air = (X > -.01) & (X < tr.gap + .01); th[air] = np.interp(X[air], [0, tr.gap], [a, b])          # in der Luft langsam umdrehen
    w = np.ones(13) / 13; th = np.convolve(np.pad(np.arctan(th), 6, mode="edge"), w, mode="valid")
    _W.update(m=m, tr=tr, X=X, Z=Z, th=th, W=S.wheel_geoms(m), act={m.actuator(i).name: i for i in range(m.nu)}, tb=m.body("trunk_base").id,
              u0=S.stand_pose()[1], x0=P[0][0] + .30, end=Q[-1][0])


def fresh(j=0):
    """Startzustand; j > 0 = leicht verschobene Starts (bis 3 mm, 1 Grad, 5 cm/s) zum Ueben und Pruefen."""
    m = _W["m"]; d = S.make_data(m, _W["tr"], _W["x0"]); d.qvel[0] = V0
    if j:
        g = np.random.default_rng(j).uniform(-1, 1, 4); d.qpos[1] += .003 * g[0]; d.qpos[0] += .003 * g[1]; d.qvel[0] += .05 * g[2]
        d.qpos[3:7] = S.arena.qmul(S.arena.qz(.017 * g[3]), d.qpos[3:7])
    for g in _W["W"]:
        b = m.geom_bodyid[g]; j = m.body_jntadr[b]
        d.qvel[m.jnt_dofadr[j]] = V0 / .015 * (1 if (d.xmat[b].reshape(3, 3) @ m.jnt_axis[j])[1] > 0 else -1)
    mujoco.mj_forward(m, d); return d


def grab(d):
    s = np.zeros(mujoco.mj_stateSize(_W["m"], STATE)); mujoco.mj_getState(_W["m"], d, s, STATE); return s


def foam(d, h):
    """Schaumstoffwuerfel, vereinfacht: zaehe Bremse auf den ganzen Koerper, dazu tragen sie ihn."""
    u = np.clip((d.qpos[0] - T.PIT[0]) / .25, 0, 1)
    if u > 0 and d.qpos[0] < T.PIT[1] and d.qpos[2] < .45:
        d.qvel[2] += h * 9.81 * u * np.clip((.19 - d.qpos[2]) / .04, 0, 1.6)
        d.qvel[:6] *= math.exp(-9.0 * u * h)


def run(kind, p, st=None, info=None, seconds=3.0, stop=None, record=False, j=0):
    """Ein Abschnitt; info = (abgehoben, gelandet) aus dem vorigen."""
    m, act, u0, X, th, tb = (_W[k] for k in ("m", "act", "u0", "X", "th", "tb"))
    if st is None:
        d = fresh(j)
    else:
        d = mujoco.MjData(m); mujoco.mj_setState(m, d, st, STATE); mujoco.mj_forward(m, d); mujoco.mj_setState(m, d, st, STATE)
    p = np.asarray(p) * scale(kind); n = len(KN[kind]); K, G = p[:n * len(CH)].reshape(len(CH), n), p[n * len(CH):]
    left, td = info or (None, None); lean = 0.0; sub, h = int(round(DT / m.opt.timestep)), m.opt.timestep
    Q, why, good, wild, xg = [], "Zeit um", 0.0, 0.0, None
    for k in range(int(seconds / DT)):
        if stop is not None and k == stop:
            return dict(st=grab(d), info=(left, td), Q=np.array(Q), why="stop")
        R = d.xmat[tb].reshape(3, 3); xw = float(d.geom_xpos[_W["W"]][:, 0].mean()); sl = float(np.interp(xw, X, th))
        if kind == "A" and xw >= -PRE:
            nose = math.atan2(R[2, 0], R[0, 0]); rate = -float(d.qvel[4])
            sc = 6 + .6 * d.qvel[0] - 2 * abs(nose - sl) - .3 * abs(rate) - 5 * abs(d.qpos[1]) - 2 * abs(R[1, 0]) - 2 * abs(R[2, 1]) - .5 * abs(d.qvel[1]) - .35 * (abs(d.qvel[3]) + abs(d.qvel[5]))
            return dict(score=sc, why="ok", v=float(d.qvel[0]), nose=math.degrees(nose - sl), rate=rate, y=float(d.qpos[1]), k=k, st=grab(d), info=(None, None), Q=np.array(Q))
        nose, rate = math.atan2(R[2, 0], math.hypot(R[0, 0], R[1, 0])), -float(d.qvel[4])
        roll, yaw = math.asin(np.clip(-R[1, 2], -1, 1)), math.asin(np.clip(R[1, 0], -1, 1)); e = nose - sl
        s = (xw - _W["x0"]) / (-PRE - _W["x0"]) if kind == "A" else (xw + PRE) / 4.4 if kind == "B" else k * DT      # B nach Ort, nicht nach Uhr
        v = {c: float(np.interp(s, KN[kind], K[i])) for i, c in enumerate(CH)}
        if left is not None and td is None:
            v["hip_pitch"] += 2 * G[4] * e + .3 * G[5] * rate; g = np.zeros(4)
        else:
            g = np.array([-1.8, -.15, -3.6, -.15]) + (G[:4] if td is None else G[6:10]) * [1, .15, 1, .15]
        v["hip_pitch"] += g[0] * e + g[1] * rate; v["ankle"] += g[2] * e + g[3] * rate
        v["hip_roll"] = G[10] * roll + .15 * G[11] * d.qvel[3]; v["hip_yaw"] = G[12] * yaw + 3 * G[13] * d.qpos[1]; v["head_yaw"] = 0.0
        u = u0.copy(); put(u, u0, act, v); d.ctrl[:] = u
        for _ in range(sub):
            mujoco.mj_step(m, d); foam(d, h)
        if record:
            Q.append(d.qpos.copy())
        R = d.xmat[tb].reshape(3, 3); W = d.geom_xpos[_W["W"]]; x = float(W[:, 0].mean()); sl = float(np.interp(x, X, th))
        up = R[2, 2] * math.cos(sl) - R[0, 2] * math.sin(sl)
        low = float((W[:, 2] - np.interp(W[:, 0], X, _W["Z"])).min()) - .015
        if left is None and W[:, 0].min() > 0:
            left = k; _W["lv"] = d.qvel[:3].copy()
        if left is not None and td is None and x > _W["tr"].gap - .03 and low < .012:
            nose, rate = math.atan2(R[2, 0], math.hypot(R[0, 0], R[1, 0])), -float(d.qvel[4])
            td = dict(k=k, x=x, kipp=math.degrees(nose - sl), rolle=math.degrees(math.asin(np.clip(-R[1, 2], -1, 1))), gier=math.degrees(math.asin(np.clip(R[1, 0], -1, 1))), rate=rate, dz=float(np.ptp(W[:, 2] - np.interp(W[:, 0], X, _W["Z"]))) * 1000)
        if td is not None and up > .5:
            hh = d.qpos[2] - float(np.interp(d.qpos[0], X, _W["Z"])); xg = float(d.qpos[0]) if hh > .075 else xg
            good += DT * up * (hh > .075); wild += DT * min(3, abs(float(d.qvel[4]))); lean += DT * (1 - max(0, up))
        if xg is not None and d.qpos[0] > T.PIT[0] + .05:
            why = "Grube"
            if not record:
                break
        elif up < .35 or abs(d.qpos[1]) > .30 or d.qpos[2] < float(np.interp(d.qpos[0], X, _W["Z"])) + .05 and not 0 < d.qpos[0] < _W["tr"].gap or d.qpos[2] < .02:
            if why != "Grube":
                why = "gekippt"; break
    x = float(d.qpos[0]); E = lambda a, b: 1 / (1 + abs(a) / b)
    if kind == "A":
        sc = (min(x, -PRE) - _W["x0"]) - 0.1
    elif left is None:
        sc = -3 + x
    elif td is None:
        sc = x / 2 - 1.0 * math.acos(np.clip(up, -1, 1)) - .3
    else:
        sc = 2 + 2.5 * E(td["kipp"], 10) + 1.0 * E(td["rolle"], 8) + .7 * E(td["gier"], 8) + .7 * E(td["rate"], 1.5) + .5 * E(td["dz"], 15)
        sc += 2.5 * max(0, (xg or td["x"]) - td["x"]) + (4 + 8 * max(0, up) - 2.5 * wild - 12 * lean if why == "Grube" else 0)
    r = dict(score=float(sc), why=why, x=x, xg=xg, up=float(up), td=td, zeit=(k + 1) * DT)
    if record:
        r["Q"] = np.array(Q)
    return r


def full(f, seconds=3.0, j=0):
    """Alle gefundenen Abschnitte hintereinander."""
    a = run("A", f["a"], record=True, j=j)
    if "b" not in f or a["why"] != "ok":
        return a
    if "b" not in f:
        return a
    if "c" not in f:
        b = run("B", f["b"], a["st"], record=True, seconds=seconds); b["Q"] = np.vstack([a["Q"], b["Q"]]); return b
    b = run("B", f["b"], a["st"], stop=int(f["kc"]), record=True)
    c = run("C", f["c"], b["st"], b["info"], record=True, seconds=seconds); c["Q"] = np.vstack([a["Q"], b["Q"], c["Q"]]); return c


def many(p, k, f, J):
    """Mittel und Minimum ueber mehrere Starts: so lernt der Regler Ausgleichen statt Auswendig-Fahren."""
    s = []
    for j in J:
        if k == "A":
            s.append(run("A", p, j=j)["score"])
        else:
            if (k, j) not in _W["cache"]:
                _W["cache"][k, j] = run("A", f["a"], j=j)
            a = _W["cache"][k, j]; s.append(run("B", p, a["st"], seconds=1.7)["score"] if a["why"] == "ok" else -5)
    return .7 * np.mean(s) + .3 * np.min(s)


def initm(k, f, J): setup(); _W.update(cache={}, mj=(k, f, J))
def costm(p): return -many(p, *_W["mj"]) + .002 * float(np.sum(np.square(p)))


def trial(a):
    """Eine Pruefffahrt mit gestoertem Start."""
    f, j = a; r = full(f, 2.0, j); return j, r["why"], r.get("xg"), r.get("td")


def init(job): setup(); _W["job"] = job
def cost(p): return -run(_W["job"][0], p, *_W["job"][1:])["score"] + .002 * float(np.sum(np.square(p)))
def fmt(r): return {k: ({a: round(float(b), 2) for a, b in v.items()} if isinstance(v, dict) else round(float(v), 3) if isinstance(v, (float, np.floating)) else v) for k, v in r.items() if k not in ("st", "Q", "info")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("a", nargs="?")
    ap.add_argument("--gens", type=int, default=50); ap.add_argument("--lam", type=int, default=36); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--kc", type=int, default=None); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--sigma", type=float, default=.4); ap.add_argument("--init"); ap.add_argument("--out"); ap.add_argument("--starts", type=int, default=0)
    a = ap.parse_args(); t0 = time.time(); setup(); f = dict(np.load(a.a)) if a.a else {}
    if a.mode == "test":                      # Starts, die beim Suchen nicht vorkamen
        with mp.Pool(a.workers, initializer=setup) as P:
            R = P.map(trial, [(f, 1000 + j) for j in range(a.lam)])
        ok = sum(w == "Grube" and x and x > T.PIT[0] - .02 for _, w, x, _ in R); td = sum(t is not None for *_, t in R)
        print(a.a, f"Schlucht geschafft {td}/{len(R)}, aufrecht bis zur Grube {ok}/{len(R)}"); raise SystemExit
    if a.starts:
        k, n = a.mode, dim(a.mode); x = np.load(a.init)[k.lower()] if a.init else np.zeros(n)
        with mp.Pool(a.workers, initializer=initm, initargs=(k, f, range(a.starts))) as P:
            x, c = cma_es(lambda X: P.map(costm, list(X), chunksize=1), x, a.sigma, a.gens, a.lam, np.random.default_rng(a.seed))
        f[k.lower()] = x; np.savez(a.out, **f); print(k, "Mehrfachstart", round(-c, 2), f"{time.time() - t0:.0f} s"); raise SystemExit
    if a.mode == "show":
        print(fmt(full(f))); raise SystemExit
    k = a.mode; job = (k, None, None, 3.0)
    if k in "BC":
        A = run("A", f["a"]); job = (k, A["st"], None, 1.7)
    if k == "C":
        kc = a.kc or run("B", f["b"], A["st"])["td"]["k"] - 5; b = run("B", f["b"], A["st"], stop=kc); f["kc"] = kc; job = (k, b["st"], b["info"], 1.4)
    x = np.load(a.init)[k.lower()] if a.init else np.zeros(dim(k)); print("Start", fmt(run(k, x, *job[1:])), flush=True)
    with mp.Pool(a.workers, initializer=init, initargs=(job,)) as P:
        x, c = cma_es(lambda X: P.map(cost, list(X), chunksize=2), x, a.sigma, a.gens, a.lam, np.random.default_rng(a.seed))
    f[k.lower()] = x; np.savez(a.out, **f); print(k, a.seed, fmt(run(k, x, *job[1:])), f"{time.time() - t0:.0f} s")
