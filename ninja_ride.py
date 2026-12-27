"""Lauf durch den Ninja-Parcours mit Reflex-Regler, ohne neuronales Netz. Suche per CMA-ES auf der CPU.

Vier Abschnitte: a Rampe, b Wackelbruecke, c Haemmer und Drehbalken (ducken!), d Anstieg und Buzzer.
    python ninja_ride.py a --out renders/ninja/a.npz
    python ninja_ride.py b renders/ninja/a.npz --out renders/ninja/b.npz      # usw. bis d
    python ninja_ride.py time renders/ninja/c.npz --out renders/ninja/ct.npz   # Haemmer und Balken auf den Lauf abstimmen
    python ninja_ride.py show|test assets/stunt/ninja_run.npz
"""
import argparse
import math
import multiprocessing as mp
import time

import mujoco
import numpy as np

import ninja_track as N
import stunt_track as S
from stunt_reflex import cma_es

DT, STATE, V0 = 0.02, mujoco.mjtState.mjSTATE_INTEGRATION, .35
CH = ("hip_pitch", "knee", "ankle", "neck_pitch")
ORDER, NK, NG = "abcd", dict(a=8, b=10, c=16, d=12), 10
CROUCH, NOD = np.array([0., 1.1, 1.1, -1.9]), .35                     # tiefe Hocke mit eingezogenem Hals: 17 statt 30 cm hoch
_W = {}
_pose = S.stand_pose()
S.stand_pose = lambda: (_pose[0].copy(), _pose[1].copy())


def put(u, u0, act, v):
    for n in ("hip_pitch", "knee", "ankle"):
        x = float(np.clip(v[n], -1.5, 1.5)); u[act["left_" + n]] = u0[act["left_" + n]] + x; u[act["right_" + n]] = u0[act["right_" + n]] - x
    for n, lim in (("hip_roll", .35), ("hip_yaw", .43)):
        x = float(np.clip(v[n], -lim, lim)); u[act["left_" + n]] = u0[act["left_" + n]] + x; u[act["right_" + n]] = u0[act["right_" + n]] + x
    u[act["neck_pitch"]] = u0[act["neck_pitch"]] + float(np.clip(v["neck_pitch"], -1.9, .7)); u[act["head_pitch"]] = u0[act["head_pitch"]] + v.get("head_pitch", 0.)


def scale(k): return np.concatenate([np.full(NK[k] * 4, .4), np.full(NG, .6)])
def dim(k): return NK[k] * 4 + NG
def course(f): return N.Course(**{str(k): float(v) for k, v in zip(f["ck"], f["cv"])}) if "ck" in f else N.Course()


def setup(c=None, T=None):
    try:
        import psutil
        psutil.Process().nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
    except Exception:
        pass
    spec, c = N.bare_spec(c); m = spec.compile(); p = c.profile(); g = np.arange(p[0, 0], p[-1, 0], .01); z = np.interp(g, p[:, 0], p[:, 1]); sl = np.arctan(np.gradient(z, g)); x0 = p[0, 0] + .30
    obs = np.array([i for i in range(m.ngeom) if m.geom(i).name.startswith(("hammer", "beam"))]); hull = [(i, m.mesh_vert[m.mesh_vertadr[m.geom_dataid[i]]:][:m.mesh_vertnum[m.geom_dataid[i]]]) for i in range(m.ngeom)
                                                                                                     if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[i] and m.body(m.geom_bodyid[i]).name in ("jaw_soft", "trunk_base")]
    if T is None:                                                    # Probelauf ohne Haemmer und Balken
        m.geom_contype[obs] = m.geom_conaffinity[obs] = 0
    _W.update(m=m, c=c, T=T, g=g, z=z, sl=sl, W=S.wheel_geoms(m), act={m.actuator(i).name: i for i in range(m.nu)}, tb=m.body("trunk_base").id, u0=S.stand_pose()[1], obs=obs, hull=hull, bq=m.joint("buzzer").qposadr[0],
              cut=dict(a=(x0, -.08), b=(-.08, 2.12), c=(2.12, c.bx[1] + .42), d=(c.bx[1] + .42, c.buzz)), buz=m.geom("buzzer").id)


def fresh(j=0):
    m, c = _W["m"], _W["c"]; d = S.make_data(m, c, c.ramp()[0][0] + .30); d.qvel[0] = V0
    if j:
        g = np.random.default_rng(j).uniform(-1, 1, 4); d.qpos[1] += .003 * g[0]; d.qpos[0] += .003 * g[1]; d.qvel[0] += .05 * g[2]
        d.qpos[3:7] = S.arena.qmul(S.arena.qz(.017 * g[3]), d.qpos[3:7])
    for g in _W["W"]:
        b = m.geom_bodyid[g]; a = m.body_jntadr[b]; d.qvel[m.jnt_dofadr[a]] = V0 / .015 * (1 if (d.xmat[b].reshape(3, 3) @ m.jnt_axis[a])[1] > 0 else -1)
    N.place(m, d, c, _W["T"] if _W["T"] is not None else [2.] * 5); mujoco.mj_forward(m, d); return d


def grab(d):
    s = np.zeros(mujoco.mj_stateSize(_W["m"], STATE)); mujoco.mj_getState(_W["m"], d, s, STATE); return s


def look(d):
    c = d.geom_xpos[_W["W"]].mean(0); x = float(c[0]); a = float(np.interp(x, _W["g"], _W["sl"])); z = float(np.interp(x, _W["g"], _W["z"])); R = d.xmat[_W["tb"]].reshape(3, 3); f, u = R[:, 0], R[:, 2]
    N_ = np.array([-math.sin(a), 0, math.cos(a)]); T = np.array([math.cos(a), 0, math.sin(a)])
    return dict(x=x, e=math.atan2(f @ N_, f @ T), rate=-float(d.qvel[4]), roll=float(-R[2, 1]), yaw=float(f[1]), y=float(c[1]), h=float(c[2] - z - .015), up=float(u @ N_), v=float(d.qvel[:3] @ T), vy=float(d.qvel[1]), hb=float(d.qpos[2] - c[2] + .015))


def top(d): return max(float((V @ d.geom_xmat[i].reshape(3, 3)[2]).max() + d.geom_xpos[i][2]) for i, V in _W["hull"])


def run(kind, p, st=None, j=0, record=False, hold=0.):
    """Ein Abschnitt. hold: so lange nach dem Buzzer weiterrechnen."""
    m, act, u0, c = _W["m"], _W["act"], _W["u0"], _W["c"]
    if st is None:
        d = fresh(j)
    else:
        d = mujoco.MjData(m); mujoco.mj_setState(m, d, st, STATE); mujoco.mj_forward(m, d); mujoco.mj_setState(m, d, st, STATE)
    p = np.asarray(p) * scale(kind); n = NK[kind]; K, G = p[:4 * n].reshape(4, n), p[4 * n:]; sub = int(round(DT / m.opt.timestep)); s0, s1 = _W["cut"][kind]; kn = np.linspace(0, 1, n); z = look(d)
    Q, LOG, why, cost, hit = [], [], "Zeit um", 0., None; x0 = z["x"]; far = x0; lim = dict(a=2.4, b=2.0, c=2.6, d=2.6)[kind] + hold
    for k in range(int(lim / DT)):
        if kind != "d" and z["x"] >= s1:
            sc = 6 + .5 * z["v"] - 2 * abs(z["e"]) - .3 * min(abs(z["rate"]), 8) - 5 * abs(z["y"]) - 2 * abs(z["yaw"]) - 2 * abs(z["roll"]) - .5 * abs(z["vy"]) - .3 * min(abs(d.qvel[3]) + abs(d.qvel[5]), 10)
            return dict(score=sc - cost, why="ok", z=z, st=grab(d), Q=Q, LOG=LOG, t=d.time)
        u_ = (z["x"] - s0) / (s1 - s0); v = {q: float(np.interp(u_, kn, K[a])) for a, q in enumerate(CH)}
        if kind == "c":                                              # Grundhaltung: vor den Balken in die Hocke
            b = float(np.interp(z["x"], [c.bx[0] - 1.05, c.bx[0] - .25, c.bx[1] + .12, c.bx[1] + .42], [0, 1, 1, .6]))
        elif kind == "d":
            b = float(np.interp(z["x"], [s0, s0 + .5], [.6, 0]))
        else:
            b = 0.
        for q, w in zip(CH, CROUCH):
            v[q] += b * w
        v["head_pitch"] = b * NOD
        g = np.array([-1.8, -.15, -3.6, -.15]) + G[:4] * [1, .15, 1, .15]
        v["hip_pitch"] += g[0] * z["e"] + g[1] * z["rate"]; v["ankle"] += g[2] * z["e"] + g[3] * z["rate"]
        v["hip_roll"] = G[4] * z["roll"] + .15 * G[5] * d.qvel[3]; v["hip_yaw"] = G[6] * z["yaw"] + 3 * G[7] * z["y"] + .3 * G[8] * z["vy"] + .1 * G[9] * d.qvel[5]; v["head_yaw"] = 0.
        u = u0.copy(); put(u, u0, act, v); d.ctrl[:] = u
        for _ in range(sub):
            mujoco.mj_step(m, d)
        if record:
            Q.append(d.qpos.copy())
        z = look(d); far = max(far, min(z["x"], s1)); LOG.append((d.time, z["x"], z["v"], z["e"], z["roll"], z["yaw"], z["y"], z["h"], z["up"], top(d) if kind == "c" or record else 0., d.qpos[_W["bq"]]))
        cost += DT * (2 * z["e"] ** 2 + .02 * min(z["rate"] ** 2, 100) + 2 * z["roll"] ** 2 + 2 * z["yaw"] ** 2 + 20 * z["y"] ** 2 + (30 * max(0., z["h"] - .008) if kind != "b" else 0.))
        if kind == "c":
            for q in c.bx:
                if abs(z["x"] - q) < .14:
                    cost += 1.2 * min(1, max(0., LOG[-1][9] - (c.bz - .008)) / .05)
        if hit is None and kind == "d" and d.qpos[_W["bq"]] > .008:
            hit = d.time; vh = LOG[-2][2] if len(LOG) > 1 else z["v"]
        cg = d.contact.geom
        if _W["T"] is not None and len(cg) and np.isin(cg, _W["obs"]).any():
            why = "getroffen"; break
        if z["up"] < .5 or z["h"] > .10 or z["hb"] < .02 or abs(z["y"]) > .19:
            why = "gekippt" if z["up"] < .5 or z["hb"] < .02 else "daneben"; break
        if hit is not None and d.time > hit + max(.6, hold):
            why = "buzzer"; break
    sc = far - x0 - 1.2 * cost
    if hit is not None:
        sc += 3 + (4 + 2 * z["up"] - abs(z["roll"]) - .3 * min(5, abs(z["rate"])) if why == "buzzer" else 1.5 * (d.time - hit)) - .4 * max(0, vh - .8)
    return dict(score=float(sc), why=why, z=z, st=grab(d), Q=Q, LOG=LOG, t=d.time, hit=hit)


def full(f, j=0, record=True, hold=0.):
    st, Q, LOG = None, [], []
    for k in ORDER:
        if k not in f:
            break
        r = run(k, f[k], st, j, record, hold if k == "d" else 0.); Q += r["Q"]; LOG += r["LOG"]
        if r["why"] != "ok":
            break
        st = r["st"]
    r.update(Q=np.array(Q), LOG=LOG, last=k if r["why"] != "ok" else r.get("last", k)); return r


def initm(k, f, J, c): setup(c, f.get("T")); _W.update(cache={}, mj=(k, f, J))


def costm(p):
    k, f, J = _W["mj"]; s = []
    for j in J:
        if k == "a":
            s.append(run("a", p, j=j)["score"]); continue
        if j not in _W["cache"]:
            _W["cache"][j] = full({q: f[q] for q in ORDER[:ORDER.index(k)]}, j, False)
        a = _W["cache"][j]; s.append(run(k, p, a["st"], j)["score"] if a["why"] == "ok" else -3)
    return -(.8 * np.mean(s) + .2 * np.min(s)) + .002 * float(np.sum(np.square(p)))


def trial(a): r = full(a[0], a[1], False); return r["why"], r["z"]["x"], r["last"]
def fmt(r): return r["last"], r["why"], round(r["score"], 2), "t", round(r["t"], 2), {k: round(v, 3) for k, v in r["z"].items()}


def table(r, step=5):
    print("   t     x     v   nick  roll  gier     y      h    up   Kopf  Buzzer")
    for q in r["LOG"][::step]:
        print(f"{q[0]:5.2f} {q[1]:6.2f} {q[2]:5.2f} {math.degrees(q[3]):5.0f} {math.degrees(q[4]):5.0f} {math.degrees(q[5]):5.0f} {q[6]:6.3f} {q[7]:6.3f} {q[8]:5.2f} {q[9]:5.3f} {1000 * q[10]:5.1f}")


def timing(f, gap=.16):
    """Haemmer schwingen abwechselnd kurz hinter und kurz vor der Ente ueber die Bahn, die Balkenarme stehen quer, wenn sie darunter ist."""
    c = _W["c"]; L = full(f)["LOG"]; t, x = np.array([q[0] for q in L]), np.array([q[1] for q in L]); at = lambda s: float(np.interp(s, x, t))
    return np.array([at(c.hx[0]) + gap, at(c.hx[1]) - gap, at(c.hx[2]) + gap, at(c.bx[0]), at(c.bx[1])])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("a", nargs="?"); ap.add_argument("--gens", type=int, default=50); ap.add_argument("--lam", type=int, default=40); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--sigma", type=float, default=.4); ap.add_argument("--init"); ap.add_argument("--out"); ap.add_argument("--starts", type=int, default=1); ap.add_argument("--gap", type=float, default=.16); ap.add_argument("--set", nargs="*", help="Name=Wert fuer die Bahn")
    a = ap.parse_args(); t0 = time.time(); f = dict(np.load(a.a)) if a.a else {}
    if a.set:
        f["ck"], f["cv"] = np.array([s.split("=")[0] for s in a.set]), np.array([float(s.split("=")[1]) for s in a.set])
    c = course(f); setup(c, f.get("T"))
    if a.mode == "show":
        r = full(f); table(r); print(fmt(r)); raise SystemExit
    if a.mode == "time":
        f.pop("T", None); setup(c); f["T"] = timing(f, a.gap); setup(c, f["T"]); np.savez(a.out, **f); print("T", f["T"].round(3), fmt(full(f))); raise SystemExit
    if a.mode == "test":
        with mp.Pool(a.workers, initializer=setup, initargs=(c, f.get("T"))) as P:
            R = P.map(trial, [(f, 1000 + j) for j in range(a.lam)])
        print(a.a, "Buzzer", sum(r[0] == "buzzer" for r in R), "/", len(R), "| ueber die Bruecke", sum(r[1] > 2.0 for r in R), "| durch die Haemmer", sum(r[1] > 3.7 for r in R), "| unter den Balken durch", sum(r[1] > 5.1 for r in R)); raise SystemExit
    k = a.mode; x = np.load(a.init)[k] if a.init else np.zeros(dim(k))
    with mp.Pool(a.workers, initializer=initm, initargs=(k, f, range(a.starts), c)) as P:
        x, _ = cma_es(lambda X: P.map(costm, list(X), chunksize=1), x, a.sigma, a.gens, a.lam, np.random.default_rng(a.seed), log=lambda *q, **w: None)
    f[k] = x; np.savez(a.out, **f); print(a.out, fmt(full(f)), f"{time.time() - t0:.0f} s")
