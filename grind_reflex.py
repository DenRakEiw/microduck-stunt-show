"""Rail-Trick mit Reflex-Regler (nur CPU): Anlauf, Kicker, 90-Grad-Drehung, Landung, Grind.

Stufe A faehrt den Anlauf mit vorgedrehtem Kopf, Stufe B uebernimmt kurz vor dem
Kicker als Zeitplan der Servos plus Rueckfuehrung. Beide sucht die CMA-ES.
    python grind_reflex.py A --out renders/pool/ga.npz
    python grind_reflex.py B renders/pool/ga.npz --out renders/pool/gb.npz
"""
import argparse
import math
import multiprocessing as mp
import time

import mujoco
import numpy as np

import arena
import pool_track as PT
import stunt_track as S
from grind_check import measure
from stunt_reflex import cma_es

DT = 0.02
LANE = PT.RAIL_Y                    # Fahrspur; die Stange liegt PT.RAIL_DY daneben, unter der Flugbahn des Schwerpunkts
STATE = mujoco.mjtState.mjSTATE_INTEGRATION
CH = ("hip_pitch", "knee", "ankle", "hip_roll", "neck_pitch", "hip_yaw", "head_yaw")
NK, NT = 10, 11
TK = np.linspace(0, 1.0, NT)
NA, NB = NK * 5 + 8, NT * len(CH) + 12
SA = np.concatenate([np.full(NK * 3, .35), np.full(NK, .3), np.full(NK, .15), np.full(4, .6), np.full(4, .3)])
SB = np.concatenate([np.repeat([.4, .4, .4, .15, .35, .3, 1.2], NT), np.full(12, .6)])
_W = {}


def add_frames(spec, M, mu=0.15):
    """Flacher Kollisionsquader unter jedem Skaterahmen (im Robotermodell fehlt er)."""
    m0 = S.roller_spec().compile(); d0 = mujoco.MjData(m0); d0.qpos[:], _ = S.stand_pose(); mujoco.mj_forward(m0, d0)
    for side, y in (("l", 0.0405), ("r", -0.0407)):
        b = m0.body(f"ankle_{side}_v1").id; R = d0.xmat[b].reshape(3, 3)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, R.T.flatten())
        spec.body(f"ankle_{side}_v1").add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.016, 0.007, 0.004], quat=q, density=0,
            pos=R.T @ (np.array([M["mid"], y, M["ground"] + M["frame"] + 0.004]) - d0.xpos[b]), contype=1, conaffinity=1,
            friction=[mu, 0.001, 0.0001], group=3, name=f"grind_{side}")


def setup(full=True):
    try:
        import psutil
        psutil.Process().nice(getattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS", 10))
    except Exception:
        pass
    spec = S.roller_spec(); kit = arena.Kit(spec, 1, 1); wb = spec.worldbody; M = measure()
    wb.add_geom(name="deck_0", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1)
    PT.add_rail(kit, wb); add_frames(spec, M); PT.harden(spec)
    m = spec.compile(); W = S.wheel_geoms(m); box = [m.geom(f"grind_{s}").id for s in "lr"]
    for g in range(0 if full else m.ngeom):          # Suche: nur Raeder und Skaterahmen kollidieren
        if m.geom_bodyid[g] and g not in W and g not in box and not (m.geom(g).name or "").startswith(("kicker", "runin", "grind", "deck")):
            m.geom_contype[g] = m.geom_conaffinity[g] = 0
    P = np.vstack([PT.runin_profile(), PT.kicker_profile()[1:]]); Q = [P[0]]
    for p, q in zip(P, P[1:]):
        n = max(1, int(np.linalg.norm(q - p) / 0.01)); Q += [p + (q - p) * (i + 1) / n for i in range(n)]
    Q = np.array(Q); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    th = np.arctan2(np.gradient(Q[:, 1]), np.gradient(Q[:, 0])); th = np.convolve(np.pad(th, 3, mode="edge"), np.ones(7) / 7, mode="valid")
    x0 = PT.runin_profile()[1][0] - 0.10
    s0 = float(np.interp(x0, Q[:, 0], s)); sb = float(np.interp(PT.kicker_profile()[0][0] - 0.30, Q[:, 0], s))
    LW = [w for w in W if m.body(m.geom_bodyid[w]).name and _side(m, w) == "l"]; RW = [w for w in W if w not in LW]
    _W.update(m=m, W=W, LW=LW, RW=RW, box=box, rail=m.geom("grind_rail").id, floor=m.geom("deck_0").id, P=Q, s=s, th=th, x0=x0, s0=s0, sb=sb,
              kn=np.linspace(0, sb - s0, NK), act={m.actuator(i).name: i for i in range(m.nu)}, tr=m.body("trunk_base").id,
              stand=S.stand_pose(), dir={w: None for w in W})


def _side(m, g):
    b = m.geom_bodyid[g]
    while b:
        n = m.body(b).name
        if n.startswith("ankle_"):
            return n[6]
        b = m.body_parentid[b]
    return "?"


def put(u, u0, act, v):
    for n in ("hip_pitch", "knee", "ankle"):
        x = float(np.clip(v[n], -1.3, 1.3)); u[act["left_" + n]] = u0[act["left_" + n]] + x; u[act["right_" + n]] = u0[act["right_" + n]] - x
    for n, lim in (("hip_roll", .35), ("hip_yaw", .43)):
        x = float(np.clip(v[n], -lim, lim)); u[act["left_" + n]] = u0[act["left_" + n]] + x; u[act["right_" + n]] = u0[act["right_" + n]] + x
    u[act["neck_pitch"]] = u0[act["neck_pitch"]] + float(np.clip(v["neck_pitch"], -1, 1))
    u[act["head_yaw"]] = u0[act["head_yaw"]] + float(np.clip(v["head_yaw"], -2.9, 2.9))


def fresh(v0):
    W = _W; m = W["m"]; d = mujoco.MjData(m); q, u = W["stand"]
    d.qpos[:], d.ctrl[:] = q, u
    d.qpos[0], d.qpos[1] = W["x0"], LANE; d.qpos[2] += PT.RUN_Z + 0.0207; d.qvel[0] = v0
    mujoco.mj_forward(m, d)
    for g in W["W"]:
        b = m.geom_bodyid[g]; j = m.body_jntadr[b]
        d.qvel[m.jnt_dofadr[j]] = v0 / 0.015 * (1 if (d.xmat[b].reshape(3, 3) @ m.jnt_axis[j])[1] > 0 else -1)
    return d


def runA(p, v0=0.35, wind=2.0, record=False):
    W = _W; m, act = W["m"], W["act"]; d = fresh(v0); u0 = d.ctrl.copy()
    p = np.asarray(p) * SA; K, G = p[:NK * 5].reshape(5, NK), p[NK * 5:]
    i0 = int(np.argmin(abs(W["s"] - W["s0"]))); Q, good, s = [], 0.0, W["s0"]
    for k in range(150):
        c = d.geom_xpos[W["W"]].mean(0); lo, hi = max(0, i0 - 25), min(len(W["s"]), i0 + 26)
        i0 = lo + int(np.argmin((W["P"][lo:hi, 0] - c[0]) ** 2 + (W["P"][lo:hi, 1] - c[2]) ** 2)); s, th = W["s"][i0], W["th"][i0]
        R = d.xmat[W["tr"]].reshape(3, 3); yaw, roll = math.asin(np.clip(R[1, 0], -1, 1)), math.asin(np.clip(-R[1, 2], -1, 1))
        nose, rate = math.atan2(R[2, 0], R[0, 0]), -float(d.qvel[4])
        if s >= W["sb"]:
            st = np.zeros(mujoco.mj_stateSize(m, STATE)); mujoco.mj_getState(m, d, st, STATE)
            sc = 6 - 6 * abs(d.qpos[1] - LANE) - 2 * abs(yaw) - 2 * abs(roll) - .5 * abs(d.qvel[1]) - .1 * np.abs(d.qvel[3:6]).sum() - .5 * abs(nose) + .5 * d.qvel[0]
            return dict(score=sc, ok=True, v=float(d.qvel[0]), y=float(d.qpos[1] - LANE), yaw=yaw, roll=roll, nose=nose, st=st, k=k, Q=np.array(Q))
        h = [np.interp(s - W["s0"], W["kn"], K[i]) for i in range(5)]
        err = nose - th - h[4]
        v = dict(hip_pitch=h[0] + (G[0]) * err + .15 * G[1] * rate, knee=h[1], ankle=h[2] + G[2] * err + .15 * G[3] * rate,
                 hip_roll=G[4] * roll + .15 * G[5] * d.qvel[3], neck_pitch=h[3], hip_yaw=G[6] * yaw + 3 * G[7] * (d.qpos[1] - LANE),
                 head_yaw=wind * min(1.0, k * DT / 0.8))
        u = u0.copy(); put(u, u0, act, v); d.ctrl[:] = u
        for _ in range(int(round(DT / m.opt.timestep))):
            mujoco.mj_step(m, d)
        if record:
            Q.append(d.qpos.copy())
        up = R[2, 2] * math.cos(th) - R[0, 2] * math.sin(th)
        if up < 0.45 or abs(d.qpos[1] - LANE) > 0.13:
            break
    return dict(score=(s - W["s0"]) - .1 * abs(roll), ok=False, s=s)


TC = np.concatenate([np.arange(0, .32, .04), [.4, .5, .65, .85]])        # Stufe C: feiner Zeitplan ab kurz vor der Landung
NC = len(TC) * len(CH) + 14
SC = np.concatenate([np.repeat([.3, .3, .3, .12, .3, .2, .8], len(TC)), np.full(14, .6)])


def runB(w, st, wind=2.0, seconds=1.1, record=False, c=None, k0=0, lip=None, stop=None):
    W = _W; m, act = W["m"], W["act"]; d = mujoco.MjData(m); u0 = W["stand"][1].copy()
    mujoco.mj_setState(m, d, st, STATE); mujoco.mj_forward(m, d); mujoco.mj_setState(m, d, st, STATE)
    w = np.asarray(w) * SB; K = w[:NT * len(CH)].reshape(len(CH), NT); G = w[NT * len(CH):]
    Q, td, grind, why, pre, xs = [], None, 0.0, "Zeit um", 0.0, []
    if c is not None:
        c = np.asarray(c) * SC; KC = c[:len(TC) * len(CH)].reshape(len(CH), len(TC)); GC = c[len(TC) * len(CH):]
    sub = int(round(DT / m.opt.timestep)); y0 = PT.RAIL_Y + PT.RAIL_DY; both = top = 0.0
    for k in range(k0, int(seconds / DT)):
        if k == stop:
            s2 = np.zeros(mujoco.mj_stateSize(m, STATE)); mujoco.mj_getState(m, d, s2, STATE)
            return dict(st=s2, lip=lip, k=k, Q=np.array(Q), u=d.ctrl.copy())
        t = k * DT; R = d.xmat[W["tr"]].reshape(3, 3)
        nose, roll, rate, rr = math.asin(np.clip(R[2, 0], -1, 1)), math.asin(np.clip(R[2, 1], -1, 1)), -float(d.qvel[4]), float(d.qvel[3])
        x = d.geom_xpos[W["W"]][:, 0].mean()
        th = float(np.interp(x, W["P"][:, 0], W["th"])) if lip is None else 0.0
        v = {n: float(np.interp(t, TK, K[i])) for i, n in enumerate(CH)}; v["head_yaw"] += wind
        g = G[:4] if lip is None else (G[4:8] if td is not None else np.zeros(4))
        base = np.array([-1.8, -.15, -3.6, -.15]) if lip is None else (np.array([0, 0, -2., -.15]) if td is not None else np.zeros(4))
        e = nose - th
        v["hip_pitch"] += (base[0] + g[0]) * e + (base[1] + .15 * g[1]) * rate; v["ankle"] += (base[2] + g[2]) * e + (base[3] + .15 * g[3]) * rate
        if td is not None:
            v["hip_roll"] += G[8] * roll + .15 * G[9] * rr
        if c is not None:                            # Feinplan plus Rueckfuehrung quer zur Stange
            tc = t - k0 * DT
            for i, n in enumerate(CH):
                v[n] += float(np.interp(tc, TC, KC[i]))
            sg = 1.0 if R[1, 0] > 0 else -1.0
            yo, vy = sg * float(d.qpos[1] - y0), sg * float(d.qvel[1]); dyaw = sg * math.atan2(R[1, 0], R[0, 0]) - math.pi / 2
            v["hip_pitch"] += GC[0] * e + .15 * GC[1] * rate + 6 * GC[2] * yo + GC[3] * vy
            v["ankle"] += GC[4] * e + .15 * GC[5] * rate + 6 * GC[6] * yo + GC[7] * vy
            v["hip_roll"] += GC[8] * roll + .15 * GC[9] * rr
            v["hip_yaw"] += GC[10] * dyaw + .15 * GC[11] * d.qvel[5]; v["head_yaw"] += 3 * GC[12] * dyaw + .5 * GC[13] * d.qvel[5]
        u = u0.copy(); put(u, u0, act, v); d.ctrl[:] = u
        for _ in range(sub):
            mujoco.mj_step(m, d)
            on = [any(W["rail"] in d.contact[i].geom and b in d.contact[i].geom for i in range(d.ncon)) for b in W["box"]]
            up = d.xmat[W["tr"]][8]
            if any(on) and up > .5:
                grind += m.opt.timestep * (.5 + .5 * all(on)); both += m.opt.timestep * all(on)
                xs.append(float(d.qpos[0]))
            if td is not None and up > .6 and d.qpos[2] > PT.RAIL_Z + .065 and abs(d.qpos[1] - y0) < .05:
                top += m.opt.timestep * up
            low = min(d.geom_xpos[g][2] for g in W["W"]) - .015
            if lip is None and min(d.geom_xpos[g][0] for g in W["W"]) > PT.LIP_X:
                lip = d.time
                R = d.xmat[W["tr"]].reshape(3, 3); pre = d.qvel[0] + d.qvel[2]
            if lip is not None and td is None and d.time - lip > .12 and d.qvel[2] < 0 and (any(on) or low < PT.RAIL_Z - .017):
                R = d.xmat[W["tr"]].reshape(3, 3); yw = abs(math.atan2(R[1, 0], R[0, 0]))
                yl, yr = (np.mean([d.geom_xpos[g][1] for g in W[s]]) - y0 for s in ("LW", "RW"))
                zz = np.ptp([d.geom_xpos[g][2] for g in W["W"]])
                cy = (d.subtree_com[W['tr']][1] - y0) * 1000; cv = d.qvel[1]
                td = dict(com=cy, vy=float(cv), t=d.time - lip, yaw=math.degrees(yw), tilt=math.degrees(math.acos(np.clip(R[2, 2], -1, 1))), yl=yl * 1000, yr=yr * 1000, dz=zz * 1000,
                          x=float(d.qpos[0]), w=float(np.linalg.norm(d.qvel[3:6])))
        if record:
            Q.append(d.qpos.copy())
        R = d.xmat[W["tr"]].reshape(3, 3)
        if (R[2, 2] < .35 if lip is not None else R[2, 2] * math.cos(th) - R[0, 2] * math.sin(th) < .35) or (lip is None and abs(d.qpos[1] - LANE) > .13):
            why = "gekippt"; break
        if d.qpos[2] < .2 and lip is not None:
            why = "unten"; break
    if lip is None:
        sc = -3 + d.qpos[0] - PT.LIP_X
    elif td is None:
        sc = -1.5 + .3 * pre - math.acos(np.clip(R[2, 2], -1, 1))
    else:
        E = lambda a, b: 1 / (1 + abs(a) / b)
        sc = 1.5 * E(td["yaw"] - 90, 25) + 1.5 * E(td["tilt"], 15) + E(td["yl"], 25) + E(td["yr"], 25) + .5 * E(td["dz"], 20) + .3 * E(td["w"], 4) + 2 * E(td["com"], 12) + .7 * E(td["vy"], .1)
        sc += .5 * (-.72 < td["x"] < .1) + 12 * min(grind, .8) + 8 * min(top, .8) + 4 * min(max(xs) - min(xs) if xs else 0, 1.1)
    r = dict(score=sc, grind=grind, beide=both, weg=(max(xs) - min(xs)) if xs else 0.0, oben=top, why=why, td=td)
    if record:
        r["Q"] = np.array(Q)
    return r


def fa(p): return -runA(p)["score"] + .001 * float(np.sum(np.square(p)))
def ib(st): setup(); _W["st"] = st
def fb(w): return -runB(w, _W["st"])["score"] + .001 * float(np.sum(np.square(w)))


def ic(w, s): setup(); _W.update(wb=w, sc=s)
def fc(c): return -runB(_W["wb"], _W["sc"]["st"], c=c, k0=_W["sc"]["k"], lip=_W["sc"]["lip"], seconds=1.5)["score"] + .001 * float(np.sum(np.square(c)))


def full(f, seconds=1.5):
    """Alle Stufen hintereinander; jede beginnt exakt im Endzustand der vorigen."""
    A = runA(f["pa"], record=True)
    if "c" not in f:
        B = runB(f["w"], A["st"], record=True, seconds=seconds); B["Q"] = np.vstack([A["Q"], B["Q"]]); return B
    b = runB(f["w"], A["st"], record=True, stop=int(f["kc"]))
    if "e" in f:
        C = runB(f["w"], b["st"], c=f["c"], k0=b["k"], lip=b["lip"], seconds=3, record=True, stop=int(f["kd"]))
        D = runD(f["e"], C["st"], f["ud"], record=True); D["Q"] = np.vstack([A["Q"], b["Q"], C["Q"], D["Q"]]); return D
    C = runB(f["w"], b["st"], c=f["c"], k0=b["k"], lip=b["lip"], seconds=seconds, record=True)
    C["Q"] = np.vstack([A["Q"], b["Q"], C["Q"]]); return C


TD = np.array([0, .06, .12, .18, .25, .35, .5, .8, 1.3])          # Stufe D: von der Stange auf den Boden
ND = len(TD) * len(CH) + 12
SD = np.concatenate([np.repeat([.4, .4, .4, .15, .3, .3, 1.0], len(TD)), np.full(12, .6)])


def runD(e, st, u1, seconds=1.8, record=False):
    """Absteigen: Zeitplan ab dem letzten Servostand; am Boden zieht der Regler in den Stand."""
    W = _W; m, act = W["m"], W["act"]; d = mujoco.MjData(m); u0 = W["stand"][1]
    mujoco.mj_setState(m, d, st, STATE); mujoco.mj_forward(m, d); mujoco.mj_setState(m, d, st, STATE)
    e = np.asarray(e) * SD; K = e[:len(TD) * len(CH)].reshape(len(CH), len(TD)); G = e[len(TD) * len(CH):]
    Q, good, tg, why, still = [], 0.0, None, "Zeit um", 0.0
    for k in range(int(seconds / DT)):
        t = k * DT; R = d.xmat[W["tr"]].reshape(3, 3)
        nose, roll, rate, rr = math.asin(np.clip(R[2, 0], -1, 1)), math.asin(np.clip(R[2, 1], -1, 1)), -float(d.qvel[4]), float(d.qvel[3])
        v = {n: float(np.interp(t, TD, K[i])) for i, n in enumerate(CH)}; g = G[:6] if tg is None else G[6:]
        b = (0, 0, 0, 0) if tg is None else (-1.8, -.15, -3.6, -.15)
        v["hip_pitch"] += (b[0] + g[0]) * nose + (b[1] + .15 * g[1]) * rate; v["ankle"] += (b[2] + g[2]) * nose + (b[3] + .15 * g[3]) * rate
        v["hip_roll"] += g[4] * roll + .15 * g[5] * rr
        w = min(1.0, t / .25); u = u0.copy(); put(u, u0, act, v); d.ctrl[:] = (1 - w) * (u1 + u - u0) + w * u
        for _ in range(int(round(DT / m.opt.timestep))):
            mujoco.mj_step(m, d)
        if record:
            Q.append(d.qpos.copy())
        up = d.xmat[W["tr"]][8]; low = min(d.geom_xpos[g][2] for g in W["W"]) - .015
        if tg is None and low < .006:
            tg = t; hit = up
        if tg is not None:
            good += DT * max(0, up) * (d.qpos[2] > .09); still = float(np.abs(d.qvel[:6]).sum())
        else:
            good += .3 * DT * max(0, up)
        if up < .3 or d.qpos[2] < .06:
            why = "gekippt"; break
    r = dict(score=4 * good + (1.5 * hit if tg is not None else 0) + (2 + 2 * up + 1 / (1 + still) if why == "Zeit um" and tg is not None else 0), why=why, tg=tg, up=up, still=still, t=(k + 1) * DT)
    if record:
        r["Q"] = np.array(Q)
    return r


def idd(st, u): setup(); _W.update(sd=st, ud=u)
def fd(e): return -runD(e, _W["sd"], _W["ud"])["score"] + .001 * float(np.sum(np.square(e)))


def fmt(r): return {k: (round(float(v), 3) if isinstance(v, (float, np.floating)) else ({a: round(float(b), 2) for a, b in v.items()} if isinstance(v, dict) else v)) for k, v in r.items() if k not in ("st", "Q")}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("a", nargs="?")
    ap.add_argument("--gens", type=int, default=60); ap.add_argument("--lam", type=int, default=48); ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--kc", type=int, default=17); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--sigma", type=float, default=.4); ap.add_argument("--init"); ap.add_argument("--out")
    a = ap.parse_args(); t0 = time.time(); setup(); rng = np.random.default_rng(a.seed)
    if a.mode == "D":
        z = dict(np.load(a.a)); b = runB(z["w"], runA(z["pa"])["st"], stop=int(z["kc"]))
        s = runB(z["w"], b["st"], c=z["c"], k0=b["k"], lip=b["lip"], seconds=3, stop=a.kc)
        dd = mujoco.MjData(_W["m"]); mujoco.mj_setState(_W["m"], dd, s["st"], STATE); u = s["u"]
        x = np.zeros(ND); print("Start", dd.qpos[:3].round(3), fmt(runD(x, s["st"], u)))
        with mp.Pool(a.workers, initializer=idd, initargs=(s["st"], u)) as P:
            x, f = cma_es(lambda X: P.map(fd, list(X), chunksize=2), x, a.sigma, a.gens, a.lam, rng)
        np.savez(a.out, **{k: v for k, v in z.items() if k != "f"}, e=x, kd=a.kc, ud=u); print(fmt(runD(x, s["st"], u)), f"{time.time() - t0:.0f} s")
    elif a.mode == "C":
        z = np.load(a.a); pa, w = z["pa"], z["w"]; s = runB(w, runA(pa)["st"], stop=a.kc); x = np.load(a.init)["c"] if a.init else np.zeros(NC)
        go = lambda x: runB(w, s["st"], c=x, k0=s["k"], lip=s["lip"], seconds=1.5)
        print("Start", fmt(go(x)))
        with mp.Pool(a.workers, initializer=ic, initargs=(w, s)) as P:
            x, f = cma_es(lambda X: P.map(fc, list(X), chunksize=2), x, a.sigma, a.gens, a.lam, rng)
        np.savez(a.out, pa=pa, w=w, c=x, kc=a.kc, f=f); print(fmt(go(x)), f"{time.time() - t0:.0f} s")
    elif a.mode == "A":
        x = np.load(a.init)["pa"] if a.init else np.concatenate([np.zeros(NK * 5), np.array([-3, -1, -6, -1]) / .6, np.zeros(4)])
        print("Start", fmt(runA(x)))
        with mp.Pool(a.workers, initializer=setup) as P:
            x, f = cma_es(lambda X: P.map(fa, list(X), chunksize=2), x, a.sigma, a.gens, a.lam, rng)
        np.savez(a.out, pa=x); print(fmt(runA(x)), f"{time.time() - t0:.0f} s")
    else:
        pa = np.load(a.a)["pa"]; st = runA(pa)["st"]
        if a.init:
            x = np.load(a.init)["w"]
        else:
            x = np.zeros(NB); x[NT * 6:NT * 7] = np.interp(TK, [0, .16, .3, 1], [0, 0, -4, -4]) / 1.2
        print("Start", fmt(runB(x, st)))
        with mp.Pool(a.workers, initializer=ib, initargs=(st,)) as P:
            x, f = cma_es(lambda X: P.map(fb, list(X), chunksize=2), x, a.sigma, a.gens, a.lam, rng)
        np.savez(a.out, pa=pa, w=x, f=f); print(fmt(runB(x, st)), f"{time.time() - t0:.0f} s")
