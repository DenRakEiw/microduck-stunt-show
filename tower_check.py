"""Hochhaus-Sprung nachmessen: Schlitten (0.7 kg, reibungsarm) faehrt die Mega-Rampe, dazu die Flugbahn.

    python tower_check.py                 # Tabelle: Absprungtempo, Flugzeit, Landepunkt, Aufprall quer zur Bahn
"""
import math
import multiprocessing as mp

import mujoco
import numpy as np

import arena
import stunt_track as S

HARD = [0.004, 1.0]


def ride(tr, v0=0.3, T=3.0):
    spec = mujoco.MjSpec(); spec.option.timestep = 0.001
    kit, wb = arena.Kit(spec, 1, 1), spec.worldbody
    S.add_surface(kit, wb, tr.inrun_profile(), tr.half_w, (1, 0, 0, 1), "inrun", walls=False)
    S.add_surface(kit, wb, tr.landing_profile(), tr.half_w, (0, 0, 1, 1), "land", walls=False)
    for g in spec.geoms:
        g.solref = HARD; g.solmix = 100.0
    x0 = tr.start_x; a = math.radians(tr.inrun_deg); n = np.array([math.sin(a), 0, math.cos(a)])
    b = wb.add_body(name="sled", pos=(np.array([x0, 0, tr.height(x0)]) + 0.030 * n).tolist(), quat=arena.qy(a)); b.add_freejoint()
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[.045, .04, .006], mass=.7, contype=0, conaffinity=0)
    for x in (-.033, .033):
        for y in (-.04, .04):
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.015, 0, 0], pos=[x, y, -.012], mass=.001, contype=1, conaffinity=1,
                       friction=[.002, 0, 0], priority=1, solref=HARD)
    m = spec.compile(); d = mujoco.MjData(m); d.qvel[0], d.qvel[2] = v0 * math.cos(a), -v0 * math.sin(a)
    X, V = [], []
    for _ in range(int(T / m.opt.timestep)):
        mujoco.mj_step(m, d); X.append(d.qpos[:3].copy()); V.append(d.qvel[:3].copy())
    X, V = np.array(X), np.array(V); i = int(np.argmax(X[:, 0] > 0.0)); v = V[i]
    # freier Flug ab der Kante, Aufprall quer zur Landebahn
    P = tr.landing_profile(); t = np.arange(0, 2, .001)
    x, z = X[i, 0] + v[0] * t, X[i, 2] - .027 + v[2] * t - 4.905 * t ** 2
    zt = np.interp(x, P[:, 0], P[:, 1], left=-9); h = np.where((x > tr.gap) & (z <= zt))[0]
    if not len(h) or z[np.argmax(x > tr.gap)] < tr.land_z:
        return dict(v=float(np.hypot(v[0], v[2])), ok=False)
    k = h[0]; s = math.atan2(np.interp(x[k] + .02, P[:, 0], P[:, 1]) - np.interp(x[k] - .02, P[:, 0], P[:, 1]), .04)
    vx, vz = v[0], v[2] - 9.81 * t[k]; vn = abs(-math.sin(s) * vx + math.cos(s) * vz)
    return dict(v=float(np.hypot(v[0], v[2])), ok=True, t=float(t[k]), x=float(x[k]), quer=float(vn), fall=float(vn ** 2 / 19.62), frei=float(z[np.argmax(x > tr.gap)] - tr.land_z),
                hoch=float(z.max() - tr.lip_z), ende=float(X[-1, 0]), vmax=float(np.linalg.norm(V[:i], axis=1).max()))


def job(k):
    deck, kick, gap, ldeg, drop = k
    tr = S.Track(deck_z=1.15 + deck, inrun_deg=38, top_r=.8, dip_r=1.3, kick_deg=kick, lip_z=1.15, gap=gap, land_z=1.15 - drop, land_deg=ldeg, land_r=2.2,
                 runout=1.6, half_w=.24, kick_len=.15)
    a = math.radians(ldeg); hang = gap + (tr.land_z - tr.land_r * (1 - math.cos(a)) - .02) / math.tan(a)      # Ende des geraden Hangs
    try:
        return k, ride(tr), tr.inrun_profile()[0][0], tr.landing_profile()[-1][0], hang
    except ValueError as e:
        return k, str(e), 0, 0, 0


if __name__ == "__main__":
    J = [(d, k, g, l, s) for d in (1.1, 1.4) for k in (12, 18, 24) for g in (1.0, 1.25, 1.5) for l in (26, 32) for s in (.1, .25)]
    print("Hoehe Kante Luecke Landung Stufe | Tempo, Flug, hoch, landet (Hang bis), Reserve, Fall aus | Rampe")
    with mp.Pool(6) as P:
        for k, r, a, b, hang in P.imap(job, J):
            if not isinstance(r, str) and r["ok"] and r["x"] < hang - .1:
                print(*k, f"| {r['v']:.2f} m/s {r['t']:.2f} s {r['hoch'] * 100:.0f} cm, {r['x']:.2f} ({hang:.2f}), {r['frei'] * 100:.0f} cm, {r['fall'] * 100:.0f} cm | {a:.2f}..{b:.2f}")
