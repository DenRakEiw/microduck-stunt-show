"""Backflip mit Landung: Landehuegel wird an die Flugbahn gelegt, danach Test mit Stoerungen."""
import json
import math
import sys
from multiprocessing import Pool

import numpy as np

import bmx_jump as J
import bmx_ride as B
from stunt_reflex import cma_es

_C = {}


def landing(R, over, rl, vor=.05, slope_add=0.):
    """Landehuegel tangential zur Flugbahn in dem Moment, in dem das Rad um over (rad) ueber die Flugrichtung hinaus gedreht ist."""
    o = R.run(2.8); k = np.where(o[:, 11] > 0)[0][0]; q = o[k + 1:]; W = np.unwrap(q[:, 4]); vx, vz = np.gradient(q[:, 1], .02), np.gradient(q[:, 3], .02); g = np.arctan2(vz, vx); e = W - 2 * math.pi - g - over; i = np.where(e > 0)[0]
    if not len(i) or i[0] < 10:
        return None
    i = i[0]; a = g[i] + slope_add; n = np.array([-math.sin(a), math.cos(a)]); c = q[i, [11, 13]] - n * B.R; t = np.array([math.cos(a), math.sin(a)])      # unter dem Hinterrad
    if c[1] < .2:
        return None
    top = c - t * vor; A = J.arc((0., 0.), a, 0, rl); drop = top[1] + A[-1][1] * 1.; h = -A[-1][1]
    L = (top[1] - h) / -math.sin(a)
    if L < .15:
        return None
    p = top + t * L; prof = [tuple(top)] + [(p[0] + x, p[1] + z) for x, z in A] + [(p[0] + A[-1][0] + 5., 0.)]
    return prof, dict(t=q[i, 0] - q[0, 0], winkel=math.degrees(a), x=c[0], z=c[1], fall=math.hypot(vx[i], vz[i]))


def ride(geo, seed=None, ctrl=None, rec=False, look=False, decorate=None, T=4.2):
    """geo = (Federhaerte, H, r, Rampenwinkel, gerades Ende, over, Auslauf-Radius)"""
    key = (geo, look)
    if key not in _C:
        _C.clear(); B.SHOCK["k"] = geo[0]; a = (geo[1], geo[2], math.radians(geo[3]), geo[4]); l = landing(J.Ride(*a), geo[5], geo[6], *geo[7:]); _C[key] = l and (J.Ride(*a, land=l[0], look=look, decorate=decorate), l[1])
    if _C[key] is None:
        return None
    R, info = _C[key]; return R.run(T, ctrl, seed, rec=rec), info, R


def verdict(o):
    """Gelandet und weitergefahren? Drehung, Tempo und Neigung am Ende."""
    e = o[-1]; up = abs(math.degrees(e[5])) < 25 and e[17] > .85 and e[9] + e[8] > 0; return up and o[:, 1].max() > 3.0 and math.degrees(e[4]) > 300, math.degrees(e[4]), e[7], math.degrees(e[5]), e[1], e[2]


def job(a):
    r = ride(*a)
    return a, r and (verdict(r[0]), r[1])


def score(a):
    """Anteil gestandener Laeufe einer Bahn, dazu die Schieflage beim Aufsetzen."""
    geo, seeds = a; n, T = 0, []
    for s in seeds:
        r = ride(geo, s)
        if r is None:
            return geo, 0, 99., None
        o = r[0]; n += bool(verdict(o)[0]); i = np.where((o[:, 11] > .5) & ((o[:, 8] > 0) | (o[:, 9] > 0)))[0]; T.append(math.degrees(math.acos(np.clip(o[i[0] - 1, 17], -1, 1))) if len(i) else 90)
    return geo, n, float(np.median(T)), r[1]


GEOS = [(792.008, 2.69, .491, 48.797, .181, .327, 1.146, .034), (667.021, 2.222, .461, 48.197, .175, .196, 1.337, .118), (930.703, 2.382, .442, 53.373, .105, .34, 1.383, .114), (736.086, 2.456, .486, 53.245, .162, .353, 1.307, .042)]
SC = np.array([.03, .05, .03, .05, .12, .10, .20, .08, .10] + [.4] * 7 + [.3] * 7 + [.4] * 7)


def control(p, S):
    """Koerperhaltung aus den Suchwerten: Vorhalt im Anlauf, Kopf und Huefte auf der Rampe und in der Luft, Lenkwerte je Abschnitt."""
    p = np.asarray(p, float) * SC; A = S.act; J.BIAS[:] = p[:3]; J.KRAMP[:] = p[9:16]; J.KFLAT[:] = p[16:23]; K0 = p[16:23].copy(); st = dict(air=False)

    def f(t, W, rot, S):
        u = np.zeros(S.m.nu); x = W[1][0]
        if W[0][0] > -.02:
            st["air"] = True
        if st["air"] and rot > 4.5:                                                     # nach dem Salto: eigene Lenkwerte, kein Vorhalt
            J.KRAMP[:] = p[23:30]; J.BIAS[:] = 0; return u
        if x > J.RAMP_X:
            i = int(st["air"]); u[A["head_yaw"]] += p[3 + i]; u[A["head_roll"]] += p[5 + i]
            for s in ("left", "right"):
                u[A[s + "_hip_roll"]] += p[7 + i]
        else:
            J.KFLAT[:] = K0
        return u
    return f


def cost(a):
    geo, p, seed = a; r = ride(geo, None, T=.02); R = r[2]; o = R.run(3.6, control(p, R.S), seed); pen = .01 * float(np.sum(np.square(p))); k = np.where(o[:, 11] > 0)[0]
    if not len(k) or k[0] + 26 > len(o):
        return 30 + pen, False
    i = np.where((o[k[0] + 12:, 8] > 0) | (o[k[0] + 12:, 9] > 0))[0]; i = i[0] + k[0] + 12 if len(i) else len(o) - 1; ok = np.abs(np.degrees(o[i:, 5])) < 50; ok &= o[i:, 17] > .5; n = len(ok) if ok.all() else int(np.argmin(ok)); q = o[i:i + max(n, 1)]; v = verdict(o)[0]
    return 10 * (1 - o[i, 17]) + 6 * (1 - min(1, n / 60)) + 2 * float(np.abs(q[:, 5]).mean()) + .5 * abs(o[-1, 2]) + (0 if v else 4) + pen, bool(v)


def learn(gi, gens, lam, seeds, workers, x0=None, sig=.4):
    geo = GEOS[gi]; g = [0]
    with Pool(workers) as p:
        def fm(X):
            g[0] += 1; return np.array([c for c, _ in p.map(cost, [(geo, k, 1000 * g[0] + s) for k in X for s in range(seeds)], chunksize=3)]).reshape(len(X), seeds).mean(1)
        x, sg = np.zeros(30) if x0 is None else np.array(x0), sig
        for part in range(max(1, gens // 14)):                                          # in Abschnitten, mit Zwischenstand
            y, _ = cma_es(fm, x, sg, min(gens, 14), lam, np.random.default_rng(100 * gi + part), log=lambda *a, **k: None); C = [np.mean([c for c, _ in p.map(cost, [(geo, k, 70000 + s) for s in range(40)], chunksize=2)]) for k in (x, y)]; print("  Abschnitt %d: Kosten alt %.2f neu %.2f" % (part, *C), flush=True); x = y if C[1] < C[0] else x; sg *= .8; json.dump(dict(geo=geo, p=x.tolist(), ok=-1), open(f"renders/bmx/flip_{gi}_zw.json", "w"))
        q = p.map(cost, [(geo, x, 90000 + s) for s in range(40)], chunksize=2); print("Bahn", gi, geo, "gestanden %d/40, Kosten %.2f" % (sum(v for _, v in q), np.mean([c for c, _ in q])), flush=True)
    json.dump(dict(geo=geo, p=x.tolist(), ok=sum(v for _, v in q)), open(f"renders/bmx/flip_{gi}.json", "w"))


if __name__ == "__main__":
    import os
    os.makedirs("renders/bmx", exist_ok=True)
if __name__ == "__main__" and sys.argv[1] == "learn":
    learn(int(sys.argv[2]), int(sys.argv[3]), 24, 4, int(sys.argv[4]), json.load(open(sys.argv[5]))["p"] if len(sys.argv) > 5 else None, .25 if len(sys.argv) > 5 else .4)
elif __name__ == "__main__":
    r = np.random.default_rng(int(sys.argv[1])); G = [tuple(np.round(r.uniform([600, 1.9, .43, 44, .10, .0, .9, .0], [1100, 2.7, .58, 60, .2, .7, 1.8, .12]), 3).tolist()) for _ in range(int(sys.argv[2]))]
    with Pool(15) as p:
        L = p.map(score, [(g, (None, 1, 2, 3, 4)) for g in G], chunksize=1)
    L.sort(key=lambda x: (-x[1], x[2])); print("Landehuegel moeglich:", sum(x[3] is not None for x in L), "von", len(L), "Treffer-Verteilung", np.bincount([x[1] for x in L]))
    for x in L[:14]:
        print(x[0], "%d/5 schief %.0f" % x[1:3], x[3] and {k: round(v, 2) for k, v in x[3].items()})
