"""BMX-Bahn: Anlaufhuegel, gebogene Absprungrampe, Landehuegel. Fahrt, Sprung und Backflip nur mit Kontakten (CPU)."""
import math

import mujoco
import numpy as np

import arena
import bmx_ride as B
import bmx_tune

KV = {2.5: [-1.42, -2.184, 0.517, -0.194, -0.599, 2.25, 1.309], 3.5: [-0.922, -1.457, -0.023, -0.143, -0.515, 2.576, 0.958], 4.5: [-0.967, -1.025, -0.884, 0.129, -0.66, 2.973, 0.84], 5.8: [-1.256, -0.808, -1.104, 0.05, -1.293, 4.269, 1.083]}       # aus bmx_tune.py


KRAMP = np.zeros(7)                                                                     # Aenderung der Lenkwerte auf der Rampe (x > RAMP_X)
RAMP_X = -.55
KFLAT = np.zeros(7)
BIAS = np.zeros(3)                                                                      # gewollte Schraeglage, Richtung und Spur im Anlauf


def gains(v):
    v = float(np.clip(v, 1.2, 5.8)); return np.array([np.interp(v, list(KV), [k[i] for k in KV.values()]) for i in range(7)]) * (1 if v > 2.5 else (2.5 / v) ** 1.5)


def arc(p, a0, a1, r, step=math.radians(1.5)):
    """Bogen ab p von Steigung a0 nach a1."""
    n = max(2, int(abs(a1 - a0) / step)); s = 1 if a1 > a0 else -1; return [(p[0] + s * r * (math.sin(a) - math.sin(a0)), p[1] - s * r * (math.cos(a) - math.cos(a0))) for a in np.linspace(a0, a1, n + 1)]


def approach(H, r, th, slope=math.radians(38), flat=1.2, rt=1.3, tail=0.):
    """Profil vom Start bis zur Kante; Kante bei x = 0, Boden bei z = 0."""
    P = arc((0., 0.), 0, th, r); P = [(0., 0.)] + P[1:] + ([(P[-1][0] + tail * math.cos(th), P[-1][1] + tail * math.sin(th))] if tail else []); dx = P[-1][0]; K = [(x - dx, z) for x, z in P]; x0 = -dx - flat; A = arc((0., 0.), -slope, 0, rt); e = A[-1]; A = [(x - e[0] + x0, z - e[1]) for x, z in A]; L = (H - A[0][1]) / math.tan(slope); return [(A[0][0] - L, H)] + A + K


def surface(spec, prof, name, half=.16, thick=.02, rgba=(.55, .42, .30, 1)):
    for i, ((x0, z0), (x1, z1)) in enumerate(zip(prof[:-1], prof[1:])):
        L, a = math.hypot(x1 - x0, z1 - z0), math.atan2(z1 - z0, x1 - x0)
        if L > 1e-5:
            spec.worldbody.add_geom(name=f"{name}_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[L / 2 + .0008, half, thick / 2], pos=[(x0 + x1) / 2 + math.sin(a) * thick / 2, 0, (z0 + z1) / 2 - math.cos(a) * thick / 2], quat=arena.qy(-a), contype=1, conaffinity=9, rgba=list(rgba))


class Ride:
    def __init__(self, H, r, th, tail=0., land=None, look=False, decorate=None, ground=None):
        self.prof = approach(H, r, th, tail=tail); self.land = land

        def deco(spec):
            surface(spec, self.prof, "anlauf")
            if land:
                surface(spec, land, "landung")
            if decorate:
                decorate(spec)
        self.S = B.Sim(look, deco, ground=bool(land) if ground is None else ground); self.S.m.opt.integrator = 3; self.lip = self.prof[-1][1]

    def run(self, T=4., ctrl=None, seed=None, rec=False, start=.10):
        """Faehrt vom Huegel los. ctrl(t, x, rot, S) -> Zusatz auf die Gelenkziele. Liefert Verlauf."""
        S, m, d = self.S, self.S.m, self.S.d; (x0, z0), (x1, z1) = self.prof[:2]; a = math.atan2(z1 - z0, x1 - x0); s0 = -B.F.REAR + start; S.reset(.3, x0 + s0 * math.cos(a), z0 + s0 * math.sin(a), a); r = np.random.default_rng(seed); rot, out, Q, t0 = a, [], [], None; hy = S.act["head_yaw"]
        if seed is not None:
            d.qvel[S.vb + 3] += r.normal(0, .1); d.qvel[m.jnt_dofadr[S.trunk] + 3] += r.normal(0, .1); d.qvel[S.vb + 1] += r.normal(0, .01)
        for i in range(int(T / .02)):
            s, f = bmx_tune.feats(S); X = d.xmat[S.id[""]].reshape(3, 3); p = math.atan2(X[2, 0], X[0, 0]); rot += (p - rot + math.pi) % (2 * math.pi) - math.pi; g = {n: False for n in ("front", "rear")}
            for c in range(d.ncon):
                for n in g:
                    if S.m.geom("bmx_tire_" + n).id in d.contact[c].geom:
                        g[n] = True
            W = [d.xpos[S.id["_" + n]].copy() for n in ("rear", "front")]; out.append([i * .02, *s["pos"], rot, s["roll"], s["yaw"], s["v"], g["rear"], g["front"], float(np.linalg.norm(d.qpos[S.a:S.a + 3] - s["pos"])), *W[0], *W[1], X[1, 1], *d.qvel[S.vb + 3:S.vb + 6]])
            if seed is not None:
                f = f + r.normal(0, [.004, .02, .003, .05, .02, .004, .003])
            up = X[2, 2]; u = S.u0.copy()
            if ctrl:
                u = u + ctrl(i * .02, W, rot, S)
            if (g["rear"] or g["front"]) and up > .3:
                u[hy] += np.clip(((gains(s["v"]) + (KRAMP if W[1][0] > RAMP_X else KFLAT)) * bmx_tune.SC) @ (f - [BIAS[0], 0, 0, 0, 0, BIAS[1], BIAS[2]]), -.7, .7)
            d.ctrl[:] = u
            for _ in range(10):
                mujoco.mj_step(m, d)
                if rec:
                    Q.append(d.qpos.copy())
        return (np.array(out, float), np.array(Q)) if rec else np.array(out, float)


def launch(a):
    H, r, th = a; R = Ride(H, r, math.radians(th)); o = R.run(3.0); k = np.where(o[:, 11] > 0)[0]; base = np.max(np.abs(np.degrees(o[:, 5]))[:k[0]]) if len(k) else 0
    if not len(k):
        return a, "kommt nicht an, bis x %.2f z %.2f, Kippen %.0f" % (o[:, 1].max(), o[-1, 3], math.degrees(o[-1, 5]))
    n = k[0]; o1 = o[n + 1:n + 8]; w = np.polyfit(o1[:, 0], o1[:, 4], 1)[0]; q = o[n:]; W = np.degrees(q[:, 4]); i = np.where(W > 325)[0]; vx, vz = np.diff(o1[:2, 1])[0] / .02, np.diff(o1[:2, 3])[0] / .02
    return a, "Kante z %.2f v %.2f (vx %.2f vz %.2f) Drehrate %.1f Kippen davor %.1f, an Kante %.1f, Lage %.0f, Abstand Ente %.3f->%.3f | " % (R.lip, math.hypot(vx, vz), vx, vz, w, base, math.degrees(q[0, 5]), W[0], o[0, 10], o[n + 5, 10]) + ("325 Grad nach %.2f s x %.2f z %.2f, Kippen %.0f, Scheitel %.2f" % (q[i[0], 0] - q[0, 0], q[i[0], 1], q[i[0], 3], math.degrees(q[i[0], 5]), q[:, 3].max()) if len(i) else "max %.0f Grad" % W.max())


if __name__ == "__main__":
    from multiprocessing import Pool
    J = [(H, r, th) for H in (1.0, 1.4, 1.8, 2.2) for r in (.35, .5, .7) for th in (45, 60, 72)]
    with Pool(14) as p:
        for a, q in p.imap(launch, J, chunksize=1):
            print("H %.1f r %.2f Winkel %d:" % a, q, flush=True)
