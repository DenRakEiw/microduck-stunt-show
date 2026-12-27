"""Bahn fuer den Looping: Rampe, Anlauf, Schraubenlooping, Auslauf. Nur Geometrie und Kollision.

Die Form des Loopings kommt aus der Physik: die Kurve des Schwerpunkts wird so integriert, dass der Druck auf die Raeder
von G_unten bis G_oben laeuft (Tropfenform statt Kreis). Eingang und Ausgang liegen nebeneinander, weil der Looping um phi
verdreht steht: auf einem Zylinder ist die schraege Gerade eine Schraubenlinie, die Ente muss also nicht lenken.
    python loop_track.py        # Tabelle: Groesse, noetiges Tempo, Rampenhoehe
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

import arena
import stunt_track as S

G9, HARD = 9.81, [0.004, 1.0]


@dataclass
class Loop:
    v0: float = 3.9          # Tempo, fuer das der Looping geformt ist
    g_low: float = 3.0       # Druck unten / oben in g
    g_top: float = 0.9
    ease: float = 0.35       # Laenge, auf der die Kruemmung einsetzt
    h: float = 0.15          # Schwerpunkt ueber der Bahn
    phi: float = 9.0         # Verdrehung in Grad
    deck: float = 1.15       # Hoehe der Startplattform
    inrun_deg: float = 38.0
    top_r: float = .8
    dip_r: float = 1.3
    deck_len: float = .45
    flat: float = .35        # gerade Strecke vor dem Looping
    runout: float = 2.4
    half_w: float = .15

    def curve(self):
        """Looping in der eigenen Ebene: Bahnpunkte (X, Z), Neigung, Bahnlaenge."""
        ds, x, z, th, s, P = .002, 0., 0., 0., 0., []
        while th < math.pi and s < 9:
            v2 = self.v0 ** 2 - 2 * G9 * z
            if v2 < .3:
                raise ValueError("zu langsam")
            f = min(1, s / self.ease); f = f * f * (3 - 2 * f)
            g = self.g_top + (self.g_low - self.g_top) * (1 + math.cos(th)) / 2
            P.append((x, z, th)); th += ds * f * (g - math.cos(th)) * G9 / v2
            x += ds * math.cos(th); z += ds * math.sin(th); s += ds
        P = np.array(P); xt = P[-1, 0]
        M = P[::-1].copy(); M[:, 0] = 2 * xt - M[:, 0]; M[:, 2] = 2 * math.pi - M[:, 2]; P = np.vstack([P, M[1:]])
        X = P[:, 0] + self.h * np.sin(P[:, 2]); Z = P[:, 1] + self.h - self.h * np.cos(P[:, 2])
        return X, Z, P[:, 2], np.concatenate([[0], np.cumsum(np.hypot(np.diff(X), np.diff(Z)))])

    def ramp(self):
        a, A = math.radians(self.inrun_deg), S.Track()._arc
        p = [(0., self.deck), (self.deck_len, self.deck)]; p += A(p[-1], 0., -a, self.top_r)
        z = self.dip_r * (1 - math.cos(a)); s = (p[-1][1] - z) / math.sin(a)
        if s < 0:
            raise ValueError("Rampe zu niedrig")
        p.append((p[-1][0] + s * math.cos(a), z)); p += A(p[-1], -a, 0., self.dip_r); p.append((p[-1][0] + self.flat, p[-1][1]))
        p = np.array(p); p[:, 0] -= p[-1, 0]; p[:, 1] -= p[-1, 1]
        return p

    def path(self, step=.01):
        """Mittellinie: Ort, Fahrtrichtung, Normale, Bahnlaenge, Kruemmung. Looping beginnt bei s = 0."""
        f = math.radians(self.phi); e1, e2, ez = np.array([math.cos(f), -math.sin(f), 0]), np.array([math.sin(f), math.cos(f), 0]), np.array([0, 0, 1.])
        r = self.ramp(); L = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(r, axis=0).T))]); s = np.arange(0, L[-1], step)
        A = np.stack([np.interp(s, L, r[:, 0]), 0 * s, np.interp(s, L, r[:, 1])], 1)
        X, Z, _, sg = self.curve(); g = np.arange(0, sg[-1], step * math.cos(f)); g = np.append(g, sg[-1])
        B = np.interp(g, sg, X)[:, None] * e1 + np.interp(g, sg, Z)[:, None] * ez + (g * math.tan(f))[:, None] * e2
        E = B[-1] + np.arange(step, self.runout + step, step)[:, None] * np.array([1., 0, 0]); P = np.vstack([A, B, E])
        T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
        nr = np.cross(T[:len(A)], [0, 1., 0]); th = np.interp(g, sg, self.curve()[2]); nl = np.outer(-np.sin(th), e1) + np.outer(np.cos(th), ez)
        N = np.vstack([nr, nl, np.tile(ez, (len(E), 1))]); N -= (N * T).sum(1)[:, None] * T; N /= np.linalg.norm(N, axis=1)[:, None]
        q = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); q -= q[len(A)]
        k = (np.gradient(T, axis=0) * N).sum(1) / np.gradient(q); k = np.convolve(np.pad(k, 5, mode="edge"), np.ones(11) / 11, mode="valid")
        return dict(P=P, T=T, N=N, s=q, k=k, a=len(A), b=len(A) + len(B))


def boxes(lp, P, ex, ey, half, name, kit, wb, rgba, wall=.03, wcol=(.1, .1, .14, 1), th=.02):
    """Fahrbahn aus Kisten zwischen aufeinanderfolgenden Punkten; ey = Querrichtung der Kisten."""
    for i in range(len(P) - 1):
        c, t = (P[i] + P[i + 1]) / 2, ex[i]; n = np.cross(t, ey); R = np.stack([t, ey, n], 1); q = np.zeros(4); mujoco.mju_mat2Quat(q, R.flatten())
        L = abs((P[i + 1] - P[i]) @ t) / 2 + .001
        kit.solid(wb, arena.BOX, rgba, name=f"{name}_{i}", size=[L, half, th / 2], pos=(c - n * th / 2).tolist(), quat=q.tolist(), shiny=.5)
        for sy in (1, -1):
            g = kit.solid(wb, arena.BOX, wcol, name=f"{name}_w{i}_{sy}", size=[L, .008, (wall + th) / 2], pos=(c + sy * (half + .008) * ey + n * (wall - th) / 2).tolist(), quat=q.tolist())
            g.friction = [.1, .005, .0001]


def loop_nodes(lp, dth=math.radians(1.5), dmax=.05):
    """Stuetzpunkte des Loopings: fein, wo er eng ist."""
    X, Z, th, sg = lp.curve(); f = math.radians(lp.phi); idx = [0]
    for i in range(1, len(X)):
        if th[i] - th[idx[-1]] >= dth or sg[i] - sg[idx[-1]] >= dmax:
            idx.append(i)
    if idx[-1] != len(X) - 1:
        idx.append(len(X) - 1)
    e1, e2 = np.array([math.cos(f), -math.sin(f), 0]), np.array([math.sin(f), math.cos(f), 0])
    P = X[idx][:, None] * e1 + Z[idx][:, None] * np.array([0, 0, 1.]) + (sg[idx] * math.tan(f))[:, None] * e2
    d = np.stack([np.diff(X[idx]), np.diff(Z[idx])], 1); d /= np.linalg.norm(d, axis=1)[:, None]
    return P, d[:, :1] * e1 + d[:, 1:] * np.array([0, 0, 1.]), e2


def add_track(kit, wb, lp, col=(.6, .5, .4, 1)):
    r = lp.ramp(); P = np.stack([r[:, 0], 0 * r[:, 0], r[:, 1]], 1); d = np.diff(P, axis=0); y = np.array([0, 1., 0])
    boxes(lp, P, d / np.linalg.norm(d, axis=1)[:, None], y, lp.half_w, "ramp", kit, wb, col)
    P, t, e2 = loop_nodes(lp); boxes(lp, P, t, e2, lp.half_w, "loop", kit, wb, col)
    E = P[-1]; o = lp.half_w * math.tan(math.radians(lp.phi)) + .005
    for nm, a, b in (("exit", E - [o, 0, 0], E + [lp.runout, 0, 0]), ("join", np.array([-.05, 0, 0]), np.array([o, 0, 0]))):
        boxes(lp, np.array([a, b]), np.array([[1., 0, 0]]), y, lp.half_w, nm, kit, wb, col, wall=.03 if nm == "exit" else -.0)
    kit.solid(wb, arena.BOX, (.3, .3, .35, 1), name="ground", size=[8, 6, .1], pos=[0, 0, -.125])


def harden(spec):
    for g in spec.geoms:
        if g.name.startswith(("ramp_", "loop_", "exit_", "join_", "ground")):
            g.solref = HARD; g.solmix = 100.


def bare_spec(lp=None):
    lp = lp or Loop(); spec = S.roller_spec(); add_track(arena.Kit(spec, 1, 1), spec.worldbody, lp); harden(spec)
    return spec, lp


if __name__ == "__main__":
    print("Tempo G unten/oben | Hoehe  Breite  Laenge  engster Radius | Versatz der Spuren | Rampe ohne Verluste")
    for v in (3.0, 3.4, 3.8, 4.2):
        for a, b in ((2.6, .7), (3.0, .9), (3.5, .9)):
            for ez in (.25, .4):
                l = Loop(v0=v, g_low=a, g_top=b, ease=ez)
                try:
                    X, Z, th, sg = l.curve()
                except ValueError as e:
                    print(v, a, b, ez, e); continue
                r = np.diff(sg) / np.maximum(np.diff(th), 1e-9)
                print(f"{v} {a}/{b} {ez} | {Z.max():.2f} {np.ptp(X):.2f} {sg[-1]:.2f} {r.min():.2f} | {l.path()['P'][l.path()['b'] - 1][1]:.2f} | {v * v / 19.62:.2f}")
