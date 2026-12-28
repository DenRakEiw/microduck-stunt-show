"""Video vom Piraten-Zirkus: Solo, Kreuzung zu zweit, dann der BONK von der Probe. Ton komplett synthetisch.

    python circus_video.py --sim solo|duo|outtake      # Lauf rechnen und ablegen
    python circus_video.py --stills [Kamera,...]
    python circus_video.py --part 0 6                  # Teile 0..5, danach ohne --part zusammenbauen
"""
import argparse
import glob
import math
import os
import pickle
import subprocess

import mujoco
import numpy as np

import circus_arena as A
import circus_run as R
import circus_show as S
import stunt_sound as SS
from ninja_duel_video import bonk
from stunt_arena import CrowdAnimator

SR, TAU, DT, WZ, L, GY = SS.SR, 2 * np.pi, R.DT, A.WZ, R.L, A.GY
MODES = ("solo", "duo", "outtake")


def load(mode):
    with open(f"renders/circus/{mode}.pkl", "rb") as f:
        return pickle.load(f)


def edit_plan(E, fps):
    """(Lauf, Laufzeit, Kamera, Fortschritt der Einstellung) je Bild."""
    s, P = 1. / fps, []

    def shot(mode, cam, a, b, speed=1., hold=0.):
        a, b = max(0, a), min(E[mode]["T"], b); T = list(np.arange(a, b, s * speed)) + [b] * int(hold * fps); P.extend((mode, t, cam, i / max(1, len(T) - 1)) for i, t in enumerate(T))
    la = E["solo"]["lanes"][0]; t0, ts, o, n = la["t0"], la["ts"], la["tout"], la["tin"]
    shot("solo", "intro", 0, 0, hold=3.0)
    shot("solo", "pump", 0, t0, 1.25)
    shot("solo", "launch", t0, ts - .06, .45); shot("solo", "trip", ts - .06, o + .10, .16)
    shot("solo", "fly", o + .10, n - .12, .24); shot("solo", "catch", n - .12, n + .45, .35); shot("solo", "net", n + .45, E["solo"]["T"], .9)
    shot("solo", "jury", E["solo"]["T"], E["solo"]["T"], hold=1.0)
    d = E["duo"]; x, n = d["cross"], max(l["tin"] for l in d["lanes"]); o = max(l["tout"] for l in d["lanes"])
    shot("duo", "both", 1.6, d["t0"], 1.3); shot("duo", "both2", d["t0"], o, .5)
    shot("duo", "cross", o, x - .02, .25); shot("duo", "moon", x - .02, x + .02, .02); shot("duo", "cross2", x + .02, n - .10, .28); shot("duo", "nets", n - .10, n + .9, .55)
    shot("duo", "top", d["t0"] + .3, n + .15, .33)
    shot("duo", "wide", d["t0"] - 1.4, n + 1.6)                                                     # alles in Echtzeit
    q = E["outtake"]; b, w = q["bonk"], min(q["splash"])
    shot("outtake", "sign", 1.2, 1.2, hold=1.5); shot("outtake", "both", 1.6, q["t0"], 1.6); shot("outtake", "both2", q["t0"], q["lanes"][0]["tout"], .6)
    shot("outtake", "near", q["lanes"][0]["tout"], b, .17); shot("outtake", "bonk", b, b, hold=1.3)
    shot("outtake", "fall", b, w + .04, .32); shot("outtake", "splash", w + .04, w + 1.05, .55); shot("outtake", "float", w + 1.05, q["T"], 1.)
    shot("outtake", "again", b - .30, w + .25, .55)
    shot("duo", "end", d["T"], d["T"], hold=2.2)
    return P


def organ(f, dur):
    """Dampforgel-Ton."""
    t = SS.ax(dur); v = f * t + .004 * f / 6 * np.sin(TAU * 6 * t); y = np.sin(TAU * v) + .45 * np.sin(TAU * 2 * v) + .22 * np.sin(TAU * 3.01 * v) + .15 * np.sin(TAU * 4 * v); return y * np.minimum(1, t / .008) * np.clip((dur - t) / .03, 0, 1)


TUNE = ["G4", "A4", "B4", "C5", "E5", None, "C5", None, "D5", "C#5", "D5", "F5", "B4", None, "G4", None, "A4", "B4", "C5", "D5", "F5", None, "D5", None, "E5", "D5", "B4", "D5", "C5", None, "C5", None]
CHORD = [("C3", "E4", "G4"), ("C3", "E4", "G4"), ("G2", "F4", "B4"), ("G2", "F4", "B4"), ("F2", "F4", "A4"), ("D3", "F4", "A4"), ("G2", "D4", "B4"), ("C3", "E4", "G4")]


def polka(out, a, b, rng, e=.150, gain=1.):
    """Eigene Zirkus-Polka: Humtata, Orgelmelodie, Becken."""
    i = 0
    while a + i * e < b - .04:
        t, c = a + i * e, CHORD[(i // 4) % 8]; g = gain * min(1, (b - t) / .5)
        if i % 2 == 0:
            if i % 4 == 0:
                out.add(t, SS.bass(SS.note(c[0]), e * 1.6), .30 * g); out.add(t, SS.kick(), .60 * g)
            else:
                out.add(t, organ(SS.note(c[1]), e * .8) + organ(SS.note(c[2]), e * .8), .085 * g, .25); out.add(t, SS.snare(rng), .30 * g)
        out.add(t, SS.hat(rng), .12 * g, .3); nn = TUNE[i % 32]
        if nn:
            out.add(t, organ(SS.note(nn) * 2, e * (1.7 if TUNE[(i + 1) % 32] is None else .92)), .11 * g, -.2)
        i += 1


def soundtrack(plan, E, fps, seed=12):
    rng = np.random.default_rng(seed); dur = len(plan) / fps; n = int(dur * SR); ts = np.arange(n) / SR; md, run, cam = [p[0] for p in plan], np.array([p[1] for p in plan]), [p[2] for p in plan]
    fx, ducks, music = SS.Track(n), SS.Track(n), SS.Track(n); star, blue, q = SS.Personality(SS.ROBOT_SEED), SS.Personality(1037), SS.quack
    cuts = [i for i in range(len(plan)) if i == 0 or (md[i], cam[i]) != (md[i - 1], cam[i - 1])]; at = lambda m, k: [i / fps for i in cuts if md[i] == m and cam[i] == k]
    ends = {i: (cuts[j + 1] if j + 1 < len(cuts) else len(plan)) / fps for j, i in enumerate(cuts)}; span = lambda m, k: [(i / fps, ends[i]) for i in cuts if md[i] == m and cam[i] == k]

    def shows(mode, t):
        return [((i + 1) / fps, cam[i]) for i in range(len(plan) - 1) if md[i] == md[i + 1] == mode and run[i] < t <= run[i + 1] and run[i + 1] - run[i] < .1]
    rate = np.interp(ts, np.arange(len(plan)) / fps, np.append(np.clip(np.diff(run), 0, .05), 0) * fps); wn = rng.standard_normal(n)
    fx.add(0, SS.filt(wn, "bandpass", [250, 900]) * .10 * (1 + .5 * np.sin(TAU * .3 * ts)), .10)                                     # Lagune
    for mode in MODES:                                                                             # Schaukeln: Seile knarren, Luft rauscht
        Q, ev = E[mode]["Q"], E[mode]; w = np.abs(np.gradient(Q[:, E[mode]["qa"][0]], DT)); m = np.array([k == mode for k in md], float); tf = np.arange(len(plan)) / fps
        v = SS.smooth(np.interp(np.interp(ts, tf, run), np.arange(len(Q)) * DT, w) * np.interp(ts, tf, m) * np.clip(rate * 1.5, 0, 1), .03); fx.add(0, SS.filt(wn, "bandpass", [180, 900]) * v * .10, .55)
        g = np.gradient(Q[:, ev["qa"][0]], DT)
        for i in np.where((g[:-1] * g[1:] < 0) & (np.abs(Q[1:, ev["qa"][0]]) > .15))[0]:
            for s, k in shows(mode, i * DT):
                t = SS.ax(.5); fx.add(s - .15, SS.filt(np.sign(np.sin(TAU * np.cumsum(120 + 50 * np.sin(7 * t)) / SR)), "bandpass", [400, 1700]) * np.sin(np.pi * t / .5), .07)
    roll = [(a, ends[int(round(b * fps))]) for (a, _), b in zip(span("solo", "pump"), at("solo", "launch"))]; hits = []
    for mode, a0, b0 in (("solo", "pump", "trip"), ("duo", "both", "both2"), ("outtake", "both", "both2")):                           # Trommelwirbel
        a, b = at(mode, a0)[0], span(mode, b0)[0][1]; hits.append(b); t = a
        while t < b - .03:
            u = (t - a) / (b - a); fx.add(t, SS.snare(rng), .10 + .34 * u * u, rng.uniform(-.3, .3)); t += .047
    crash = lambda s, g: fx.add(s, SS.filt(rng.standard_normal(int(1.8 * SR)), "highpass", 3200) * np.exp(-2.6 * SS.ax(1.8)), .42 * g)
    for mode in MODES:
        for j, l in enumerate(E[mode]["lanes"]):
            if l["ts"] is None:
                continue
            for s, k in shows(mode, l["ts"]):                                                      # Kiste schlaegt an
                t = SS.ax(.35); g = .5 if k == "wide" else .85; fx.add(s, np.sin(TAU * (95 * t + 2 * (1 - np.exp(-30 * t)))) * np.exp(-11 * t) + .5 * np.sin(TAU * 310 * t) * np.exp(-35 * t), .6 * g, -.4 + .8 * j)
            if l["tin"] is None:
                continue
            for s, k in shows(mode, l["tin"]):                                                     # Landung im Schaum
                t = SS.ax(.5); g = .6 if k == "wide" else 1.; fx.add(s + .02, SS.filt(rng.standard_normal(len(t)), "lowpass", 420) * 2.4 * np.exp(-9 * t) + np.sin(TAU * 62 * t) * np.exp(-9 * t), .55 * g, -.3 + .6 * j)
                if j == 0:
                    crash(s + .02, g); ducks.add(s + .55, q(star, .5, [(0, 420), (.15, 820), (.32, 800), (.5, 520)], ("bell", .05, .2), am_scale=.5, peak_dbfs=-3), .48 * g)
                else:
                    ducks.add(s + .85, q(blue, .4, [(0, 380), (.12, 700), (.4, 480)], ("bell", .05, .2), am_scale=.5, peak_dbfs=-3), .42 * g)
    for mode, a, b, p, g in [("solo", "fly", "fly", star, .45), ("duo", "cross", "cross", star, .38), ("duo", "cross", "cross2", blue, .32), ("duo", "top", "top", star, .25), ("outtake", "near", "near", star, .40)]:      # "Wiiiih" im Flug
        s = at(mode, a)[0]; d = min(3.4, span(mode, b)[0][1] - s); t = SS.ax(d); fx.add(s, SS.filt(rng.standard_normal(len(t)), "bandpass", [300, 1500]) * np.sin(np.pi * t / d) ** 2, .20)
        ducks.add(s + (.15 if p is blue else 0), q(p, d, [(0, 300), (.3 * d, 640), (.7 * d, 700), (d, 420)], ("bell", .05, .12), mods=dict(vibrato_rate_hz=7., vibrato_depth=.9), am_scale=.4, peak_dbfs=-3), g)
    j0 = at("solo", "jury")[0]
    for k, nn in enumerate(("E5", "G#5", "B5")):
        t = SS.ax(.7); fx.add(j0 + .1 + .22 * k, sum(np.sin(TAU * SS.note(nn) * h * t) * np.exp(-t * (5 + 3 * h)) / h for h in (1, 2, 3)), .18, -.4 + .4 * k)
    B, W, soft = shows("outtake", E["outtake"]["bonk"]), shows("outtake", min(E["outtake"]["splash"])), []; B0 = at("outtake", "bonk")[0]; B = [(B0, "bonk")] + [b for b in B if abs(b[0] - B0) > .5]
    for s, k in B:
        g = 1. if k == "bonk" else .75; t = SS.ax(.8); soft.append((s, 1.3)); fx.add(s, np.sin(TAU * (58 * t + 3.2 * (1 - np.exp(-22 * t)))) * np.exp(-6 * t) + .5 * np.sin(TAU * 410 * t) * np.exp(-16 * t) + .3 * np.sin(TAU * 1130 * t) * np.exp(-30 * t) + .7 * SS.filt(rng.standard_normal(len(t)), "lowpass", 2500) * np.exp(-55 * t), 1.3 * g)
        for p, o in ((star, .10), (blue, .28)):
            ducks.add(s + o, q(p, 1.2, [(0, 520), (.1, 980), (.42, 900), (1.2, 240)], ("bell", .04, .15), mods=dict(vibrato_rate_hz=11., vibrato_depth=1.8), am_scale=.5, peak_dbfs=-3), .45 * g)
    for s, k in W:
        soft.append((s, .8))
        for o in (0, .12):
            t = SS.ax(1.3); fx.add(s + o, (SS.filt(rng.standard_normal(len(t)), "bandpass", [350, 5200]) * 1.7 + SS.filt(rng.standard_normal(len(t)), "lowpass", 260) * 3.) * np.minimum(1, t / .015) * np.exp(-3.6 * t), .55)
        for i in range(20):
            u = SS.ax(.07); f0 = rng.uniform(380, 900); fx.add(s + .5 + rng.uniform(0, 1.5), np.sin(TAU * (f0 * u + 2600 * u * u)) * np.sin(np.pi * u / .07), .16, rng.uniform(-.4, .4))
    f0 = at("outtake", "float")[0]
    for j, (f, d) in enumerate(((330, .30), (300, .30), (270, .30), (235, .95))):                   # traurig: wah, wah, wah, waaah
        for p, r in ((star, 1.), (blue, .84)):
            ducks.add(f0 + .2 + .36 * j, q(p, d, [(0, f * r), (.5 * d, f * r * 1.04), (d, f * r * .9)], mods=dict(vibrato_rate_hz=6., vibrato_depth=.9 if j == 3 else .2), peak_dbfs=-3), .36)
    joy = np.full(n, .25); inside = lambda a, b, v: joy.__setitem__(slice(int(a * SR), int(b * SR)), v)
    inside(at("solo", "catch")[0] + .35, at("duo", "both")[0], 1.); inside(at("duo", "nets")[0] + .2, at("duo", "top")[0], 1.); inside(at("duo", "wide")[0] + 3.0, at("outtake", "sign")[0], 1.); inside(at("duo", "end")[0], dur, 1.); inside(B0, f0, .04)
    for k in range(26):
        p = SS.Personality(1000 + 37 * k); calls = [SS.cheer(p, j, rng) for j in (0, 1, 2)]; t = rng.uniform(0, 1.2)
        while t < dur:
            j = joy[min(n - 1, int(t * SR))]; ducks.add(t, calls[rng.choice(3)], .14 * j, -.8 + 1.6 * k / 25); t += rng.uniform(.6, 1.7) / (.3 + 1.2 * j)
    polka(music, .15, at("solo", "pump")[0], rng); polka(music, at("solo", "catch")[0] + .38, at("duo", "both")[0], rng); polka(music, at("duo", "nets")[0] + .2, at("duo", "wide")[0] + 1.2, rng); polka(music, at("duo", "wide")[0] + 1.6, at("outtake", "sign")[0], rng); polka(music, at("outtake", "sign")[0] + .1, at("outtake", "both")[0], rng, gain=.7)
    polka(music, at("outtake", "again")[0], dur, rng)
    duck = np.ones(n)
    for t0, d in soft:
        duck = np.minimum(duck, 1 - .72 * np.clip((ts - t0 + .06) / .05, 0, 1) * np.clip((t0 + d + .4 - ts) / .4, 0, 1))
    mix = SS.reverb(ducks.x, rng, 1.1, .28) + SS.reverb(fx.x, rng, .8, .14) + .62 * SS.reverb(music.x, rng, .9, .16) * duck[:, None]; mix = np.stack([SS.filt(mix[:, k], "highpass", 32) for k in (0, 1)], 1); mix = np.tanh(.9 * mix / np.percentile(np.abs(mix), 99.7)); mix *= np.minimum(1, ts / .02)[:, None] * np.clip((dur - ts) / .5, 0, 1)[:, None]
    return .58 * mix / np.abs(mix).max()


class Stage:
    """Eine Kulisse (duo auch fuer das Solo, outtake eigen) mit Kameras."""

    def __init__(self, mode, E):
        self.h, self.kind = E[mode]["h"], mode; self.m = m = A.build_spec(self.h, mode).compile(); A.finish(m, self.h, mode); self.d = mujoco.MjData(m); self.crowd, self.fx = CrowdAnimator(m), A.Effects(m, self.h["D"]); self.map = {k: A.mapping(m, S.bare(k, self.h)[0]) for k in (("solo", "duo") if mode == "duo" else ("outtake",))}
        self.ren = mujoco.Renderer(m, 720, 1280, max_geom=40000); self.free = mujoco.MjvCamera(); self.free.type = mujoco.mjtCamera.mjCAMERA_FREE; self.jaw = [m.body(k + "_F_jaw_soft").id for k in "ab"]; A.captain(m, self.d, self.h); self.E = E

    def frame(self, mode, t, k, u, show, since):
        m, d, ev = self.m, self.d, self.E[mode]; Q, f = ev["Q"], ev["free"]; s = float(np.clip(t / DT, 0, len(Q) - 1.001)); i, w = int(s), s - int(s); q = (1 - w) * Q[i] + w * Q[i + 1]
        for a in f:
            b = Q[i + 1][a + 3:a + 7] * (np.sign(Q[i][a + 3:a + 7] @ Q[i + 1][a + 3:a + 7]) or 1); q[a + 3:a + 7] = (1 - w) * Q[i][a + 3:a + 7] + w * b; q[a + 3:a + 7] /= np.linalg.norm(q[a + 3:a + 7])
        pa, pb = (q[a:a + 3].copy() for a in f); D, dz = self.h["D"], self.h["dz"]; cx, V = D / 2, lambda *x: np.array(x, float); e = u * u * (3 - 2 * u); mid = (pa + pb) / 2; tin = [l["tin"] for l in ev["lanes"] if l["tin"]]; done = max(tin) if tin else 1e9
        self.crowd.apply(d, show, 1. if t > done or (mode == "outtake" and t > ev["bonk"]) else .45, look_at=pa if mode == "solo" else mid)
        for i, j, n in self.map[mode]:
            d.qpos[i:i + n] = q[j:j + n]
        self.fx.confetti(.2 + u * 2.2 if k == "end" else t - done if mode == "duo" else -1); mujoco.mj_kinematics(m, d)
        if mode == "outtake":
            sp = ev["splash"]; self.fx.water([(t - sp[i], ev[f"sp{i}"]) for i in (0, 1)]); self.fx.stars(np.clip((t - max(sp) - .8) / .3, 0, 1) * (min(d.xpos[j][2] for j in self.jaw) > WZ - .04), [d.xpos[j].copy() for j in self.jaw], show)
        mujoco.mj_forward(m, d); P0, P1 = V(cx, -7.2, .55), V(cx, .3, .40); x = pa[0]; gy = ev["gy"]
        nb = V(D - L * math.sin(q[ev["qb"][0]]), 0, dz - L * math.cos(q[ev["qb"][0]])); nc = V(L * math.sin(q[ev["qb"][1]]), gy, dz - L * math.cos(q[ev["qb"][1]]))              # Fangkoerbe der Bahnen a und b
        nb[0] = D - L * math.sin(q[ev["qb"][0]])
        eye, aim = dict(intro=lambda: (P0 + (V(1.0, -1.35, -1.05) - P0) * e, P1 + (pa + V(.05, 0, .02) - P1) * e), pump=lambda: (V(1.0 - .6 * e, -1.35 - 1.15 * e, -1.05 + .1 * e), (1 - e) * (pa + V(.05, 0, .02)) + e * V(.45 * x, 0, -1.12)),
                        launch=lambda: (V(.40 + .9 * e, -2.50 + 1.1 * e, -.95), V(.45 * x + .55 * x * e, 0, -1.12 * (1 - e) + pa[2] * e)), trip=lambda: (V(1.30 + .30 * e, -1.40 + .45 * e, -.95 * (1 - e) + (pa[2] - .07) * e), pa + V(.03, 0, .05)),
                        fly=lambda: (V(x + .22 - .35 * e, -.95 + .10 * e, pa[2] - .07 + .10 * e), pa + V(.04, 0, 0)), catch=lambda: (V(nb[0] - .45, -1.20, nb[2] + .80), nb * .6 + pa * .4 + V(0, 0, .05)),
                        net=lambda: (V(nb[0] - .10 - .15 * e, -.42, nb[2] + .92), nb + V(0, 0, .06)), jury=lambda: (V(cx - .25 + .5 * e, -.10, WZ + .85), V(cx, 1.9, WZ + .50)),
                        both=lambda: (V(cx, -4.6 + .5 * e, -.65), V(cx, .3, -.75)), both2=lambda: (V(cx, -4.1 + 1.2 * e, -.65 - .15 * e), V(cx, .3, -.75 - .25 * e)),
                        cross=lambda: (V(cx + .22 * e, -2.9 + 1.75 * e, -.80 * (1 - e) + (mid[2] + .05) * e), V(cx, gy / 2, mid[2] * e - 1.0 * (1 - e))), moon=lambda: (V(cx, 0, mid[2]) + 1.28 * V(math.sin(.155 - .62 * e), -math.cos(.155 - .62 * e), .06), V(cx, gy / 2, mid[2])),
                        cross2=lambda: (V(cx - .57 + .57 * e, -1.10 - 2.0 * e, (mid[2] + .08) * (1 - e) - .55 * e), V(cx, gy / 2, mid[2])), nets=lambda: (V(cx, -3.9, -.30), V(cx, gy / 2, -1.35)),
                        top=lambda: (V(cx, gy / 2 - .06, 1.62), V(cx, gy / 2, -1.35)), wide=lambda: (V(cx, -6.3, .10), V(cx, .3, -.10)), end=lambda: (V(cx, -6.6 - .6 * e, .45), V(cx, .3, .32)),
                        sign=lambda: (V(cx, -1.1 - 3.5 * e, 1.25 - 1.90 * e), V(cx, 1.45 - 1.15 * e, 1.43 - 2.18 * e)), near=lambda: (V(cx + .1 * e, -2.9 + 1.85 * e, -.80 * (1 - e) + (mid[2] + .05) * e), V(cx, 0, mid[2] * e - 1.0 * (1 - e))),
                        bonk=lambda: (mid + 1.05 * V(math.sin(.10 + .7 * e), -math.cos(.10 + .7 * e), .05) , mid + V(-.10, 0, .02)), fall=lambda: (V(mid[0] + .70 - .4 * e, -.90 - .5 * e, max(WZ + .45, mid[2] - .05 + .45 * e)), mid),
                        splash=lambda: (V(ev["sp0"][0] + .55, -1.75, WZ + .60), V(ev["sp0"][0], 0, WZ + .22)), float=lambda: (V(mid[0] + .75 - .6 * e, mid[1] - .85, WZ + .52 - .08 * e), mid + V(0, 0, .07)), again=lambda: (V(cx - .6, -2.2, .6 * mid[2] - .60), V(cx, 0, .8 * mid[2] - .35)))[k]()
        v = aim - eye; r = np.linalg.norm(v); c = self.free; c.lookat[:], c.azimuth, c.elevation, c.distance = aim, np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(v[2] / r)), r
        img = A.render(self.ren, d, c); return bonk(img, since) if k == "bonk" and since > .02 else img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="renders/circus/flying_quacks.mp4"); ap.add_argument("--fps", type=int, default=50); ap.add_argument("--sim"); ap.add_argument("--stills", nargs="?", const="all"); ap.add_argument("--part", type=int, nargs=2); a = ap.parse_args()
    os.makedirs("renders/circus", exist_ok=True)
    if a.sim:
        Q, ev, sim = S.play(a.sim); S.show(a.sim, ev); ev.update(Q=Q, free=[int(sim.jnt_qposadr[i]) for i in range(sim.njnt) if sim.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE], qa=[int(sim.joint(k + "_barA").qposadr[0]) for k in "ab"], qb=[int(sim.joint(k + "_barB").qposadr[0]) for k in "ab"])
        with open(f"renders/circus/{a.sim}.pkl", "wb") as f:
            pickle.dump(ev, f)
        return
    E = {k: load(k) for k in MODES}; plan = edit_plan(E, a.fps); base = os.path.splitext(a.out)[0]; print(len(plan), "Bilder", round(len(plan) / a.fps, 1), "s", flush=True)
    if a.part is None and not a.stills:
        import imageio_ffmpeg
        from scipy.io import wavfile
        wavfile.write(base + ".wav", SR, (soundtrack(plan, E, a.fps) * 32767).astype(np.int16)); parts = sorted(glob.glob(base + "_part*.mp4"))
        with open(base + ".txt", "w") as f:
            f.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", base + ".txt", "-i", base + ".wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", a.out], check=True); print("saved", a.out, len(parts), "Teile"); return
    since, j, stage = [], 0, {}
    for i, p in enumerate(plan):
        j = 0 if i == 0 or (plan[i - 1][0], plan[i - 1][2]) != (p[0], p[2]) else j + 1; since.append(j / a.fps)

    def frame(i):
        mode, t, k, u = plan[i]; s = "outtake" if mode == "outtake" else "duo"
        if s not in stage:
            stage[s] = Stage(s, E)
        return stage[s].frame(mode, t, k, u, i / a.fps, since[i])
    if a.stills:
        from PIL import Image, ImageDraw
        keys = [k for k in a.stills.split(",")]; idx = [i for i, p in enumerate(plan) if (p[0] + ":" + p[2]) in keys or p[0] in keys]; o = Image.new("RGB", (1920, 1620))
        for n, i in enumerate(np.linspace(0, len(idx) - 1, 24).astype(int)):
            i = idx[i]; im = Image.fromarray(frame(i)).resize((480, 270)); ImageDraw.Draw(im).text((6, 4), f"{plan[i][2]} {i / a.fps:.1f}s", fill="yellow"); o.paste(im, (480 * (n % 4), 270 * (n // 4)))
        o.save(f"{base}_{keys[0].replace(':', '_')}.png"); return
    import imageio.v2 as iio
    i, n = a.part; e = np.linspace(0, len(plan), n + 1).astype(int)
    with iio.get_writer(f"{base}_part{i:02d}.mp4", fps=a.fps, quality=8, macro_block_size=8) as w:
        for k in range(e[i], e[i + 1]):
            w.append_data(frame(k))
    print("Teil", i, e[i + 1] - e[i])


if __name__ == "__main__":
    main()
