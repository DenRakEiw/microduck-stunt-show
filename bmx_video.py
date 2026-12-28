"""Video vom BMX-Park: Take 1 geht schief, Take 2 ist der gestandene Backflip. Ton komplett synthetisch.

    python bmx_video.py --sim flip|crash [Startwert]   # Lauf rechnen, Ablage renders/bmx/run_*.npz
    python bmx_video.py --stills [flip:cam,...]
    python bmx_video.py --part 0 6                     # Teile, danach ohne --part zusammenbauen
"""
import argparse
import glob
import json
import math
import os
import subprocess

import mujoco
import numpy as np

import bmx_arena as A
import bmx_land as L
import bmx_ride as B
import stunt_sound as SS
from ninja_duel_video import bonk

SR, TAU, DT, OUT = SS.SR, 2 * np.pi, .002, "renders/bmx/"
PARAMS = "assets/bmx/flip.json"
smooth = lambda u: u * u * (3 - 2 * u)


def simulate(name, seed):
    P = json.load(open(PARAMS)); geo = tuple(P["geo"]); R = L.ride(geo, None, T=.02)[2]; o, Q = R.run(4.6, L.control(P["p"], R.S), seed, rec=True); m, d = R.S.m, R.S.d; tyre = {m.geom("bmx_tire_" + n).id for n in ("front", "rear")}; rider = {i for i in range(m.ngeom) if m.geom_bodyid[i] > 0}; k = int(np.where(o[:, 11] > 0)[0][0]) * 10; k = next(i for i in range(k, len(Q)) if not touches(m, d, Q[i], rider)); down, bang = None, None      # Absprung, Aufsetzen, Sturz
    for i in range(k + 60, len(Q), 2):
        t = touches(m, d, Q[i], rider)
        if t and down is None:
            down = i
        if t - tyre:
            bang = i; break
    v = L.verdict(o); print(name, seed, "gestanden" if v[0] else "gestuerzt", "Drehung %.0f, Tempo %.1f, Kippen %.0f, x %.1f" % v[1:5], "Absprung %.2f s, Aufsetzen %.2f s, Sturz %s, Hoehe %.2f m" % (k * DT, down * DT, bang and round(bang * DT, 2), o[:, 3].max())); np.savez_compressed(f"{OUT}run_{name}.npz", o=o, Q=Q.astype(np.float32), t0=k * DT, t1=down * DT, bang=-1. if bang is None else bang * DT, geo=geo)


def touches(m, d, q, rider):
    """Koerperteile von Rad oder Ente, die gerade die Bahn beruehren."""
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_collision(m, d); return {g for c in range(d.ncon) for g, h in (d.contact[c].geom, d.contact[c].geom[::-1]) if g in rider and h not in rider}


def load(name):
    z = np.load(f"{OUT}run_{name}.npz"); return dict(o=z["o"], Q=z["Q"], t0=float(z["t0"]), t1=float(z["t1"]), bang=float(z["bang"]), geo=tuple(z["geo"].tolist()))


def edit_plan(E, fps):
    """(Lauf, Laufzeit, Kamera, Fortschritt) je Bild."""
    s, P = 1. / fps, []

    def shot(run, cam, a, b, speed=1., hold=0.):
        T = list(np.arange(max(0, a), b, s * speed)) + [b] * int(hold * fps); P.extend((run, t, cam, i / max(1, len(T) - 1)) for i, t in enumerate(T))
    c, f = E["crash"], E["flip"]; g = lambda e, x: float(np.interp(x, e["o"][:, 1], e["o"][:, 0])); b = c["bang"]
    shot("crash", "intro", 0, 0, hold=3.2)
    shot("crash", "drop", 0, g(c, -1.6), .75); shot("crash", "run", g(c, -1.6), c["t0"] - .02, .5); shot("crash", "side", c["t0"] - .02, b, .28); shot("crash", "bonk", b, b, hold=1.2); shot("crash", "tumble", b, min(4.5, b + 1.2), .45, hold=.6)
    shot("flip", "take", 0, 0, hold=2.4); shot("flip", "face", 0, g(f, -3.3), .45); shot("flip", "chase", g(f, -3.3), g(f, -.62), .60); shot("flip", "kick", g(f, -.62), f["t0"] + .03, .22)
    shot("flip", "orbit", f["t0"] + .03, f["t1"] - .05, .13); shot("flip", "touch", f["t1"] - .05, f["t1"] + .28, .20); shot("flip", "away", f["t1"] + .28, g(f, 6.7), .75); shot("flip", "jury", g(f, 6.7), g(f, 6.7), hold=1.5)
    shot("flip", "front", f["t0"] - .12, f["t1"] + .22, .22); shot("flip", "low", f["t0"] - .10, f["t1"] - .08, .26); shot("flip", "rider", f["t0"] - .25, f["t1"] + .30, .28)
    shot("flip", "wide", 0, g(f, 6.9)); shot("flip", "end", g(f, 7.0), g(f, 7.0), hold=2.4)
    return P


def soundtrack(P, E, fps):
    n = int(len(P) / fps * SR); dur, ts, rng = n / SR, np.arange(n) / SR, np.random.default_rng(5); fx, ducks, music = SS.Track(n), SS.Track(n), SS.Track(n); star, q = SS.Personality(SS.ROBOT_SEED), SS.quack; key = [(p[0], p[2]) for p in P]; tf = np.arange(len(P)) / fps
    def at(run, cam):
        i = key.index((run, cam)); return i / fps
    def shows(run, t):                                                                  # alle Stellen, an denen dieser Moment im Bild ist
        return [((i + 1) / fps, P[i][2]) for i in range(len(P) - 1) if P[i][0] == P[i + 1][0] == run and P[i][2] == P[i + 1][2] and P[i][1] < t <= P[i + 1][1]]
    vol = lambda k: dict(wide=.6).get(k, 1.)
    roll, tick, wind = np.zeros(len(P)), 0., np.zeros(len(P)); clicks = []               # Rollen, Freilauf-Klicken, Fahrtwind aus der Simulation
    for i in range(1, len(P)):
        (r0, a, k0, _), (r1, b, k1, _) = P[i - 1], P[i]
        if (r0, k0) != (r1, k1) or b <= a:
            continue
        o = E[r1]["o"]; j = min(len(o) - 1, int(b / .02)); v = abs(o[j, 7]); sp = (b - a) * fps; bad = r1 == "crash" and b > E[r1]["bang"]; roll[i] = 0 if bad else min(1, v / 4.5) * (o[j, 8] + o[j, 9]) / 2 * sp ** .5; wind[i] = min(1, v / 5) * (o[j, 8] + o[j, 9] == 0)
        if not bad:
            tick += v * sp ** .6 / fps / .05 * 9 / TAU
            while tick > 1:
                tick -= 1; clicks.append(i / fps + tick / fps / 3)
    up = lambda x: np.interp(ts, tf, np.convolve(x, np.ones(5) / 5, "same")); N = rng.standard_normal(n); fx.add(0, SS.filt(N, "bandpass", [90, 700]) * up(roll), .42); fx.add(0, SS.filt(N, "bandpass", [500, 2600]) * up(wind), .20); t = SS.ax(.012); c = np.sin(TAU * 3100 * t) * np.exp(-t * 520)
    for s in clicks:
        fx.add(s, c, .16, rng.uniform(-.2, .2))
    for run in ("crash", "flip"):
        for s, k in shows(run, E[run]["t0"]):                                            # Absprung
            t = SS.ax(.5); fx.add(s, np.sin(TAU * (70 * t + 90 * t * t)) * np.exp(-9 * t) + .6 * SS.filt(rng.standard_normal(len(t)), "bandpass", [300, 3000]) * np.sin(np.pi * t / .5) ** 2, .45 * vol(k))
        for s, k in shows(run, E[run]["t1"]):                                            # Aufsetzen auf Erde
            t = SS.ax(.5); fx.add(s, np.sin(TAU * (60 * t + 2 * (1 - np.exp(-30 * t)))) * np.exp(-10 * t) + 1.2 * SS.filt(rng.standard_normal(len(t)), "lowpass", 900) * np.exp(-13 * t), .70 * vol(k))
            if run == "flip":
                ducks.add(s + .30, q(star, .55, [(0, 420), (.15, 840), (.35, 820), (.55, 520)], ("bell", .05, .2), am_scale=.5, peak_dbfs=-3), .45 * vol(k))
    for run, cam, g in (("crash", "side", .36), ("flip", "orbit", .42), ("flip", "front", .30), ("flip", "low", .25), ("flip", "rider", .30)):      # "Wiiiih"
        s = at(run, cam) + .1; d = min(3.6, sum(k == (run, cam) for k in key) / fps - .15); ducks.add(s, q(star, d, [(0, 300), (.3 * d, 660), (.7 * d, 720), (d, 430)], ("bell", .05, .12), mods=dict(vibrato_rate_hz=7., vibrato_depth=.9), am_scale=.4, peak_dbfs=-3), g)
    B0, soft = at("crash", "bonk"), []; soft.append((B0, 1.3)); t = SS.ax(.8); fx.add(B0, np.sin(TAU * (58 * t + 3.2 * (1 - np.exp(-22 * t)))) * np.exp(-6 * t) + .5 * np.sin(TAU * 410 * t) * np.exp(-16 * t) + .3 * np.sin(TAU * 1130 * t) * np.exp(-30 * t) + .7 * SS.filt(rng.standard_normal(len(t)), "lowpass", 2500) * np.exp(-55 * t), 1.)
    ducks.add(B0 + .10, q(star, 1.2, [(0, 520), (.1, 980), (.42, 900), (1.2, 240)], ("bell", .04, .15), mods=dict(vibrato_rate_hz=11., vibrato_depth=1.8), am_scale=.5, peak_dbfs=-3), .5); T0 = at("crash", "tumble")
    for i in range(9):                                                                   # Scheppern
        t = SS.ax(.25); f = rng.uniform(500, 2600); fx.add(T0 + .05 + rng.uniform(0, 1.5), (np.sin(TAU * f * t) + .6 * np.sin(TAU * 1.53 * f * t)) * np.exp(-18 * t), .16, rng.uniform(-.4, .4))
    for j, (f, d) in enumerate(((330, .28), (300, .28), (270, .28), (235, .9))):
        ducks.add(T0 + 1.0 + .33 * j, q(star, d, [(0, f), (.5 * d, f * 1.04), (d, f * .9)], mods=dict(vibrato_rate_hz=6., vibrato_depth=.9 if j == 3 else .2), peak_dbfs=-3), .36)
    for k, nn in enumerate(("E5", "G#5", "B5")):
        t = SS.ax(.7); fx.add(at("flip", "jury") + .15 + .22 * k, sum(np.sin(TAU * SS.note(nn) * h * t) * np.exp(-t * (5 + 3 * h)) / h for h in (1, 2, 3)), .2, -.4 + .4 * k)
    joy = np.full(n, .30); ins = lambda a, b, v: joy.__setitem__(slice(int(a * SR), int(b * SR)), v); land = [s for s, _ in shows("flip", E["flip"]["t1"])]; ins(land[0], at("flip", "front"), 1.); [ins(s, s + 1.4, .9) for s in land[1:]]; ins(at("flip", "end"), dur, 1.); ins(B0, T0 + 2.4, .03)
    for k in range(26):
        p = SS.Personality(1000 + 37 * k); calls = [SS.cheer(p, j, rng) for j in (0, 1, 2)]; t = rng.uniform(0, 1.2)
        while t < dur:
            j = joy[min(n - 1, int(t * SR))]; ducks.add(t, calls[rng.choice(3)], .14 * j, -.8 + 1.6 * k / 25); t += rng.uniform(.6, 1.7) / (.3 + 1.2 * j)
    beat = 60 / 148; F0, O, T1 = at("flip", "face"), at("flip", "orbit"), land[0]
    for a, b, an, lead in ((.1, at("crash", "side"), .1, True), (F0, at("flip", "kick"), F0, True), (T1, dur, T1, True)):
        SS.groove(music, a, b, an, beat, rng, lead)
    for a, b in ((at("crash", "side"), B0), (at("flip", "kick"), T1)):                    # Spannung: Herzschlag und steigender Ton in der Zeitlupe
        s = a
        while s < b - .1:
            music.add(s, SS.kick(), .7); music.add(s + .16, SS.kick(), .45); s += .62
        t = SS.ax(b - a); u = t / (b - a); music.add(a, np.sin(TAU * np.cumsum(110 * 2 ** (1.6 * u)) / SR) * .5 * u + SS.filt(rng.standard_normal(len(t)), "bandpass", [400, 1800]) * .18 * u ** 2, .30)
    duck = np.ones(n)
    for t0, d in soft:
        duck = np.minimum(duck, 1 - .75 * np.clip((ts - t0 + .06) / .05, 0, 1) * np.clip((t0 + d + .4 - ts) / .4, 0, 1))
    mix = SS.reverb(ducks.x, rng, .7, .16) + SS.reverb(fx.x, rng, .5, .08) + .62 * music.x * duck[:, None]; mix = np.stack([SS.filt(mix[:, k], "highpass", 32) for k in (0, 1)], 1); mix = np.tanh(.9 * mix / np.percentile(np.abs(mix), 99.7)); mix *= np.minimum(1, ts / .02)[:, None] * np.clip((dur - ts) / .5, 0, 1)[:, None]; return .58 * mix / np.abs(mix).max()


class Stage:
    def __init__(self, name, E):
        self.e, self.name = E[name], name; self.a = A.Arena(self.e["geo"], 1 if name == "crash" else 2); self.free = mujoco.MjvCamera(); self.free.type = mujoco.mjtCamera.mjCAMERA_FREE; m = self.a.m; self.jaw, self.fr = m.body("jaw_soft").id, m.body("bmx").id; self.quat = [j + 3 for i, j, w in self.a.map if w == 7]
        o = self.e["o"]; c = o[:, 1:4] + .12 * np.stack([-np.sin(o[:, 4]), 0 * o[:, 4], np.cos(o[:, 4])], 1); g = np.exp(-.5 * (np.arange(-6, 7) / 2.5) ** 2); g /= g.sum(); self.cc = np.stack([np.convolve(np.pad(c[:, k], 6, "edge"), g, "valid") for k in range(3)], 1)

    def center(self, t): return np.array([np.interp(t, self.e["o"][:, 0], self.cc[:, k]) for k in range(3)])

    def frame(self, t, k, u, show, since):
        a, e, d = self.a, self.e, self.a.d; Q = e["Q"]; s = float(np.clip(t / DT, 0, len(Q) - 1.001)); i, w = int(s), s - int(s); p, r = Q[i].astype(float), Q[i + 1].astype(float)
        for j in self.quat:
            r[j:j + 4] *= np.sign(p[j:j + 4] @ r[j:j + 4]) or 1
        q = (1 - w) * p + w * r; crash = self.name == "crash"; bang = e["bang"] if crash else 1e9; V = lambda *x: np.array(x, float); c = self.center(t); E = smooth(u); x = c[0]
        a.crowd.apply(d, show, .12 if t >= bang else 1. if t > e["t1"] or k in ("end", "jury") else .5, look_at=c); a.put(q); a.confetti(.15 + 2.4 * u if k == "end" else 1.0 + u if k == "jury" else (t - e["t1"] - .25) * 1.0 if not crash and k in ("away", "wide") else -1, 6. if k in ("end", "jury") else 5.2)
        o = e["o"]; at = lambda tt: [np.interp(tt, o[:, 0], o[:, 11]), 0, np.interp(tt, o[:, 0], o[:, 13]) - .06]; P = [(t - e["t0"], at(e["t0"]), .7, 2.), (t - e["t1"], at(e["t1"]), 1., 3.)] + ([(t - bang, at(bang), 1.2, 2.5)] if crash else []); a.dust([(s, p, g, v) for s, p, g, v in P]); mujoco.mj_kinematics(a.m, d); a.stars(float(np.clip((t - bang - .45) / .2, 0, 1)) if crash else 0., d.xpos[self.jaw].copy(), show); mujoco.mj_forward(a.m, d)
        S = self.center(0.)
        eye, aim = dict(intro=lambda: (V(1.8, -7.0, 2.0) * (1 - E) + (S + V(.75, -1.0, .30)) * E, V(1.1, .6, 1.25) * (1 - E) + (S + V(0, 0, .02)) * E), drop=lambda: (c + V(.02 - .45 * E, -.62, .24), c + V(.10 + .12 * E, 0, -.02)), run=lambda: (c + V(.62, -.62, .10), c + V(.03, 0, .02)),
                        side=lambda: (V(.15 + .75 * x, -1.75 + .35 * E, .55 + .25 * c[2]), c * [.8, 0, .85] + V(.18, 0, .05)), bonk=lambda: (c + V(.45 - .3 * E, -.72, .22), c + V(-.13, 0, .06)), tumble=lambda: (V(x + .5, -1.05, c[2] + .42), c),
                        take=lambda: (V(-.62 + .12 * E, .06 - .55 * E, .25 + .04 * E), V(-.62, .6, .235)), face=lambda: (c + V(.60 - .1 * E, -.34 + .1 * E, .06), c + V(.03, 0, .035)), chase=lambda: (c + V(-.50, -.20 - .36 * E, .66 - .48 * E), c + V(.12, 0, 0)), kick=lambda: (V(-.40 + .3 * E, -.88, .34), c + V(.04, 0, .02)),
                        orbit=lambda: (c + .86 * V(math.sin(-.55 + 1.05 * E), -math.cos(-.55 + 1.05 * E), .02), c), touch=lambda: (c + V(.52, -.66, .16), c + V(.02, 0, 0)), away=lambda: (V(x + .75 - .5 * E, -.95 - .3 * E, .42), c + V(.05, 0, .05)), jury=lambda: (V(4.0 + .2 * E, .75, .66), V(4.35, 1.75, .56)),
                        front=lambda: (c + V(.92, -.30 + .15 * E, .12), c), low=lambda: (V(.80, -1.15, .12), c), rider=lambda: (c + V(-.18, -.62, .10), c + V(.02, 0, 0)), wide=lambda: (V(.7 + .18 * x, -4.1, 1.0), V(.45 + .42 * x, .4, .95)), end=lambda: (c + V(-.9 + 1.7 * E, -1.0 - .5 * E, .30 + .25 * E), c + V(0, 0, .06 + .25 * E)))[k]()
        v = aim - eye; r = np.linalg.norm(v); f = self.free; f.lookat[:], f.azimuth, f.elevation, f.distance = aim, np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(v[2] / r)), r; img = a.render(f); return bonk(img, since) if k == "bonk" and since > .02 else img


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=OUT + "bmx_backflip.mp4"); ap.add_argument("--fps", type=int, default=50); ap.add_argument("--sim", nargs="+"); ap.add_argument("--stills", nargs="?", const="all"); ap.add_argument("--part", type=int, nargs=2); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    if a.sim:
        return simulate(a.sim[0], int(a.sim[1]) if len(a.sim) > 1 else None)
    E = {k: load(k) for k in ("crash", "flip")}; P = edit_plan(E, a.fps); base = a.out[:-4]; print(len(P), "Bilder", round(len(P) / a.fps, 1), "s", flush=True)
    if a.part is None and not a.stills:
        import imageio_ffmpeg
        from scipy.io import wavfile
        wavfile.write(base + ".wav", SR, (soundtrack(P, E, a.fps) * 32767).astype(np.int16)); parts = sorted(glob.glob(base + "_part*.mp4"))
        with open(base + ".txt", "w") as f:
            f.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", base + ".txt", "-i", base + ".wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", a.out], check=True); print("saved", a.out, len(parts), "Teile"); return
    since, j, stage = [], 0, {}
    for i, p in enumerate(P):
        j = 0 if i == 0 or (P[i - 1][0], P[i - 1][2]) != (p[0], p[2]) else j + 1; since.append(j / a.fps)

    def frame(i):
        run, t, k, u = P[i]
        if run not in stage:
            stage[run] = Stage(run, E)
        return stage[run].frame(t, k, u, i / a.fps, since[i])
    if a.stills:
        from PIL import Image, ImageDraw
        keys = a.stills.split(","); idx = [i for i, p in enumerate(P) if a.stills == "all" or p[0] + ":" + p[2] in keys or p[0] in keys]; o = Image.new("RGB", (1920, 1620))
        for n, i in enumerate(np.linspace(0, len(idx) - 1, 24).astype(int)):
            i = idx[i]; im = Image.fromarray(frame(i)).resize((480, 270)); ImageDraw.Draw(im).text((6, 4), f"{P[i][2]} {i / a.fps:.1f}s", fill="yellow"); o.paste(im, (480 * (n % 4), 270 * (n // 4)))
        o.save(f"{base}_{keys[0].replace(':', '_')}.png"); return
    import imageio.v2 as iio
    i, n = a.part; e = np.linspace(0, len(P), n + 1).astype(int)
    with iio.get_writer(f"{base}_part{i:02d}.mp4", fps=a.fps, quality=8, macro_block_size=8) as w:
        for k in range(e[i], e[i + 1]):
            w.append_data(frame(k))
    print("Teil", i, e[i + 1] - e[i])


if __name__ == "__main__":
    main()
