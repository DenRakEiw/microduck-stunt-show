"""Video vom Ninja-Parcours mit mehreren Kameras und synthetischem Ton (Taiko, Hammersausen, Quaken).

    python ninja_video.py assets/stunt/ninja_run.npz --stills
    python ninja_video.py assets/stunt/ninja_run.npz --part 0 5      # Teile 0..4, danach ohne --part zusammenbauen
"""
import argparse
import glob
import os
import subprocess

import mujoco
import numpy as np

import ninja_arena as A
import ninja_ride as R
import stunt_sound as SS
from pool_video import pose
from stunt_arena import CrowdAnimator

SR, TAU, DT = SS.SR, 2 * np.pi, R.DT


def record(npz):
    f = dict(np.load(npz)); c = R.course(f); R.setup(c, f["T"]); r = R.full(f, hold=1.2); L = np.array(r["LOG"]); print(R.fmt(r))
    x = L[:, 1]; at = lambda s: DT * int(np.argmax(x > s))
    return r["Q"], x, R._W["c"], f["T"], dict(drop=at(-1.45), foot=at(-.05), bridge=at(c.b0), land=at(c.b1), ham=[at(q) for q in c.hx], beam=[at(q) for q in c.bx], rise=at(c.rise0), hit=float(r["hit"]) if r["hit"] else DT * len(L), T=(len(L) - 1) * DT)


def edit_plan(ev, fps, slow):
    """(Laufzeit, Kamera, Fortschritt der Einstellung 0..1) je Bild."""
    s, P = 1. / fps, []

    def shot(cam, a, b, speed=1., hold=0.):
        a, b = max(0, a), min(ev["T"], b); T = list(np.arange(a, b, s * speed)) + [b] * int(hold * fps); P.extend((t, cam, i / max(1, len(T) - 1)) for i, t in enumerate(T))
    D, F, B, L, H, M, U, G, T = (ev[k] for k in ("drop", "foot", "bridge", "land", "ham", "beam", "rise", "hit", "T"))
    shot("zoomin", 0, 0, hold=2.2)
    shot("start", max(0, D - .8), F, .9)
    shot("bridge", F, L + .06, .32)
    shot("hammers", L + .06, H[1], .30); shot("freeze", H[1], H[1], hold=1.5); shot("hammers2", H[1], H[2] + .10, .30)
    shot("duck", H[2] + .10, M[1] + .10, .30)
    shot("goal", M[1] + .10, G + .30, .55); shot("jury", G + .3, G + .9, .6)
    ev["replay"] = len(P) / fps
    shot("chase", F - .1, M[1] + .12, .42)
    shot("head", M[0] - .16, M[1] + .10, .22)
    shot("buzz", G - .24, G + .45, .40)
    shot("wide", max(0, D - .2), G + 1.0)                                                             # alles in Echtzeit
    shot("end", T, T, hold=1.6)
    return P


def soundtrack(Q, x, plan, ev, c, T, fps, seed=31):
    rng = np.random.default_rng(seed); dur = len(plan) / fps; n = int(dur * SR); ts, tf = np.arange(n) / SR, np.arange(len(plan)) / fps
    run, cam = np.array([p[0] for p in plan]), [p[1] for p in plan]; tq = np.arange(len(Q)) * DT; wn = rng.standard_normal(n)
    r = np.interp(ts, tf, run); rate = np.interp(ts, tf, np.append(np.clip(np.diff(run), 0, None), 0) * fps); go = np.clip(rate * 1.6, 0, 1); xs = np.interp(r, tq[:len(x)], x)
    v = SS.smooth(np.interp(r, tq, np.linalg.norm(np.gradient(Q[:, :3], DT, axis=0), axis=1)) * go, .03)
    lev = SS.smooth(np.interp(ts, tf, [dict(zoomin=.3, jury=.2, wide=.6, end=.2, chase=1.2).get(q, 1) for q in cam]), .03); shows = lambda t: [float(tf[k]) for k in np.where((run[:-1] < t) & (run[1:] >= t))[0]]
    fx, ducks, music = SS.Track(n), SS.Track(n), SS.Track(n); on = SS.smooth(((xs > c.b0) & (xs < c.b1)).astype(float), .01)
    fx.add(0, lev * (1 - .5 * on) * (.6 * SS.filt(wn, "bandpass", [120, 800]) * np.minimum(v, 4) + .18 * SS.filt(wn, "bandpass", [900, 4200]) * np.minimum(v, 4) ** 1.3), .34)
    fx.add(0, SS.filt(wn, "bandpass", [250, 900]) * .10 * (1 + .5 * np.sin(TAU * .3 * ts)), .12)                    # Wasser
    L = (c.b1 - c.b0) / c.planks
    for i in range(c.planks):                                                                         # Bretter klappern, wenn die Rollen darueber gehen
        for s in shows(DT * int(np.argmax(x > c.b0 + i * L))):
            t = SS.ax(.09); f0 = 330 + 60 * (i * 7 % 5); fx.add(s, np.sin(TAU * f0 * t) * np.exp(-t * 60) + .5 * np.sin(TAU * 2.7 * f0 * t) * np.exp(-t * 90), .30, .3 * np.sin(i))
    for s in shows(ev["bridge"] + .1):                                                                # Seile aechzen
        t = SS.ax(1.1); w = np.sin(np.pi * t / 1.1); fx.add(s, SS.filt(np.sign(np.sin(TAU * np.cumsum(95 + 40 * np.sin(5 * t)) / SR)), "bandpass", [300, 1500]) * w, .10)
    for i in range(len(c.hx)):                                                                        # Haemmer sausen
        for s in shows(T[i]):
            t = SS.ax(.7); u = (t - .35) / .12; w = np.exp(-u * u); fx.add(s - .35, SS.filt(rng.standard_normal(len(t)), "bandpass", [180, 1100]) * w * 2.2 + np.sin(TAU * 70 * t) * w * .6, .55, .3 * (-1) ** i)
    for i in range(len(c.bx)):
        for s in shows(ev["beam"][i]):
            t = SS.ax(.6); w = np.exp(-((t - .3) / .11) ** 2); fx.add(s - .3, SS.filt(rng.standard_normal(len(t)), "bandpass", [500, 2600]) * w * 1.6, .40)

    def taiko(s, g=1., f=68.):
        t = SS.ax(.7); music.add(s, np.sin(TAU * (f * t + 34 / 28 * (1 - np.exp(-28 * t)))) * np.exp(-6.5 * t) + .35 * SS.filt(rng.standard_normal(len(t)), "lowpass", 900) * np.exp(-60 * t), 1.5 * g)
    s0, hot = shows(ev["foot"])[0], shows(ev["hit"])[0]; beat = 60 / 132
    for k, g in ((-6, .5), (-5, .55), (-4, .7), (-3, .75), (-2, .9), (-1.5, .8), (-1, 1.), (-.5, 1.)):            # Trommelwirbel vor dem Start
        if s0 + k * beat > 0:
            taiko(s0 + k * beat, g)
    pat = ((0, 1., 62), (1.5, .6, 82), (2, .9, 62), (3, .7, 82), (3.5, .7, 82)); k = 0
    while s0 + 4 * k * beat < hot:
        for q, g, f in pat:
            t = s0 + (4 * k + q) * beat
            if t < hot - .05:
                taiko(t, .85 * g, f)
        k += 1
    for s in shows(ev["hit"]):                                                                        # Buzzer und Gong
        t = SS.ax(.55); fx.add(s, SS.filt(np.sign(np.sin(TAU * 196 * t)) + np.sign(np.sin(TAU * 247 * t)), "lowpass", 2600) * np.minimum(1, (.55 - t) / .08), .09)
        t = SS.ax(2.4); fx.add(s, sum(np.sin(TAU * f * t) * np.exp(-t * d) for f, d in ((98, 1.2), (163, 1.6), (231, 2.2), (347, 3.), (512, 4.5))) * np.minimum(1, t / .004), .24)
    star, q = SS.Personality(SS.ROBOT_SEED), SS.quack; ducks.add(1.3, q(star, .16, [(0, 260), (.04, 340), (.16, 250)], peak_dbfs=-3), .42)
    for s in shows(ev["bridge"] + .12):
        ducks.add(s, q(star, .9, [(0, 300), (.2, 420), (.4, 330), (.6, 450), (.9, 320)], ("bell", .05, .12), mods=dict(vibrato_rate_hz=9., vibrato_depth=1.4), am_scale=.5, peak_dbfs=-3), .32)
    for t0 in (T[0], T[2]):
        for s in shows(t0 - .05):
            ducks.add(s, q(star, .14, [(0, 500), (.05, 760), (.14, 520)], peak_dbfs=-3), .34)
    for s in shows(ev["beam"][0] - .10):
        ducks.add(s, q(star, .35, [(0, 380), (.35, 170)], peak_dbfs=-3), .38)                          # "Quooo..." beim Ducken
    for s in shows(ev["hit"] + .02):
        ducks.add(s + .10, q(star, .55, [(0, 420), (.15, 820), (.35, 800), (.55, 520)], ("bell", .05, .2), am_scale=.5, peak_dbfs=-3), .50)
    for k in range(24):
        p = SS.Personality(1000 + 37 * k); calls = [SS.cheer(p, j, rng) for j in (0, 1, 2)]; t = rng.uniform(0, 1.2)
        while t < dur:
            j = 1. if t > hot else .28; ducks.add(t, calls[rng.choice(3)], .14 * j, -.8 + 1.6 * k / 23); t += rng.uniform(.6, 1.7) / (.3 + 1.2 * j)
    SS.groove(music, hot, dur, hot, 60 / 160, rng, lead=True)
    mix = SS.reverb(ducks.x, rng, 1., .28) + SS.reverb(fx.x, rng, .7, .14) + .46 * SS.reverb(music.x, rng, .8, .14)
    mix = np.stack([SS.filt(mix[:, k], "highpass", 32) for k in (0, 1)], 1); mix = np.tanh(.9 * mix / np.percentile(np.abs(mix), 99.7)); mix *= np.minimum(1, ts / .02)[:, None] * np.clip((dur - ts) / .4, 0, 1)[:, None]
    return .56 * mix / np.abs(mix).max()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("--out", default="renders/ninja/ninja_run.mp4"); ap.add_argument("--fps", type=int, default=50)
    ap.add_argument("--slow", type=float, default=.30); ap.add_argument("--stills", nargs="?", const="all"); ap.add_argument("--part", type=int, nargs=2); a = ap.parse_args()
    Q, xs, c, T, ev = record(a.npz); plan = edit_plan(ev, a.fps, a.slow); base = os.path.splitext(a.out)[0]; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    print({k: np.round(v, 2).tolist() for k, v in ev.items()}, len(plan), "Bilder", round(len(plan) / a.fps, 1), "s")
    if a.part is None and not a.stills:
        import imageio_ffmpeg
        from scipy.io import wavfile
        wavfile.write(base + ".wav", SR, (soundtrack(Q, xs, plan, ev, c, T, a.fps) * 32767).astype(np.int16)); parts = sorted(glob.glob(base + "_part*.mp4"))
        with open(base + ".txt", "w") as f:
            f.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", base + ".txt", "-i", base + ".wav",
                        "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", a.out], check=True)
        print("saved", a.out, len(parts), "Teile"); return
    spec, c = A.build_spec(c); m = spec.compile(); d = mujoco.MjData(m); nq = Q.shape[1]; crowd = CrowdAnimator(m); petals = A.Petals(m, c); d.ctrl[:] = R._W["u0"]
    assert all(m.joint(i).name == R._W["m"].joint(i).name for i in range(R._W["m"].njnt))                  # gleiche Reihenfolge wie in der Simulation
    ren = mujoco.Renderer(m, 720, 1280, max_geom=20000); free = mujoco.MjvCamera(); free.type = mujoco.mjtCamera.mjCAMERA_FREE; V = lambda *k: np.array(k, float); hx, bx, zb = c.hx, c.bx, c.height(c.buzz)

    def frame(t, show, k, u):
        q = pose(Q, DT, t); x, y, z = q[:3]; e = u * u * (3 - 2 * u); crowd.apply(d, show, 1. if t >= ev["hit"] else .45, look_at=q[:3].copy()); d.qpos[:nq] = q; petals.apply(show, t - ev["hit"] + (u * 1.6 if k == "end" else 0)); mujoco.mj_forward(m, d)
        x0 = c.ramp()[0][0]; W0, W1 = V(2.4, -4.6, 1.35), V(2.5, .5, .45); D1, D2 = V(x + .40, y - .62, z + .06), V(x + .02, y, z + .02)
        eye, aim = dict(zoomin=lambda: (W0 + (D1 - W0) * e, W1 + (D2 - W1) * e), start=lambda: (V(x + .40 - .55 * e, y - .62 - .25 * e, z + .06 + .14 * e), V(x + .02 + .12 * e, y, z + .02)),
                        bridge=lambda: (V(.85 + .55 * e, -1.05, .10), V(.55 * x + .45 * 1.15, 0, .08)), hammers=lambda: (V(hx[1] + .85, -.62, .44), V(.7 * x + .3 * hx[1], .02, .22)), hammers2=lambda: (V(hx[2] + .75, -.62, .36), V(.8 * x + .2 * hx[2], .02, .20)),
                        freeze=lambda: (V(x, 0, .26) + .92 * V(np.sin(1.05 - 2.0 * e), -np.cos(1.05 - 2.0 * e), .22), V(x, 0, .24)), duck=lambda: (V(x + .52 - .22 * e, -.43, .16), V(x + .03, 0, .15)),
                        goal=lambda: (V(c.buzz - .30 + .12 * e, -.98, zb + .30), V(.70 * x + .30 * c.buzz, 0, zb + .10)), jury=lambda: (V(c.buzz - .75, -.35, zb + .45), V(c.buzz + .45, .95, .06)),
                        chase=lambda: (V(x - .62, .05, .42), V(x + .45, 0, .16)), head=lambda: (V(x + .66, -.09, .10), V(x, 0, .15)), buzz=lambda: (V(c.buzz - .42, -.62, zb + .20), V(c.buzz - .08, 0, zb + .13)),
                        wide=lambda: (V(.75 * x + .5, -2.5, .85), V(.85 * x + .30, .3, .30)), end=lambda: (V(2.6, -4.3 - .5 * e, 1.3 + .1 * e), V(2.6, .5, .5)))[k]()
        v = aim - eye; D = np.linalg.norm(v); free.lookat[:], free.azimuth, free.elevation, free.distance = aim, np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(v[2] / D)), D
        ren.update_scene(d, free); return A.glow(ren.render(), .42, 190)
    if a.stills:
        from PIL import Image
        idx = [i for i, p in enumerate(plan) if a.stills == "all" or p[1] in a.stills.split(",")]; o = Image.new("RGB", (1920, 1890))
        for k, i in enumerate(np.linspace(0, len(idx) - 1, 28).astype(int)):
            i = idx[i]; o.paste(Image.fromarray(frame(plan[i][0], i / a.fps, *plan[i][1:])).resize((480, 270)), (480 * (k % 4), 270 * (k // 4)))
        o.save(base + "_stills.png"); return
    import imageio.v2 as iio
    i, n = a.part; e = np.linspace(0, len(plan), n + 1).astype(int)
    with iio.get_writer(f"{base}_part{i}.mp4", fps=a.fps, quality=8, macro_block_size=8) as w:
        for k in range(e[i], e[i + 1]):
            w.append_data(frame(plan[k][0], k / a.fps, *plan[k][1:]))
    print("Teil", i, e[i + 1] - e[i])


if __name__ == "__main__":
    main()
