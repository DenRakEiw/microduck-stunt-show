"""Video vom Ninja-Duell: Rot kommt ins Ziel, Blau bekommt den Hammer ab. Ton komplett synthetisch.

    python ninja_duel_video.py --stills [Kamera,...]
    python ninja_duel_video.py --part 0 5      # Teile 0..4, danach ohne --part zusammenbauen
"""
import argparse
import glob
import math
import os
import subprocess

import mujoco
import numpy as np

import arena
import ninja_arena as A
import ninja_duel as U
import ninja_ride as R
import ninja_video as V
import stunt_sound as SS
from pool_video import pose
from stunt_arena import CrowdAnimator

SR, TAU, DT, WZ, Y2 = SS.SR, 2 * np.pi, R.DT, A.WZ, -U.D
NS, NR, KR, ST = 260, 3, 44, 7                         # Tropfen, Ringe, Teile je Ring, Sterne
WIDTH = {mujoco.mjtJoint.mjJNT_FREE: 7, mujoco.mjtJoint.mjJNT_BALL: 4}


def joints(m): return [(m.joint(i).name, int(m.jnt_qposadr[i]), WIDTH.get(m.jnt_type[i], 1)) for i in range(m.njnt)]


def add_effects(spec):
    wb = spec.worldbody
    for n, q in (("drop", (.72, .88, 1., 1)), ("star", (1., .85, .15, 1))):
        spec.add_material(name=f"fx_{n}", rgba=list(q), emission=.7, specular=.3, shininess=.3)
    kw = dict(contype=0, conaffinity=0, group=1, density=0, pos=[0, 0, -5])
    for i in range(NS + NR * KR):
        wb.add_geom(name=f"fx_{i}", type=arena.ELL, size=[.01, .01, .01], material="fx_drop", **kw)
    for i in range(3 * ST):
        wb.add_geom(name=f"star_{i}", type=arena.BOX, size=[.013, .0045, .0045], material="fx_star", **kw)


class Effects:
    """Wasserspritzer mit Ringen am Aufschlagpunkt, danach kreisen Sterne ueber dem Kopf."""

    def __init__(self, m, p):
        self.m, self.p, self.g, self.s = m, np.array(p), m.geom("fx_0").id, m.geom("star_0").id; r = np.random.default_rng(3); a = r.uniform(0, TAU, NS); q = r.uniform(0, 1, NS)
        self.v = np.stack([np.cos(a) * (.25 + 1.1 * q), np.sin(a) * (.25 + 1.1 * q) - .35, 3.1 - 2.0 * q + r.uniform(-.4, .4, NS)], 1); self.r = r.uniform(.003, .010, NS); self.d = r.uniform(0, .07, NS); m.geom_sameframe[self.g:self.g + NS + NR * KR] = 0; m.geom_sameframe[self.s:self.s + 3 * ST] = 0

    def apply(self, since, head, clock):
        m = self.m; k = slice(self.g, self.g + NS); s = np.maximum(since - self.d, 0)[:, None]; P = self.p + self.v * s - np.array([0, 0, 4.905]) * s * s; alive = (s[:, 0] > 0) & (P[:, 2] > WZ - .01); m.geom_pos[k] = np.where(alive[:, None], P, [0, 0, -5]); m.geom_size[k] = self.r[:, None] * np.array([1, 1, 1.5])
        a = np.linspace(0, TAU, KR, endpoint=False)
        for i in range(NR):
            u = since - .05 - .22 * i; k = slice(self.g + NS + i * KR, self.g + NS + (i + 1) * KR); f = max(0., 1 - u / 1.5); r = .06 + .75 * u
            if u <= 0 or f <= 0:
                m.geom_pos[k] = [0, 0, -5]; continue
            m.geom_pos[k] = self.p + np.stack([r * np.cos(a), r * np.sin(a), 0 * a], 1); m.geom_pos[k, 2] = WZ + .002; m.geom_quat[k] = np.stack([np.cos(a / 2), 0 * a, 0 * a, np.sin(a / 2)], 1); m.geom_size[k] = [.012 * f, r * TAU / KR * .52, .004]
        w = np.clip((since - .9) / .3, 0, 1)
        for i in range(ST):
            b = TAU * i / ST + 3.4 * clock; c = head + np.array([.115 * math.cos(b), .115 * math.sin(b), .13 + .012 * math.sin(5 * clock + i)])
            for j in range(3):
                g = self.s + 3 * i + j; h = math.pi / 3 * j / 2 + math.pi / 4; q = np.zeros(4); mujoco.mju_mulQuat(q, np.array([math.cos(clock), 0, 0, math.sin(clock)]), np.array([math.cos(h * 2 / 1.5), 0, math.sin(h * 2 / 1.5), 0])); m.geom_pos[g] = c if w > 0 else [0, 0, -5]; m.geom_quat[g] = q; m.geom_size[g] = np.array([.011, .0032, .0032]) * max(w, .01)


def edit_plan(ev, fps):
    s, P = 1. / fps, []

    def shot(cam, a, b, speed=1., hold=0.):
        a, b = max(0, a), min(ev["T"], b); T = list(np.arange(a, b, s * speed)) + [b] * int(hold * fps); P.extend((t, cam, i / max(1, len(T) - 1)) for i, t in enumerate(T))
    H, S, F = ev["bonk"], ev["splash"], ev["foot"]; G, M = ev["hit"], ev["beam"]
    shot("zoomin", 0, 0, hold=2.4)
    shot("start", max(0, ev["drop"] - .4), F - .15, .85)
    shot("bridge", F - .15, ev["land"], .40)
    shot("between", ev["land"], H - .07, .38)
    shot("smash", H - .07, H + .05, .10); shot("bonk", H + .05, H + .05, hold=1.3)
    shot("flight", H + .05, S + .05, .16); shot("splash", S + .05, S + .55, .40)
    shot("duck", M[0] - .24, M[1] + .10, .32); shot("goal", M[1] + .10, G + .25, .60); shot("jury", G + .25, G + .85, .7)
    shot("float", G + .30, ev["T"], .60)
    shot("again", H - .14, H + .34, .16)                                                              # Treffer noch einmal von vorn
    shot("wide", max(0, ev["drop"] - .1), G + 1.0)                                                    # alles in Echtzeit
    shot("end", ev["T"], ev["T"], hold=1.8)
    return P


def bonk(img, k, W=1280, H=720):
    """Comic-Stern mit BONK! ueber das Bild legen; k = Sekunden seit dem Aufploppen."""
    from PIL import Image, ImageDraw, ImageFont
    f = min(1, k / .10); f *= 1 + .18 * math.exp(-9 * k) * math.cos(26 * k); q = 2; o = Image.new("RGBA", (760, 560)); d = ImageDraw.Draw(o); c = np.array([380, 280])
    for r, col in ((1.07, (10, 10, 20, 255)), (1., (255, 214, 30, 255)), (.80, (230, 25, 30, 255))):
        d.polygon([tuple(c + r * np.array([370, 255]) * (1 if i % 2 == 0 else .66) * [math.cos(TAU * i / 28 + .1), math.sin(TAU * i / 28 + .1)] * (.94 + .06 * math.sin(5 * i)) / 1.07) for i in range(28)], fill=col)
    d.text((380, 275), "BONK!", font=ImageFont.truetype("impact.ttf", 170), anchor="mm", fill=(255, 255, 255, 255), stroke_width=12, stroke_fill=(10, 10, 20, 255))
    o = o.rotate(9, resample=Image.BICUBIC); s = max(.05, f) * .62; o = o.resize((int(760 * s), int(560 * s)), Image.LANCZOS); b = Image.fromarray(img).convert("RGBA"); b.alpha_composite(o, (max(0, int(300 - o.width / 2)), max(0, int(190 - o.height / 2)))); return np.asarray(b.convert("RGB"))


def soundtrack(QA, x, plan, ev, c, T, fps):
    """Ton des Einzellaufs, dazu Treffer, Entsetzensschrei, Platscher und Blubbern."""
    base = V.soundtrack(QA, x, plan, ev, c, T, fps); n = len(base); rng = np.random.default_rng(8); run, tf = np.array([p[0] for p in plan]), np.arange(len(plan)) / fps; cam = [p[1] for p in plan]
    shows = lambda t: [(float(tf[k]), cam[k]) for k in np.where((run[:-1] < t) & (run[1:] >= t) & (np.diff(run) < .1))[0]]
    fx, star, q = SS.Track(n), SS.Personality(SS.ROBOT_SEED), SS.quack; gain = lambda k: .55 if k == "wide" else 1.
    for s, k in shows(ev["bonk"]):
        t = SS.ax(.8); fx.add(s, np.sin(TAU * (58 * t + 3.2 * (1 - np.exp(-22 * t)))) * np.exp(-6 * t) + .5 * np.sin(TAU * 410 * t) * np.exp(-16 * t) + .3 * np.sin(TAU * 1130 * t) * np.exp(-30 * t) + .7 * SS.filt(rng.standard_normal(len(t)), "lowpass", 2500) * np.exp(-55 * t), .95 * gain(k))
        L = dict(wide=.6).get(k, 1.5); fx.add(s + .10, q(star, L, [(0, 520), (.08 * L, 980), (.35 * L, 900), (L, 240)], ("bell", .04, .15), mods=dict(vibrato_rate_hz=11., vibrato_depth=1.8), am_scale=.5, peak_dbfs=-3), .60 * gain(k))
    for s, k in shows(ev["splash"]):
        t = SS.ax(1.3); w = np.minimum(1, t / .015) * np.exp(-3.6 * t); fx.add(s, (SS.filt(rng.standard_normal(len(t)), "bandpass", [350, 5200]) * 1.7 + SS.filt(rng.standard_normal(len(t)), "lowpass", 260) * 3.) * w, .75 * gain(k))
        for i in range(16):
            u = SS.ax(.07); f0 = rng.uniform(380, 900); fx.add(s + .45 + rng.uniform(0, 1.3), np.sin(TAU * (f0 * u + 2600 * u * u)) * np.sin(np.pi * u / .07), .16 * gain(k), rng.uniform(-.4, .4))
    for i, k in enumerate(cam):
        if k == "float" and cam[i - 1] != "float":
            for j, (f0, L) in enumerate(((330, .30), (300, .30), (270, .30), (235, .95))):                 # traurige Ente: wah, wah, wah, waaah
                fx.add(i / fps + .15 + .36 * j, q(star, L, [(0, f0), (.5 * L, f0 * 1.04), (L, f0 * .90)], mods=dict(vibrato_rate_hz=6., vibrato_depth=.9 if j == 3 else .2), peak_dbfs=-3), .5)
    ts, duck = np.arange(n) / SR, np.ones(n)                                                          # Musik weicht Treffer und Platscher kurz aus
    for t0, L in [(s, 1.3) for s, _ in shows(ev["bonk"])] + [(s, .8) for s, _ in shows(ev["splash"])]:
        duck = np.minimum(duck, 1 - .72 * np.clip((ts - t0 + .06) / .05, 0, 1) * np.clip((t0 + L + .4 - ts) / .4, 0, 1))
    y = base * (.62 / np.abs(base).max()) * duck[:, None] + .95 * SS.reverb(fx.x, rng, .8, .16); y = np.tanh(1.1 * y); return .60 * y / np.abs(y).max()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="renders/ninja/ninja_duel.mp4"); ap.add_argument("--fps", type=int, default=50); ap.add_argument("--stills", nargs="?", const="all"); ap.add_argument("--part", type=int, nargs=2); a = ap.parse_args()
    B = U.blue(); jb = joints(R._W["m"]); u0 = R._W["u0"]; iw = R._W["tb"]; QA, x, c, T, ev = V.record(U.RUN); ja = joints(R._W["m"]); QB = B["Q"]; ev.update(bonk=B["hit"] - U.LEAD, splash=B["splash"] - U.LEAD); ev["T"] = min(ev["T"], (len(QB) - 1) * DT - U.LEAD)
    PB = B["P"]; atB = lambda t: np.array([np.interp(t + U.LEAD, PB[:, 0], PB[:, k]) for k in (1, 2, 3)]) + [0, Y2, 0]; X = B["x"]
    plan = edit_plan(ev, a.fps); base = os.path.splitext(a.out)[0]; os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); print({k: np.round(v, 2).tolist() for k, v in ev.items()}, len(plan), "Bilder", round(len(plan) / a.fps, 1), "s")
    if a.part is None and not a.stills:
        import imageio_ffmpeg
        from scipy.io import wavfile
        wavfile.write(base + ".wav", SR, (soundtrack(QA, x, plan, ev, c, T, a.fps) * 32767).astype(np.int16)); parts = sorted(glob.glob(base + "_part*.mp4"))
        with open(base + ".txt", "w") as f:
            f.writelines(f"file '{os.path.basename(p)}'\n" for p in parts)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", base + ".txt", "-i", base + ".wav", "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", a.out], check=True)
        print("saved", a.out, len(parts), "Teile"); return
    spec, c = A.build_spec(c, second=(B["c"], Y2)); add_effects(spec); m = spec.compile(); d = mujoco.MjData(m); adr = lambda n: int(m.joint(n).qposadr[0])
    IA, IB = [(adr(n), i, w) for n, i, w in ja], [(adr("b_" + n), i, w) for n, i, w in jb]; yb = IB[0][0] + 1; crowd, petals = CrowdAnimator(m), A.Petals(m, c); p0 = atB(ev["splash"]); fx = Effects(m, [p0[0], p0[1], WZ])
    ren = mujoco.Renderer(m, 720, 1280, max_geom=30000); free = mujoco.MjvCamera(); free.type = mujoco.mjtCamera.mjCAMERA_FREE; W = lambda *k: np.array(k, float); bx, zb = c.bx, c.height(c.buzz); hb = m.body("b_jaw_soft").id

    def frame(t, show, k, u, i0):
        qa, qb = pose(QA, DT, t), pose(QB, DT, t + U.LEAD); d.qpos[:] = m.qpos0; H, S = ev["bonk"], ev["splash"]
        look = qa[:3].copy() if t > S + .5 else qb[:3] + [0, Y2, 0]; crowd.apply(d, show, 1. if t >= ev["hit"] or H < t < S + .8 else .45, look_at=look)
        for I, q in ((IA, qa), (IB, qb)):
            for i, j, w in I:
                d.qpos[i:i + w] = q[j:j + w]
        d.qpos[yb] += Y2; petals.apply(show, t - ev["hit"] + (u * 1.8 if k == "end" else 0)); mujoco.mj_kinematics(m, d); fx.apply(t - S + (u * 1.8 if k == "end" else 0), d.xpos[hb].copy(), show); mujoco.mj_forward(m, d)
        x, y, z = qa[:3]; xb, zz = qb[0], qb[2]; e = u * u * (3 - 2 * u); xm = .5 * (x + xb); pb = atB(t) if t > H else W(xb, qb[1] + Y2, zz); ym = Y2 / 2; X0 = c.ramp()[0][0] + .30; P0, P1 = W(2.4, -6.6, 2.1), W(2.5, -.3, .40); E0, E1 = W(X0 + 1.75, ym - .30, z + .20), W(X0 - .02, ym, z - .04)
        eye, aim = dict(zoomin=lambda: (P0 + (E0 - P0) * e, P1 + (E1 - P1) * e), start=lambda: (W(xm + 1.72 - .1 * e, ym - .25 + .3 * e, z + .22 + .1 * e), W(xm, ym, z - .05)), bridge=lambda: (W(1.75 + .35 * e, -2.75, .50), W(.75 * xm + .28, ym - .15, .07)),
                        between=lambda: (W(xm + 1.65, ym + .03, .88), W(xm, ym, .12)), smash=lambda: (W(X + .72, Y2 - .90, .36), W(X, Y2, .17)), bonk=lambda: (W(X, Y2, 0) + W(1.153 * math.cos(-.896 - .55 * e), 1.153 * math.sin(-.896 - .55 * e), .36 - .06 * e), W(X, Y2 - .03 * e, .17)),
                        flight=lambda: (W(X + .13 + .40 * e, Y2 - 1.14 - .55 * e, .30 - .22 * e), (1 - .15 * e) * pb + .15 * e * W(X, Y2, .1) + W(0, 0, .10 * (1 - e))), splash=lambda: (W(p0[0] + .48, p0[1] - 1.15, WZ + .46), W(p0[0], p0[1], WZ + .20)),
                        duck=lambda: (W(x + .52 - .22 * e, -.43, .16), W(x + .03, 0, .15)), goal=lambda: (W(c.buzz - .55 + .15 * e, -.80, zb + .36), W(.70 * x + .30 * c.buzz, 0, zb + .10)), jury=lambda: (W(c.buzz - .75, -.35, zb + .45), W(c.buzz + .45, .95, .06)),
                        float=lambda: (W(pb[0] + .40 - .3 * e, pb[1] - .55, WZ + .34 - .06 * e), W(pb[0] + .02, pb[1], WZ + .07)), again=lambda: (W(X + 1.05, Y2 + .02 - .35 * e, .66), W(X, Y2 - .30 * e, .13 - .12 * e)),
                        wide=lambda: (W(.85 * xm + .4, -3.75, 1.05), W(.9 * xm + .25, -.75, .06)), end=lambda: (W(2.6, -5.6 - .6 * e, 1.7 + .2 * e), W(2.6, -.4, .30)))[k]()
        v = aim - eye; D = np.linalg.norm(v); free.lookat[:], free.azimuth, free.elevation, free.distance = aim, np.degrees(np.arctan2(v[1], v[0])), np.degrees(np.arcsin(v[2] / D)), D
        ren.update_scene(d, free); img = A.glow(ren.render(), .42, 190); return bonk(img, i0) if k == "bonk" and i0 > .02 else img
    since = []; j = 0
    for i, p in enumerate(plan):                                                                      # Sekunden seit Beginn der Einstellung
        j = 0 if i == 0 or plan[i - 1][1] != p[1] else j + 1; since.append(j / a.fps)
    if a.stills:
        from PIL import Image
        idx = [i for i, p in enumerate(plan) if a.stills == "all" or p[1] in a.stills.split(",")]; o = Image.new("RGB", (1920, 1890))
        for k, i in enumerate(np.linspace(0, len(idx) - 1, 28).astype(int)):
            i = idx[i]; o.paste(Image.fromarray(frame(plan[i][0], i / a.fps, *plan[i][1:], since[i])).resize((480, 270)), (480 * (k % 4), 270 * (k // 4)))
        o.save(base + "_stills.png"); return
    import imageio.v2 as iio
    i, n = a.part; e = np.linspace(0, len(plan), n + 1).astype(int)
    with iio.get_writer(f"{base}_part{i}.mp4", fps=a.fps, quality=8, macro_block_size=8) as w:
        for k in range(e[i], e[i + 1]):
            w.append_data(frame(plan[k][0], k / a.fps, *plan[k][1:], since[k]))
    print("Teil", i, e[i + 1] - e[i])


if __name__ == "__main__":
    main()
