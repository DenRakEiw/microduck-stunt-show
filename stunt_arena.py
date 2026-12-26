"""Stunt-Arena: Rollschuh-Ente springt von der Schanze durch einen brennenden Reifen.

Skatepark bei Nacht: Holzrampen auf Geruest, Graffiti-Banden, Flutlicht, jubelnde
Microducks auf zwei Tribuenen, drei Reachy Minis als Schiedsrichter. Einzige Logos:
Hugging Face und Pollen Robotics. Nur Bahn und Boden kollidieren.

    spec = build_spec(); model = spec.compile()
    fire = Fire(model); crowd = CrowdAnimator(model)   # pro Frame: apply(...)
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

import arena
import arena_crowd
from arena import BOX, CAP, CYL, ELL, SPH, cap, look_quat, qmul, qy, qz
from arena_crowd import CrowdAnimator  # noqa: F401  (Teil der API)
from stunt_track import Track, add_surface, make_data, roller_spec  # noqa: F401

TEX = Path(__file__).resolve().parent / "assets" / "stunt"
MESH = mujoco.mjtGeom.mjGEOM_MESH
STREET = dict(
    pink=(1.00, 0.18, 0.49, 1), sky=(0.10, 0.83, 0.95, 1), mint=(0.71, 1.00, 0.18, 1),
    lemon=(1.00, 0.82, 0.12, 1), lavender=(0.10, 0.10, 0.14, 1), coral=(1.00, 0.18, 0.30, 1),
    peach=(1.00, 0.42, 0.07, 1), white=(0.95, 0.94, 0.92, 1), cream=(0.60, 0.45, 0.30, 1),
    navy=(0.06, 0.06, 0.09, 1), silver=(0.70, 0.72, 0.76, 1), orange=(1.00, 0.42, 0.07, 1),
    black=(0.04, 0.04, 0.06, 1), duck=(1.00, 0.84, 0.16, 1), duckwing=(0.98, 0.76, 0.10, 1),
    violet=(0.35, 0.17, 0.88, 1),
)
C = STREET


# ── texturierte Flaechen ─────────────────────────────────────────────────────
class Tex:
    """PNG -> Textur + Material; quad() haengt ein Bild als Mesh mit UV in die Szene."""

    def __init__(self, spec):
        self.spec, self.n, self.mats = spec, 0, {}

    def mat(self, name, emission=0.0, refl=0.0, shiny=0.3):
        key = (name, emission, refl)
        if key not in self.mats:
            if self.spec.texture("tx_" + name) is None:
                self.spec.add_texture(name="tx_" + name, type=mujoco.mjtTexture.mjTEXTURE_2D,
                                      file=str(TEX / f"{name}.png"))
            m = self.spec.add_material(name=f"mx_{len(self.mats)}_{name}", emission=emission,
                                       reflectance=refl, shininess=shiny, specular=0.25)
            t = list(m.textures)
            t[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = "tx_" + name
            m.textures = t
            self.mats[key] = m.name
        return self.mats[key]

    def surface(self, body, verts, uvs, faces, name, two_sided=False, **kw):
        """Duennes Mesh aus beliebigen Flaechen (Volumen kuenstlich, nur Optik)."""
        self.n += 1
        mn = f"txq_{self.n}"
        v, f = np.asarray(verts, float), [list(t) for t in faces]
        if two_sided:
            f = f + [[a, c, b] for a, b, c in f]
        m = self.spec.add_mesh(name=mn, uservert=v.flatten().tolist(),
                               userface=np.asarray(f).flatten().tolist(),
                               usertexcoord=np.asarray(uvs, float).flatten().tolist(),
                               userfacetexcoord=np.asarray(f).flatten().tolist())
        m.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        return body.add_geom(type=MESH, meshname=mn, material=self.mat(name, **kw),
                             contype=0, conaffinity=0, group=1, density=0)

    def quad(self, body, p, ux, uz, name, u=(0, 1), v=(0, 1), two_sided=False, **kw):
        """Bild an Ecke p (unten links) mit Kantenvektoren ux (rechts) und uz (oben)."""
        p, ux, uz = (np.asarray(k, float) for k in (p, ux, uz))
        verts = [p, p + ux, p + ux + uz, p + uz]
        uvs = [(u[0], v[1]), (u[1], v[1]), (u[1], v[0]), (u[0], v[0])]
        return self.surface(body, verts, uvs, [(0, 1, 2), (0, 2, 3)], name, two_sided, **kw)


def strip(tex, wb, prof, half_w, name, lift=0.0008, per_m=0.5):
    """Holzbelag auf der Fahrbahn: eine durchgehende Textur entlang des Profils."""
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(prof, axis=0).T))])
    v, uv, f = [], [], []
    for (x, z), si in zip(prof, s):
        for y, t in ((half_w, 0.0), (-half_w, 1.0)):
            v.append((x, y, z + lift)); uv.append((si * per_m, t))
    for i in range(len(prof) - 1):
        a = 2 * i
        f += [(a, a + 1, a + 3), (a, a + 3, a + 2)]
    tex.surface(wb, v, uv, f, name, shiny=0.5)


def skirt(tex, wb, prof, y, name, z0=0.0, width_m=3.2):
    """Seitenverkleidung unter der Bahn (Graffiti), beidseitig sichtbar."""
    x0, zmax = prof[0][0], max(p[1] for p in prof)
    v, uv, f = [], [], []
    for x, z in prof:
        zt = z - 0.018
        for zz in (z0, zt):
            v.append((x, y, zz)); uv.append(((x - x0) / width_m, 1 - zz / max(zmax, 0.8)))
    for i in range(len(prof) - 1):
        a = 2 * i
        f += [(a, a + 2, a + 3), (a, a + 3, a + 1)]
    tex.surface(wb, v, uv, f, name, two_sided=True)


# ── Bauteile ─────────────────────────────────────────────────────────────────
def pipe(kit, wb, a, b, r=0.009, col=None):
    cap(kit, wb, a, b, r, col or C["silver"], shiny=0.9, spec=0.8)


def scaffold(kit, wb, x0, x1, y0, y1, z, nx=2, r=0.009, bays=2):
    """Geruest: Staender, Riegel, Kreuzstreben."""
    xs = np.linspace(x0, x1, nx)
    zs = np.linspace(0.02, z, bays + 1)
    for y in (y0, y1):
        for x in xs:
            pipe(kit, wb, [x, y, 0], [x, y, z], r)
        for zz in zs[1:]:
            pipe(kit, wb, [x0, y, zz], [x1, y, zz], r * 0.8)
        for i in range(len(xs) - 1):
            for j in range(bays):
                a, b = (zs[j], zs[j + 1]) if (i + j) % 2 else (zs[j + 1], zs[j])
                pipe(kit, wb, [xs[i], y, a], [xs[i + 1], y, b], r * 0.55)
    for x in xs:
        for zz in zs[1:]:
            pipe(kit, wb, [x, y0, zz], [x, y1, zz], r * 0.7)


def track_dressing(kit, tex, wb, tr):
    a, b = tr.inrun_profile(), tr.landing_profile()
    w = tr.half_w
    strip(tex, wb, a, w, "wood"); strip(tex, wb, b, w, "wood")
    yo = w + 0.018
    for y in (yo, -yo):
        skirt(tex, wb, a, y, "art_ramp"); skirt(tex, wb, b[:-1], y, "art_b", width_m=2.2)
        for p in (a, b):                       # Kantenrohr (Coping) entlang der Bande
            for i in range(len(p) - 1):
                pipe(kit, wb, [p[i][0], y, p[i][1] + 0.034], [p[i + 1][0], y, p[i + 1][1] + 0.034], 0.007, C["pink"])
    # Abschluesse: Tischkante mit Warnstreifen, Rueckwand, Landebahn-Stirn
    lip, land = a[-1], b[0]
    n = 10
    for x, ztop in ((lip[0] + 0.002, lip[1] - 0.004), (land[0] - 0.002, land[1] - 0.004)):
        for i in range(n):
            y0 = -yo + 2 * yo * i / n
            kit.deco(wb, BOX, C["lemon"] if i % 2 else C["black"], emission=0.25,
                     size=[0.004, yo / n, 0.030], pos=[x, y0 + yo / n, ztop - 0.030])
        kit.deco(wb, BOX, C["navy"], size=[0.003, yo, (ztop - 0.06) / 2], pos=[x, 0, (ztop - 0.06) / 2])
        pipe(kit, wb, [x, -yo, ztop], [x, yo, ztop], 0.008, C["silver"])
    # Startturm: Plattform, Gelaender, Startbalken-Tor mit Ampel
    xb, zt = a[0][0], tr.deck_z
    scaffold(kit, wb, xb - 0.02, xb + tr.deck_len, -yo - 0.05, yo + 0.05, zt - 0.03, nx=3, bays=3)
    for y in (yo + 0.03, -yo - 0.03):
        pipe(kit, wb, [xb, y, zt + 0.16], [xb + tr.deck_len, y, zt + 0.16], 0.007, C["lemon"])
        for x in np.linspace(xb, xb + tr.deck_len, 4):
            pipe(kit, wb, [x, y, zt - 0.03], [x, y, zt + 0.16], 0.006)
    xs, zs = tr.start_x + 0.02, tr.height(tr.start_x)
    for y in (yo + 0.05, -yo - 0.05):
        pipe(kit, wb, [xs, y, 0], [xs, y, zs + 0.52], 0.012, C["black"])
        kit.deco(wb, BOX, C["sky"], emission=0.9, size=[0.004, 0.004, 0.22], pos=[xs + 0.013, y, zs + 0.28])
    tex.quad(wb, [xs + 0.001, -0.30, zs + 0.38], [0, 0.60, 0], [0, 0, 0.094], "banner_hf_y", emission=0.35)
    tex.quad(wb, [xs - 0.001, 0.30, zs + 0.38], [0, -0.60, 0], [0, 0, 0.094], "banner_hf_y", emission=0.35)
    for i, col in enumerate((C["coral"], C["lemon"], C["mint"])):
        kit.deco(wb, SPH, col, emission=1.0, size=[0.014, 0, 0], pos=[xs + 0.02, -0.05 + 0.05 * i, zs + 0.355])


def ring(kit, wb, tr):
    """Feuerreifen auf Stahlgestell; die Flammen haengt Fire daran."""
    R, n = tr.ring_r, 40
    c = np.array([tr.ring_x, 0, tr.ring_z])
    p = [c + [0, R * math.cos(t), R * math.sin(t)] for t in np.linspace(0, 2 * math.pi, n + 1)]
    for i in range(n):
        cap(kit, wb, p[i], p[i + 1], tr.ring_tube, (0.16, 0.05, 0.03, 1), shiny=0.7, emission=0.35)
    ys = R + 0.16
    for s in (1, -1):
        pipe(kit, wb, [c[0], s * ys, 0], [c[0], s * ys, c[2] + 0.20], 0.013, C["black"])
        pipe(kit, wb, [c[0], s * ys, c[2]], [c[0], s * (R + 0.01), c[2]], 0.008)
        pipe(kit, wb, [c[0], s * ys, c[2] + 0.17], [c[0], s * R * 0.75, c[2] + R * 0.68], 0.006)
        for dx in (0.13, -0.13):
            pipe(kit, wb, [c[0] + dx, s * ys, 0.01], [c[0], s * ys, 0.22], 0.008, C["black"])
        kit.deco(wb, CYL, C["black"], size=[0.05, 0.03, 0], pos=[c[0], s * (ys + 0.17), 0.03])     # Flammenwerfer
        kit.deco(wb, CYL, C["orange"], emission=0.8, size=[0.030, 0.032, 0], pos=[c[0], s * (ys + 0.17), 0.032])


def quarter(kit, tex, wb, name, pos, yaw, w=0.9, h=0.42, r=0.62):
    """Quarterpipe als Kulisse."""
    b = wb.add_body(name=name, pos=list(pos), quat=qz(yaw))
    prof = [(0.0, 0.004)]
    amax = math.acos(max(-1, 1 - h / r))
    prof += [(r * math.sin(t), r * (1 - math.cos(t)) + 0.004) for t in np.linspace(0, amax, 16)[1:]]
    xe, ze = prof[-1]
    full = np.array(prof + [(xe + 0.22, ze)])
    strip(tex, b, full, w / 2, "wood")
    for y in (w / 2, -w / 2):
        skirt(tex, b, full, y, "art_a", width_m=1.6)
    pipe(kit, b, [xe, -w / 2, ze + 0.003], [xe, w / 2, ze + 0.003], 0.011)
    for y in (w / 2, -w / 2):
        pipe(kit, b, [xe + 0.22, y, ze], [xe + 0.22, y, ze + 0.16], 0.006)
    pipe(kit, b, [xe + 0.22, -w / 2, ze + 0.16], [xe + 0.22, w / 2, ze + 0.16], 0.006, C["lemon"])
    tex.quad(b, [xe + 0.222, w / 2, 0], [0, -w, 0], [0, 0, ze], "art_a", two_sided=True)


def stands(kit, tex, spec, wb, rng, y0, side, x0, x1, tiers, tag, step=0.215, fans=True):
    """Tribuene laengs der Bahn; side=+1 hinten (Blick -y), -1 vorn."""
    scarves = [C[c] for c in ("pink", "sky", "mint", "lemon", "peach", "violet")]
    base = 0.12
    n_b = max(1, round((x1 - x0) / 1.02))
    names = ("banner_hf", "banner_pollen_p", "banner_hf_y", "banner_pollen")
    L = (x1 - x0) / n_b
    for i in range(n_b):       # Bande vor der Tribuene
        yb = y0 - side * 0.13
        nm = names[(i + (0 if side > 0 else 1)) % 4]
        if side > 0:
            tex.quad(wb, [x0 + i * L, yb, 0.0], [L * .995, 0, 0], [0, 0, L * .156], nm, emission=0.30)
        else:
            tex.quad(wb, [x0 + (i + 1) * L, yb, 0.0], [-L * .995, 0, 0], [0, 0, L * .156], nm, emission=0.30)
        kit.deco(wb, BOX, C["navy"], size=[L / 2, 0.008, L * .079], pos=[x0 + (i + .5) * L, yb + side * 0.0095, L * .079])
    for i in range(tiers):
        h, y = base + 0.105 * i, y0 + side * 0.17 * i
        kit.deco(wb, BOX, (0.13, 0.13, 0.17, 1), size=[(x1 - x0) / 2, 0.085, h / 2], pos=[(x0 + x1) / 2, y, h / 2])
        kit.deco(wb, BOX, (C["pink"], C["sky"], C["lemon"], C["mint"])[i % 4], emission=0.45,
                 size=[(x1 - x0) / 2, 0.003, 0.004], pos=[(x0 + x1) / 2, y - side * 0.085, h - 0.006])
        x, k = x0 + 0.10 + 0.09 * (i % 2), 0
        while fans and x < x1 - 0.06:
            yaw = math.atan2(-y, 0.35 - x) * 0.55 - side * math.pi / 2 * 0.45 + rng.uniform(-0.15, 0.15)
            arena_crowd.add_fan(spec, wb, f"fan_{tag}{i}_{k}", [x, y + side * 0.02, h + 0.003], yaw,
                                scarves[rng.integers(len(scarves))])
            x += step * rng.uniform(0.94, 1.10); k += 1
    yb, zt = y0 + side * (0.17 * tiers - 0.05), base + 0.105 * tiers
    for x in np.linspace(x0, x1, 5):
        pipe(kit, wb, [x, yb, 0], [x, yb, zt + 0.12], 0.008)
    pipe(kit, wb, [x0, yb, zt + 0.12], [x1, yb, zt + 0.12], 0.008, C["lemon"])


def light_tower(kit, wb, x, y, h, target):
    base = np.array([x, y, 0.0])
    for ox, oy in ((.06, .06), (-.06, .06), (.06, -.06), (-.06, -.06)):
        pipe(kit, wb, base + [ox, oy, 0], base + [ox, oy, h], 0.008)
    for i, z in enumerate(np.arange(0.05, h - 0.2, 0.22)):
        s = 1 if i % 2 else -1
        for a, b in (((s * .06, .06), (-s * .06, .06)), ((s * .06, -.06), (-s * .06, -.06)),
                     ((.06, s * .06), (.06, -s * .06)), ((-.06, s * .06), (-.06, -s * .06))):
            pipe(kit, wb, base + [*a, z], base + [*b, z + .22], 0.004)
    top = base + [0, 0, h]
    d = np.asarray(target, float) - top; d /= np.linalg.norm(d)
    side = np.cross(d, [0, 0, 1.0]); side /= np.linalg.norm(side); up = np.cross(side, d)
    q = np.zeros(4); mujoco.mju_quatZ2Vec(q, d)
    pipe(kit, wb, top - side * .30, top + side * .30, 0.014, C["black"])
    for i in range(4):
        for j in range(2):
            p = top + side * (i - 1.5) * .15 + up * (0.05 + j * .14)
            kit.deco(wb, CYL, C["black"], size=[0.062, 0.030, 0], pos=p.tolist(), quat=q.tolist())
            kit.deco(wb, CYL, (1, 0.98, 0.92, 1), emission=1.0, size=[0.052, 0.002, 0],
                     pos=(p + d * 0.031).tolist(), quat=q.tolist())
    return top, d


def screen(kit, tex, wb, x, y, w=2.3):
    """Grosser LED-Schirm hinter der Tribuene mit Graffiti-Bild und Logobaendern."""
    h = w / 4
    z = 1.05
    for sx in (-1, 1):
        for dy in (0.05, 0.17):
            pipe(kit, wb, [x + sx * (w / 2 + .05), y + dy, 0], [x + sx * (w / 2 + .05), y + dy, z + h + .5], 0.014)
    kit.deco(wb, BOX, C["black"], size=[w / 2 + .04, 0.02, h / 2 + w * .078 + .05], pos=[x, y + 0.03, z + h / 2 + w * .078])
    tex.quad(wb, [x - w / 2, y, z + w * .078], [w, 0, 0], [0, 0, h], "art_a", emission=0.9)
    for i, nm in enumerate(("banner_hf", "banner_pollen")):
        tex.quad(wb, [x - w / 2 + i * w / 2, y - .001, z], [w / 2, 0, 0], [0, 0, w * .078], nm, emission=0.9)


def crowd_lights(kit, wb, rng):
    """Dunkle Raenge weiter hinten mit Handylichtern: billige Tiefe."""
    for (r, h) in ((4.6, 0.55), (5.2, 1.0), (5.8, 1.45)):
        m = 60
        for i in range(m):
            a = 2 * math.pi * (i + .5) / m
            kit.deco(wb, BOX, (0.07, 0.07, 0.11, 1), shiny=0.1, spec=0.05, size=[r * math.pi / m * 1.05, 0.3, h / 2],
                     pos=[0.3 + r * math.cos(a), r * math.sin(a), h / 2], quat=qz(a + math.pi / 2))
        for _ in range(110):
            a, rr = rng.uniform(0, 2 * math.pi), r + rng.uniform(-.2, .25)
            col = [(1, .95, .85, 1), C["sky"], C["pink"], C["lemon"]][rng.choice(4, p=[.7, .1, .1, .1])]
            kit.deco(wb, SPH, col, emission=1.0, size=[rng.uniform(.008, .016), 0, 0],
                     pos=[0.3 + rr * math.cos(a), rr * math.sin(a), h + rng.uniform(.02, .10)])


# ── Feuer ────────────────────────────────────────────────────────────────────
FLAME = [  # Material je Alter: weissgelb -> orange -> rot -> Rauch
    (1.0, 0.86, 0.42, 0.55), (1.0, 0.66, 0.14, 0.50), (1.0, 0.42, 0.05, 0.42),
    (0.95, 0.22, 0.03, 0.32), (0.55, 0.10, 0.03, 0.18), (0.10, 0.09, 0.10, 0.07)]
N_RING, N_JET, N_SPARK = 1300, 420, 90


def add_fire(spec, wb, tr):
    for i, c in enumerate(FLAME):
        spec.add_material(name=f"flame_{i}", rgba=list(c), emission=1.0 if i < 5 else 0.1, specular=0.0, shininess=0.0)
    for i in range(N_RING + N_JET + N_SPARK):
        wb.add_geom(name=f"fire_{i}", type=ELL, size=[0.001] * 3, pos=[tr.ring_x, 0, -1], material="flame_0",
                    contype=0, conaffinity=0, group=1, density=0)
    lt = wb.add_light(name="fire_light", pos=[tr.ring_x, 0, tr.ring_z + 0.1], dir=[0, 0, -1],
                      diffuse=[1.0, 0.5, 0.15], specular=[0.4, 0.2, 0.05], castshadow=False,
                      cutoff=180.0, exponent=0.0, attenuation=[1.0, 0.5, 1.6])
    lt.type = mujoco.mjtLightType.mjLIGHT_POINT


class Fire:
    """Partikelfeuer: verschiebt/skaliert pro Frame die fire_*-Geoms des Modells."""

    def __init__(self, model, tr=None, seed=1):
        self.m, self.tr = model, tr or Track()
        rng = np.random.default_rng(seed)
        g = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.n = N_RING + N_JET + N_SPARK
        self.g0 = g("fire_0")
        self.mats = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, f"flame_{i}") for i in range(len(FLAME))])
        self.light = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "fire_light")
        self.light0 = model.light_diffuse[self.light].copy()
        self.phase = rng.uniform(0, 1, self.n)
        self.seed = rng.uniform(0, 1, (self.n, 4))

    def apply(self, t, jets=0.0):
        """jets 0..1: Flammensaeulen neben dem Reifen (Hoehepunkt)."""
        m, tr = self.m, self.tr
        kind = np.zeros(self.n, int); kind[N_RING:N_RING + N_JET] = 1; kind[N_RING + N_JET:] = 2
        life = np.choose(kind, [0.34 + 0.22 * self.seed[:, 1], 0.42 + 0.1 * self.seed[:, 1], 0.7 + 0.5 * self.seed[:, 1]])
        c = t / life + self.phase
        cyc, a = np.floor(c), c - np.floor(c)
        h = lambda k: np.modf(np.abs(np.sin(self.seed[:, k] * 91.7 + cyc * (12.9 + k) ) * 4375.5))[0]
        r1, r2, r3 = h(0), h(2), h(3)
        th = 2 * math.pi * r1
        pos, size = np.zeros((self.n, 3)), np.zeros((self.n, 3))
        wob = 0.022 * np.sin(9 * t + 7 * th) * a
        R = tr.ring_r + 0.030 * (r2 - 0.35)
        out = 0.03 * a                              # leicht nach aussen: Durchflug bleibt frei
        rise = np.choose(kind, [0.17 * a * (0.55 + 0.6 * r3) * np.where(np.sin(th) < 0, 0.45, 1.0), 0.62 * a, 0.55 * a])
        pos[:, 0] = tr.ring_x + 0.040 * (self.seed[:, 0] - .5) + wob * 0.6 + np.where(kind == 2, .25 * a * (r3 - .5), 0)
        pos[:, 1] = (R + out) * np.cos(th) + wob
        pos[:, 2] = tr.ring_z + (R + out) * np.sin(th) + rise
        s = np.where(r1 < .5, -1, 1) * (tr.ring_r + 0.16 + 0.17)
        jet = kind == 1
        pos[jet, 0] = (tr.ring_x + 0.10 * (r2 - .5) * (0.35 + a) * (1.25 - a))[jet]
        pos[jet, 1] = (s + 0.10 * (r3 - .5) * (0.35 + a) * (1.25 - a))[jet]
        pos[jet, 2] = (0.06 + rise * jets)[jet]
        w = np.sin(np.pi * np.clip(a * 0.85 + 0.18, 0, 1))
        base = np.choose(kind, [0.0085 + 0.0065 * r2, 0.013 + 0.012 * r2, np.full(self.n, 0.0024)])
        size[:, 0] = size[:, 1] = base * w
        size[:, 2] = base * w * np.choose(kind, [2.6, 2.8, 1.0])
        size[jet] *= max(jets, 0.0) ** 0.5
        size = np.maximum(size, 1e-5)
        i = slice(self.g0, self.g0 + self.n)
        m.geom_pos[i], m.geom_size[i] = pos, size
        m.geom_rbound[i] = size.max(1)
        idx = np.clip((a * len(FLAME)).astype(int), 0, len(FLAME) - 1)
        idx[kind == 2] = np.minimum(idx[kind == 2], 2)
        m.geom_matid[i] = self.mats[idx]
        f = 0.85 + 0.10 * math.sin(23 * t) + 0.07 * math.sin(41.3 * t + 1) + 0.5 * jets
        m.light_diffuse[self.light] = self.light0 * f


def glow(img, strength=0.75, thresh=150):
    """Leichter Leuchtschein um Feuer und LED-Flaechen (Bildnachbearbeitung)."""
    from PIL import Image, ImageFilter
    x = img.astype(np.float32)
    lum = x.max(2, keepdims=True); sat = lum - x.min(2, keepdims=True)
    hot = x * np.clip((lum - thresh) / (255 - thresh), 0, 1) * np.clip(sat / 90, 0, 1)
    k = max(1, img.shape[1] // 320)
    small = Image.fromarray(hot.astype(np.uint8)).resize((img.shape[1] // k, img.shape[0] // k), Image.BILINEAR)
    b = sum(np.asarray(small.filter(ImageFilter.GaussianBlur(r)).resize(img.shape[1::-1], Image.BILINEAR), np.float32)
            for r in (2, 7)) * 0.5 * strength
    return (255 - (255 - x) * (255 - np.clip(b, 0, 255)) / 255).clip(0, 255).astype(np.uint8)


# ── Zusammenbau ──────────────────────────────────────────────────────────────
def build_spec(tr: Track | None = None, seed: int = 3, fans: bool = True):
    tr = tr or Track()
    arena.C.clear(); arena.C.update(arena.C_GALA); arena.C.update(STREET); arena._STYLE[0] = "gala"
    rng = np.random.default_rng(seed)
    spec = roller_spec()
    kit, tex, wb = arena.Kit(spec, 1, 1), Tex(spec), spec.worldbody
    spec.add_texture(name="stunt_sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.02, 0.02, 0.07], rgb2=[0.20, 0.07, 0.26], width=512, height=3072)
    # Boden (kollidiert) + Bodenbild
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], contype=1, conaffinity=1,
                material=kit.mat((0.10, 0.10, 0.13, 1), 0.4, 0.2, 0.0))
    tex.quad(wb, [-3.1, -2.45, 0.001], [7.2, 0, 0], [0, 4.8, 0], "plaza", shiny=0.4)

    add_surface(kit, wb, tr.inrun_profile(), tr.half_w, C["cream"], "inrun", wall_rgba=C["black"])
    add_surface(kit, wb, tr.landing_profile(), tr.half_w, C["cream"], "land", wall_rgba=C["black"])
    track_dressing(kit, tex, wb, tr)
    ring(kit, wb, tr)

    arena_crowd.reset_registry()
    stands(kit, tex, spec, wb, rng, 1.20, 1, -1.55, 1.75, 3, "b", fans=fans)
    x_end = tr.landing_profile()[-1][0]
    # Schiedsrichter: Reachy Minis neben der Landung, Blick zum Reifen
    arena_crowd.jury(kit, spec, wb, C, center=(2.35, 0.80), yaw=math.atan2(0.80, 2.35 - 0.5))
    quarter(kit, tex, wb, "quarter_l", [-2.35, 1.35, 0], math.pi * 0.75, w=1.0)
    quarter(kit, tex, wb, "quarter_r", [3.05, 1.45, 0], math.pi * 0.30, w=1.2)
    # Grindrail + Prellbock am Auslaufende
    pipe(kit, wb, [-1.9, -1.15, 0.16], [-0.7, -1.15, 0.16], 0.011, C["lemon"])
    for x in (-1.8, -0.8):
        pipe(kit, wb, [x, -1.15, 0], [x, -1.15, 0.16], 0.010)
    kit.solid(wb, BOX, C["navy"], name="bumper", size=[0.06, 0.34, 0.13], pos=[x_end + 0.06, 0, 0.13], solref=[0.05, 1.0])
    tex.quad(wb, [x_end - 0.002, 0.34, 0.075], [0, -0.68, 0], [0, 0, 0.106], "banner_pollen", emission=0.3)
    screen(kit, tex, wb, 0.25, 1.95)
    crowd_lights(kit, wb, rng)
    tw = [light_tower(kit, wb, *p, h, t) for p, h, t in (
        ((-2.35, -1.75), 2.5, (-0.9, 0, .4)), ((2.9, -1.75), 2.5, (1.2, 0, .2)),
        ((-2.0, 2.35), 2.8, (-0.4, 0, .5)), ((2.6, 2.45), 2.8, (0.8, 0, .3)))]
    for k, (p, d) in enumerate(tw):
        lt = wb.add_light(pos=(p + 0.15 * d).tolist(), dir=d.tolist(), diffuse=[0.36, 0.37, 0.42], specular=[.2, .2, .2],
                          castshadow=k < 2, cutoff=42.0, exponent=3.0, attenuation=[1.0, 0.0, 0.0])
        lt.type = mujoco.mjtLightType.mjLIGHT_SPOT
    for pos, col in (((-1.6, 1.6, 1.9), [.30, .05, .22]), ((2.4, 1.5, 1.9), [.04, .22, .30])):   # Farblicht
        lt = wb.add_light(pos=list(pos), dir=[0, -0.35, -1], diffuse=col, castshadow=False, cutoff=65.0, exponent=2.0,
                          attenuation=[1, 0, 0])
        lt.type = mujoco.mjtLightType.mjLIGHT_SPOT
    add_fire(spec, wb, tr)

    v = spec.visual
    v.headlight.ambient = [0.25, 0.25, 0.30]; v.headlight.diffuse = [0.13, 0.13, 0.15]; v.headlight.specular = [0.02] * 3
    v.map.fogstart, v.map.fogend, v.map.znear = 5.0, 14.0, 0.005
    v.rgba.fog = [0.08, 0.04, 0.12, 1]; v.rgba.haze = [0.22, 0.08, 0.28, 1]
    v.quality.shadowsize, v.quality.offsamples = 8192, 8
    v.global_.offwidth, v.global_.offheight = 1920, 1080
    v.quality.numslices, v.quality.numstacks = 20, 12
    spec.stat.extent = 2.6; spec.stat.center = [0.2, 0.2, 0.4]

    def cam(name, pos, target, fovy=42):
        wb.add_camera(name=name, pos=list(pos), quat=look_quat(pos, target), fovy=fovy)
    cam("wide", [1.75, -3.0, 1.35], [0.0, 0.1, 0.50], 50)
    cam("ring", [1.35, -1.15, 0.62], [0.15, 0.05, 0.50], 46)
    cam("landing", [2.75, -0.95, 0.42], [0.45, 0.10, 0.42], 46)
    cam("start", [tr.start_x - 0.75, -0.55, 1.55], [0.35, 0.05, 0.42], 52)
    cam("refs", [1.55, 0.18, 0.42], [2.40, 0.85, 0.24], 52)
    cam("crowd", [0.95, 0.42, 0.50], [0.10, 1.45, 0.34], 60)
    return spec, tr
