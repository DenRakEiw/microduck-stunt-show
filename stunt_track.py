"""Skischanze fuer die Rollschuh-Ente: Startturm -> Senke -> Schanzentisch ->
(Flug durch den Reifen) -> schraege Landebahn -> Auslauf.

Reine Geometrie + Kollision, ohne Deko; stunt_arena.py baut die Show darum.
Fahrtrichtung +x, die Tischkante (Absprung) liegt bei x = 0. Masse in Metern.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

import arena


@dataclass
class Track:
    deck_z: float = 1.02        # Startplattform
    deck_len: float = 0.45
    inrun_deg: float = 28.0     # Anlaufspur
    top_r: float = 0.60         # Radius Kuppe oben
    dip_r: float = 1.00         # Radius Senke
    kick_deg: float = 18.0      # Absprungwinkel
    kick_len: float = 0.12      # gerades Stueck vor der Kante
    lip_z: float = 0.32         # Hoehe Tischkante
    gap: float = 0.50           # Luecke bis zur Landebahn
    land_z: float = 0.27        # Hoehe Landebahn-Anfang
    land_deg: float = 22.0
    land_r: float = 2.40        # Radius Uebergang in den Auslauf
    runout: float = 1.80
    half_w: float = 0.20        # halbe Bahnbreite
    ring_x: float = 0.27        # Reifen: Lage und Radius
    ring_z: float = 0.51
    ring_r: float = 0.27        # Mitte des Rohrs
    ring_tube: float = 0.012

    # ── Profil ───────────────────────────────────────────────────────────────
    def _arc(self, p, a0, a1, r, step=math.radians(1.5)):
        n = max(1, int(math.ceil(abs(a1 - a0) / step)))
        pts = []
        x, z = p
        for i in range(n):
            am = a0 + (a1 - a0) * (i + 0.5) / n
            ds = r * abs(a1 - a0) / n
            x, z = x + ds * math.cos(am), z + ds * math.sin(am)
            pts.append((x, z))
        return pts

    def inrun_profile(self):
        """Polylinie (x, z) vom Startdeck bis zur Tischkante (0, lip_z)."""
        a, k = math.radians(self.inrun_deg), math.radians(self.kick_deg)
        p = [(0.0, self.deck_z), (self.deck_len, self.deck_z)]
        p += self._arc(p[-1], 0.0, -a, self.top_r)
        drop_dip = self.dip_r * (1 - math.cos(a))
        rise = self.dip_r * (1 - math.cos(k)) + self.kick_len * math.sin(k)
        z_dip0 = self.lip_z - rise + drop_dip      # Hoehe, wo die Senke beginnt
        s = (p[-1][1] - z_dip0) / math.sin(a)
        if s < 0:
            raise ValueError("Anlauf zu kurz fuer diese Radien")
        p.append((p[-1][0] + s * math.cos(a), z_dip0))
        p += self._arc(p[-1], -a, k, self.dip_r)
        p.append((p[-1][0] + self.kick_len * math.cos(k), p[-1][1] + self.kick_len * math.sin(k)))
        x1 = p[-1][0]
        return np.array([(x - x1, z) for x, z in p])

    def landing_profile(self):
        a = math.radians(self.land_deg)
        s = (self.land_z - self.land_r * (1 - math.cos(a)) - 0.02) / math.sin(a)
        p = [(self.gap, self.land_z), (self.gap + s * math.cos(a), self.land_z - s * math.sin(a))]
        p += self._arc(p[-1], -a, 0.0, self.land_r)
        p.append((p[-1][0] + self.runout, p[-1][1]))
        return np.array(p)

    @property
    def start_x(self):
        """Startbalken: auf dem geraden Anlaufstueck, kurz hinter der Kuppe."""
        n = max(1, int(math.ceil(math.radians(self.inrun_deg) / math.radians(1.5))))
        return self.inrun_profile()[1 + n][0] + 0.12

    def height(self, x):
        p = self.inrun_profile() if x <= 0 else self.landing_profile()
        return float(np.interp(x, p[:, 0], p[:, 1]))


def add_surface(kit, wb, prof, half_w, rgba, name, thick=0.02, walls=True, wall_rgba=None, wall_h=0.03):
    """Fahrbahn aus duennen Kisten entlang der Polylinie; Oberkante = Profil."""
    for i in range(len(prof) - 1):
        (x0, z0), (x1, z1) = prof[i], prof[i + 1]
        L, a = math.hypot(x1 - x0, z1 - z0), -math.atan2(z1 - z0, x1 - x0)
        cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
        nx, nz = math.sin(a), math.cos(a)
        q = arena.qy(a)
        kit.solid(wb, arena.BOX, rgba, name=f"{name}_{i}", size=[L / 2 + 0.001, half_w, thick / 2],
                  pos=[cx - nx * thick / 2, 0, cz - nz * thick / 2], quat=q, shiny=0.5)
        if walls:
            for sy in (1, -1):
                h = (wall_h + thick) / 2
                off = wall_h - h
                g = kit.solid(wb, arena.BOX, wall_rgba or rgba, name=f"{name}_w{i}_{'l' if sy > 0 else 'r'}",
                              size=[L / 2 + 0.001, 0.008, h],
                              pos=[cx + nx * off, sy * (half_w + 0.008), cz + nz * off], quat=q, shiny=0.6)
                g.friction = [0.1, 0.005, 0.0001]


# Das Originalmodell gibt den Raedern 1e-4 kg m^2 Zusatztraegheit (armature), etwa
# das 200-Fache des echten Rads (5.4e-7). Bergab bremst das die Fuesse aus und
# die Ente kippt nach vorn; fuer die Schanze deshalb ein realistischer Wert.
WHEEL_ARMATURE = 2e-6


def roller_spec(wheel_armature=WHEEL_ARMATURE):
    """Rollschuh-Ente ohne Boden/Licht aus scene_rollers.xml."""
    import os
    spec = mujoco.MjSpec.from_file(os.path.join(arena.ROBOT_DIR, "scene_rollers.xml"))
    for j in spec.joints:
        if j.name.startswith("passive_") and j.name.endswith("_wheel"):
            j.armature = wheel_armature
    for k in list(spec.keys):
        spec.delete(k)
    for g in list(spec.geoms):
        if g.name == "floor":
            spec.delete(g)
    for t in list(spec.textures):
        if t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX or t.name == "groundplane":
            spec.delete(t)
    if spec.material("groundplane") is not None:
        spec.delete(spec.material("groundplane"))
    for l in list(spec.lights):
        if l.parent.name == "world":
            spec.delete(l)
    return spec


def stand_pose():
    import os
    m = mujoco.MjModel.from_xml_path(os.path.join(arena.ROBOT_DIR, "scene_rollers.xml"))
    k = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    return m.key_qpos[k].copy(), m.key_ctrl[k].copy()


def bare_spec(tr: Track):
    """Nur Ente + Bahn + Boden, schnell fuer Physiktests."""
    spec = roller_spec()
    kit = arena.Kit(spec, 1, 1)
    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], rgba=[0.3, 0.3, 0.35, 1])
    add_surface(kit, wb, tr.inrun_profile(), tr.half_w, (0.8, 0.3, 0.3, 1), "inrun")
    add_surface(kit, wb, tr.landing_profile(), tr.half_w, (0.3, 0.5, 0.8, 1), "land")
    return spec


def wheel_geoms(model):
    out = []
    for g in range(model.ngeom):
        b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[g]) or ""
        if b.startswith("tire") and model.geom_contype[g]:
            out.append(g)
    return out


def make_data(model, tr: Track, x=None):
    """Ente steht in STAND-Pose am Startbalken, senkrecht zur Anlaufspur."""
    q, u = stand_pose()
    x = tr.start_x if x is None else x
    a = math.atan2(tr.height(x + 0.01) - tr.height(x - 0.01), 0.02)   # Steigung (negativ = bergab)
    n = np.array([-math.sin(a), 0.0, math.cos(a)])
    d = mujoco.MjData(model)
    d.qpos[:len(q)] = q
    d.qpos[3:7] = arena.qy(-a)
    foot = np.array([x, 0.0, tr.height(x)])
    d.qpos[:3] = foot + n * q[2]
    d.ctrl[:] = u
    mujoco.mj_forward(model, d)
    # Raeder genau auf die Bahn setzen (Abstand entlang der Bahnnormalen)
    lo = 1e9
    for g in wheel_geoms(model):
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        lo = min(lo, float(((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - foot) @ n).min()))
    d.qpos[:3] += n * (0.0005 - lo)
    mujoco.mj_forward(model, d)
    return d
