"""Ninja-Parcours: Rampe, Wackelbruecke, drei Haemmer, zwei Drehbalken, Anstieg, Buzzer. Geometrie und Kollision.

Fahrtrichtung +x, die Rampe endet bei x = 0. Bruecke, Haemmer, Balken und Buzzer sind echte bewegliche Koerper:
die Bruecke ist eine Kette aus Brettern unter Seilspannung, die Haemmer schwingen frei, die Balken drehen frei.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import mujoco
import numpy as np

import arena
import stunt_track as S

HARD, NAMES = [0.004, 1.0], ("ramp_", "deck_", "rise_", "plank_")
BIT = 4                                                     # Kollisionsbit der Hindernisse, trifft Kiste (1) und Rumpf (2)


@dataclass
class Course:
    deck: float = .45        # Hoehe der Startplattform
    inrun_deg: float = 28.
    top_r: float = .8
    dip_r: float = 1.2
    deck_len: float = .45
    half_w: float = .18
    b0: float = .40          # Bruecke von .. bis
    b1: float = 1.90
    planks: int = 18
    plank_m: float = .035
    tension: float = 60.     # Seilspannung in N
    twist: float = .8       # Verdrehsteife je Brett in Nm/rad
    hx: tuple = (2.45, 2.95, 3.45)
    hz: float = .98          # Haemmer: Drehpunkt, Stiel, Ausschlag
    hl: float = .78
    amp: float = 62.
    hm: float = .35          # Masse des Hammerkopfs
    bx: tuple = (4.20, 4.90)
    by: float = .50          # Drehbalken: Achse neben der Bahn, Armlaenge, Unterkante, Drehzahl
    br: float = .66
    bz: float = .21
    bw: float = 2.6
    rise0: float = 5.45
    rise: float = .19
    rise_deg: float = 15.
    buzz: float = 7.05       # Buzzer

    def ramp(self):
        a, A = math.radians(self.inrun_deg), S.Track()._arc
        p = [(0., self.deck), (self.deck_len, self.deck)]; p += A(p[-1], 0., -a, self.top_r)
        z = self.dip_r * (1 - math.cos(a)); s = (p[-1][1] - z) / math.sin(a)
        if s < 0:
            raise ValueError("Rampe zu niedrig")
        p.append((p[-1][0] + s * math.cos(a), z)); p += A(p[-1], -a, 0., self.dip_r); p = np.array(p); return p - p[-1]

    def end(self):
        a, A = math.radians(self.rise_deg), S.Track()._arc; r = self.rise / 2 / (1 - math.cos(a)); r = min(r, 1.2)
        p = [(self.rise0, 0.)]; p += A(p[-1], 0., a, r); s = (self.rise - 2 * p[-1][1]) / math.sin(a)
        if s > 1e-4:
            p.append((p[-1][0] + s * math.cos(a), p[-1][1] + s * math.sin(a)))
        p += A(p[-1], a, 0., r); p.append((self.buzz + .25, p[-1][1])); return np.array(p)

    def profile(self): return np.vstack([self.ramp(), self.end()])
    def height(self, x): p = self.profile(); return float(np.interp(x, p[:, 0], p[:, 1]))


def surface(kit, wb, prof, half, rgba, name):
    S.add_surface(kit, wb, prof, half, rgba, name, wall_rgba=(.1, .1, .14, 1))


def obstacle(body, mats, **kw):
    g = body.add_geom(contype=BIT, conaffinity=3, condim=3, friction=[.4, .005, .0001], **kw)
    if mats:
        g.material = mats
    return g


def bridge(kit, wb, c, col):
    """Bretterkette zwischen zwei Podesten; das Ende haengt an einem Schlitten, den die Seilspannung nach +x zieht."""
    n, L = c.planks, (c.b1 - c.b0) / c.planks; par = wb
    for i in range(n):
        b = par.add_body(name=f"plank_{i}", pos=[c.b0, 0, 0] if i == 0 else [L, 0, 0])
        b.add_joint(name=f"plank_y{i}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 1, 0], damping=.0015, armature=1e-5, stiffness=.02)
        b.add_joint(name=f"plank_x{i}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0], damping=.004, armature=1e-5, stiffness=c.twist)
        g = kit.solid(b, arena.BOX, col[i % len(col)], name=f"plank_{i}", size=[L / 2, c.half_w, .006], pos=[L / 2, 0, -.006], shiny=.4)
        g.density = 0; b.mass = c.plank_m; b.ipos = [L / 2, 0, -.006]; b.inertia = [c.plank_m * c.half_w ** 2 / 3, 1e-5, c.plank_m * c.half_w ** 2 / 3]; b.explicitinertial = True; par = b
    s = wb.add_body(name="tension", pos=[c.b1, 0, 0]); s.add_joint(name="tension", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], damping=4., springref=c.tension / 400., stiffness=400.)
    s.mass = .08; s.inertia = [1e-4] * 3; s.ipos = [0, 0, 0]; s.explicitinertial = True
    par.add_site(name="b_end", pos=[L, 0, 0]); s.add_site(name="b_fix", pos=[0, 0, 0])
    kit.spec.add_equality(name="b_weld", type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_SITE, name1="b_end", name2="b_fix", solref=[.006, 1.])
    par.add_site(name="b_e2", pos=[L, .12, 0]); s.add_site(name="b_f2", pos=[0, .12, 0])
    kit.spec.add_equality(name="b_weld2", type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_SITE, name1="b_e2", name2="b_f2", solref=[.006, 1.])
    for i in (0, 1, n - 2, n - 1):
        kit.spec.add_exclude(bodyname1="world", bodyname2=f"plank_{i}")


def hammers(wb, c, mats=(None, None)):
    for i, x in enumerate(c.hx):
        b = wb.add_body(name=f"hammer_{i}", pos=[x, 0, c.hz]); b.add_joint(name=f"hammer_{i}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[1, 0, 0], damping=0.)
        obstacle(b, mats[0], name=f"hammer_a{i}", type=arena.CAP, fromto=[0, 0, 0, 0, 0, -c.hl], size=[.011, 0, 0], mass=.05)
        obstacle(b, mats[1], name=f"hammer_h{i}", type=arena.CYL, fromto=[0, -.10, -c.hl, 0, .10, -c.hl], size=[.062, 0, 0], mass=c.hm)


def beams(wb, c, mats=(None,)):
    for i, x in enumerate(c.bx):
        s = 1 if i % 2 == 0 else -1; b = wb.add_body(name=f"beam_{i}", pos=[x, s * c.by, c.bz + .024]); b.add_joint(name=f"beam_{i}", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], damping=0.)
        for k in range(2):
            a = math.pi / 2 * k; v = np.array([math.cos(a), math.sin(a), 0]) * c.br
            obstacle(b, mats[0], name=f"beam_{i}_{k}", type=arena.CAP, fromto=[*(-v), *v], size=[.024, 0, 0], mass=.4)


def buzzer(wb, c, mats=(None,)):
    z = c.height(c.buzz); b = wb.add_body(name="buzzer", pos=[c.buzz, 0, z + .15]); b.add_joint(name="buzzer", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[1, 0, 0], stiffness=120., damping=6., range=[-.001, .05], limited=True)
    obstacle(b, mats[0], name="buzzer", type=arena.CYL, fromto=[0, 0, 0, .05, 0, 0], size=[.13, 0, 0], mass=.1, solref=[.02, 1.])


def add_course(kit, wb, c, col=(.6, .5, .4, 1), planks=((.7, .5, .3, 1), (.6, .4, .25, 1)), mats=((None, None), (None,), (None,))):
    surface(kit, wb, c.ramp(), c.half_w, col, "ramp"); surface(kit, wb, np.array([[0, 0], [c.b0 - .002, 0]]), c.half_w, col, "deck_a")
    surface(kit, wb, np.array([[c.b1 + .002, 0], [c.rise0, 0]]), c.half_w, col, "deck_b"); surface(kit, wb, c.end(), c.half_w, col, "rise")
    bridge(kit, wb, c, planks); hammers(wb, c, mats[0]); beams(wb, c, mats[1]); buzzer(wb, c, mats[2])


def harden(spec):
    for g in spec.geoms:
        if g.name.startswith(NAMES):
            g.solref = HARD; g.solmix = 100.


def bare_spec(c=None):
    c = c or Course(); spec = S.roller_spec(); add_course(arena.Kit(spec, 1, 1), spec.worldbody, c); harden(spec); return spec, c


def pendulum(m, c, i, cross, sign):
    """Startzustand von Hammer i, sodass er zur Zeit cross mit Richtung sign ueber die Bahnmitte schwingt."""
    b = m.body(f"hammer_{i}").id; r = np.linalg.norm(m.body_ipos[b]); I = m.dof_M0[m.joint(f"hammer_{i}").dofadr[0]]
    k = m.body_mass[b] * 9.81 * r / I; th, w, h = 0., -sign * math.sqrt(2 * k * (1 - math.cos(math.radians(c.amp)))), 2e-4      # rueckwaerts rechnen
    for _ in range(int(round(cross / h))):
        w -= .5 * h * k * math.sin(th); th += h * w; w -= .5 * h * k * math.sin(th)
    return th, -w


def place(m, d, c, T):
    """Hindernisse stellen: T = Durchgangszeiten der 3 Haemmer und Zeiten, zu denen ein Arm der 2 Balken quer ueber der Bahn steht."""
    for i in range(len(c.hx)):
        j = m.joint(f"hammer_{i}"); d.qpos[j.qposadr[0]], d.qvel[j.dofadr[0]] = pendulum(m, c, i, T[i], 1 if i % 2 else -1)
    for i in range(len(c.bx)):
        j = m.joint(f"beam_{i}"); s = 1 if i % 2 == 0 else -1; d.qvel[j.dofadr[0]] = s * c.bw; d.qpos[j.qposadr[0]] = -s * c.bw * T[len(c.hx) + i]
