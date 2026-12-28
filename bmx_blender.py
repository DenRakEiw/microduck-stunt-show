"""Mini-BMX fuer den Microduck, komplett aus Code in Blender gebaut.

    blender -b --factory-startup -P bmx_blender.py -- [--render]
Schreibt assets/bmx/<Teil>__<Material>.obj (fuer MuJoCo) und renders/bmx/bmx.blend. Koordinaten wie in bmx_fit.py;
Raeder, Kurbel und Pedale haben ihren Ursprung in der eigenen Achse.
"""
import math
import os
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__)); OUT, REN = os.path.join(HERE, "assets", "bmx"), os.path.join(HERE, "renders", "bmx")
R, BB, REAR, FRONT, HTA, TRAIL, PED_Y, CRANK = .050, .056, -.072, .128, math.radians(72), .012, .052, .022          # wie bmx_fit.py
MATS = dict(paint=((1., .16, .03), .0, .22), chrome=((.82, .84, .88), 1., .14), black=((.018, .018, .022), .0, .45), rubber=((.022, .022, .024), .0, .75), gum=((.62, .33, .12), .0, .6), yellow=((1., .62, .02), .0, .3), teal=((.0, .62, .68), .3, .22), steel=((.42, .43, .46), 1., .3), white=((.92, .92, .9), .0, .35))
AX = Vector((-math.cos(HTA), 0, math.sin(HTA))); sx = lambda z: FRONT + TRAIL - z / math.tan(HTA); parts = {}


def keep(o, part, mat):
    m = bpy.data.materials.get(mat) or bpy.data.materials.new(mat); m.use_nodes = True; b = m.node_tree.nodes["Principled BSDF"]; c, me, ro = MATS[mat]; b.inputs["Base Color"].default_value = (*c, 1); b.inputs["Metallic"].default_value = me; b.inputs["Roughness"].default_value = ro
    if mat in ("paint", "teal"):
        b.inputs["Coat Weight"].default_value = .8
    o.data.materials.clear(); o.data.materials.append(m); parts.setdefault((part, mat), []).append(o); return o


def mesh(bm, part, mat, name="t"):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); o = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(o); return keep(o, part, mat)


def spline(P, n=10):
    """Weiche Kurve durch die Punkte."""
    P = [Vector(p) for p in P]; Q = [2 * P[0] - P[1]] + P + [2 * P[-1] - P[-2]]; out = []
    for i in range(1, len(Q) - 2):
        a, b, c, d = Q[i - 1:i + 3]
        for k in range(n):
            t = k / n; out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    return out + [P[-1]]


def tube(part, mat, P, r, seg=18, closed=False, squash=None):
    """Rohr entlang der Punkte; r Zahl oder Liste, squash = (Achse, Faktor) fuer ovale Rohre."""
    P = [Vector(p) for p in P]; n = len(P); r = r if isinstance(r, (list, tuple)) else [r] * n; bm = bmesh.new(); rings = []; up = None
    for i in range(n):
        t = ((P[(i + 1) % n] - P[i - 1]) if closed else (P[min(i + 1, n - 1)] - P[max(i - 1, 0)])).normalized(); u = (up - t * up.dot(t)) if up is not None else t.orthogonal(); u.normalize(); up = u; w = t.cross(u); ring = []
        for k in range(seg):
            a = 2 * math.pi * k / seg; v = (u * math.cos(a) + w * math.sin(a)) * r[i]
            if squash:
                v -= Vector(squash[0]) * v.dot(Vector(squash[0])) * (1 - squash[1])
            ring.append(bm.verts.new(P[i] + v))
        rings.append(ring)
    for i in range(n if closed else n - 1):
        a, b = rings[i], rings[(i + 1) % n]
        for k in range(seg):
            bm.faces.new((a[k], a[(k + 1) % seg], b[(k + 1) % seg], b[k]))
    if not closed:
        bm.faces.new(rings[0]); bm.faces.new(rings[-1])
    return mesh(bm, part, mat)


def cyl(part, mat, c, ax, r, h, seg=32, bevel=.0006):
    """Zylinder mit gebrochenen Kanten, Mitte c, Achse ax."""
    c, ax = Vector(c), Vector(ax).normalized(); b = min(bevel, h * .3, r * .3); return tube(part, mat, [c - ax * h / 2, c - ax * (h / 2 - b), c + ax * (h / 2 - b), c + ax * h / 2], [r - b, r, r, r - b], seg)


def lathe(part, mat, prof, seg=72):
    """Drehkoerper um die y-Achse, Profil (Radius, y), geschlossen."""
    bm = bmesh.new(); V = [[bm.verts.new((q * math.cos(2 * math.pi * k / seg), y, q * math.sin(2 * math.pi * k / seg))) for q, y in prof] for k in range(seg)]; n = len(prof)
    for k in range(seg):
        for j in range(n):
            bm.faces.new((V[k][j], V[(k + 1) % seg][j], V[(k + 1) % seg][(j + 1) % n], V[k][(j + 1) % n]))
    return mesh(bm, part, mat)


def box(part, mat, c, size, rot=None, bevel=.0012):
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if bevel:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=min(bevel, min(size) * .35), segments=3, affect="EDGES", profile=.5)
    bmesh.ops.transform(bm, matrix=Matrix.Translation(c) @ (rot.to_4x4() if rot else Matrix()), verts=bm.verts); return mesh(bm, part, mat)


def wheel(part, front):
    r = .0085; T = [(R - r + r * math.cos(a) * (1 if math.cos(a) > 0 else .9), r * 1.12 * math.sin(a)) for a in [2 * math.pi * k / 28 for k in range(28)]]
    lathe(part, "rubber", [(R - r * .95 - .0002 + (r * .95) * math.cos(a), r * 1.10 * math.sin(a)) for a in [2 * math.pi * k / 28 for k in range(28)]], 96)
    for s in (-1, 1):                                                                 # helle Flanke
        lathe(part, "gum", [(R - .0120, s * .0088), (R - .0060, s * .0099), (R - .0045, s * .0094), (R - .0045, s * .0080), (R - .0130, s * .0080)], 96)
    for k in range(40):                                                               # Stollenprofil
        a = 2 * math.pi * k / 40; o = [(0, .0040)] if k % 2 else [(-.0052, .0034), (.0052, .0034)]
        for y, w in o:
            t = y / (r * 1.1); q = R - .0009 - (r * .95) * (1 - math.sqrt(max(0, 1 - t * t))); box(part, "rubber", (q * math.cos(a), y, q * math.sin(a)), (.0024, w, .0046), Matrix.Rotation(-a, 3, "Y") @ Matrix.Rotation(math.asin(t) * .9, 3, "Z"), .0004)
    lathe(part, "teal", [(R - .0155, -.0072), (R - .0125, -.0078), (R - .0120, -.0066), (R - .0140, -.0050), (R - .0140, .0050), (R - .0120, .0066), (R - .0125, .0078), (R - .0155, .0072), (R - .0185, .0030), (R - .0185, -.0030)], 96)
    cyl(part, "teal", (0, 0, 0), (0, 1, 0), .0042, .017); [cyl(part, "teal", (0, s * .0078, 0), (0, 1, 0), .0072, .0016) for s in (-1, 1)]
    for k in range(28):                                                               # gekreuzte Speichen
        s = 1 if k % 2 else -1; a = 2 * math.pi * k / 28; b = a + (.95 if k % 4 < 2 else -.95); q = R - .0175; tube(part, "chrome", [(.0062 * math.cos(b), s * .0078, .0062 * math.sin(b)), (q * math.cos(a), s * .0012, q * math.sin(a))], .00042, 6)
    if not front:
        cyl(part, "steel", (0, -.0125, 0), (0, 1, 0), .0072, .0016, 28); cyl(part, "steel", (0, -.0105, 0), (0, 1, 0), .0052, .004)


def frame():
    Hb, Ht = .118, .150; hb, ht = Vector((sx(Hb), 0, Hb)), Vector((sx(Ht), 0, Ht)); b, s0, ax = Vector((0, 0, BB)), Vector((-.0065, 0, .090)), Vector((REAR, 0, R)); p = lambda *P: tube("frame", "paint", *P)
    p([hb - AX * .003, ht + AX * .003], .0078, 28); [cyl("frame", "chrome", c, AX, .0088, .0035) for c in (hb - AX * .0045, ht + AX * .0045)]
    p([b, b + (hb - b) * .5, hb + AX * .006], .0062, 22); p([s0 + Vector((.0010, 0, -.018)), ht - AX * .021], .0050, 20); p([b, s0], .0052, 20)
    tube("frame", "paint", [hb + AX * .017 + (b - hb).normalized() * .004, hb + (b - hb) * .22 + Vector((0, 0, .0085))], .0028, 12)
    cyl("frame", "paint", b, (0, 1, 0), .0088, .026); [cyl("frame", "chrome", b + Vector((0, s * .0138, 0)), (0, 1, 0), .0078, .0022) for s in (-1, 1)]
    for s in (-1, 1):
        p(spline([b + Vector((-.006, s * .0070, -.001)), b + Vector((-.018, s * .0128, -.002)), ax + Vector((.022, s * .0168, .0006)), ax + Vector((.004, s * .0165, 0))]), .0031, 14); p(spline([s0 + Vector((-.002, s * .003, -.004)), s0 + Vector((-.013, s * .0125, -.012)), ax + Vector((.018, s * .0168, .015)), ax + Vector((.003, s * .0165, .003))]), .0026, 14)
        box("frame", "steel", ax + Vector((.001, s * .0165, .0005)), (.014, .0032, .011)); cyl("frame", "chrome", ax + Vector((0, s * .0195, 0)), (0, 1, 0), .0042, .0036, 6); cyl("frame", "chrome", ax + Vector((0, s * .0300, 0)), (0, 1, 0), .0048, .020)
        for k in range(5):
            cyl("frame", "steel", ax + Vector((0, s * (.0235 + .0032 * k), 0)), (0, 1, 0), .0052, .0010)
    tube("frame", "chrome", [s0 + Vector((.0010, 0, -.006)), s0 + Vector((-.0015, 0, .0105))], .0038, 18); cyl("frame", "black", s0 + Vector((.0004, 0, -.001)), Vector((-.17, 0, 1)), .0068, .005)
    bm = bmesh.new(); V = []; n, k = 26, 13                                            # Sattel, 12 Grad nach vorn geneigt
    for i in range(n + 1):
        u = i / n; x = -.036 + .053 * u; w = .0225 * (1 - .62 * u ** 1.4) * (max(0, 1 - (2 * u - 1) ** 8)) ** .5 + .0006; row = []
        for j in range(2 * k):
            a = math.pi * j / k; c, z = math.cos(a), math.sin(a); th = .0045 if z > 0 else .0040; row.append(bm.verts.new((x, w * math.copysign(abs(c) ** .75, c), .0012 * math.cos(6.28 * u) + th * z * (1 - .25 * abs(2 * u - 1) ** 6))))
        V.append(row)
    for i in range(n):
        for j in range(2 * k):
            bm.faces.new((V[i][j], V[i][(j + 1) % (2 * k)], V[i + 1][(j + 1) % (2 * k)], V[i + 1][j]))
    bm.faces.new(V[0]); bm.faces.new(V[-1]); bmesh.ops.transform(bm, matrix=Matrix.Translation((.0010, 0, .1036)) @ Matrix.Rotation(math.radians(12), 4, "Y"), verts=bm.verts); mesh(bm, "frame", "black")
    G = [Vector((-.006, math.sin(a) * .0365, .150 + math.cos(a) * .0475)) for a in [2 * math.pi * k / 40 for k in range(40)]]                    # Sattelgurt um die Huefte
    tube("frame", "yellow", G, .0050, 12, closed=True, squash=((0, math.sin(.0), 1), .999)); box("frame", "black", (-.006, 0, .1995), (.012, .016, .007), None, .0015)
    y, c0, r0, c1, r1 = -.0125, b, .0132, ax, .0068; d = c1 - c0; L = d.length; e = math.atan2(d.z, d.x); f = math.acos((r0 - r1) / L); P = []             # Kette
    for q in range(25):
        a = e + f + (2 * math.pi - 2 * f) * q / 24; P.append(c0 + Vector((r0 * math.cos(a), y, r0 * math.sin(a))))
    for q in range(25):
        a = e - f + 2 * f * q / 24; P.append(c1 + Vector((r1 * math.cos(a), y, r1 * math.sin(a))))
    S = [0.]; Q = P + [P[0]]; [S.append(S[-1] + (Q[i + 1] - Q[i]).length) for i in range(len(P))]; N = 2 * round(S[-1] / .0064)
    for i in range(N):
        t = S[-1] * i / N; j = max(k for k in range(len(P)) if S[k] <= t); v = (Q[j + 1] - Q[j]).normalized(); c = Q[j] + v * (t - S[j]); a = math.atan2(v.z, v.x); box("frame", "steel" if i % 2 else "black", c, (.0042, .0030 if i % 2 else .0018, .0026), Matrix.Rotation(-a, 3, "Y"), .0006)


def fork():
    cr = Vector((sx(.1105), 0, .1105)); ax = Vector((FRONT, 0, R)); top = Vector((sx(.166), 0, .166)); X = Vector((math.sin(HTA), 0, math.cos(HTA))); tube("fork", "chrome", [cr, Vector((sx(.158), 0, .158))], .0046); cyl("fork", "paint", cr, AX, .0075, .006)
    for s in (-1, 1):
        o = Vector((0, s * .0160, 0)); mid = cr + (ax - cr) * .5; e = (cr - mid).normalized()                 # Federgabel: Standrohr oben, Tauchrohr mit Rad unten
        tube("fork", "paint", spline([cr + Vector((0, s * .003, 0)), cr + Vector((.0008, s * .0125, -.001)), cr + o - e * .006]), .0044, 16); tube("fork", "chrome", [cr + o - e * .003, mid + o - e * .004], .0031, 16); cyl("fork", "yellow", cr + o - e * .008, e, .0050, .0035)
        tube("slider", "paint", [mid + o + e * .002, ax + o + e * .003], [.0046, .0040], 16); cyl("slider", "black", mid + o + e * .002, e, .0052, .0040)
        box("slider", "steel", ax + Vector((0, s * .0160, -.0005)), (.010, .0032, .012)); cyl("slider", "chrome", ax + Vector((0, s * .0190, 0)), (0, 1, 0), .0042, .0036, 6); cyl("slider", "chrome", ax + Vector((0, s * .0295, 0)), (0, 1, 0), .0048, .020)
        for k in range(5):
            cyl("slider", "steel", ax + Vector((0, s * (.0230 + .0032 * k), 0)), (0, 1, 0), .0052, .0010)
    st = top + X * .014; box("fork", "black", top + X * .006, (.028, .017, .013), Matrix.Rotation(HTA - math.pi / 2, 3, "Y"), .003); cyl("fork", "chrome", Vector((sx(.1565), 0, .1565)), AX, .0072, .0075); [cyl("fork", "chrome", top + X * .006 + AX * .0068 + Vector((0, s * .005, 0)) + X * .007, AX, .0016, .0016, 6) for s in (-1, 1)]
    zg, g = .206, Vector((sx(.206) + .006, 0, .206))                                   # Lenker mit Querstrebe
    B = [Vector((g.x - .010, s * y, zg)) if y > .05 else v for s, y, v in ((-1, .098, None), (-1, .066, None))] + [g + Vector((0, -.055, -.002)), st + Vector((.0, -.026, .001)), st + Vector((0, -.012, 0)), st + Vector((0, .012, 0)), st + Vector((0, .026, .001)), g + Vector((0, .055, -.002)), Vector((g.x - .010, .066, zg)), Vector((g.x - .010, .098, zg))]
    tube("fork", "chrome", spline(B, 8), .0036, 16); m = (st + g) / 2; tube("fork", "chrome", [Vector((m.x + .0006, -.0445, m.z + .006)), Vector((m.x + .0006, .0445, m.z + .006))], .0026, 14); tube("fork", "yellow", [Vector((m.x + .0006, -.022, m.z + .006)), Vector((m.x + .0006, .022, m.z + .006))], .0062, 22)
    for s in (-1, 1):
        G = Vector((g.x - .010, s * .083, zg)); cyl("fork", "yellow", G, (0, 1, 0), .0050, .032); [cyl("fork", "yellow", G + Vector((0, s * (-.0135 + .0036 * k), 0)), (0, 1, 0), .0060, .0016) for k in range(8)]; cyl("fork", "yellow", G + Vector((0, -s * .0165, 0)), (0, 1, 0), .0092, .0018); cyl("fork", "black", G + Vector((0, s * .0170, 0)), (0, 1, 0), .0052, .0030)
    f0, f1 = st + Vector((.004, 0, .002)), Vector((.112, 0, .2350))                     # Schnabelgabel
    tube("fork", "chrome", spline([f0, f0 + Vector((.012, 0, .014)), f1 + Vector((-.001, 0, -.010)), f1]), .0032, 14)
    tube("fork", "chrome", spline([Vector((.112, -.0525, .262)), Vector((.112, -.0520, .242)), Vector((.112, -.040, .2362)), Vector((.112, 0, .2350)), Vector((.112, .040, .2362)), Vector((.112, .0520, .242)), Vector((.112, .0525, .262))]), .0030, 14)
    for s in (-1, 1):
        box("fork", "yellow", (.112, s * .0479, .264), (.026, .0050, .026), None, .0022); cyl("fork", "black", (.112, s * .0535, .264), (0, 1, 0), .0048, .0024)
    n = Vector((math.cos(.05), 0, math.sin(.05)))                                        # Startnummer vorn (Bild kommt in MuJoCo darauf)
    bm = bmesh.new(); o = Vector((.1205, 0, .2020)); up = Vector((-n.z, 0, n.x)); C = []
    for a in range(48):
        t = 2 * math.pi * a / 48; C.append((math.copysign(abs(math.cos(t)) ** .55, math.cos(t)) * .0255 * (1 - .12 * (math.sin(t) < 0) * abs(math.sin(t))), math.copysign(abs(math.sin(t)) ** .55, math.sin(t)) * .0215))
    F, K = ([bm.verts.new(o + Vector((0, y, 0)) + up * z + n * q) for y, z in C] for q in (.0008, -.0008)); bm.faces.new(F); bm.faces.new(K)
    for i in range(48):
        bm.faces.new((F[i], F[(i + 1) % 48], K[(i + 1) % 48], K[i]))
    mesh(bm, "fork", "white")


def crank():
    r = .0132; y = -.0125; bm = bmesh.new(); T = 28; O, I = [], []
    for k in range(T * 4):
        a = 2 * math.pi * k / (T * 4); q = r + (.0011 if k % 4 in (1, 2) else -.0006); O.append((q * math.cos(a), q * math.sin(a))); I.append(((r - .0034) * math.cos(a), (r - .0034) * math.sin(a)))
    V = [[bm.verts.new((x, y + s * .0007, z)) for x, z in L] for s in (-1, 1) for L in (O, I)]; n = T * 4
    for k in range(n):
        j = (k + 1) % n; bm.faces.new((V[0][k], V[0][j], V[1][j], V[1][k])); bm.faces.new((V[2][k], V[2][j], V[3][j], V[3][k])); bm.faces.new((V[0][k], V[0][j], V[2][j], V[2][k])); bm.faces.new((V[1][k], V[1][j], V[3][j], V[3][k]))
    mesh(bm, "crank", "teal")
    for k in range(5):
        a = 2 * math.pi * k / 5 + .3; tube("crank", "teal", [(.002 * math.cos(a), y, .002 * math.sin(a)), (.0108 * math.cos(a), y, .0108 * math.sin(a))], .0014, 8)
    cyl("crank", "chrome", (0, 0, 0), (0, 1, 0), .0036, .044)
    for s in (-1, 1):
        x = s * CRANK; tube("crank", "chrome", [(0, s * .0205, 0), (x * .5, s * .0212, 0), (x, s * .0220, 0)], [.0042, .0032, .0036], 16, squash=((0, 1, 0), .62)); cyl("crank", "chrome", (0, s * .0205, 0), (0, 1, 0), .0052, .0050); cyl("crank", "chrome", (x, s * .0220, 0), (0, 1, 0), .0042, .0048); cyl("crank", "steel", (x, s * PED_Y * .72, 0), (0, 1, 0), .0014, .034)


def pedal():
    for s in (-1, 1):
        box("pedal", "yellow", (s * .0125, 0, 0), (.0050, .036, .0070), None, .0014); box("pedal", "yellow", (0, s * .0160, 0), (.028, .0042, .0070), None, .0014)
    box("pedal", "yellow", (0, 0, 0), (.010, .034, .0062), None, .0014)
    for x in (-.0125, .0125):
        for y in (-.013, -.0045, .0045, .013):
            cyl("pedal", "steel", (x, y, .0036), (0, 0, 1), .0008, .0016, 8)


def export(o_list, path):
    import numpy as np
    V, N, F, n = [], [], [], 0
    for o in o_list:
        me = o.data; me.polygons.foreach_set("use_smooth", [True] * len(me.polygons)); me.set_sharp_from_angle(angle=math.radians(38)); me.calc_loop_triangles(); cn = me.corner_normals
        for t in me.loop_triangles:
            for l in t.loops:
                V.append(tuple(me.vertices[me.loops[l].vertex_index].co)); N.append(tuple(cn[l].vector))
    key, idx, vv, nn = {}, [], [], []
    for v, q in zip(V, N):
        k = tuple(round(c, 6) for c in v) + tuple(round(c, 2) for c in q)
        if k not in key:
            key[k] = len(vv) + 1; vv.append(v); nn.append(q)
        idx.append(key[k])
    with open(path, "w", newline="\n") as f:
        f.writelines("v %.6f %.6f %.6f\n" % v for v in vv); f.writelines("vn %.3f %.3f %.3f\n" % q for q in nn); f.writelines("f %d//%d %d//%d %d//%d\n" % (a, a, b, b, c, c) for a, b, c in zip(idx[::3], idx[1::3], idx[2::3]) if len({a, b, c}) == 3)
    return len(idx) // 3


bpy.ops.object.select_all(action="SELECT"); bpy.ops.object.delete(); wheel("front", True); wheel("rear", False); frame(); fork(); crank(); pedal(); total = 0
for (p, m), L in parts.items():
    k = export(L, os.path.join(OUT, f"{p}__{m}.obj")); total += k; print("Teil", p, m, k, "Dreiecke")
print("gesamt", total)
at = dict(front=(FRONT, 0, R), rear=(REAR, 0, R), crank=(0, 0, BB), frame=(0, 0, 0), fork=(0, 0, 0), slider=(0, 0, 0))
for (p, m), L in list(parts.items()):
    for o in L:
        if p == "pedal":
            c = o.copy(); bpy.context.collection.objects.link(c); c.location = Vector((-CRANK, -PED_Y, BB)); o.location = Vector((CRANK, PED_Y, BB))
        else:
            o.location = Vector(at[p])
duck = os.path.join(REN, "duck")
if os.path.isdir(duck) and "--duck" in sys.argv:                                     # Ente in Fahrhaltung, aus bmx_ride.py --export
    for f in sorted(os.listdir(duck)):
        if f.endswith(".obj"):
            bpy.ops.wm.obj_import(filepath=os.path.join(duck, f), forward_axis="Y", up_axis="Z"); c = tuple(int(f[k:k + 2], 16) / 255 for k in (0, 2, 4)); MATS[f] = (tuple(x ** 2.2 for x in c), 0., .38); keep(bpy.context.object, "duck", f)
if "--render" in sys.argv:
    sc = bpy.context.scene; sc.render.engine = "CYCLES"; sc.cycles.device = "CPU"; sc.cycles.samples = 96; sc.cycles.use_denoising = True; sc.render.threads_mode = "FIXED"; sc.render.threads = 12; sc.render.resolution_x, sc.render.resolution_y = 1600, 1000; sc.view_settings.view_transform = "AgX"
    W = bpy.data.worlds.new("w"); sc.world = W; W.use_nodes = True; W.node_tree.nodes["Background"].inputs[0].default_value = (.10, .13, .22, 1); W.node_tree.nodes["Background"].inputs[1].default_value = .7
    bpy.ops.mesh.primitive_plane_add(size=6); g = bpy.context.object; MATS["floor"] = ((.09, .11, .16), .0, .28); keep(g, "x", "floor")
    for loc, e, s, c in (((.45, -.55, .65), 13, .35, (1, .93, .82)), ((-.55, -.25, .40), 6, .4, (.45, .75, 1)), ((-.1, .65, .55), 14, .3, (1, .55, .35))):
        l = bpy.data.lights.new("l", "AREA"); l.energy, l.size, l.color = e, s, c; o = bpy.data.objects.new("l", l); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector((.03, 0, .1)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    for n, loc, aim, f in (("seite", (.10, -.62, .17), (.028, 0, .137), 62), ("vorn", (.48, -.36, .27), (.035, 0, .137), 62)):
        c = bpy.data.cameras.new(n); c.lens = f * .58; c.clip_start = .01; o = bpy.data.objects.new(n, c); sc.collection.objects.link(o); o.location = loc; o.rotation_euler = (Vector(aim) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); sc.camera = o; sc.render.filepath = os.path.join(REN, f"blender_{n}.png"); bpy.ops.render.render(write_still=True)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(REN, "bmx.blend"))
