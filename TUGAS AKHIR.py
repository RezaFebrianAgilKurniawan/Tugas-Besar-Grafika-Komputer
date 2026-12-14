import os
import sys
import math
import time

import numpy as np
import matplotlib

HEADLESS = bool(os.environ.get("PERSIMPANGAN_HEADLESS")) or any(
    a in sys.argv for a in ("--selftest", "--render", "--demo-transform"))
if HEADLESS:
    matplotlib.use("Agg")
else:
    try:
        matplotlib.use("TkAgg")
    except Exception:           
        pass

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ----------------------------------------------------------------------------
# KONSTANTA SCENE (satuan: meter fiktif). Sumbu: X = timur, Y = utara, Z = atas
# ----------------------------------------------------------------------------
E = 12.0            
ROAD_HW = 3.0       
LANE = 1.5          
STOP = -3.6         
DT = 0.04           
ELEV0, AZIM0 = 30, -58          
BOX_ASPECT = (1, 1, 0.34)
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bukti")


# ----------------------------------------------------------------------------
# 1. MATRIKS TRANSFORMASI HOMOGEN 4x4
# ----------------------------------------------------------------------------
def T(x, y, z):
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def S(sx, sy, sz):
    return np.diag([sx, sy, sz, 1.0])


def Rx(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    m = np.eye(4); m[1, 1], m[1, 2], m[2, 1], m[2, 2] = c, -s, s, c
    return m


def Ry(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    m = np.eye(4); m[0, 0], m[0, 2], m[2, 0], m[2, 2] = c, s, -s, c
    return m


def Rz(deg):
    a = math.radians(deg); c, s = math.cos(a), math.sin(a)
    m = np.eye(4); m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


# ----------------------------------------------------------------------------
# 2. MESH PRIMITIF (semua berpusat di titik asal, ukuran satuan)
# ----------------------------------------------------------------------------
class Mesh:
    def __init__(self, V, groups):
        self.V = np.asarray(V, float)
        self.groups = [np.asarray(g, int) for g in groups]


def make_box():
    V = [[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)]
    F = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1],
         [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    return Mesh(V, [F])


def make_cylinder(n=14):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[0.5 * np.cos(a), 0.5 * np.sin(a)]
    V = np.vstack([np.c_[ring, -0.5 * np.ones(n)], np.c_[ring, 0.5 * np.ones(n)]])
    side = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return Mesh(V, [side, [list(range(n))], [list(range(n, 2 * n))]])


def make_sphere(rings=6, seg=10):
    V = []
    for i in range(rings + 1):
        phi = np.pi * i / rings
        for j in range(seg):
            th = 2 * np.pi * j / seg
            V.append([0.5 * np.sin(phi) * np.cos(th),
                      0.5 * np.sin(phi) * np.sin(th),
                      0.5 * np.cos(phi)])
    F = [[i * seg + j, i * seg + (j + 1) % seg,
          (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j]
         for i in range(rings) for j in range(seg)]
    return Mesh(V, [F])


BOX, CYL = make_box(), make_cylinder()
SPH, SPH_S = make_sphere(6, 10), make_sphere(4, 8)


# ----------------------------------------------------------------------------
# 3. NODE GRAF SCENE (hierarki induk-anak)
# ----------------------------------------------------------------------------
def rgb(r, g, b):
    return np.array([r, g, b], float)


class Node:
    def __init__(self, name, mesh=None, color=(.7, .7, .7), position=(0, 0, 0),
                 rotation=(0, 0, 0), scale=(1, 1, 1), pivot=(0, 0, 0), style=None):
        self.name, self.mesh = name, mesh
        self.color = rgb(*color)
        self.position, self.rotation = list(position), list(rotation)
        self.scale, self.pivot = list(scale), list(pivot)
        self.style = style          
        self.parent, self.children = None, []

    def add(self, child):
        child.parent = self
        self.children.append(child)
        return child

    def local_matrix(self):
        R = Rz(self.rotation[2]) @ Ry(self.rotation[1]) @ Rx(self.rotation[0])
        return T(*self.position) @ R @ S(*self.scale) @ T(*(-np.array(self.pivot, float)))

    def world_matrix(self):
        m = self.local_matrix()
        return m if self.parent is None else self.parent.world_matrix() @ m

    def world_point(self, p=(0, 0, 0)):
        return (self.world_matrix() @ np.array([*p, 1.0]))[:3]

    def walk(self, parent_m=None):
        m = self.local_matrix() if parent_m is None else parent_m @ self.local_matrix()
        yield self, m
        for c in self.children:
            yield from c.walk(m)

    def find(self, name):
        for n, _ in self.walk():
            if n.name == name:
                return n
        return None

    def print_tree(self, depth=0, out=print):
        out("  " * depth + ("└─ " if depth else "") + self.name
            + (f"  [{ 'box' if self.mesh is BOX else 'silinder' if self.mesh is CYL else 'bola' if self.mesh in (SPH, SPH_S) else '?'}]" if self.mesh else "  [kosong/grup]"))
        for c in self.children:
            c.print_tree(depth + 1, out)


# ----------------------------------------------------------------------------
# 4. OBJEK MAJEMUK
# ----------------------------------------------------------------------------
GREY, DARK, TIRE = (.55, .55, .58), (.15, .15, .17), (.08, .08, .09)


def make_vehicle(name, L, W, H, r, body_col, cab_col, cab_dims, cab_dx):
    root = Node(name)
    zb = 0.8 * r
    root.add(Node("badan", BOX, body_col, position=(0, 0, zb + H / 2), scale=(L, W, H)))
    cl, cw, ch = cab_dims
    root.add(Node("kabin", BOX, cab_col, position=(cab_dx, 0, zb + H + ch / 2), scale=(cl, cw, ch)))
    wheels, wd = [], 0.25 * W
    for fx, nx in ((+1, "depan"), (-1, "belakang")):
        for fy, ny in ((+1, "kiri"), (-1, "kanan")):
            pivot = root.add(Node(f"roda_{nx}_{ny}", None,
                                  position=(fx * 0.3 * L, fy * (W / 2 - wd / 2 + 0.03), r)))
            pivot.add(Node("ban", CYL, TIRE, rotation=(90, 0, 0), scale=(2 * r, 2 * r, wd)))
            pivot.add(Node("jari", BOX, (.8, .8, .85), scale=(1.7 * r, wd + 0.06, 0.12 * r + 0.04)))
            wheels.append(pivot)
    for fy, ny in ((+1, "kiri"), (-1, "kanan")):
        def lamp_style(sc):
            return ((1.0, 0.95, 0.6), True) if sc.night else ((0.9, 0.9, 0.75), False)
        root.add(Node(f"lampu_depan_{ny}", SPH_S, (.9, .9, .75),
                      position=(L / 2, fy * W * 0.3, zb + H * 0.55),
                      scale=(0.22, 0.22, 0.22), style=lamp_style))
    return dict(root=root, wheels=wheels, L=L, r=r)


def make_traffic_light(name, pos, yaw, axis):
    root = Node(name, position=pos, rotation=(0, 0, yaw))
    root.add(Node("tiang", CYL, GREY, position=(0, 0, 1.6), scale=(0.16, 0.16, 3.2)))
    root.add(Node("rumah_lampu", BOX, DARK, position=(0, 0, 3.45), scale=(0.45, 0.42, 1.15)))
    for code, dz, on, off in (("R", .38, (1, .1, .1), (.28, .06, .06)),
                              ("Y", 0.0, (1, .85, .1), (.28, .24, .05)),
                              ("G", -.38, (.1, 1, .25), (.05, .26, .08))):
        def style(sc, code=code, on=on, off=off, axis=axis):
            return (on, True) if sc.ctrl.state(axis) == code else (off, False)
        root.add(Node(f"lampu_{code}", SPH_S, off, position=(0.2, 0, 3.45 + dz),
                      scale=(0.3, 0.3, 0.3), style=style))
    return root


def make_bus_stop(pos):
    root = Node("halte", position=pos)
    root.add(Node("atap", BOX, (.25, .45, .75), position=(0, 0, 2.25), scale=(3.0, 1.4, 0.12)))
    for sx in (-1.3, 1.3):
        root.add(Node("tiang", CYL, GREY, position=(sx, 0.55, 1.1), scale=(0.12, 0.12, 2.2)))
    root.add(Node("dinding", BOX, (.7, .85, .95), position=(0, 0.65, 1.3), scale=(2.8, 0.06, 1.2)))
    root.add(Node("bangku", BOX, (.55, .35, .2), position=(0, 0.3, 0.5), scale=(2.0, 0.45, 0.1)))
    return root


def make_tree(pos, crown=2.2):
    root = Node("pohon", position=pos)
    root.add(Node("batang", CYL, (.4, .26, .12), position=(0, 0, 0.9), scale=(0.4, 0.4, 1.8)))
    root.add(Node("tajuk", SPH, (.15, .5, .18), position=(0, 0, 2.6), scale=(crown, crown, crown * 0.9)))
    return root


# ----------------------------------------------------------------------------
# 5. LOGIKA: FASE LAMPU & PENGEMUDI
# ----------------------------------------------------------------------------
PHASES = [  # (nama, status arus A [sumbu X], status arus B [sumbu Y], durasi s)
    ("A hijau  / B merah",  "G", "R", 6.0),
    ("A kuning / B merah",  "Y", "R", 2.0),
    ("Semua merah (1)",     "R", "R", 1.5),
    ("A merah  / B hijau",  "R", "G", 6.0),
    ("A merah  / B kuning", "R", "Y", 2.0),
    ("Semua merah (2)",     "R", "R", 1.5),
]


class TrafficController:
    def __init__(self):
        self.mode, self.index, self.elapsed = "auto", 0, 0.0

    def state(self, axis):
        p = PHASES[self.index]
        return p[1] if axis == "x" else p[2]

    @property
    def phase_name(self):
        return PHASES[self.index][0]

    def update(self, dt):
        if self.mode != "auto":
            return
        self.elapsed += dt
        if self.elapsed >= PHASES[self.index][3]:
            self.next_phase()

    def next_phase(self):
        self.index = (self.index + 1) % len(PHASES)
        self.elapsed = 0.0

    def toggle_mode(self):
        self.mode = "manual" if self.mode == "auto" else "auto"
        self.elapsed = 0.0


class Driver:
    VMAX, ACC, BRK = 3.5, 3.0, 6.0

    def __init__(self, veh, axis, start):
        self.veh, self.axis, self.pos, self.v = veh, axis, start, 0.0
        self.half, self.spin = veh["L"] / 2, 0.0
        self.place()

    def place(self):
        root = self.veh["root"]
        if self.axis == "x":
            root.position, root.rotation = [self.pos, -LANE, 0], [0, 0, 0]
        else:
            root.position, root.rotation = [LANE, self.pos, 0], [0, 0, 90]
        for w in self.veh["wheels"]:
            w.rotation = [0, self.spin, 0]

    def step(self, dt, state, sc):
        prev_front = self.pos + self.half
        dist = STOP - prev_front                    
        stop = state in ("R", "Y") and dist >= -0.01
        if state == "Y" and dist < 1.6:             
            stop = False
        target = self.VMAX
        if stop:
            target = min(self.VMAX, max(0.0, 1.6 * (dist - 0.3)))
        self.v += float(np.clip(target - self.v, -self.BRK * dt, self.ACC * dt))
        self.pos += self.v * dt
        if stop:                                    
            limit = STOP - 0.05 - self.half
            if self.pos > limit:
                self.pos, self.v = limit, 0.0
        front = self.pos + self.half
        if prev_front <= STOP < front and state == "R":
            sc.red_violations += 1
        if state == "R" and self.v < 0.02 and 0 <= STOP - front < 0.6:
            sc.stop_frames += 1
        self.spin += math.degrees(self.v * dt / self.veh["r"])
        if self.pos > E:
            self.pos = -E
        self.place()


class Scene:
    def __init__(self):
        self.root = Node("dunia")
        self.ctrl = TrafficController()
        self.night, self.paused, self.t = False, False, 0.0
        self.red_violations = self.green_conflicts = self.stop_frames = 0

        car = make_vehicle("mobil", 2.2, 1.1, 0.55, 0.3, (.85, .12, .12), (.7, .85, .95),
                           (1.1, 1.0, 0.5), -0.1)
        bus = make_vehicle("bus", 3.6, 1.3, 0.95, 0.36, (.95, .75, .1), (.65, .8, .9),
                           (3.2, 1.25, 0.42), 0.0)
        self.root.add(car["root"]); self.root.add(bus["root"])
        self.drivers = [Driver(car, "x", -E + 1), Driver(bus, "y", -E + 4)]
        self.lamp_a = self.root.add(make_traffic_light("lampu_lalin_A", (-4.5, -3.8, 0), 180, "x"))
        self.lamp_b = self.root.add(make_traffic_light("lampu_lalin_B", (3.8, -4.5, 0), -90, "y"))
        self.root.add(make_bus_stop((7.0, -4.4, 0)))
        self.root.add(make_tree((-7.5, 7.5, 0)))
        self.root.add(make_tree((8.0, 8.0, 0), crown=2.6))

    def step(self, dt):
        self.ctrl.update(dt)
        for d in self.drivers:
            d.step(dt, self.ctrl.state(d.axis), self)
        if self.ctrl.state("x") == "G" and self.ctrl.state("y") == "G":
            self.green_conflicts += 1
        self.t += dt

    # --- penyusunan sisi (polygon) berwarna untuk digambar -------------------
    def collect(self):
        Ld = np.array([-0.45, -0.35, 0.82]); Ld /= np.linalg.norm(Ld)
        amb, dif, tint = ((0.30, 0.25, np.array([.7, .8, 1.0])) if self.night
                          else (0.50, 0.50, np.array([1., 1., 1.])))
        polys, cols = [], []
        for node, M in self.root.walk():
            if node.mesh is None:
                continue
            Vw = node.mesh.V @ M[:3, :3].T + M[:3, 3]
            c0 = Vw.mean(axis=0)
            color, emit = (node.style(self) if node.style else (node.color, False))
            color = np.asarray(color, float)
            for idx in node.mesh.groups:
                P = Vw[idx]
                n = np.cross(P, np.roll(P, -1, axis=1)).sum(axis=1)        
                sign = np.sign(np.einsum("ij,ij->i", n, P.mean(axis=1) - c0))
                sign[sign == 0] = 1
                n = n * sign[:, None]
                ln = np.linalg.norm(n, axis=1); ln[ln == 0] = 1
                lam = np.clip((n / ln[:, None]) @ Ld, 0, None)              
                f = (amb + dif * lam)[:, None]
                rgbv = np.ones((len(P), 1)) * color if emit else color * f * tint
                cols.append(np.c_[np.clip(rgbv, 0, 1), np.ones(len(P))])
                polys.extend(P)
        return polys, np.vstack(cols)


# ----------------------------------------------------------------------------
# 6. TAMPILAN / APLIKASI MATPLOTLIB
# ----------------------------------------------------------------------------
def rect(x0, x1, y0, y1, z):
    return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)


def ground_layers():
    grass = [rect(-E, E, -E, E, 0)]
    road = [rect(-E, E, -ROAD_HW, ROAD_HW, .01), rect(-ROAD_HW, ROAD_HW, -E, E, .01)]
    walk = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            walk.append(rect(sx * 3, sx * E, sy * 3, sy * 5.5, .02))
            walk.append(rect(sx * 3, sx * 5.5, sy * 5.5, sy * E, .02))
    marks = []
    for k in range(4):                                       
        a = 4.6 + k * 2.2
        for sx in (-1, 1):
            marks.append(rect(sx * a, sx * (a + 1.2), -.06, .06, .03))
            marks.append(rect(-.06, .06, sx * a, sx * (a + 1.2), .03))
    marks.append(rect(STOP - .3, STOP + .2 - .1, -3, 0, .03))            
    marks.append(rect(0, 3, STOP - .3, STOP + .2 - .1, .03))             
    return [("rumput", grass, (.33, .6, .28), 1), ("jalan", road, (.2, .2, .22), 2),
            ("trotoar", walk, (.72, .72, .7), 3), ("marka", marks, (.95, .93, .8), 4)]


class App:
    KEYS = {" ": "toggle_pause", "o": "toggle_projection", "r": "reset_view",
            "m": "toggle_mode", "n": "next_phase", "d": "toggle_night",
            "s": "save_screenshot"}

    def __init__(self, scene):
        for k in list(plt.rcParams.keys()):                  
            if k.startswith("keymap."):
                plt.rcParams[k] = []
        self.sc, self.proj, self.msg = scene, "persp", ""
        self.fig = plt.figure(figsize=(11, 7.6))
        self.ax = self.fig.add_axes([0.0, 0.09, 1.0, 0.91], projection="3d")
        ax = self.ax
        ax.computed_zorder = False
        ax.set_axis_off()
        self._set_limits()
        self.ground = []
        for _, quads, col, z in ground_layers():
            pc = Poly3DCollection(quads, zorder=z)
            pc.base = np.array(col)
            ax.add_collection3d(pc)
            self.ground.append(pc)
        self.obj = Poly3DCollection([], zorder=10, linewidths=0.25)
        ax.add_collection3d(self.obj)
        for v, c, lab in (((3, 0, 0), "r", "X"), ((0, 3, 0), "g", "Y"), ((0, 0, 3), "b", "Z")):
            o = (-E + .8, -E + .8, 0)
            ax.plot([o[0], o[0] + v[0]], [o[1], o[1] + v[1]], [o[2], o[2] + v[2]],
                    color=c, lw=2, zorder=20)
            ax.text(o[0] + v[0] * 1.2, o[1] + v[1] * 1.2, o[2] + v[2] * 1.2, lab, color=c, zorder=20)
        ax.view_init(ELEV0, AZIM0)
        self.fig.text(0.012, 0.985, "KONTROL\n"
                      "Mouse kiri : orbit kamera\nMouse kanan: zoom\n"
                      "Spasi: jeda/lanjut   O: ortografis/perspektif\n"
                      "R: reset kamera      M: mode lampu auto/manual\n"
                      "N: fase berikut (manual)  D: siang/malam\nS: simpan PNG",
                      va="top", fontsize=8, family="monospace")
        self.hud = self.fig.text(0.988, 0.985, "", va="top", ha="right", fontsize=9, family="monospace")
        self.buttons = []
        defs = [("Jeda/Lanjut", "toggle_pause"), ("Ortho/Persp", "toggle_projection"),
                ("Reset Kamera", "reset_view"), ("Mode Lampu", "toggle_mode"),
                ("Fase Berikut", "next_phase"), ("Siang/Malam", "toggle_night"),
                ("Simpan PNG", "save_screenshot")]
        for i, (lab, fn) in enumerate(defs):
            b = Button(self.fig.add_axes([0.02 + i * 0.1385, 0.015, 0.128, 0.05]), lab)
            b.on_clicked(lambda _e, fn=fn: getattr(self, fn)())
            self.buttons.append(b)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.apply_environment()
        self.refresh()
        self.anim = None

    # --- kamera ----------------------------------------------------------------
    def _set_limits(self):
        self.ax.set_xlim(-E, E); self.ax.set_ylim(-E, E); self.ax.set_zlim(0, 9)
        try:
            self.ax.set_box_aspect(BOX_ASPECT, zoom=1.25)
        except TypeError:
            self.ax.set_box_aspect(BOX_ASPECT)

    def set_projection(self, p):
        self.proj = p
        self.ax.set_proj_type("ortho" if p == "ortho" else "persp")
        self.refresh()

    def toggle_projection(self):
        self.set_projection("ortho" if self.proj == "persp" else "persp")

    def reset_view(self):
        self.ax.view_init(ELEV0, AZIM0)
        self._set_limits()
        self.refresh()

    # --- kontrol simulasi ------------------------------------------------------
    def toggle_pause(self):
        self.sc.paused = not self.sc.paused
        self.refresh()

    def toggle_mode(self):
        self.sc.ctrl.toggle_mode()
        self.refresh()

    def next_phase(self):
        if self.sc.ctrl.mode == "manual":
            self.sc.ctrl.next_phase(); self.msg = ""
        else:
            self.msg = "Ganti ke mode manual dulu (tombol M)"
        self.refresh()

    def toggle_night(self):
        self.sc.night = not self.sc.night
        self.apply_environment()
        self.refresh()

    def apply_environment(self):
        n = self.sc.night
        f = np.array([.3, .35, .5]) if n else np.ones(3)
        for pc in self.ground:
            col = np.append(np.clip(pc.base * f, 0, 1), 1.0)
            pc.set_facecolor(col); pc.set_edgecolor(col)
        bg = "#0b1020" if n else "#cfe8ff"
        self.fig.patch.set_facecolor(bg)
        self.ax.set_facecolor(bg)
        self.hud.set_color("white" if n else "black")
        for t in self.fig.texts:
            t.set_color("white" if n else "black")

    def save_screenshot(self, path=None):
        os.makedirs(OUT_DIR, exist_ok=True)
        path = path or os.path.join(OUT_DIR, time.strftime(f"tangkapan_{self.proj}_%H%M%S.png"))
        self.fig.savefig(path, dpi=140, facecolor=self.fig.get_facecolor())
        self.msg = f"Tersimpan: {os.path.relpath(path)}"
        self.refresh()
        return path

    # --- render ------------------------------------------------------------------
    def refresh(self, draw=True):
        polys, cols = self.sc.collect()
        self.obj.set_verts(polys)
        self.obj.set_facecolor(cols)
        self.obj.set_edgecolor(np.c_[cols[:, :3] * 0.55, np.full(len(cols), .6)])
        c = self.sc.ctrl
        self.hud.set_text(
            f"Proyeksi : {'Perspektif' if self.proj == 'persp' else 'Ortografis'}\n"
            f"Animasi  : {'JEDA' if self.sc.paused else 'Berjalan'}\n"
            f"Lampu    : {'Otomatis' if c.mode == 'auto' else 'Manual'}\n"
            f"Fase     : {c.phase_name}\n"
            f"Waktu    : {self.sc.t:6.1f} s\n"
            f"Konflik hijau: {self.sc.green_conflicts}   Terobos merah: {self.sc.red_violations}\n"
            f"{self.msg}")
        if draw:
            self.fig.canvas.draw_idle()

    def tick(self):
        if not self.sc.paused:
            self.sc.step(DT)
            self.refresh(draw=False)

    def _on_key(self, ev):
        fn = self.KEYS.get(ev.key)
        if fn:
            getattr(self, fn)()

    def run(self):
        self.anim = FuncAnimation(self.fig, lambda _i: self.tick(), interval=int(DT * 1000),
                                  blit=False, cache_frame_data=False)
        plt.show()

    def image(self):
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba()).copy()


# ----------------------------------------------------------------------------
# 7. DEMO TRANSFORMASI, PIVOT, HIERARKI
# ----------------------------------------------------------------------------
def fmt(v):
    return "(" + ", ".join(f"{x:6.2f}" for x in v) + ")"


def demo_transform(out=print):
    veh = make_vehicle("mobil_demo", 2.2, 1.1, 0.55, 0.3, (.85, .12, .12), (.7, .85, .95), (1.1, 1.0, 0.5), -0.1)
    root = veh["root"]; wheel = root.find("roda_depan_kiri")
    out("=== A. HIERARKI OBJEK MAJEMUK (kendaraan) ===")
    root.print_tree(out=out)
    out("\n=== B. INDUK MENGUBAH ANAK (acuan: titik pusat roda depan kiri) ===")
    out(f"Posisi lokal roda terhadap induk : {fmt(wheel.position)}")
    cases = [("Awal (induk di titik asal)", None, None, None),
             ("Translasi induk (4, 2, 0)", (4, 2, 0), None, None),
             ("Rotasi induk yaw 90 derajat", None, (0, 0, 90), None),
             ("Skala induk 1.5 (seragam)", None, None, (1.5, 1.5, 1.5)),
             ("Gabungan T(4,2,0) . Rz(90) . S(1.5)", (4, 2, 0), (0, 0, 90), (1.5, 1.5, 1.5))]
    for label, pos, rot, sca in cases:
        root.position, root.rotation, root.scale = list(pos or (0, 0, 0)), list(rot or (0, 0, 0)), list(sca or (1, 1, 1))
        out(f"{label:<38}-> posisi dunia roda: {fmt(wheel.world_point())}")
    root.position, root.rotation, root.scale = [0, 0, 0], [0, 0, 0], [1, 1, 1]

    out("\n=== C. TITIK POROS (PIVOT) PADA ROTASI ===")
    out("Batang box panjang 2 (sumbu X), diputar yaw 90 derajat di posisi (0,0,0).")
    for label, pv in (("Pivot di pusat batang      ", (0, 0, 0)), ("Pivot di ujung kiri batang  ", (-.5, 0, 0))):
        bar = Node("batang", BOX, scale=(2, .2, .2), rotation=(0, 0, 90), pivot=pv)
        out(f"{label}: pusat batang -> {fmt(bar.world_point((0, 0, 0)))}   ujung kanan -> {fmt(bar.world_point((.5, 0, 0)))}")
    out("Roda kendaraan: pivot = pusat roda, sumbu putar = Y lokal (putaran = jarak / jari-jari).")

    out("\n=== D. URUTAN TRANSFORMASI (titik p = (1,0,0), S=2, R=Rz90, T=(5,0,0)) ===")
    p = np.array([1, 0, 0, 1.0])
    out(f"T . R . S . p  (skala, rotasi, lalu translasi) = {fmt((T(5,0,0) @ Rz(90) @ S(2,2,2) @ p)[:3])}")
    out(f"R . T . S . p  (skala, translasi, lalu rotasi) = {fmt((Rz(90) @ T(5,0,0) @ S(2,2,2) @ p)[:3])}")
    out("Urutan berbeda -> hasil berbeda. Program memakai T . R . S . T(-pivot).")


# ----------------------------------------------------------------------------
# 8. UJI OTOMATIS (bukti pengujian)
# ----------------------------------------------------------------------------
def selftest():
    rows = []

    def check(idn, skenario, harap, aktual, ok):
        rows.append((idn, skenario, harap, aktual, "LULUS" if ok else "GAGAL"))

    # U1 hierarki induk-anak
    veh = make_vehicle("uji", 2.2, 1.1, 0.55, 0.3, (1, 0, 0), (1, 1, 1), (1, 1, .5), 0)
    root = veh["root"]; w = root.find("roda_depan_kiri"); lx, ly, lz = w.position
    root.position, root.rotation, root.scale = [10, 5, 0], [0, 0, 90], [1.5] * 3
    exp = np.array([10 - 1.5 * ly, 5 + 1.5 * lx, 1.5 * lz])
    act = w.world_point()
    check("U1", "Translasi+rotasi 90+skala 1.5 pada induk, cek posisi dunia anak (roda)",
          fmt(exp), fmt(act), np.allclose(exp, act))

    sc = Scene(); app = App(sc)
    # U2 proyeksi
    img_p = app.image(); app.set_projection("ortho"); img_o = app.image()
    ortho_flag = np.isinf(getattr(app.ax, "_focal_length", np.inf))
    app.set_projection("persp")
    check("U2", "Beralih perspektif -> ortografis -> perspektif",
          "Gambar berbeda; flag ortho aktif", f"beda={bool(np.any(img_p != img_o))}, ortho={bool(ortho_flag)}",
          bool(np.any(img_p != img_o)) and bool(ortho_flag))
    # U3 reset kamera
    app.ax.view_init(80, 10); app.reset_view()
    check("U3", "Ubah kamera lalu tekan reset", f"elev={ELEV0}, azim={AZIM0}",
          f"elev={app.ax.elev:.0f}, azim={app.ax.azim:.0f}",
          round(app.ax.elev) == ELEV0 and round(app.ax.azim) == AZIM0)
    # U4 jeda / lanjut
    for _ in range(25): app.tick()
    p0, t0 = sc.drivers[0].pos, sc.t
    app.toggle_pause()
    for _ in range(25): app.tick()
    same = (sc.drivers[0].pos == p0 and sc.t == t0)
    app.toggle_pause()
    for _ in range(25): app.tick()
    moved = sc.drivers[0].pos != p0
    check("U4", "Jeda 25 frame lalu lanjut 25 frame", "Diam saat jeda, bergerak lagi",
          f"diam={same}, bergerak={moved}", same and moved)
    # U5 simulasi otomatis 190 s
    s2 = Scene()
    for _ in range(int(190 / DT)): s2.step(DT)
    check("U5", "Simulasi otomatis 190 s: tidak ada dua arus hijau bersamaan",
          "0 konflik", f"{s2.green_conflicts} konflik", s2.green_conflicts == 0)
    check("U6", "Kendaraan tidak melewati garis henti saat merah; benar-benar berhenti",
          "0 terobosan, berhenti >0 frame", f"{s2.red_violations} terobosan, {s2.stop_frames} frame berhenti",
          s2.red_violations == 0 and s2.stop_frames > 0)
    # U7 mode manual
    s3 = Scene(); s3.ctrl.toggle_mode()
    for _ in range(int(30 / DT)): s3.step(DT)
    held = s3.ctrl.index == 0
    seq, conf = [], 0
    for _ in range(len(PHASES)):
        s3.ctrl.next_phase(); seq.append(s3.ctrl.index)
        conf += s3.ctrl.state("x") == "G" and s3.ctrl.state("y") == "G"
    check("U7", "Mode manual: fase bertahan 30 s, tiap tekan maju satu fase, 1 siklus tanpa konflik",
          "fase tetap; urut 1..5,0; 0 konflik", f"tetap={held}, urut={seq}, konflik={conf}",
          held and seq == [1, 2, 3, 4, 5, 0] and conf == 0)
    # U8 siang/malam
    d = np.mean(app.obj.get_facecolor()[:, :3]); app.toggle_night(); n = np.mean(app.obj.get_facecolor()[:, :3])
    app.toggle_night()
    check("U8", "Beralih siang -> malam", "Warna rata-rata lebih gelap", f"siang={d:.3f}, malam={n:.3f}", n < d)

    w = [34, 14, 22, 22]
    head = ("ID", "Skenario", "Diharapkan", "Aktual", "Hasil")
    lines = [" | ".join(h.ljust(x) for h, x in zip(head, [4, 60, 36, 40, 6]))]
    for r in rows:
        lines.append(" | ".join(c.ljust(x) for c, x in zip(r, [4, 60, 36, 40, 6])))
    text = "\n".join(lines)
    print(text)
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "hasil_uji.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    return all(r[-1] == "LULUS" for r in rows)


def render_evidence():
    os.makedirs(OUT_DIR, exist_ok=True)
    sc = Scene()
    for _ in range(int(9.0 / DT)): sc.step(DT)
    sc.paused = True
    app = App(sc)
    app.msg = ""
    for proj, name in (("persp", "proyeksi_perspektif"), ("ortho", "proyeksi_ortografis")):
        app.set_projection(proj)
        app.save_screenshot(os.path.join(OUT_DIR, name + ".png"))
    app.ax.view_init(90, -90); app.set_projection("ortho")
    app.save_screenshot(os.path.join(OUT_DIR, "tampak_atas.png"))
    app.reset_view(); app.set_projection("persp"); app.toggle_night()
    app.save_screenshot(os.path.join(OUT_DIR, "malam.png"))
    print("Gambar tersimpan di", OUT_DIR)


if __name__ == "__main__":
    if "--demo-transform" in sys.argv:
        demo_transform()
    elif "--selftest" in sys.argv:
        sys.exit(0 if selftest() else 1)
    elif "--render" in sys.argv:
        render_evidence()
    else:
        App(Scene()).run()
