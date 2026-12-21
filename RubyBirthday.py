#!/usr/bin/env python3
"""
RubyBirthday.py - a procedurally generated birthday bouquet for Ruby.

Every surface (roses, leaves, paper, ribbon, butterfly, album art) is made of
tiny characters placed on real 3D geometry and drawn on the GPU with instancing
(pygame-ce window + ModernGL).

Keys:  Space replay   Esc quit   F11 fullscreen   M mute   P pause
Extra: --windowed            start in a window
       --snap 2,8,14 --out d save PNG frames at those times (offscreen)
       --render preview.mp4  render an MP4 with sound (needs imageio-ffmpeg)
"""
import os, sys, math, time, glob, wave, argparse, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
WINFONTS = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")

# ------------------------------------------------------------------ timeline
T_FLIGHT0 = 2.0          # butterfly leaves the spot where it was generated
T_LAND0 = 11.1           # final approach towards the landing rose
T_LANDED = 12.35         # feet on the petal
T_MUSIC = 12.5           # music starts (after the bouquet and the landing)
CLIP = 13.0              # seconds of the instrumental that are used
T_TYPE = T_MUSIC + 0.6   # greeting starts typing
PUSH_START, PUSH_PERIOD = 19.0, 50.0
GREETING = "Happy Birthday Ruby!"
SIGNATURE = "- Johan"

GOLD = math.radians(137.50776)
# spacing between neighbouring characters (world units); --lite spreads them out for weak GPUs.
# Read from argv here because the builders bind it as a default argument at import time.
LITE = "--lite" in sys.argv
SP = 0.0105 * (1.6 if LITE else 1.0)
Y_NECK, R_NECK, Y_BOT = -0.52, 0.07, -0.86
CONE_K = 0.82
DOME_C = np.array([0.0, 0.22, 0.0])
RD = 0.72
BF_SCALE = 0.23
F0 = np.array([-0.05, 0.30, 1.45])  # where the butterfly is born

# ------------------------------------------------------------------ colours
def srgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)], np.float32)


def lin(c):
    return np.power(np.asarray(c, np.float32), 2.2)


def ramp(hexes, g):
    P = lin(np.array([srgb(h) for h in hexes]))
    x = np.clip(np.asarray(g, np.float32), 0, 1) * (len(P) - 1)
    i = np.minimum(x.astype(int), len(P) - 2)
    f = (x - i)[..., None]
    return (P[i] * (1 - f) + P[i + 1] * f).astype(np.float32)


CRIMSON = ["#500B20", "#780F2B", "#A71935", "#CB304B", "#E65A6D"]
IVORY = ["#B79872", "#D7B991", "#F0D8B5", "#FFF0D8", "#FFF9ED"]
BLUSH = ["#A95E70", "#D88F9A", "#EFB2B9", "#FFD0CF", "#FFE4DE"]
GOLDEN = ["#A96919", "#D99C29", "#F3BB43", "#FFD66B", "#FFE9A1"]
EUCA = ["#344C43", "#4E6D5F", "#6F8D7C", "#8EA89A", "#A5BCAF"]
FOLIAGE = ["#15241C", "#1F3628", "#2B4A36", "#3D6148"]
SEPAL = ["#22382A", "#33503A", "#4A6B4B"]
PAPER = ["#60263D", "#81405A", "#A96079", "#C98196", "#E5A6B5", "#F4C5CF"]
RIBBON = ["#B79872", "#D9C29C", "#EBD9B8", "#F7EBD3", "#FFF8EC"]
STEMC = ["#2A3F2C", "#3E5A3A", "#58744B"]
BABY = ["#CFCBC0", "#E9E5DB", "#F7F4EC", "#FFFFFF"]
BFLY = ["#07152E", "#102D67", "#155CB3", "#238BE2", "#45BEF0", "#8DE4FF"]
ROSE_PALS = {"crimson": CRIMSON, "ivory": IVORY, "blush": BLUSH, "gold": GOLDEN}
BG = ["#050609", "#080B12", "#0B101A"]
MINT = srgb("#A9DDCB")
PINK = srgb("#FFB6D1")
PINK_SOFT = srgb("#EAA6BE")


# ------------------------------------------------------------------ math helpers
def nrm(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def perp_frame(a):
    a = a / np.linalg.norm(a)
    h = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(h, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


def smooth(e0, e1, x):
    x = np.clip((np.asarray(x, float) - e0) / (e1 - e0), 0, 1)
    return x * x * (3 - 2 * x)


def tri_wave(x):
    return 1 - 4 * np.abs(np.mod(x, 1.0) - 0.5)


def roty(th):
    c, s = math.cos(th), math.sin(th)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def roty_many(th):
    c, s = np.cos(th), np.sin(th)
    R = np.zeros((len(th), 3, 3))
    R[:, 0, 0] = c; R[:, 0, 2] = s; R[:, 1, 1] = 1; R[:, 2, 0] = -s; R[:, 2, 2] = c
    return R


def cone_r(y):
    return R_NECK + CONE_K * np.maximum(np.asarray(y) - Y_NECK, 0)


def clamp_in_cone(P, margin=0.96):
    """Keep greenery inside the paper cone so nothing pokes through the wrapper."""
    r = np.linalg.norm(P[..., [0, 2]], axis=-1)
    lim = cone_r(P[..., 1]) * margin
    k = np.where(r > lim, lim / np.maximum(r, 1e-9), 1.0)
    P = P.copy()
    P[..., 0] *= k
    P[..., 2] *= k
    return P


# bouquet rotation: slow while generating, ~16 s per turn afterwards
W0, W1, TA, TB, TH0 = 0.10, 2 * math.pi / 16.0, 9.0, 14.0, -0.35


def theta(t):
    t = np.asarray(t, float)
    x = np.clip((t - TA) / (TB - TA), 0, None)
    I = np.where(x < 1, x ** 3 - x ** 4 / 2, 0.5 + (x - 1))
    return TH0 + W0 * t + (W1 - W0) * (TB - TA) * I


def dtheta(t):
    return W0 + (W1 - W0) * float(smooth(TA, TB, t))


# ------------------------------------------------------------------ fonts / atlases
def font_path(name):
    for p in (os.path.join(ASSETS, name), os.path.join(WINFONTS, name)):
        if os.path.exists(p):
            return p
    return None


ATLAS_COLS, ATLAS_ROWS = 16, 6          # printable ASCII 32..126


def make_glyph_atlas():
    """Bold typewriter glyphs used for every 3D character (mipmapped on the GPU)."""
    cw, ch = 64, 80
    img = Image.new("L", (cw * ATLAS_COLS, ch * ATLAS_ROWS), 0)
    d = ImageDraw.Draw(img)
    p = font_path("courbd.ttf") or font_path("cour.ttf")
    f = ImageFont.truetype(p, 70) if p else ImageFont.load_default()
    for i in range(96):
        c = chr(32 + i)
        x = (i % ATLAS_COLS) * cw + cw / 2
        y = (i // ATLAS_COLS) * ch + ch * 0.70
        d.text((x, y), c, font=f, fill=255, anchor="ms")
    return img


def gidx(s):
    return np.array([max(0, min(94, ord(c) - 32)) for c in s], np.float32)


class UIFont:
    """Courier New raster: 1-px binary for small text, anti-aliased for larger text."""

    def __init__(self, size, binary):
        p = font_path("cour.ttf")
        self.font = ImageFont.truetype(p, size) if p else ImageFont.load_default()
        asc, desc = self.font.getmetrics()
        self.adv = self.font.getlength("M")
        self.pad = max(2, int(size * 0.3))
        self.cw = int(math.ceil(self.adv)) + 2 * self.pad
        self.ch = asc + desc + 2 * self.pad
        self.asc = asc
        img = Image.new("L", (self.cw * 16, self.ch * 6), 0)
        d = ImageDraw.Draw(img)
        if binary:
            d.fontmode = "1"
        for i in range(96):
            x = (i % 16) * self.cw + self.pad
            y = (i // 16) * self.ch + self.pad + asc
            d.text((x, y), chr(32 + i), font=self.font, fill=255, anchor="ls")
        self.img = img
        self.blur = img.filter(ImageFilter.GaussianBlur(max(1.5, size * 0.11)))
        self.binary = binary

    def uv(self, c):
        i = max(0, min(95, ord(c) - 32))
        x, y = (i % 16) * self.cw, (i // 16) * self.ch
        W, H = self.img.size
        return (x / W, y / H, (x + self.cw) / W, (y + self.ch) / H)


# ------------------------------------------------------------------ geometry builder
FIELDS = [("pos", 3), ("nrm", 3), ("tan", 3), ("bit", 3), ("col", 3), ("birth", 1), ("flight", 1),
          ("emit", 3), ("glyph", 1), ("size", 2), ("ao", 1), ("sway", 2), ("mat", 1), ("seed", 1),
          ("bill", 1)]
OFF = {}
_o = 0
for _k, _n in FIELDS:
    OFF[_k] = slice(_o, _o + _n)
    _o += _n
STRIDE = _o
FMT = " ".join(f"{n}f" for _, n in FIELDS)
NAMES = ["a_" + k for k, _ in FIELDS]

MAT_PETAL, MAT_LEAF, MAT_STEM, MAT_PAPER, MAT_RIBBON, MAT_BABY, MAT_DARK = range(7)


def _fixdir(D, valid):
    if valid.all():
        return D
    m = D[valid].mean(0) if valid.any() else np.zeros(3)
    m = m / np.linalg.norm(m) if np.linalg.norm(m) > 1e-6 else np.array([0.0, 1.0, 0.0])
    D = D.copy()
    D[~valid] = m
    return D


class Builder:
    def __init__(self, rng):
        self.rng = rng
        self.chunks, self.tris = [], []
        self.groups, self.orders = [], []
        self.gid = {}
        self.n = 0

    def group(self, name):
        if name not in self.gid:
            self.gid[name] = len(self.gid)
        return self.gid[name]

    def _push(self, m, d, group, order, tris=None):
        arr = np.zeros((m, STRIDE), np.float32)
        for k, n in FIELDS:
            if k not in d:
                continue
            v = np.asarray(d[k], np.float32)
            v = v.reshape(m, n) if v.size == m * n else np.broadcast_to(v.reshape(-1)[:n], (m, n))
            arr[:, OFF[k]] = v
        arr[:, OFF["seed"]] = self.rng.random((m, 1))
        self.chunks.append(arr)
        self.groups.append(np.full(m, self.group(group), np.int32))
        self.orders.append(np.broadcast_to(np.asarray(order, np.float32).reshape(-1), (m,)).copy()
                           if np.size(order) in (1, m) else np.zeros(m, np.float32))
        if tris is not None:
            self.tris.append(tris + self.n)
        self.n += m

    def surface(self, P, col, text, mat, group, order, sp=SP, ao=1.0, sway=None, under=True,
                size_mul=1.0, keep=None, flipn=False, bill=0.0, textoff=0):
        nv, nu = P.shape[:2]
        Pu = np.gradient(P, axis=1)
        Pv = np.gradient(P, axis=0)
        du = np.linalg.norm(Pu, axis=-1)
        dv = np.linalg.norm(Pv, axis=-1)
        T = nrm(Pu)
        Bv = nrm(Pv)
        N = np.cross(T, Bv)
        valid = np.linalg.norm(N, axis=-1) > 1e-6
        N = _fixdir(nrm(N).reshape(-1, 3), valid.reshape(-1)).reshape(nv, nu, 3)
        T = _fixdir(T.reshape(-1, 3), (du > 1e-9).reshape(-1)).reshape(nv, nu, 3)
        B = nrm(np.cross(N, T))
        B = _fixdir(B.reshape(-1, 3), (np.linalg.norm(B, axis=-1) > 0.5).reshape(-1)).reshape(nv, nu, 3)
        if flipn:
            N = -N
        hx = np.clip(du * 0.92, 0.10 * sp, 1.15 * sp) * size_mul
        hy = np.clip(dv * 0.78, 0.15 * sp, 1.05 * sp) * size_mul
        if keep is not None:
            hx = np.where(keep, hx, 0.0)
        g = gidx(text)
        rows = np.arange(nv)[:, None]
        cols = np.arange(nu)[None, :]
        glyph = g[(cols + rows * 3 + textoff) % len(g)]
        col = np.broadcast_to(np.asarray(col, np.float32), (nv, nu, 3))
        sw = np.zeros((nv, nu, 2), np.float32)
        if sway is not None:
            sw[..., 0] = sway[0]
            sw[..., 1] = sway[1]
        m = nv * nu
        tris = None
        if under:
            r = np.arange(nv - 1)[:, None]
            c = np.arange(nu - 1)[None, :]
            i0 = r * nu + c
            i1, i2 = i0 + 1, i0 + nu
            i3 = i2 + 1
            tris = np.stack([i0, i2, i1, i1, i2, i3], -1).reshape(-1, 3).astype(np.int64)
        self._push(m, dict(pos=P.reshape(m, 3), nrm=N.reshape(m, 3), tan=T.reshape(m, 3),
                           bit=B.reshape(m, 3), col=col.reshape(m, 3), glyph=glyph.reshape(m),
                           size=np.stack([hx, hy], -1).reshape(m, 2),
                           ao=np.broadcast_to(np.asarray(ao, np.float32), (nv, nu)).reshape(m),
                           sway=sw.reshape(m, 2), mat=mat, bill=bill),
                   group, np.broadcast_to(np.asarray(order, np.float32), (nv, nu)).reshape(m), tris)

    def points(self, P, N, T, col, text, mat, group, order, size, ao=1.0, sway=None, bill=0.5):
        m = len(P)
        B = nrm(np.cross(N, T))
        g = gidx(text)
        sw = np.zeros((m, 2), np.float32)
        if sway is not None:
            sw[:, 0] = sway[0]
            sw[:, 1] = sway[1]
        self._push(m, dict(pos=P, nrm=N, tan=T, bit=B, col=np.broadcast_to(col, (m, 3)),
                           glyph=g[np.arange(m) % len(g)], size=np.broadcast_to(size, (m, 2)),
                           ao=ao, sway=sw, mat=mat, bill=bill), group, order)

    # ----- primitives
    def tube(self, C, rad, pal, text, mat, group, order0=0.0, order1=1.0, sp=SP, sway=None,
             g0=0.3, g1=0.7, ao=1.0):
        seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        L = s[-1]
        nu = max(2, int(L / (0.66 * sp)) + 1)
        ss = np.linspace(0, L, nu)
        Cs = np.stack([np.interp(ss, s, C[:, i]) for i in range(3)], -1)
        Tg = nrm(np.gradient(Cs, axis=0))
        h = nrm(np.cross(Tg.mean(0), [0.31, 0.93, 0.17]))
        if np.linalg.norm(h) < 0.5:
            h = np.array([1.0, 0.0, 0.0])
        n1 = nrm(np.cross(Tg, h))
        n2 = np.cross(Tg, n1)
        rad = np.broadcast_to(np.asarray(rad, float), (nu,))
        nv = max(4, int(2 * math.pi * rad.max() / sp) + 1)
        a = np.linspace(0, 2 * math.pi, nv)[:, None, None]
        P = Cs[None] + rad[None, :, None] * (np.cos(a) * n1[None] + np.sin(a) * n2[None])
        u = np.linspace(0, 1, nu)[None, :]
        gcol = ramp(pal, g0 + (g1 - g0) * (0.5 + 0.5 * np.cos(a[..., 0] - 0.8)) * np.ones_like(u))
        self.surface(P, gcol, text, mat, group, order0 + (order1 - order0) * u * np.ones((nv, 1)),
                     sp=sp, sway=sway, flipn=True, ao=ao)

    def leaf(self, base, d, n, length, width, pal, text, mat, group, shape="round", cup=0.25,
             droop=0.1, sway_w=1.0, g=(0.3, 0.7), ao=1.0, sp=SP, vein=True, order0=0.0, order1=1.0):
        rng = self.rng
        d = nrm(np.asarray(d, float))
        side = nrm(np.cross(n, d))
        n = np.cross(d, side)
        nv = max(4, int(length / sp) + 1)
        nu = max(4, int(2 * width / (0.66 * sp)) + 1)
        v = np.linspace(0.02, 1.0, nv)[:, None]
        u = np.linspace(-1, 1, nu)[None, :]
        if shape == "round":
            w = width * np.sqrt(np.clip(np.sin(np.pi * v), 0, 1))
        else:
            w = width * np.sin(np.pi * np.clip(v, 0, 1) ** 0.75) ** 0.9 * (1 - 0.25 * v)
        lat = u * w
        lift = cup * u ** 2 * w - droop * length * v ** 2
        P = (base + d * (v * length)[..., None] + side * lat[..., None] + n * lift[..., None])
        P = clamp_in_cone(P)
        tone = rng.uniform(g[0], g[1])
        gg = tone + 0.18 * v - 0.08 * np.abs(u) + 0.05 * np.sin(13 * u + 7 * v)
        if vein:
            gg = gg - 0.22 * np.exp(-(u / 0.09) ** 2) * (v < 0.93)
        col = ramp(pal, gg)
        aoa = ao * (0.65 + 0.35 * smooth(0.0, 0.5, v)) * np.ones_like(u)
        ph = rng.uniform(0, 6.28)
        order = order0 + (order1 - order0) * np.clip(0.65 * v + 0.35 * np.abs(u), 0, 1)
        self.surface(P, col, text, mat, group, order, sp=sp, ao=aoa,
                     sway=(sway_w * (0.3 + 0.7 * v) * np.ones_like(u), ph), textoff=int(ph * 10))


# ------------------------------------------------------------------ bouquet parts
def place_roses(rng, n=24, cap_deg=68.0):
    cap = math.radians(cap_deg)
    dirs = []
    for i in range(n):
        z = 1 - (i + 0.5) / n * (1 - math.cos(cap))
        pol, az = math.acos(z), i * GOLD + 0.6
        dirs.append([math.sin(pol) * math.sin(az), math.cos(pol), math.sin(pol) * math.cos(az)])
    dirs = np.array(dirs)
    radii = rng.uniform(0.150, 0.178, n)
    radii[0] = 0.170
    for _ in range(80):  # angular relaxation so neighbours nestle without colliding
        for i in range(n):
            for j in range(i + 1, n):
                dot = np.clip(dirs[i] @ dirs[j], -1, 1)
                ang = math.acos(dot)
                want = 1.3 * (radii[i] + radii[j]) * 0.78 / RD
                if ang < want:
                    push = (want - ang) * 0.25
                    t = nrm(dirs[j] - dirs[i])
                    dirs[i] = nrm(dirs[i] - t * push)
                    dirs[j] = nrm(dirs[j] + t * push)
        pol = np.arccos(np.clip(dirs[:, 1], -1, 1))
        over = pol > cap
        if over.any():
            k = np.sin(cap) / np.maximum(np.linalg.norm(dirs[over][:, [0, 2]], axis=1), 1e-9)
            dirs[over, 0] *= k
            dirs[over, 2] *= k
            dirs[over, 1] = math.cos(cap)
            dirs = nrm(dirs)
    # colours: the counts follow the brief (5:3:4:3 visible from the front)
    counts = {"crimson": 8, "ivory": 5, "blush": 6, "gold": 5}
    colors = [None] * n
    colors[0] = "crimson"
    counts["crimson"] -= 1
    for i in range(1, n):
        best, bs = None, 1e9
        for c, k in counts.items():
            if k <= 0:
                continue
            same = sum(1 for j in range(i) if colors[j] == c and dirs[i] @ dirs[j] > math.cos(0.75))
            score = same * 10 - k + rng.random() * 0.5
            if score < bs:
                best, bs = c, score
        colors[i] = best
        counts[best] -= 1
    return dirs, radii, colors


def build_rose(b, c, a, R, pal, rng, group, text):
    e1, e2 = perp_frame(a)
    spin = rng.uniform(0, 2 * math.pi)
    n_pet = int(rng.integers(26, 33))
    tv = np.linspace(0, 1, 64)
    hue = rng.normal(0, 0.04)
    for k in range(n_pet):
        s = k / (n_pet - 1)
        phi = spin + k * GOLD + rng.normal(0, 0.10)
        L = R * (0.50 + 0.62 * s ** 0.85) * rng.uniform(0.93, 1.07)
        r0 = R * (0.07 + 0.28 * s ** 1.3)
        W = (4.4 - 2.5 * s ** 0.5) * rng.uniform(0.9, 1.1)
        tilt = 0.05 + 0.80 * s ** 1.4 + rng.normal(0, 0.05)
        bend = 0.10 + 0.55 * s
        reflex = 0.55 * s ** 2
        incurl = 0.40 * (1 - s) ** 2
        spiral = 0.6 * (1 - s) ** 2
        cup = 0.06 - 0.16 * s
        alpha = tilt + bend * tv + reflex * np.clip((tv - 0.6) / 0.4, 0, 1) ** 2 - incurl * tv ** 2
        dr, dz = np.sin(alpha), np.cos(alpha)
        rad_t = np.concatenate([[0], np.cumsum((dr[1:] + dr[:-1]) / 2) / 63])
        ax_t = np.concatenate([[0], np.cumsum((dz[1:] + dz[:-1]) / 2) / 63])
        mid_r = r0 + L * np.interp(0.6, tv, rad_t)
        nu = int(np.clip(W * mid_r / (0.66 * SP), 5, 140))
        nv = int(np.clip(L / SP, 4, 60))
        u = np.linspace(-1, 1, nu)[None, :]
        v = np.linspace(0, 1, nv)[:, None]
        sw = rng.uniform(0, 6.28)
        vmax = 1 - 0.20 * u ** 2 - 0.035 * np.sin(4.3 * u + sw) * (0.3 + s)
        vv = v * vmax
        rad = np.interp(vv, tv, rad_t)
        axl = np.interp(vv, tv, ax_t)
        widthp = 0.42 + 0.58 * np.sin(np.pi / 2 * np.clip(vv / 0.68, 0, 1))
        ang = phi + u * W / 2 * widthp
        radial = r0 * (1 + spiral * (u + 1)) + L * rad + L * cup * u ** 2 * vv
        radial = radial + L * 0.09 * s * np.clip(np.abs(u) - 0.6, 0, 1) ** 2 / 0.16 * vv
        h = L * axl - R * 0.12 * s
        P = (c + e1 * (radial * np.cos(ang))[..., None] + e2 * (radial * np.sin(ang))[..., None]
             + a * h[..., None])
        g = (0.10 + 0.55 * s + 0.35 * vv ** 0.8 - 0.22 * (1 - vv) * (1 - s)
             + 0.13 * smooth(0.86, 1.0, v) + rng.normal(0, 0.04) + hue)
        col = ramp(pal, g) * (1 + 0.06 * np.sin(23 * u + 17 * v + k))[..., None]
        ao = ((0.35 + 0.65 * smooth(0, 0.55, vv)) * (0.55 + 0.45 * s ** 0.7)
              * (0.6 + 0.4 * smooth(-0.5 * R, 0.3 * R, h)))
        order = np.clip(0.80 * s + 0.20 * vv, 0, 1)
        b.surface(P, col, text, MAT_PETAL, group, order, ao=ao, textoff=k * 5)
    # sepals tucked under the outer petals
    for k in range(5):
        ang = spin + k * 2 * math.pi / 5 + rng.normal(0, 0.15)
        radial = e1 * math.cos(ang) + e2 * math.sin(ang)
        base = c - a * 0.10 * R + radial * 0.22 * R
        d = nrm(radial * 0.9 - a * 0.45)
        n = nrm(np.cross(d, np.cross(a, radial)))
        b.leaf(base, d, -n if n @ a < 0 else n, 0.62 * R, 0.13 * R, SEPAL, "leafsage", MAT_LEAF,
               group, shape="pointed", cup=0.3, droop=0.15, sway_w=0.0, g=(0.3, 0.6), ao=0.6,
               vein=False, order0=0.0, order1=0.05)


def gap_dirs(rose_dirs, rose_ang, n, pol_lo, pol_hi, rng, min_sep):
    m = 4000
    i = np.arange(m) + 0.5
    z = 1 - i / m * 2
    pol = np.arccos(z)
    az = i * GOLD
    cand = np.stack([np.sin(pol) * np.sin(az), z, np.sin(pol) * np.cos(az)], -1)
    keep = (pol > pol_lo) & (pol < pol_hi)
    cand = cand[keep]
    ang = np.arccos(np.clip(cand @ rose_dirs.T, -1, 1)) - rose_ang[None]
    clear = ang.min(1) + rng.random(len(cand)) * 0.05
    out = []
    for _ in range(n):
        j = int(np.argmax(clear))
        out.append(cand[j])
        clear[np.arccos(np.clip(cand @ cand[j], -1, 1)) < min_sep] = -9
    return np.array(out)


def qbez(p0, p1, p2, n):
    s = np.linspace(0, 1, n)[:, None]
    return (1 - s) ** 2 * p0 + 2 * (1 - s) * s * p1 + s ** 2 * p2


def build_wrapper(b, rng):
    sheets = [  # (centre deg, width deg, top y, corners (u, rise, left w, right w), tone, layer, spacing)
        (0, 360, 0.30, [(0.08, 0.26, 0.09, 0.07), (0.34, 0.20, 0.06, 0.09), (0.58, 0.30, 0.08, 0.06),
                        (0.84, 0.18, 0.07, 0.08)], 0.82, 0, 0.019),
        (178, 205, 0.44, [(0.22, 0.32, 0.14, 0.10), (0.74, 0.25, 0.10, 0.14)], 0.66, 1, 0.0145),
        (58, 185, 0.32, [(0.12, 0.27, 0.10, 0.12), (0.66, 0.30, 0.12, 0.10)], 0.58, 2, 0.0145),
        (-72, 175, 0.27, [(0.30, 0.29, 0.12, 0.10), (0.88, 0.21, 0.10, 0.08)], 0.52, 3, 0.0145),
        (118, 150, 0.22, [(0.18, 0.23, 0.10, 0.10), (0.80, 0.29, 0.12, 0.09)], 0.47, 4, 0.0145),
        (-12, 150, 0.17, [(0.15, 0.21, 0.09, 0.11), (0.86, 0.29, 0.12, 0.08)], 0.43, 5, 0.0145),
    ]
    for phc, wdeg, ytop, corners, tone, layer, sp in sheets:
        W = math.radians(wdeg)
        nu = max(8, int(W * 0.95 / (0.66 * sp)))
        nv = max(8, int(1.25 / sp))
        u = np.linspace(0, 1, nu)[None, :]
        v = np.linspace(0, 1, nv)[:, None]
        top = ytop + 0.012 * np.sin(9 * u + layer)
        for uc, dh, wl, wr in corners:
            dd = np.where(u < uc, (uc - u) / wl, (u - uc) / wr)
            top = top + 0.75 * dh * np.clip(1 - dd, 0, 1) ** 1.7
        y = Y_NECK + v * (top - Y_NECK)
        hgt = y - Y_NECK
        phi = math.radians(phc) + (u - 0.5) * W
        nf = max(4, int(wdeg / 20))
        fold = tri_wave(nf * u + 0.37 * layer)
        r = cone_r(y) * (1 + 0.024 * (layer + 1))
        r = r + 0.034 * fold * np.clip(hgt / 0.5, 0, 1) ** 0.8 + 0.035 * v ** 4
        edge = np.clip(1 - np.minimum(u, 1 - u) / 0.06, 0, 1) if wdeg < 359 else 0 * u
        r = r + 0.02 * edge ** 2 * v
        P = np.stack([r * np.sin(phi), y, r * np.cos(phi)], -1)
        noise = np.sin(41 * u + 3 * layer) * np.sin(29 * v + 1.7 * layer) + 0.5 * np.sin(97 * u + 63 * v)
        g = (tone + 0.10 * v - 0.40 * (1 - smooth(0, 0.40, v)) + 0.035 * noise + 0.05 * fold
             + rng.normal(0, 0.02, (nv, nu)))
        col = ramp(PAPER, g)
        ao = (0.40 + 0.60 * smooth(0.0, 0.5, v)) * (0.90 + 0.06 * fold) * (0.86 + 0.028 * layer)
        keep = rng.random((nv, nu)) > 0.05
        order = np.clip(v * 0.85 + 0.15 * rng.random((nv, nu)), 0, 1)
        b.surface(P, col, "paperwrap", MAT_PAPER, "wrap", order, sp=sp, ao=ao, keep=keep,
                  textoff=layer * 4)
    # flared paper below the ribbon
    for layer in range(2):
        sp = 0.0125
        nu = int(2 * math.pi * 0.17 / (0.66 * sp))
        nv = int(0.40 / sp)
        u = np.linspace(0, 1, nu)[None, :]
        v = np.linspace(0, 1, nv)[:, None]
        bottom = (Y_BOT + 0.03 * layer - 0.05 * np.clip(1 - np.abs(u - 0.2 - 0.3 * layer) / 0.12, 0, 1) ** 1.5
                  - 0.035 * np.clip(1 - np.abs(u - 0.68) / 0.10, 0, 1) ** 1.5)
        y = (Y_NECK - 0.01) - v * ((Y_NECK - 0.01) - bottom)
        h = (Y_NECK - y) / (Y_NECK - Y_BOT)
        phi = u * 2 * math.pi + layer * 0.4
        fold = tri_wave(13 * u + 0.5 * layer)
        r = R_NECK * (0.98 + 0.06 * layer) + 0.10 * np.clip(h, 0, 1.2) ** 1.3 + 0.012 * fold * (0.3 + h)
        P = np.stack([r * np.sin(phi), y, r * np.cos(phi)], -1)
        g = 0.55 - 0.1 * layer + 0.10 * h + 0.05 * fold - 0.25 * (1 - smooth(0, 0.3, v))
        col = ramp(PAPER, g + rng.normal(0, 0.02, (nv, nu)))
        ao = 0.55 + 0.45 * smooth(0, 0.5, v)
        b.surface(P, col, "paperwrap", MAT_PAPER, "handle", 1 - v, sp=sp, ao=ao,
                  keep=rng.random((nv, nu)) > 0.04, flipn=True)
    # cut stem ends under the flare
    for k in range(7):
        a0 = k * 2 * math.pi / 7 + rng.normal(0, 0.2)
        rr = rng.uniform(0.0, 0.045)
        p0 = np.array([rr * math.sin(a0), Y_NECK + 0.04, rr * math.cos(a0)])
        p1 = np.array([rr * 0.8 * math.sin(a0), Y_BOT - 0.06 - rng.uniform(0, 0.03), rr * 0.8 * math.cos(a0)])
        b.tube(np.stack([p0, p1]), 0.0085, STEMC, "stem", MAT_STEM, "handle", 1.0, 0.0)


def build_ribbon(b, rng):
    rb = R_NECK * 1.17 + 0.033
    sp = 0.0085

    def strip(C, Wd, width, order0, order1, twist=None, vcut=False, g0=0.55):
        m = len(C)
        Tg = nrm(np.gradient(C, axis=0))
        Wd = nrm(Wd - Tg * np.sum(Wd * Tg, -1, keepdims=True))
        if twist is not None:
            nb = np.cross(Tg, Wd)
            Wd = Wd * np.cos(twist)[:, None] + nb * np.sin(twist)[:, None]
        width = np.broadcast_to(np.asarray(width, float), (m,))
        nw = max(3, int(width.max() / sp) + 1)
        v = np.linspace(-0.5, 0.5, nw)[:, None]
        if vcut:  # V-notch at the end of the tails
            seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
            s = np.concatenate([[0], np.cumsum(seg)])
            smax = s[-1] * (1 - 0.10 * (1 - 2 * np.abs(v)))
            ss = np.linspace(0, 1, m)[None, :] * smax
            Cg = np.stack([np.interp(ss, s, C[:, i]) for i in range(3)], -1)
            Wg = np.stack([np.interp(ss, s, Wd[:, i]) for i in range(3)], -1)
            wg = np.interp(ss, s, width)
            P = Cg + Wg * (v * wg)[..., None]
        else:
            P = C[None] + Wd[None] * (v * width[None])[..., None]
        uu = np.linspace(0, 1, m)[None, :]
        g = g0 + 0.10 * np.sin(11 * uu + 3 * v) + 0.12 * (0.5 - np.abs(v)) + rng.normal(0, 0.02, P.shape[:2])
        b.surface(P, ramp(RIBBON, g), "silkribbon", MAT_RIBBON, "ribbon",
                  order0 + (order1 - order0) * uu * np.ones_like(v), sp=sp, ao=0.85)

    # band around the gathered neck
    a = np.linspace(0, 2 * math.pi, int(2 * math.pi * rb / (0.66 * sp)))
    C = np.stack([rb * np.sin(a), np.full_like(a, Y_NECK), rb * np.cos(a)], -1)
    strip(C, np.tile([0.0, 1.0, 0.0], (len(a), 1)), 0.048, 0.0, 0.25)
    K = np.array([0.0, Y_NECK, rb + 0.013])
    # knot
    a = np.linspace(0, 2 * math.pi, 40)
    C = K + np.stack([0 * a, 0.022 * np.sin(a), 0.014 * np.cos(a)], -1)
    strip(C, np.tile([1.0, 0.0, 0.0], (len(a), 1)), 0.034, 0.15, 0.3, g0=0.5)
    # two loops
    for side in (-1, 1):
        tau = np.linspace(0, 2 * math.pi, 70)
        Lx, Lz = 0.135, 0.040
        x = side * Lx * (1 - np.cos(tau)) / 2
        y = 0.30 * np.abs(x) + 0.010 * np.sin(tau) + 0.006 * np.sin(2 * tau)
        z = Lz * np.sin(tau) / 2 + 0.012 + 0.006 * np.sin(tau / 2)
        C = K + np.stack([x, y, z], -1)
        Wd = np.tile([0.0, 1.0, 0.0], (len(tau), 1)) + np.stack([0 * tau, 0 * tau, 0.25 * np.sin(tau)], -1)
        width = 0.050 * (1 + 0.25 * np.sin(tau / 2))
        strip(C, Wd, width, 0.3, 0.7, twist=0.25 * np.sin(tau) * side, g0=0.6)
    # two tails
    for side in (-1, 1):
        s = np.linspace(0, 1, 60)
        x = side * (0.010 + 0.060 * s + 0.010 * np.sin(3 * s))
        y = -0.015 - 0.27 * s
        z = 0.016 + 0.035 * s - 0.03 * s ** 2
        C = K + np.stack([x, y, z], -1)
        Wd = np.tile([1.0, 0.12 * side, -0.25 * side], (len(s), 1))
        strip(C, Wd, 0.044, 0.55, 1.0, twist=0.8 * s * side, vcut=True, g0=0.5)


def build_greenery(b, rng, rose_dirs, rose_ang, roses):
    # dark filler dome under the roses so the bouquet never looks hollow
    spf = 0.02
    Rf = 0.58
    nv = int(1.72 * Rf / spf)
    nu = int(2 * math.pi * Rf / (0.66 * spf))
    pol = np.linspace(0.02, 1.72, nv)[:, None]
    az = np.linspace(0, 2 * math.pi, nu)[None, :]
    bump = 1 + 0.05 * np.sin(7 * az + 3 * pol) * np.sin(5 * pol + 2 * az)
    P = DOME_C + Rf * bump[..., None] * np.stack([np.sin(pol) * np.sin(az), np.cos(pol) * np.ones_like(az),
                                                   np.sin(pol) * np.cos(az)], -1)
    P = clamp_in_cone(P)
    g = 0.35 + 0.25 * np.sin(11 * az) * np.sin(9 * pol) + rng.normal(0, 0.05, (nv, nu))
    b.surface(P, ramp(FOLIAGE, g), "leafsage", MAT_DARK, "fill", pol / 1.72 * np.ones_like(az),
              sp=spf, ao=0.45)
    # rose stems (visible while the bouquet grows)
    for (c, a, R, _) in roses:
        p2 = c - a * 0.14 * R
        p0 = np.array([rng.normal(0, 0.02), Y_NECK + 0.03, rng.normal(0, 0.02)])
        p1 = np.array([p2[0] * 0.25, (p0[1] + p2[1]) * 0.5, p2[2] * 0.25])
        b.tube(qbez(p0, p1, p2, 24), 0.0085, STEMC, "stem", MAT_STEM, "stems", 0.0, 1.0)
    # darker leaves around the rim and between roses
    for d in gap_dirs(rose_dirs, rose_ang, 30, math.radians(52), math.radians(84), rng, 0.20):
        base = DOME_C + d * 0.48
        out = nrm(d + rng.normal(0, 0.12, 3) + np.array([0, 0.12, 0]))
        L = rng.uniform(0.22, 0.30)
        tang = nrm(np.cross([0, 1, 0], d))
        n = nrm(np.cross(out, tang))
        if n[1] < 0:
            n = -n
        b.leaf(base, out, n, L, L * rng.uniform(0.26, 0.32), FOLIAGE, "leaf", MAT_LEAF, "leaf",
               shape="pointed", cup=0.18, droop=0.12, sway_w=0.6, g=(0.45, 0.85), ao=0.75)
    # eucalyptus sprigs with paired round leaves
    for d in gap_dirs(rose_dirs, rose_ang, 18, math.radians(30), math.radians(80), rng, 0.30):
        base = DOME_C + d * 0.30
        tip = DOME_C + d * (RD + rng.uniform(0.22, 0.32)) + np.array([0, 0.04, 0])
        mid = (base + tip) / 2 + np.array([0, 0.05, 0]) + rng.normal(0, 0.03, 3)
        C = clamp_in_cone(qbez(base, mid, tip, 30))
        ph = rng.uniform(0, 6.28)
        b.tube(C, 0.0055, STEMC, "stem", MAT_STEM, "leaf", 0.0, 0.4, sway=(0.6, ph))
        Tg = nrm(np.gradient(C, axis=0))
        stations = np.linspace(0.42, 0.96, 4)
        for si, st in enumerate(stations):
            i = int(st * (len(C) - 1))
            p, t = C[i], Tg[i]
            outw = nrm(p - DOME_C)
            side = nrm(np.cross(t, outw))
            for sg in (-1, 1):
                dirl = nrm(side * sg * 0.85 + t * 0.55 + outw * 0.15 + rng.normal(0, 0.12, 3))
                nl = nrm(outw - dirl * (outw @ dirl))
                L = (0.085 - 0.035 * st) * rng.uniform(0.85, 1.15)
                b.leaf(p + side * sg * 0.004, dirl, nl, L, L * 0.48, EUCA, "leafsage", MAT_LEAF, "leaf",
                       shape="round", cup=0.28, droop=0.08, sway_w=1.0, g=(0.25, 0.75),
                       order0=0.35 + 0.5 * st, order1=0.55 + 0.45 * st)
        outw = nrm(tip - DOME_C)
        b.leaf(C[-1], Tg[-1], nrm(np.cross(Tg[-1], np.cross(outw, Tg[-1]))), 0.045, 0.02, EUCA, "sage",
               MAT_LEAF, "leaf", shape="round", order0=0.9, order1=1.0)


def build_babys_breath(b, rng, rose_dirs, rose_ang):
    fib = np.array([[math.sqrt(1 - z * z) * math.cos(i * GOLD), z, math.sqrt(1 - z * z) * math.sin(i * GOLD)]
                    for i, z in enumerate(np.linspace(0.9, -0.9, 9))])
    for d in gap_dirs(rose_dirs, rose_ang, 28, math.radians(8), math.radians(86), rng, 0.24):
        base = DOME_C + d * 0.42
        tip = DOME_C + d * (RD + rng.uniform(0.13, 0.20))
        C = clamp_in_cone(qbez(base, (base + tip) / 2 + rng.normal(0, 0.02, 3), tip, 20))
        tip = C[-1]
        b.tube(C, 0.0026, STEMC, "flora", MAT_STEM, "baby", 0.0, 0.3, sp=0.008)
        florets = []
        for _ in range(int(rng.integers(4, 7))):
            bd = nrm(d + rng.normal(0, 0.55, 3))
            end = tip + bd * rng.uniform(0.03, 0.065)
            b.tube(clamp_in_cone(np.stack([tip, (tip + end) / 2 + rng.normal(0, 0.006, 3), end])), 0.0017,
                   STEMC, "flora", MAT_STEM, "baby", 0.3, 0.6, sp=0.007)
            florets.append(end)
            for _ in range(int(rng.integers(2, 4))):
                fl = end + nrm(bd + rng.normal(0, 0.7, 3)) * rng.uniform(0.008, 0.02)
                florets.append(fl)
        F = clamp_in_cone(np.array(florets))
        for fl in F:
            rr = rng.uniform(0.0062, 0.0088)
            N = fib
            P = fl + N * rr
            T = nrm(np.cross(N, [0.3, 1.0, 0.1]))
            col = ramp(BABY, rng.uniform(0.35, 1.0, len(N)))
            b.points(P, N, T, col, "bloomflora", MAT_BABY, "baby", rng.uniform(0.6, 1.0, len(N)),
                     (0.0036, 0.0044), ao=0.9, sway=(0.7, rng.uniform(0, 6.28)), bill=0.45)


# ------------------------------------------------------------------ butterfly
FORE = [(0.02, 0.07), (0.25, 0.15), (0.55, 0.21), (0.82, 0.23), (0.97, 0.17), (1.0, 0.05), (0.94, -0.12),
        (0.80, -0.29), (0.62, -0.39), (0.45, -0.41), (0.26, -0.30), (0.09, -0.12), (0.02, -0.02)]
HIND = [(0.02, -0.02), (0.20, -0.06), (0.48, -0.12), (0.70, -0.22), (0.80, -0.38), (0.75, -0.57),
        (0.61, -0.73), (0.43, -0.81), (0.26, -0.77), (0.13, -0.62), (0.05, -0.40), (0.02, -0.18)]


def catmull_closed(pts, per=18):
    pts = np.array(pts, float)
    n = len(pts)
    out = []
    for i in range(n):
        p0, p1, p2, p3 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        for s in np.linspace(0, 1, per, endpoint=False):
            out.append(0.5 * (2 * p1 + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s * s
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * s ** 3))
    return np.array(out)


def inside_poly(px, pz, poly):
    inside = np.zeros(px.shape, bool)
    x0, z0 = poly[:, 0], poly[:, 1]
    x1, z1 = np.roll(x0, -1), np.roll(z0, -1)
    for a, b_, c, d in zip(x0, z0, x1, z1):
        cond = ((b_ > pz) != (d > pz)) & (px < (c - a) * (pz - b_) / (d - b_ + 1e-12) + a)
        inside ^= cond
    return inside


def seg_dist(px, pz, A, B):
    """distance from points to a polyline given by consecutive A->B segments."""
    p = np.stack([px, pz], -1)[:, None, :]
    ab = (B - A)[None]
    t = np.clip(np.sum((p - A[None]) * ab, -1) / np.maximum(np.sum(ab * ab, -1), 1e-12), 0, 1)
    q = A[None] + ab * t[..., None]
    return np.linalg.norm(p - q, axis=-1).min(1)


def wing_pattern(px, pz, outline, kind, rng):
    rho = np.sqrt(px ** 2 + pz ** 2) / (1.0 if kind == 0 else 0.85)
    A, B = outline, np.roll(outline, -1, 0)
    dm = seg_dist(px, pz, A, B)
    # perimeter parameter of every outline point
    per = np.concatenate([[0], np.cumsum(np.linalg.norm(B - A, axis=1))])[:-1]
    per /= per[-1] + 1e-9
    base = ramp(BFLY[1:6], 0.10 + 0.70 * smooth(0.02, 0.85, rho) + 0.12 * np.exp(-((rho - 0.55) / 0.12) ** 2))
    bw = (0.125 if kind == 0 else 0.105) + 0.014 * np.sin(np.arctan2(pz, px) * 23)
    if kind == 0:
        bw = bw + 0.11 * smooth(0.6, 0.97, px) * smooth(-0.05, 0.2, pz)
    border = smooth(bw, bw * 0.55, dm)
    bcol = ramp(BFLY[0:2], np.clip(dm / bw, 0, 1) * 0.8)
    col = base * (1 - border[:, None]) + bcol * border[:, None]
    # veins from the wing root to the margin
    root = np.array([0.03, 0.0 if kind == 0 else -0.04])
    targets = [0.10, 0.19, 0.27, 0.35, 0.43, 0.51, 0.60, 0.70] if kind == 0 else \
        [0.18, 0.28, 0.38, 0.48, 0.58, 0.68, 0.80]
    vd = np.full(px.shape, 9.0)
    for tt in targets:
        e = outline[int(tt * len(outline)) % len(outline)]
        mid = (root + e) / 2 + np.array([-(e - root)[1], (e - root)[0]]) * 0.06
        pts = qbez(root, mid, e, 12)
        vd = np.minimum(vd, seg_dist(px, pz, pts[:-1], pts[1:]))
    vein = smooth(0.016, 0.006, vd) * (1 - border) * smooth(0.08, 0.2, rho)
    col = col * (1 - 0.85 * vein[:, None]) + lin(srgb("#07152E")) * 0.85 * vein[:, None]
    # small pale markings along the outer margin
    outer = outline[(outline[:, 0] > 0.45)]
    spot_m = np.zeros(px.shape)
    cen = np.array([np.mean(outline[:, 0]), np.mean(outline[:, 1])])
    for j in range(0, len(outer), 9):
        q = outer[j]
        inward = nrm(cen - q)
        sc = q + inward * (bw if np.isscalar(bw) else 0.09) * 0.55
        rr = 0.026 + 0.006 * math.sin(j)
        spot_m = np.maximum(spot_m, smooth(rr, rr * 0.4, np.hypot(px - sc[0], pz - sc[1])))
    col = col * (1 - spot_m[:, None]) + ramp(BFLY[4:6] + ["#E6F8FF"], 0.7)[None] * spot_m[:, None]
    # ventral (underside): dusky navy with pale eye rings
    vcol = ramp(["#24508F", "#3A74BC", "#5E9AD8"], 0.25 + 0.6 * smooth(0.0, 0.9, rho))
    eyes = [(0.62, -0.08)] if kind == 0 else [(0.50, -0.42), (0.34, -0.62)]
    for ex, ez in eyes:
        dd = np.hypot(px - ex, pz - ez)
        ring = smooth(0.016, 0.0, np.abs(dd - 0.065)) * 0.8
        core = smooth(0.05, 0.035, dd)
        vcol = vcol * (1 - ring[:, None]) + lin(srgb("#9FD6F0")) * ring[:, None]
        vcol = vcol * (1 - core[:, None]) + lin(srgb("#070C18")) * core[:, None]
    return col.astype(np.float32), vcol.astype(np.float32), rho


def build_butterfly(rng):
    sb = 0.030  # character spacing in butterfly units (1 = half wingspan)
    G, M = [], []  # glyph rows, mesh vertices
    tris = []

    def add_glyphs(lp, part, ln, lt, lb, cd, cv, text, size, tform, reveal, bill=0.0):
        m = len(lp)
        start = F0 + nrm(rng.normal(0, 1, (m, 3)) * [1.0, 0.8, 0.5]) * rng.uniform(0.10, 0.42, (m, 1))
        g = gidx(text)
        a = np.zeros((m, 30), np.float32)
        a[:, 0:3] = lp; a[:, 3] = part; a[:, 4:7] = ln; a[:, 7:10] = lt; a[:, 10:13] = lb
        a[:, 13:16] = cd; a[:, 16:19] = cv; a[:, 19] = g[np.arange(m) % len(g)]
        a[:, 20:22] = size; a[:, 22] = tform; a[:, 23:26] = start; a[:, 26] = rng.random(m)
        a[:, 27] = reveal; a[:, 28] = bill
        G.append(a)

    for kind, shape in ((0, FORE), (1, HIND)):
        outline = catmull_closed(shape)
        xs = np.arange(0.0, 1.05, 0.66 * sb)
        zs = np.arange(-0.85, 0.30, sb)
        X, Z = np.meshgrid(xs, zs)
        X = X + (np.arange(len(zs))[:, None] % 2) * 0.33 * sb
        X, Z = X.ravel(), Z.ravel()
        ins = inside_poly(X, Z, outline)
        X, Z = X[ins], Z[ins]
        cd, cv, rho = wing_pattern(X, Z, outline, kind, rng)
        yoff = 0.004 if kind == 0 else 0.0
        camber = -0.03 * X * (1 - X) + yoff
        for side in (-1, 1):
            part = (1 if side < 0 else 3) + kind
            lp = np.stack([X * side, camber, Z], -1)
            m = len(X)
            ln = np.tile([0.0, 1.0, 0.0], (m, 1))
            lt = np.tile([1.0, 0.0, 0.0], (m, 1))
            lb = np.tile([0.0, 0.0, 1.0], (m, 1))
            tform = 0.95 + 0.75 * np.clip(rho, 0, 1) + rng.uniform(0, 0.08, m)
            reveal = 1.10 + 0.40 * np.clip(rho, 0, 1)
            add_glyphs(lp, part, ln, lt, lb, cd, cv, "morphowingfly"[::side], (0.66 * sb * 0.92, sb * 0.80),
                       tform, reveal)
            # underlay fan (dim wing membrane between characters)
            ol = outline
            base = len(M)
            rootp = np.array([0.03 * side, yoff, 0.0])
            M.append([*rootp, part, 0, 1, 0, *ramp(BFLY, 0.2), *ramp(["#0E1830"], 0), 0.95])
            ocd, ocv, orho = wing_pattern(ol[:, 0], ol[:, 1], ol, kind, rng)
            for i, (x, z) in enumerate(ol):
                M.append([x * side, -0.03 * x * (1 - x) + yoff, z, part, 0, 1, 0, *ocd[i], *ocv[i],
                          0.95 + 0.75 * min(orho[i], 1)])
            n = len(ol)
            for i in range(n):
                tris.append([base, base + 1 + i, base + 1 + (i + 1) % n])
    # body: head, thorax, abdomen as a surface of revolution along z
    zs = np.linspace(0.20, -0.50, int(0.70 / (0.66 * sb)))
    prof = np.where(zs > 0.12, 0.045 * np.sqrt(np.clip(1 - ((zs - 0.165) / 0.05) ** 2, 0.05, 1)),
                    np.where(zs > -0.08, 0.062 * np.sqrt(np.clip(1 - ((zs - 0.02) / 0.105) ** 2, 0.1, 1)),
                             0.046 * np.clip((zs + 0.52) / 0.44, 0.08, 1) ** 0.6))
    na = 9
    ang = np.linspace(0, 2 * math.pi, na, endpoint=False)
    Z, A = np.meshgrid(zs, ang)
    Rr = np.broadcast_to(prof, Z.shape)
    lp = np.stack([Rr * np.cos(A), Rr * np.sin(A) + 0.01, Z], -1).reshape(-1, 3)
    ln = np.stack([np.cos(A), np.sin(A), 0 * A], -1).reshape(-1, 3)
    lt = np.tile([0.0, 0.0, 1.0], (len(lp), 1))
    lb = nrm(np.cross(ln, lt))
    g = 0.25 + 0.35 * (Z.ravel() > -0.08) + 0.2 * np.sin(A.ravel()) ** 2
    cd = ramp(BFLY[0:3], g * 0.6)
    add_glyphs(lp, 0, ln, lt, lb, cd, cd * 0.8, "fly", (0.66 * sb * 0.8, sb * 0.7),
               0.50 + 0.35 * (0.2 - Z.ravel()) / 0.7, np.full(len(lp), 1.0))
    base = len(M)
    for i in range(len(lp)):
        M.append([*lp[i] * 0.92, 0, *ln[i], *cd[i] * 0.6, *cd[i] * 0.5, 0.5 + 0.35 * (0.2 - lp[i][2]) / 0.7])
    nz = len(zs)
    for ai in range(na):
        for zi in range(nz - 1):
            i0 = base + ai * nz + zi
            i1 = base + ((ai + 1) % na) * nz + zi
            tris += [[i0, i1, i0 + 1], [i1, i1 + 1, i0 + 1]]
    # antennae with little clubs
    for side in (-1, 1):
        p0 = np.array([0.02 * side, 0.03, 0.19])
        p2 = np.array([0.22 * side, 0.12, 0.62])
        C = qbez(p0, np.array([0.06 * side, 0.10, 0.42]), p2, 22)
        club = p2 + rng.normal(0, 0.012, (6, 3))
        P = np.vstack([C, club])
        m = len(P)
        cd = ramp(BFLY[0:2], np.linspace(0.2, 0.9, m))
        add_glyphs(P, 5, np.tile([0, 1, 0], (m, 1)), np.tile([1, 0, 0], (m, 1)), np.tile([0, 0, 1], (m, 1)),
                   cd, cd, "fly", (0.013, 0.016), 0.80 + 0.2 * np.linspace(0, 1, m), np.full(m, 1.0), bill=1.0)
    return np.concatenate(G).astype(np.float32), np.array(M, np.float32), np.array(tris, np.uint32)


BF_KEYS = np.array([
    (2.0, -0.05, 0.30, 1.45), (2.7, 0.55, -0.10, 1.25), (3.4, 0.32, -0.55, 0.95), (4.0, -0.32, -0.66, 0.92),
    (4.6, -1.05, -0.30, 0.35), (5.2, -0.95, 0.00, -0.75), (5.8, 0.15, 0.18, -1.20), (6.4, 1.15, 0.32, -0.25),
    (7.0, 0.95, 0.55, 0.85), (7.6, 0.20, 0.82, 1.05), (8.2, -0.65, 0.92, 0.60), (8.8, -0.90, 0.82, -0.35),
    (9.4, -0.15, 1.05, -0.85), (10.0, 0.70, 1.05, -0.30), (10.6, 0.55, 1.15, 0.45), (11.1, 0.15, 1.30, 0.45)])


class Path:
    """Piecewise cubic Bezier through key points (Catmull-Rom tangents, eased start)."""

    def __init__(self, keys):
        self.t, self.p = keys[:, 0], keys[:, 1:]
        n = len(self.t)
        m = np.zeros_like(self.p)
        for i in range(1, n - 1):
            m[i] = (self.p[i + 1] - self.p[i - 1]) / (self.t[i + 1] - self.t[i - 1])
        m[-1] = (self.p[-1] - self.p[-2]) / (self.t[-1] - self.t[-2])
        self.m = m

    def __call__(self, t):
        t = np.clip(np.asarray(t, float), self.t[0], self.t[-1])
        i = np.clip(np.searchsorted(self.t, t, "right") - 1, 0, len(self.t) - 2)
        t0, t1 = self.t[i], self.t[i + 1]
        dt = (t1 - t0)[..., None]
        x = ((t - t0) / (t1 - t0))[..., None]
        p0, p3 = self.p[i], self.p[i + 1]
        p1 = p0 + self.m[i] * dt / 3
        p2 = p3 - self.m[i + 1] * dt / 3
        u = 1 - x
        return u ** 3 * p0 + 3 * u * u * x * p1 + 3 * u * x * x * p2 + x ** 3 * p3


class Flight:
    def __init__(self, land_p, land_a, land_f):
        self.path = Path(BF_KEYS)
        self.pl, self.al, self.fl = land_p, land_a, land_f
        self.H = land_p + land_a * 0.17
        tA = T_LAND0
        w0 = self.path(tA)
        vw = (self.path(tA) - self.path(tA - 1e-3)) / 1e-3
        R = roty(float(theta(tA)))
        P0 = R.T @ w0
        vl = R.T @ vw - dtheta(tA) * np.cross([0, 1, 0], P0)
        self.L = (P0, P0 + vl * (0.65 / 3), self.H + land_a * 0.07, self.H)

    def local_land(self, t):
        if t < T_LAND0 + 0.65:
            x = (t - T_LAND0) / 0.65
            u = 1 - x
            p0, p1, p2, p3 = self.L
            return u ** 3 * p0 + 3 * u * u * x * p1 + 3 * u * x * x * p2 + x ** 3 * p3
        if t < 11.95:
            return self.H
        x = float(np.clip((t - 11.95) / (T_LANDED - 11.95), 0, 1))
        x = x * x * x * (x * (6 * x - 15) + 10)
        return self.H * (1 - x) + self.pl * x

    def pos(self, t):
        if t < T_FLIGHT0:
            return F0.copy()
        if t <= T_LAND0:
            return self.path(t)
        return roty(float(theta(t))) @ self.local_land(t)

    def pos_many(self, ts):
        ts = np.asarray(ts, float)
        out = self.path(np.clip(ts, T_FLIGHT0, T_LAND0))
        late = ts > T_LAND0
        for i in np.nonzero(late)[0]:
            out[i] = self.pos(ts[i])
        return out

    def vel(self, t, h=0.04):
        return (self.pos(t + h) - self.pos(t - h)) / (2 * h)


# ------------------------------------------------------------------ scene assembly
class Scene:
    def __init__(self, seed=20261221):
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        b = Builder(rng)
        dirs, radii, colors = place_roses(rng)
        roses = []
        for i, (d, R, cn) in enumerate(zip(dirs, radii, colors)):
            c = DOME_C + d * (RD + rng.uniform(-0.035, 0.035) + (0.03 if i == 0 else 0))
            a = nrm(d + np.array([0, 0.45, 0]) + rng.normal(0, 0.08, 3))
            if i == 0:
                a = nrm(d + np.array([0, 0.9, 0]))
            roses.append((c, a, R, cn))
        rose_ang = 1.25 * radii / RD
        for i, (c, a, R, cn) in enumerate(roses):
            text = ["rosebloomrosespetal", "petalroserosesbloom", "bloomrosepetalroses"][i % 3]
            build_rose(b, c, a, R, ROSE_PALS[cn], rng, f"rose{i}", text)
        build_wrapper(b, rng)
        build_ribbon(b, rng)
        build_greenery(b, rng, dirs, rose_ang, roses)
        build_babys_breath(b, rng, dirs, rose_ang)
        self.data = np.concatenate(b.chunks)
        self.tris = np.concatenate(b.tris).astype(np.uint32)
        self.group = np.concatenate(b.groups)
        self.order = np.concatenate(b.orders)
        self.gid = b.gid
        # landing spot on top of the highest rose (crimson)
        c, a, R, _ = roses[0]
        side = nrm(np.cross(a, [0.0, 0.0, 1.0]))
        self.flight = Flight(c + a * (0.70 * R) + side * 0.0, a, nrm(np.cross(a, nrm(c - DOME_C) + [0, 0, 1e-3])))
        self.assign_emission(rng, roses)
        self.bfly, self.bmesh, self.btris = build_butterfly(rng)
        self.trail = self.build_trail(rng)
        self.build_time = time.perf_counter() - t0
        self.roses = roses

    def assign_emission(self, rng, roses):
        n = len(self.data)
        te = np.zeros(n)
        windows = {"handle": (2.05, 3.30, 0.8), "ribbon": (2.85, 4.05, 0.8), "stems": (4.10, 6.10, 1.5),
                   "wrap": (4.10, 6.90, 1.0), "fill": (7.00, 9.80, 1.2), "leaf": (5.00, 7.10, 1.0),
                   "baby": (9.10, 10.45, 1.2)}
        P = self.data[:, OFF["pos"]].astype(np.float64)
        for name, gid in self.gid.items():
            idx = np.nonzero(self.group == gid)[0]
            if not len(idx):
                continue
            o = self.order[idx]
            if name.startswith("rose"):
                c = roses[int(name[4:])][0]
                ts = np.linspace(6.9, 9.95, 80)
                w = np.einsum("tij,j->ti", roty_many(theta(ts)), c)
                tv = ts[np.argmin(np.linalg.norm(w - self.flight.pos_many(ts), axis=1))]
                te[idx] = tv - 0.35 + o * 0.95 + rng.normal(0, 0.03, len(idx))
                continue
            t0, t1, lam = windows[name]
            ts = np.linspace(t0, t1, 48)
            Bp = self.flight.pos_many(ts)
            Rm = roty_many(theta(ts))
            pref = t0 + o * (t1 - t0)
            for s in range(0, len(idx), 20000):
                sl = idx[s:s + 20000]
                W = np.einsum("tij,nj->nti", Rm, P[sl])
                cost = np.linalg.norm(W - Bp[None], axis=-1) + lam * np.abs(ts[None] - pref[s:s + 20000, None])
                te[sl] = ts[np.argmin(cost, axis=1)] + rng.normal(0, 0.04, len(sl))
        flight = rng.uniform(0.55, 0.95, n)
        ts_u = np.round(te, 2)
        uniq, inv = np.unique(ts_u, return_inverse=True)
        bp = self.flight.pos_many(uniq)[inv]
        fw = np.array([nrm(self.flight.vel(t)) for t in uniq])[inv]
        emit = bp - fw * 0.03 + rng.normal(0, 0.022, (n, 3))
        self.data[:, OFF["birth"]] = (te + flight)[:, None]
        self.data[:, OFF["flight"]] = flight[:, None]
        self.data[:, OFF["emit"]] = emit

    def build_trail(self, rng):
        n = 2600
        te = np.sort(rng.uniform(1.9, 12.25, n))
        p = self.flight.pos_many(te)
        v = np.array([self.flight.vel(t) for t in te])
        a = np.zeros((n, 10), np.float32)
        a[:, 0:3] = p - nrm(v) * 0.03 + rng.normal(0, 0.02, (n, 3))
        a[:, 3:6] = -v * 0.06 + rng.normal(0, 0.035, (n, 3))
        a[:, 6] = te
        a[:, 7] = gidx(".*+.o.'*+")[rng.integers(0, 9, n)]
        a[:, 8] = rng.uniform(0.006, 0.012, n)
        a[:, 9] = rng.random(n)
        return a


# ------------------------------------------------------------------ butterfly animation state
def flap_angles(t, bank):
    ph = 2 * math.pi * 2.5 * t

    def fl(tt):
        flat = 0.06 + 0.02 * math.sin(tt * 3)
        r = float(smooth(1.45, 2.1, tt))
        hover = float(smooth(11.6, 11.8, tt) * (1 - smooth(12.25, 12.5, tt)))
        amp = 0.62 * (1 - hover) + 0.40 * hover
        mean = 0.42 * (1 - hover) + 0.55 * hover
        fly = flat * (1 - r) + (mean + amp * math.sin(2 * math.pi * 2.5 * tt)) * r
        p = (tt - 12.4) % 6.5
        pulse = float(smooth(0, 0.9, p) * (1 - smooth(1.7, 2.8, p)))
        rest = 0.95 - 0.72 * pulse + 0.03 * math.sin(tt * 1.7)
        lw = float(smooth(12.2, 12.7, tt))
        return fly * (1 - lw) + rest * lw

    fore = fl(t)
    hind = fl(t - 0.04) * 0.95 + 0.03
    lw = float(smooth(12.2, 12.7, t))
    asym = bank * 0.15 * (1 - lw)
    return np.array([fore + asym, hind + asym, fore - asym, hind - asym], np.float32), ph


def orthobasis(F, U):
    F = nrm(F)
    U = nrm(U - F * (U @ F))
    return np.stack([np.cross(U, F), U, F], 1)  # columns: right, up, forward


def bfly_state(scene, t, cam):
    fl = scene.flight
    p = fl.pos(t)
    up = np.array([0.0, 1.0, 0.0])
    # formation pose: back towards the camera, head up
    Uf = nrm(cam - F0)
    Mform = orthobasis(up - Uf * (up @ Uf), Uf)
    # flight pose from velocity, banking with lateral acceleration
    tt = max(t, T_FLIGHT0 + 0.25)
    v = fl.vel(tt)
    acc = (fl.vel(tt + 0.15) - fl.vel(tt - 0.15)) / 0.3
    F = nrm(v * np.array([1.0, 0.45, 1.0]) + 1e-6)
    M = orthobasis(F, up)
    a_lat = float(acc @ M[:, 0])
    bank = float(np.clip(0.22 * a_lat, -0.55, 0.55))
    U = M[:, 1] * math.cos(bank) + M[:, 0] * math.sin(bank)
    flaps, ph = flap_angles(t, bank)
    pitch = 0.06 * math.sin(ph + 1.0) * float(smooth(1.6, 2.3, t))
    Fp = F * math.cos(pitch) + U * math.sin(pitch)
    Mfly = orthobasis(Fp, U)
    w = float(smooth(1.9, 2.6, t))
    Mb = orthobasis(Mform[:, 2] * (1 - w) + Mfly[:, 2] * w, Mform[:, 1] * (1 - w) + Mfly[:, 1] * w)
    # landing: blend to the rose-attached pose (rotates with the bouquet)
    R = roty(float(theta(t)))
    Mland = R @ orthobasis(fl.fl, fl.al)
    lw = float(smooth(11.35, 12.15, t))
    if lw > 0:
        Mb = orthobasis(Mb[:, 2] * (1 - lw) + Mland[:, 2] * lw, Mb[:, 1] * (1 - lw) + Mland[:, 1] * lw)
    flying = float(smooth(1.6, 2.3, t) * (1 - smooth(11.9, 12.3, t)))
    p = p + Mb[:, 1] * 0.012 * math.sin(ph - 1.2) * flying
    return p, Mb, flaps


# ------------------------------------------------------------------ camera
def push_amount(t):
    if t < PUSH_START:
        return 0.0
    c = (t - PUSH_START) % PUSH_PERIOD

    def ss(x):
        x = min(max(x, 0.0), 1.0)
        return x * x * x * (x * (6 * x - 15) + 10)

    if c < 7:
        return ss(c / 7)
    if c < 14:
        return 1.0
    if c < 22:
        return 1 - ss((c - 14) / 8)
    return 0.0


def perspective(fovy, aspect, n, f):
    k = 1 / math.tan(fovy / 2)
    return np.array([[k / aspect, 0, 0, 0], [0, k, 0, 0], [0, 0, (f + n) / (n - f), 2 * f * n / (n - f)],
                     [0, 0, -1, 0]], np.float32)


def look_at(eye, tgt, up):
    f = nrm(tgt - eye)
    s = nrm(np.cross(f, up))
    u = np.cross(s, f)
    M = np.eye(4, dtype=np.float32)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M


def camera(t, aspect):
    f = push_amount(t)
    el = 0.16 + 0.035 * math.sin(0.23 * t) + 0.12 * f
    D = 5.85 - 0.45 * (1 - float(smooth(0, 12, t))) + 0.12 * math.sin(0.11 * t) - 2.75 * f
    tgt = np.array([0.0, -0.02 + 0.72 * f, 0.0])
    az = 0.05 * math.sin(0.07 * t)
    if aspect < 1.4:  # narrow windows: pull back a little so nothing is cropped
        D *= 1.4 / max(aspect, 0.6)
    eye = tgt + D * np.array([math.sin(az) * math.cos(el), math.sin(el), math.cos(az) * math.cos(el)])
    fov = 30.0
    dbg = os.environ.get("RUBY_CAM")  # QA only: "ex,ey,ez,tx,ty,tz,fov"
    if dbg:
        v = [float(s) for s in dbg.split(",")]
        eye, tgt, fov = np.array(v[0:3]), np.array(v[3:6]), v[6]
    V = look_at(eye, tgt, np.array([0.0, 1.0, 0.0]))
    P = perspective(math.radians(fov), aspect, 0.05, 40.0)
    return eye, V, P


# ------------------------------------------------------------------ album artwork (original scene)
def album_scene(x, y):
    """A red vintage couch in a dark woodland clearing under a teal night sky."""
    col = np.zeros(x.shape + (3,))
    reg = np.zeros(x.shape, int)
    k = np.clip(y / 0.62, 0, 1)[..., None]
    col[:] = srgb("#06171D") * (1 - k) + srgb("#18454A") * k
    col += np.exp(-((x - 0.60) ** 2 + (y - 0.30) ** 2) / 0.05)[..., None] * np.array([0.03, 0.06, 0.06])
    yfar = 0.585 - 0.075 * np.abs(np.sin(x * 47.0)) * (0.6 + 0.4 * np.sin(x * 7.3 + 1)) - 0.025 * np.sin(x * 13 + 2)
    m = (y > yfar) & (y < 0.66)
    col[m] = srgb("#0A2222") * (0.8 + 0.2 * np.sin(x[m] * 90))[..., None]
    reg[m] = 1
    g = y >= 0.64
    gk = np.clip((y - 0.64) / 0.36, 0, 1)
    clearing = np.exp(-(((x - 0.5) / 0.33) ** 2 + ((y - 0.74) / 0.10) ** 2))
    gc = srgb("#0E2A1D")[None] * (1 - gk[..., None]) + srgb("#08180F")[None] * gk[..., None]
    gc = gc + clearing[..., None] * (srgb("#24502F") - srgb("#0E2A1D")) * 0.8
    col[g] = gc[g]
    reg[g] = 4
    # couch shadow on the grass
    sh = np.exp(-(((x - 0.51) / 0.24) ** 2 + ((y - 0.752) / 0.022) ** 2))
    col *= (1 - 0.55 * sh * g)[..., None]
    # tall trees framing the picture
    trunks = [(0.05, 0.075, 0.25, 0.0), (0.17, 0.035, 0.6, 0.03), (0.255, 0.022, 0.8, -0.02),
              (0.77, 0.026, 0.75, 0.02), (0.86, 0.045, 0.45, -0.03), (0.96, 0.07, 0.2, 0.01)]
    for xc, w, light, lean in sorted(trunks, key=lambda q: -q[2]):
        cx = xc + lean * (1 - y)
        ww = w * (1 + 0.35 * y)
        m = np.abs(x - cx) < ww / 2
        shade = 0.35 + 0.65 * light
        bark = srgb("#0B1D1C") * shade * (0.85 + 0.15 * np.sin(y * 140 + xc * 50))[..., None]
        col[m] = bark[m]
        reg[m] = 2
        for j in range(4):  # branches
            by = 0.10 + 0.13 * j + 0.02 * math.sin(xc * 30 + j)
            dirx = 1 if xc < 0.5 else -1
            L = 0.10 + 0.05 * math.sin(j + xc * 10)
            ax0, ay0 = xc, by + 0.06
            ax1, ay1 = xc + dirx * L, by - 0.03
            t_ = np.clip(((x - ax0) * (ax1 - ax0) + (y - ay0) * (ay1 - ay0)) / ((ax1 - ax0) ** 2 + (ay1 - ay0) ** 2), 0, 1)
            dd = np.hypot(x - (ax0 + t_ * (ax1 - ax0)), y - (ay0 + t_ * (ay1 - ay0)))
            mb = dd < 0.010 * (1.2 - t_) * (0.6 + w * 8)
            col[mb] = srgb("#0A1A19") * shade
            reg[mb] = 2
    # canopy shadows at the top corners
    can = (y < 0.20 + 0.10 * np.sin(x * 23) * np.sin(x * 7)) & (np.abs(x - 0.5) > 0.22 + 0.08 * np.sin(y * 31))
    col[can] = srgb("#050E0D") * (0.8 + 0.4 * np.sin(x[can] * 61 + y[can] * 47) ** 2)[..., None]
    reg[can] = 3
    # the couch
    red, redh, reds = srgb("#8E1B1F"), srgb("#C2342F"), srgb("#3E080C")
    light = (1.0 + 0.30 * (0.5 - x) + 0.15 * (0.6 - y))[..., None]
    back_top = 0.508 + 0.08 * ((x - 0.5) / 0.19) ** 2
    back = (x > 0.325) & (x < 0.675) & (y > back_top) & (y < 0.64)
    bc = red * (0.75 + 0.5 * np.clip((0.60 - y) / 0.1, 0, 1))[..., None]
    bc = bc + (redh - red) * np.exp(-((y - back_top) / 0.012) ** 2)[..., None]
    gx, gy = (x - 0.5) / 0.055, (y - 0.555) / 0.035
    tuft = (np.abs(gx - np.round(gx)) < 0.12) & (np.abs(gy - np.round(gy)) < 0.18) & ((np.round(gx) + np.round(gy)) % 2 == 0)
    bc[tuft] = reds
    col[back] = (bc * light)[back]
    reg[back] = 5
    for ax_ in (0.315, 0.685):  # rolled armrests
        arm = (np.abs(x - ax_) < 0.032) & (y > 0.585) & (y < 0.70)
        cap = np.hypot((x - ax_) / 0.032, (y - 0.592) / 0.020) < 1
        ac = red * (0.9 + 0.35 * np.clip((ax_ - x) * np.sign(0.5 - ax_) / 0.03 + 0.5, 0, 1))[..., None]
        m = arm | cap
        col[m] = (ac * light)[m]
        reg[m] = 5
        scroll = np.abs(np.hypot((x - ax_) / 0.022, (y - 0.607) / 0.016) - 1) < 0.28
        col[scroll] = (redh * light)[scroll] * 0.9
    seat = (x > 0.345) & (x < 0.655) & (y > 0.628) & (y < 0.668)
    sc = red * (1.05 + 0.25 * np.clip((0.645 - y) / 0.02, 0, 1))[..., None] + (redh - red) * 0.25
    seams = (np.abs(x - 0.448) < 0.004) | (np.abs(x - 0.552) < 0.004)
    sc[seams] = reds
    col[seat] = (sc * light)[seat]
    reg[seat] = 5
    skirt = (x > 0.30) & (x < 0.70) & (y >= 0.668) & (y < 0.722)
    col[skirt] = (red * 0.72 * light)[skirt] * (1 - 0.4 * smooth(0.70, 0.722, y[skirt]))[..., None]
    reg[skirt] = 5
    piping = skirt & (np.abs(y - 0.671) < 0.004)
    col[piping] = (redh * light)[piping]
    for lx in (0.33, 0.67, 0.40, 0.60):
        leg = (np.abs(x - lx) < 0.009) & (y >= 0.722) & (y < 0.748)
        col[leg] = srgb("#2A140A")
        reg[leg] = 5
    # foreground grass silhouettes
    rs = np.random.default_rng(3)
    for _ in range(90):
        bx, bh, lean = rs.uniform(0, 1), rs.uniform(0.05, 0.20), rs.uniform(-0.04, 0.04)
        top = 1.0 - bh
        t_ = np.clip((1.0 - y) / bh, 0, 1)
        cx = bx + lean * t_ ** 2
        m = (y > top) & (np.abs(x - cx) < 0.007 * (1 - t_) + 0.0015)
        col[m] = srgb("#030A06")
        reg[m] = 6
    return np.clip(col, 0, 1), reg


def album_cells(n=52):
    ss = 3
    xs = (np.arange(n * ss) + 0.5) / (n * ss)
    X, Y = np.meshgrid(xs, xs)
    col, reg = album_scene(X, Y)
    col = col.reshape(n, ss, n, ss, 3).mean((1, 3))
    c = (np.arange(n) + 0.5) / n
    _, reg = album_scene(*np.meshgrid(c, c))
    rng = np.random.default_rng(11)
    sets = {0: ".:'.`.", 1: "^A^!", 2: "|l!I|", 3: "%&#*@", 4: ",.`'\"", 5: "couchsofa", 6: "/\\|,"}
    lum = col @ np.array([0.3, 0.55, 0.15])
    chars = np.empty((n, n), dtype="<U1")
    bright = col.copy()
    for i in range(n):
        for j in range(n):
            r = reg[i, j]
            s = sets[r]
            if r == 5:
                chars[i, j] = s[(j + i * 2) % len(s)]
            else:
                chars[i, j] = s[int(rng.integers(0, len(s)))]
    stars = (reg == 0) & (rng.random((n, n)) < 0.035) & (np.arange(n)[:, None] < n * 0.5)
    chars[stars] = np.where(rng.random(stars.sum()) < 0.5, "*", "+")
    bright[stars] = srgb("#CFE8E0") * rng.uniform(0.5, 1.0, (stars.sum(), 1))
    yy, xx = np.mgrid[0:n, 0:n]
    dist = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) / (n / 2)
    t0 = 0.6 + dist * 2.4 + rng.uniform(0, 0.15, (n, n))
    return chars, col, bright, t0, lum


# ------------------------------------------------------------------ audio
def find_audio():
    cands = []
    for ext in ("mp3", "wav", "ogg", "flac"):
        cands += glob.glob(os.path.join(ASSETS, f"*.{ext}")) + glob.glob(os.path.join(HERE, f"*.{ext}"))
    if not cands:
        return None
    cands.sort(key=lambda p: (0 if "conspiracy" in os.path.basename(p).lower() else 1, p))
    return cands[0]


def cassette(x, sr):
    """Gentle cassette colour: wow/flutter, softened highs, warm mids, light saturation, fades."""
    n = len(x)
    t = np.arange(n) / sr
    d = (0.0010 * np.sin(2 * np.pi * 0.45 * t) + 0.00022 * np.sin(2 * np.pi * 1.07 * t + 1.3)
         + 0.00003 * np.sin(2 * np.pi * 6.8 * t + 0.4))
    src = np.clip(t * sr - (d + 0.0013) * sr, 0, n - 1)
    grid = np.arange(n, dtype=np.float64)
    y = np.stack([np.interp(src, grid, x[:, c]) for c in range(x.shape[1])], 1)
    F = np.fft.rfft(y, axis=0)
    f = np.fft.rfftfreq(n, 1 / sr)
    fl = np.maximum(f, 1.0)
    g = 1 / np.sqrt(1 + (f / 9000.0) ** 4)
    g *= 10 ** ((1.6 * np.exp(-0.5 * (np.log2(fl / 420) / 1.1) ** 2)
                 + 0.8 * np.exp(-0.5 * (np.log2(fl / 120) / 0.8) ** 2)) / 20)
    g *= f / np.sqrt(f ** 2 + 28.0 ** 2)
    y = np.fft.irfft(F * g[:, None], n=n, axis=0)
    y = y / (np.abs(y).max() + 1e-9) * 0.92
    drive = 1.8
    y = 0.6 * y + 0.4 * np.tanh(drive * y) / np.tanh(drive)
    fo = np.clip((CLIP - t) / 2.8, 0, 1)
    fo = np.sin(fo * np.pi / 2) ** 2
    fi = np.clip(t / 0.012, 0, 1)
    y *= (fo * fi)[:, None]
    rms = np.sqrt(np.mean(y ** 2)) + 1e-9
    y *= min(0.85 / (np.abs(y).max() + 1e-9), 0.14 / rms)
    return y.astype(np.float32)


def analyze(y, sr, fps=60, nb=24):
    mono = y.mean(1)
    hop = sr / fps
    n = int(CLIP * fps) + 2
    win = 2048
    pad = np.pad(mono, (win // 2, win * 2))
    idx = (np.arange(n) * hop).astype(int)[:, None] + np.arange(win)[None]
    frames = pad[idx] * np.hanning(win)
    mag = np.abs(np.fft.rfft(frames, axis=1))
    binw = sr / win
    edges = np.round(np.geomspace(45, 11000, nb + 1) / binw).astype(int)
    edges = np.clip(edges, 1, mag.shape[1] - 1)
    for i in range(1, len(edges)):
        edges[i] = max(edges[i], edges[i - 1] + 1)
    E = np.stack([(mag[:, edges[i]:edges[i + 1]] ** 2).mean(1) for i in range(nb)], 1)
    db = 10 * np.log10(E + 1e-10)
    lo = np.percentile(db, 8, axis=0)
    hi = np.percentile(db, 99, axis=0)
    v = np.clip((db - lo) / (hi - lo + 1e-6), 0, 1) ** 1.6
    rms = np.sqrt((frames ** 2).mean(1))
    env = rms / (rms.max() + 1e-9)
    v *= (0.35 + 0.65 * env[:, None] ** 0.7)
    return v.astype(np.float32)


class Audio:
    def __init__(self, use_mixer=True):
        self.path = find_audio()
        self.sound = self.chan = None
        self.bands = None
        self.samples = None
        self.sr = 44100
        self.muted = False
        self.started_at = None
        self.cur = np.zeros(24, np.float32)
        if self.path is None:
            print("[audio] no audio file found in assets/ - running silently")
            return
        try:
            import pygame
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 2, 1024)
            self.sr, _, ch = pygame.mixer.get_init()
            raw = pygame.sndarray.array(pygame.mixer.Sound(self.path))
            x = raw.astype(np.float32) / 32768.0
            if x.ndim == 1:
                x = np.stack([x, x], 1)
            need = int(CLIP * self.sr)
            x = x[:need]  # first 13 seconds, from 0:00
            if len(x) < need:
                x = np.pad(x, ((0, need - len(x)), (0, 0)))
            y = cassette(x, self.sr)
            self.samples = y
            self.bands = analyze(y, self.sr)
            out = (np.clip(y, -1, 1) * 32767).astype(np.int16)
            if ch == 1:
                out = out.mean(1).astype(np.int16)
            if use_mixer:
                self.sound = pygame.sndarray.make_sound(np.ascontiguousarray(out))
            print(f"[audio] {os.path.basename(self.path)}: using 0:00-0:13, cassette-processed")
        except Exception as e:  # keep the animation running even if decoding fails
            print("[audio] could not load audio:", e)
            self.sound = None

    def reset(self):
        if self.chan is not None:
            self.chan.stop()
        self.chan = None
        self.started_at = None
        self.cur[:] = 0

    def update(self, t):
        if self.started_at is None and t >= T_MUSIC:
            self.started_at = t
            if self.sound is not None:
                self.chan = self.sound.play()
                if self.chan is not None:
                    self.chan.set_volume(0.0 if self.muted else 1.0)

    def music_time(self, t):
        return None if self.started_at is None else t - self.started_at

    def toggle_mute(self):
        self.muted = not self.muted
        if self.chan is not None:
            self.chan.set_volume(0.0 if self.muted else 1.0)

    def bars(self, t, dt):
        m = self.music_time(t)
        target = np.zeros(24, np.float32)
        if self.bands is not None and m is not None and 0 <= m < CLIP:
            f = m * 60
            i = int(f)
            fr = f - i
            target = self.bands[i] * (1 - fr) + self.bands[min(i + 1, len(self.bands) - 1)] * fr
        rate = np.where(target > self.cur, 20.0, 7.0)
        self.cur += (target - self.cur) * (1 - np.exp(-rate * dt))
        return self.cur

    def wav_track(self, total):
        """Silent generation, the processed clip at T_MUSIC, silence after (for MP4 export)."""
        n = int(total * self.sr)
        out = np.zeros((n, 2), np.float32)
        if self.samples is not None:
            s = int(T_MUSIC * self.sr)
            k = min(len(self.samples), n - s)
            out[s:s + k] = self.samples[:k]
        return (np.clip(out, -1, 1) * 32767).astype(np.int16)


# ------------------------------------------------------------------ shaders
B_COMMON = """
uniform mat4 u_vp; uniform mat4 u_view; uniform vec3 u_cam; uniform float u_time;
uniform mat3 u_rot; uniform vec2 u_fog; uniform vec3 u_bg;
in vec3 a_pos; in vec3 a_nrm; in vec3 a_tan; in vec3 a_bit; in vec3 a_col;
in float a_birth; in float a_flight; in vec3 a_emit; in float a_glyph; in vec2 a_size;
in float a_ao; in vec2 a_sway; in float a_mat; in float a_seed; in float a_bill;
vec3 hash3(float n){ return fract(sin(vec3(n, n + 1.731, n + 3.117)) * vec3(43758.5453, 22578.1459, 19642.349)); }
vec3 swayed(vec3 p){
    float w = a_sway.x, ph = a_sway.y, t = u_time;
    return p + w * vec3(0.010*sin(0.83*t + ph) + 0.004*sin(1.9*t + 2.3*ph),
                        0.005*sin(1.27*t + 1.7*ph), 0.010*cos(0.71*t + 0.6*ph));
}
vec3 backtint(float mat){
    if (mat < 0.5) return vec3(0.93, 0.88, 0.90);
    if (mat < 1.5) return vec3(0.82, 0.92, 0.86);
    if (mat > 2.5 && mat < 3.5) return vec3(0.64, 0.50, 0.58);
    return vec3(0.9);
}
vec3 light(vec3 base, vec3 N, vec3 V, vec3 T, float ao, float mat){
    vec3 L1 = normalize(vec3(-0.55, 0.78, 0.60));
    vec3 L2 = normalize(vec3(0.90, 0.10, 0.40));
    vec3 L3 = normalize(vec3(0.30, 0.40, -0.85));
    float d1 = clamp((dot(N, L1) + 0.40) / 1.40, 0.0, 1.0);
    float d2 = clamp((dot(N, L2) + 0.25) / 1.25, 0.0, 1.0);
    vec3 amb = mix(vec3(0.045, 0.032, 0.040), vec3(0.10, 0.105, 0.14), N.y * 0.5 + 0.5);
    vec3 c = base * (amb + vec3(1.00, 0.91, 0.82) * d1 * 1.05 * ao
                     + vec3(0.55, 0.56, 0.72) * d2 * 0.30 * (0.5 + 0.5 * ao));
    float nv = clamp(dot(N, V), 0.0, 1.0);
    float rim = pow(1.0 - nv, 3.0) * (0.35 + 0.65 * clamp(dot(-V, L3) * 0.5 + 0.5, 0.0, 1.0));
    c += rim * mix(base, vec3(0.65, 0.72, 1.0), 0.45) * 0.40 * (0.4 + 0.6 * ao);
    vec3 H = normalize(L1 + V);
    float nh = max(dot(N, H), 0.0);
    if (mat < 0.5) {
        c += base * pow(1.0 - nv, 2.0) * 0.16;
        c += base * max(dot(-N, L1), 0.0) * 0.22 * ao;
        c += vec3(1.0, 0.95, 0.9) * pow(nh, 28.0) * 0.05 * ao;
    } else if (mat < 1.5) {
        c += vec3(0.8, 0.9, 0.85) * pow(nh, 22.0) * 0.07 * ao;
    } else if (mat < 2.5) {
        c += vec3(0.7, 0.8, 0.6) * pow(nh, 16.0) * 0.05;
    } else if (mat < 3.5) {
        c += vec3(1.0, 0.92, 0.95) * pow(nh, 10.0) * 0.06 * ao;
        c += base * max(dot(-N, L1), 0.0) * 0.10;
    } else if (mat < 4.5) {
        float th = dot(T, H);
        c += vec3(1.0, 0.96, 0.88) * pow(sqrt(max(1.0 - th * th, 0.0)), 70.0) * 0.55 * ao;
        c += vec3(1.0) * pow(nh, 40.0) * 0.15 * ao;
    } else if (mat < 5.5) {
        c += base * 0.10;
    }
    return c;
}
"""

GLYPH_VS = "#version 330\n" + B_COMMON + """
uniform int u_pass; uniform vec2 u_grid;
out vec2 v_uv; out vec3 v_col; out float v_a;
void main(){
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    float t = u_time;
    float te = a_birth - a_flight;
    float k = (t - te) / a_flight;
    bool hide = (a_size.x <= 0.0) || (u_pass == 0 ? (t < a_birth) : (k <= 0.0 || k >= 1.0));
    if (hide) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); v_uv = vec2(0.0); v_col = vec3(0.0); v_a = 0.0; return; }
    vec3 P = u_rot * swayed(a_pos);
    vec3 N = normalize(u_rot * a_nrm), T = normalize(u_rot * a_tan), B = normalize(u_rot * a_bit);
    vec3 V = normalize(u_cam - P);
    bool back = dot(N, V) < 0.0;
    vec3 Nf = back ? -N : N;
    vec3 camR = vec3(u_view[0][0], u_view[1][0], u_view[2][0]);
    vec3 camU = vec3(u_view[0][1], u_view[1][1], u_view[2][1]);
    vec3 ax = normalize(mix(T, camR, a_bill));
    vec3 ay = normalize(mix(B, camU, a_bill));
    if (dot(cross(ax, ay), V) < 0.0) ax = -ax;  // never show mirrored letters
    vec3 base = a_col * (back ? backtint(a_mat) : vec3(1.0));
    vec3 col = light(base, Nf, V, T, a_ao, a_mat);
    vec3 W = P; float alpha = 1.0; float sc = 1.0;
    if (u_pass == 1) {
        float e = k * k * (3.0 - 2.0 * k);
        vec3 r = hash3(a_seed * 91.7) - 0.5;
        vec3 outw = normalize(P - vec3(0.0, 0.1, 0.0));
        vec3 p1 = a_emit + r * 0.32 + vec3(0.0, 0.05, 0.0);
        vec3 p2 = P + outw * 0.26 + r.yzx * 0.10;
        float u = 1.0 - e;
        W = u*u*u*a_emit + 3.0*u*u*e*p1 + 3.0*u*e*e*p2 + e*e*e*P;
        col = mix(vec3(0.30, 0.58, 1.05), col * 1.3 + base * 0.12, smoothstep(0.45, 1.0, k));
        alpha = smoothstep(0.08, 0.45, k) * (1.0 - smoothstep(0.86, 1.0, k)) * 0.10;
        sc = mix(1.25, 1.0, e);
        ax = normalize(mix(camR, ax, e)); ay = normalize(mix(camU, ay, e));
    } else {
        col += vec3(0.30, 0.55, 1.0) * exp(-(t - a_birth) * 3.5) * 0.28;
    }
    col = mix(col, u_bg, smoothstep(u_fog.x, u_fog.y, length(u_cam - W)) * 0.6);
    vec2 q = c * 2.0 - 1.0;
    vec3 wp = W + (ax * q.x * a_size.x + ay * q.y * a_size.y) * sc;
    gl_Position = u_vp * vec4(wp, 1.0);
    if (u_pass == 0) gl_Position.z -= 0.0002 * gl_Position.w;
    vec2 cell = vec2(mod(a_glyph, u_grid.x), floor(a_glyph / u_grid.x));
    v_uv = (cell + vec2(c.x, 1.0 - c.y)) / u_grid;
    v_col = col; v_a = alpha;
}
"""

GLYPH_FS = """#version 330
uniform sampler2D u_atlas; uniform int u_pass;
in vec2 v_uv; in vec3 v_col; in float v_a;
out vec4 f;
void main(){
    float a = texture(u_atlas, v_uv).r;
    if (u_pass == 0) { float cov = smoothstep(0.22, 0.60, a); if (cov < 0.03) discard; f = vec4(v_col, cov); }
    else { f = vec4(v_col * a * v_a, 1.0); }
}
"""

UNDER_VS = "#version 330\n" + B_COMMON + """
uniform float u_under;
out vec3 v_col; out float v_born;
void main(){
    vec3 P = u_rot * swayed(a_pos);
    vec3 N = normalize(u_rot * a_nrm), T = normalize(u_rot * a_tan);
    vec3 V = normalize(u_cam - P);
    bool back = dot(N, V) < 0.0;
    vec3 base = a_col * (back ? backtint(a_mat) : vec3(1.0));
    vec3 col = light(base, back ? -N : N, V, T, a_ao, a_mat) * u_under;
    col = mix(col, u_bg, smoothstep(u_fog.x, u_fog.y, length(u_cam - P)) * 0.6);
    v_col = col * smoothstep(a_birth, a_birth + 0.45, u_time);
    v_born = (u_time >= a_birth) ? 1.0 : 0.0;
    gl_Position = u_vp * vec4(P, 1.0);
}
"""

UNDER_FS = """#version 330
in vec3 v_col; in float v_born; out vec4 f;
void main(){ if (v_born < 0.5) discard; f = vec4(v_col, 1.0); }
"""

BF_COMMON = """
uniform mat4 u_vp; uniform mat4 u_view; uniform vec3 u_cam; uniform float u_time;
uniform vec3 u_bpos; uniform mat3 u_bm; uniform float u_bs; uniform vec4 u_flap;
uniform vec3 u_bg; uniform vec2 u_fog;
vec3 flapv(vec3 v, float part){
    if (part < 0.5 || part > 4.5) return v;
    int i = int(part + 0.5) - 1;
    float ang = u_flap[i];
    float sg = (part < 2.5) ? -1.0 : 1.0;
    float ca = cos(ang), sa = sin(ang) * sg;
    return vec3(v.x * ca - v.y * sa, v.x * sa + v.y * ca, v.z);
}
vec3 bshade(vec3 cd, vec3 cv, vec3 N, vec3 V, bool back, float wing){
    vec3 L1 = normalize(vec3(-0.55, 0.78, 0.60));
    vec3 Nf = back ? -N : N;
    float d1 = clamp((dot(Nf, L1) + 0.5) / 1.5, 0.0, 1.0);
    float nv = clamp(dot(Nf, V), 0.0, 1.0);
    float nh = max(dot(Nf, normalize(L1 + V)), 0.0);
    if (!back || wing < 0.5) {
        float lum = dot(cd, vec3(0.3, 0.5, 0.2));
        vec3 irid = mix(vec3(0.60, 0.45, 1.10), vec3(0.85, 1.15, 1.25), pow(nv, 0.6));
        vec3 c = cd * irid * (0.55 + 0.95 * d1) + cd * 0.30;
        c += vec3(0.30, 0.70, 1.00) * pow(nh, 18.0) * 0.9 * smoothstep(0.02, 0.2, lum) * wing;
        return c;
    }
    return cv * (0.45 + 0.8 * d1) + cv * 0.25 + vec3(0.25, 0.45, 0.8) * pow(1.0 - nv, 3.0) * 0.3;
}
vec3 hash3(float n){ return fract(sin(vec3(n, n + 1.731, n + 3.117)) * vec3(43758.5453, 22578.1459, 19642.349)); }
"""

BF_VS = "#version 330\n" + BF_COMMON + """
in vec3 a_lp; in float a_part; in vec3 a_ln; in vec3 a_lt; in vec3 a_lb; in vec3 a_cd; in vec3 a_cv;
in float a_glyph; in vec2 a_size; in float a_tform; in vec3 a_start; in float a_seed; in float a_reveal; in float a_bill;
uniform vec2 u_grid;
out vec2 v_uv; out vec3 v_col;
void main(){
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    float t = u_time;
    float appear = smoothstep(0.0, 0.5, t - 0.05 - a_seed * 0.4);
    if (appear <= 0.0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); v_uv = vec2(0.0); v_col = vec3(0.0); return; }
    vec3 P = u_bpos + u_bm * (flapv(a_lp, a_part) * u_bs);
    vec3 N = normalize(u_bm * flapv(a_ln, a_part));
    vec3 T = normalize(u_bm * flapv(a_lt, a_part));
    vec3 B = normalize(u_bm * flapv(a_lb, a_part));
    vec3 V = normalize(u_cam - P);
    bool back = dot(N, V) < 0.0;
    vec3 camR = vec3(u_view[0][0], u_view[1][0], u_view[2][0]);
    vec3 camU = vec3(u_view[0][1], u_view[1][1], u_view[2][1]);
    vec3 ax = normalize(mix(T, camR, a_bill));
    vec3 ay = normalize(mix(B, camU, a_bill));
    if (dot(cross(ax, ay), V) < 0.0) ax = -ax;
    vec3 plain = vec3(0.02, 0.24, 0.78);
    vec3 cd = mix(plain, a_cd, smoothstep(a_reveal, a_reveal + 0.45, t));
    float wing = (a_part > 0.5 && a_part < 4.5) ? 1.0 : 0.0;
    vec3 col = bshade(cd, a_cv, N, V, back, wing);
    float k = clamp((t - (a_tform - 0.6)) / 0.6, 0.0, 1.0);
    if (k < 1.0) {
        float e = k * k * (3.0 - 2.0 * k);
        vec3 drift = (hash3(a_seed * 53.1) - 0.5) * 0.08 * sin(t * 1.3 + a_seed * 20.0);
        vec3 s0 = a_start + drift + vec3(0.0, 0.02 * sin(t * 0.9 + a_seed * 7.0), 0.0);
        vec3 mid = mix(s0, u_bpos, 0.65);
        float u = 1.0 - e;
        P = u * u * s0 + 2.0 * u * e * mid + e * e * P;
        col = mix(vec3(0.30, 0.62, 1.30), col, e * e);
        ax = normalize(mix(camR, ax, e)); ay = normalize(mix(camU, ay, e));
    }
    col *= appear;
    col = mix(col, u_bg, smoothstep(u_fog.x, u_fog.y, length(u_cam - P)) * 0.5);
    vec2 q = c * 2.0 - 1.0;
    vec3 wp = P + (ax * q.x * a_size.x + ay * q.y * a_size.y) * u_bs;
    gl_Position = u_vp * vec4(wp, 1.0);
    gl_Position.z -= 0.0002 * gl_Position.w;
    vec2 cell = vec2(mod(a_glyph, u_grid.x), floor(a_glyph / u_grid.x));
    v_uv = (cell + vec2(c.x, 1.0 - c.y)) / u_grid;
    v_col = col;
}
"""

BF_FS = """#version 330
uniform sampler2D u_atlas;
in vec2 v_uv; in vec3 v_col; out vec4 f;
void main(){ float a = texture(u_atlas, v_uv).r; float cov = smoothstep(0.22, 0.6, a);
    if (cov < 0.03) discard; f = vec4(v_col, cov); }
"""

BFM_VS = "#version 330\n" + BF_COMMON + """
in vec3 a_lp; in float a_part; in vec3 a_ln; in vec3 a_cd; in vec3 a_cv; in float a_tform;
out vec3 v_col; out float v_on;
void main(){
    vec3 P = u_bpos + u_bm * (flapv(a_lp, a_part) * u_bs);
    vec3 N = normalize(u_bm * flapv(a_ln, a_part));
    vec3 V = normalize(u_cam - P);
    bool back = dot(N, V) < 0.0;
    float wing = (a_part > 0.5 && a_part < 4.5) ? 1.0 : 0.0;
    v_col = bshade(a_cd, a_cv, N, V, back, wing) * 0.30 * smoothstep(a_tform, a_tform + 0.4, u_time);
    v_on = u_time >= a_tform ? 1.0 : 0.0;
    gl_Position = u_vp * vec4(P, 1.0);
}
"""

BFM_FS = """#version 330
in vec3 v_col; in float v_on; out vec4 f;
void main(){ if (v_on < 0.5) discard; f = vec4(v_col, 1.0); }
"""

TRAIL_VS = """#version 330
uniform mat4 u_vp; uniform mat4 u_view; uniform float u_time; uniform vec2 u_grid;
in vec3 a_p; in vec3 a_v; in float a_t; in float a_glyph; in float a_sz; in float a_seed;
out vec2 v_uv; out vec3 v_col;
void main(){
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    float life = 1.3;
    float age = u_time - a_t;
    if (age < 0.0 || age > life) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); v_uv = vec2(0.0); v_col = vec3(0.0); return; }
    vec3 W = a_p + a_v * age + vec3(0.0, -0.02, 0.0) * age * age;
    float al = smoothstep(0.0, 0.12, age) * (1.0 - smoothstep(0.35 * life, life, age));
    v_col = mix(vec3(0.65, 0.88, 1.35), vec3(0.20, 0.45, 1.10), age / life) * al * 0.22;
    vec3 camR = vec3(u_view[0][0], u_view[1][0], u_view[2][0]);
    vec3 camU = vec3(u_view[0][1], u_view[1][1], u_view[2][1]);
    vec2 q = c * 2.0 - 1.0;
    float s = a_sz * (1.0 - 0.4 * age / life);
    gl_Position = u_vp * vec4(W + (camR * q.x * 0.8 + camU * q.y) * s, 1.0);
    vec2 cell = vec2(mod(a_glyph, u_grid.x), floor(a_glyph / u_grid.x));
    v_uv = (cell + vec2(c.x, 1.0 - c.y)) / u_grid;
}
"""

ADD_FS = """#version 330
uniform sampler2D u_atlas; in vec2 v_uv; in vec3 v_col; out vec4 f;
void main(){ f = vec4(v_col * texture(u_atlas, v_uv).r, 1.0); }
"""

OV_VS = """#version 330
in vec4 a_rect; in vec4 a_uv; in vec4 a_col; in vec4 a_anim;
uniform vec2 u_res; uniform float u_time;
out vec2 v_uv; out vec4 v_col; out vec2 v_q; flat out float v_kind;
void main(){
    vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    float kind = a_anim.y;
    float al = smoothstep(a_anim.x, a_anim.x + 0.35, u_time);
    vec2 off = vec2(0.0);
    if (kind > 1.5) {
        float tw = 0.5 + 0.5 * sin(u_time * a_anim.z + a_anim.w);
        if (kind < 2.5) al *= 0.30 + 0.70 * tw * tw;
        else al *= pow(max(0.0, sin(u_time * a_anim.z + a_anim.w)), 14.0);
        off = vec2(sin(u_time * 0.031 + a_anim.w), cos(u_time * 0.027 + a_anim.w * 1.3)) * 3.0;
    }
    vec2 p = a_rect.xy + off + c * a_rect.zw;
    gl_Position = vec4(p.x / u_res.x * 2.0 - 1.0, 1.0 - p.y / u_res.y * 2.0, 0.0, 1.0);
    v_uv = mix(a_uv.xy, a_uv.zw, c);
    v_col = vec4(a_col.rgb, a_col.a * al);
    v_q = c * 2.0 - 1.0;
    v_kind = kind;
}
"""

OV_FS = """#version 330
uniform sampler2D u_tex;
in vec2 v_uv; in vec4 v_col; in vec2 v_q; flat in float v_kind;
out vec4 f;
void main(){
    float a;
    if (v_kind > 0.5 && v_kind < 1.5) a = 1.0;
    else if (v_kind > 2.5) {
        vec2 q = v_q;
        a = exp(-abs(q.x) * 9.0) * exp(-q.y * q.y * 2.5) + exp(-abs(q.y) * 9.0) * exp(-q.x * q.x * 2.5);
        a = a * 0.8 + exp(-dot(q, q) * 14.0) * 0.6;
    } else a = texture(u_tex, v_uv).r;
    f = vec4(v_col.rgb, v_col.a * a);
}
"""

FS_QUAD_VS = """#version 330
in vec2 a_p; out vec2 v_uv;
void main(){ v_uv = a_p * 0.5 + 0.5; gl_Position = vec4(a_p, 0.0, 1.0); }
"""

BGND_FS = """#version 330
in vec2 v_uv; uniform vec3 u_c0; uniform vec3 u_c1; uniform vec3 u_c2; uniform float u_aspect; out vec4 f;
void main(){
    vec2 d = (v_uv - vec2(0.5, 0.55)) * vec2(u_aspect, 1.0);
    float r = length(d);
    vec3 c = mix(u_c2, u_c1, smoothstep(0.0, 0.7, r));
    c = mix(c, u_c0, smoothstep(0.6, 1.2, r));
    f = vec4(c, 1.0);
}
"""

BRIGHT_FS = """#version 330
in vec2 v_uv; uniform sampler2D u_src; uniform vec2 u_texel; out vec4 f;
void main(){
    vec3 c = vec3(0.0);
    for (int i = -1; i <= 1; i += 2) for (int j = -1; j <= 1; j += 2)
        c += texture(u_src, v_uv + vec2(i, j) * u_texel).rgb;
    c *= 0.25;
    float l = max(c.r, max(c.g, c.b));
    f = vec4(c * smoothstep(0.55, 1.6, l), 1.0);
}
"""

BLUR_FS = """#version 330
in vec2 v_uv; uniform sampler2D u_src; uniform vec2 u_dir; out vec4 f;
void main(){
    float w[5] = float[](0.227, 0.194, 0.121, 0.054, 0.016);
    vec3 c = texture(u_src, v_uv).rgb * w[0];
    for (int i = 1; i < 5; i++) {
        c += texture(u_src, v_uv + u_dir * float(i)).rgb * w[i];
        c += texture(u_src, v_uv - u_dir * float(i)).rgb * w[i];
    }
    f = vec4(c, 1.0);
}
"""

COMP_FS = """#version 330
in vec2 v_uv; uniform sampler2D u_scene; uniform sampler2D u_bloom; uniform vec2 u_res;
uniform vec3 u_bgs; uniform vec4 u_player; uniform float u_bloomk; out vec4 f;
float hash(vec2 p){ return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
void main(){
    vec3 c = texture(u_scene, v_uv).rgb + texture(u_bloom, v_uv).rgb * u_bloomk;
    c = 1.0 - exp(-c * 1.55);
    c = pow(c, vec3(1.0 / 2.2));
    float aspect = u_res.x / u_res.y;
    float d = length((v_uv - vec2(0.5, 0.52)) * vec2(aspect, 1.0));
    c *= mix(1.0, 0.70, smoothstep(0.45, 1.15, d));
    float yft = 1.0 - v_uv.y;
    float mb = smoothstep(0.82, 0.965, yft) * 0.88;
    vec2 px = vec2(v_uv.x, yft) * u_res;
    vec2 q = abs(px - (u_player.xy + u_player.zw * 0.5)) - u_player.zw * 0.5;
    float sd = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0);
    float mp = (1.0 - smoothstep(0.0, u_res.y * 0.06, sd)) * 0.80;
    c = mix(c, u_bgs, max(mb, mp));
    c += (hash(gl_FragCoord.xy) - 0.5) / 255.0;
    f = vec4(c, 1.0);
}
"""


# ------------------------------------------------------------------ renderer
def mat_bytes(M):
    return np.ascontiguousarray(np.asarray(M, np.float32).T).tobytes()


def setu(prog, name, value):
    u = prog.get(name, None)
    if u is None:
        return
    if isinstance(value, np.ndarray) and value.ndim == 2:
        u.write(mat_bytes(value))
    else:
        u.value = value


class Renderer:
    def __init__(self, ctx, scene, size):
        import moderngl
        self.mgl = moderngl
        self.ctx = ctx
        self.scene = scene
        p = ctx.program
        self.p_glyph = p(vertex_shader=GLYPH_VS, fragment_shader=GLYPH_FS)
        self.p_under = p(vertex_shader=UNDER_VS, fragment_shader=UNDER_FS)
        self.p_bf = p(vertex_shader=BF_VS, fragment_shader=BF_FS)
        self.p_bfm = p(vertex_shader=BFM_VS, fragment_shader=BFM_FS)
        self.p_trail = p(vertex_shader=TRAIL_VS, fragment_shader=ADD_FS)
        self.p_ov = p(vertex_shader=OV_VS, fragment_shader=OV_FS)
        self.p_bg = p(vertex_shader=FS_QUAD_VS, fragment_shader=BGND_FS)
        self.p_bright = p(vertex_shader=FS_QUAD_VS, fragment_shader=BRIGHT_FS)
        self.p_blur = p(vertex_shader=FS_QUAD_VS, fragment_shader=BLUR_FS)
        self.p_comp = p(vertex_shader=FS_QUAD_VS, fragment_shader=COMP_FS)
        img = make_glyph_atlas()
        self.atlas = ctx.texture(img.size, 1, img.tobytes())
        self.atlas.build_mipmaps()
        self.atlas.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.atlas.anisotropy = 8.0
        self.atlas_px = img.size
        grid = (float(ATLAS_COLS), float(ATLAS_ROWS))
        for pr in (self.p_glyph, self.p_bf, self.p_trail):
            setu(pr, "u_grid", grid)
        self.vbo = ctx.buffer(scene.data.tobytes())
        self.ibo = ctx.buffer(scene.tris.tobytes())
        self.n = len(scene.data)
        self.vao_glyph = ctx.vertex_array(self.p_glyph, [(self.vbo, FMT + " /i", *NAMES)], skip_errors=True)
        self.vao_under = ctx.vertex_array(self.p_under, [(self.vbo, FMT, *NAMES)], index_buffer=self.ibo,
                                          index_element_size=4, skip_errors=True)
        self.bvbo = ctx.buffer(scene.bfly.tobytes())
        self.vao_bf = ctx.vertex_array(self.p_bf, [(self.bvbo, "3f 1f 3f 3f 3f 3f 3f 1f 2f 1f 3f 1f 1f 1f 1x4 /i",
                                                    "a_lp", "a_part", "a_ln", "a_lt", "a_lb", "a_cd", "a_cv", "a_glyph",
                                                    "a_size", "a_tform", "a_start", "a_seed", "a_reveal", "a_bill")],
                                       skip_errors=True)
        self.bmvbo = ctx.buffer(scene.bmesh.tobytes())
        self.bmibo = ctx.buffer(scene.btris.tobytes())
        self.vao_bfm = ctx.vertex_array(self.p_bfm, [(self.bmvbo, "3f 1f 3f 3f 3f 1f", "a_lp", "a_part", "a_ln", "a_cd",
                                                      "a_cv", "a_tform")], index_buffer=self.bmibo,
                                        index_element_size=4, skip_errors=True)
        self.tvbo = ctx.buffer(scene.trail.tobytes())
        self.vao_trail = ctx.vertex_array(self.p_trail, [(self.tvbo, "3f 3f 1f 1f 1f 1f /i", "a_p", "a_v", "a_t",
                                                          "a_glyph", "a_sz", "a_seed")], skip_errors=True)
        quad = np.array([-1, -1, 1, -1, -1, 1, 1, 1], np.float32)
        self.qbuf = ctx.buffer(quad.tobytes())
        self.vao_q = {}
        for name, pr in (("bg", self.p_bg), ("bright", self.p_bright), ("blur", self.p_blur), ("comp", self.p_comp)):
            self.vao_q[name] = ctx.vertex_array(pr, [(self.qbuf, "2f", "a_p")])
        self.ovbuf = ctx.buffer(reserve=16 * 4 * 20000, dynamic=True)
        self.vao_ov = ctx.vertex_array(self.p_ov, [(self.ovbuf, "4f 4f 4f 4f /i", "a_rect", "a_uv", "a_col", "a_anim")])
        self.album = album_cells()
        self.size = None
        self.resize(size)

    # ----- size dependent resources
    def resize(self, size):
        W, H = max(64, int(size[0])), max(64, int(size[1]))
        if self.size == (W, H):
            return
        self.size = (W, H)
        mgl, ctx = self.mgl, self.ctx
        for attr in ("fbo_ms", "fbo_res", "fbo_b1", "fbo_b2", "rb_c", "rb_d", "t_res", "t_b1", "t_b2",
                     "t_small", "t_big", "t_sig", "t_small_blur", "t_big_blur", "t_sig_blur"):
            o = getattr(self, attr, None)
            if o is not None:
                o.release()
        samples = min(2 if LITE else 4, ctx.max_samples)
        self.rb_c = ctx.renderbuffer((W, H), 4, samples=samples, dtype="f2")
        self.rb_d = ctx.depth_renderbuffer((W, H), samples=samples)
        self.fbo_ms = ctx.framebuffer([self.rb_c], self.rb_d)
        self.t_res = ctx.texture((W, H), 4, dtype="f2")
        self.t_res.filter = (mgl.LINEAR, mgl.LINEAR)
        self.fbo_res = ctx.framebuffer([self.t_res])
        bw, bh = max(1, W // 4), max(1, H // 4)
        self.t_b1 = ctx.texture((bw, bh), 4, dtype="f2")
        self.t_b2 = ctx.texture((bw, bh), 4, dtype="f2")
        for tx in (self.t_b1, self.t_b2):
            tx.filter = (mgl.LINEAR, mgl.LINEAR)
            tx.repeat_x = tx.repeat_y = False
        self.fbo_b1 = ctx.framebuffer([self.t_b1])
        self.fbo_b2 = ctx.framebuffer([self.t_b2])
        # interface fonts (sizes follow the window height; 15 px at 1080p like the reference)
        self.f_small = UIFont(max(12, round(15 * H / 1080)), True)
        self.f_big = UIFont(max(18, round(0.040 * H)), False)
        self.f_sig = UIFont(max(14, round(0.025 * H)), False)

        def tex(img, nearest):
            t = ctx.texture(img.size, 1, img.tobytes())
            t.filter = (mgl.NEAREST, mgl.NEAREST) if nearest else (mgl.LINEAR, mgl.LINEAR)
            return t

        self.t_small = tex(self.f_small.img, True)
        self.t_small_blur = tex(self.f_small.blur, False)
        self.t_big = tex(self.f_big.img, False)
        self.t_big_blur = tex(self.f_big.blur, False)
        self.t_sig = tex(self.f_sig.img, False)
        self.t_sig_blur = tex(self.f_sig.blur, False)
        # layout
        self.m = round(0.034 * H)
        self.S = round(0.185 * H)
        self.stars = self.make_stars(W, H)
        self.album_inst = self.make_album()

    def glyph_uv(self, ch):
        i = max(0, min(95, ord(ch) - 32))
        x, y = i % ATLAS_COLS, i // ATLAS_COLS
        return (x / ATLAS_COLS, y / ATLAS_ROWS, (x + 1) / ATLAS_COLS, (y + 1) / ATLAS_ROWS)

    def make_stars(self, W, H):
        rng = np.random.default_rng(5)
        rows = []
        tints = [lin(srgb(h)) for h in ("#FFF4E6", "#FFD9E2", "#CFE0FF", "#F3E2C0")]
        n = int(380 * W * H / (1920 * 1080)) + 60
        for _ in range(n):
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            r = rng.random()
            ch = "." if r < 0.72 else ("+" if r < 0.92 else "*")
            s = rng.uniform(0.006, 0.011) * H * (1.0 if ch == "." else 0.75)
            c = tints[int(rng.integers(0, 4))] * rng.uniform(0.10, 0.55)
            u = self.glyph_uv(ch)
            rows.append([x - s * 0.4, y - s * 0.5, s * 0.8, s, *u, *c, 1.0, rng.uniform(0.0, 1.5), 2.0,
                         rng.uniform(0.3, 1.8), rng.uniform(0, 6.28)])
        for _ in range(12):  # rare soft four-point sparkles
            x, y = rng.uniform(0, W), rng.uniform(0, H)
            s = rng.uniform(0.012, 0.020) * H
            c = tints[int(rng.integers(0, 4))] * 0.55
            rows.append([x - s, y - s, 2 * s, 2 * s, 0, 0, 0, 0, *c, 1.0, 1.0, 3.0, rng.uniform(0.15, 0.35),
                         rng.uniform(0, 6.28)])
        return np.array(rows, np.float32)

    def make_album(self):
        chars, col, bright, t0, lum = self.album
        n = chars.shape[0]
        S, m = self.S, self.m
        cs = S / n
        rows = []
        for i in range(n):
            for j in range(n):
                x, y = m + j * cs, m + i * cs
                bg = np.clip(col[i, j] * 0.42 + 0.004, 0, 1)
                rows.append([x, y, cs + 0.6, cs + 0.6, 0, 0, 0, 0, *bg, 1.0, t0[i, j], 1.0, 0, 0])
                u = self.glyph_uv(chars[i, j])
                fg = np.clip(bright[i, j] * 1.7 + 0.03, 0, 1)
                rows.append([x - cs * 0.15, y - cs * 0.12, cs * 1.3, cs * 1.3, *u, *fg, 1.0, t0[i, j] + 0.05, 0.0, 0, 0])
        return np.array(rows, np.float32)

    # ----- overlay helpers
    def text_rows(self, font, s, x, y, rgb, alphas, kind_t0=-10.0):
        rows = []
        adv = round(font.adv) if font.binary else font.adv
        for i, ch in enumerate(s):
            a = alphas[i] if hasattr(alphas, "__len__") else alphas
            if ch == " " or a <= 0:
                continue
            u = font.uv(ch)
            cx = x + i * adv - font.pad
            cy = y - font.pad
            if font.binary:
                cx, cy = round(cx), round(cy)
            c = rgb[i] if np.ndim(rgb) == 2 else rgb
            rows.append([cx, cy, font.cw, font.ch, *u, *c, a, kind_t0, 0.0, 0, 0])
        return rows

    def draw_ov(self, rows, tex, additive=False):
        if rows is None or len(rows) == 0:
            return
        arr = np.asarray(rows, np.float32)
        ctx, mgl = self.ctx, self.mgl
        for s in range(0, len(arr), 20000):
            chunk = arr[s:s + 20000]
            self.ovbuf.write(chunk.tobytes())
            tex.use(0)
            setu(self.p_ov, "u_tex", 0)
            ctx.enable(mgl.BLEND)
            ctx.blend_func = (mgl.SRC_ALPHA, mgl.ONE) if additive else (mgl.SRC_ALPHA, mgl.ONE_MINUS_SRC_ALPHA)
            self.vao_ov.render(mgl.TRIANGLE_STRIP, vertices=4, instances=len(chunk))

    # ----- frame
    def render(self, t, audio, bars, target, paused=False):
        ctx, mgl, sc = self.ctx, self.mgl, self.scene
        W, H = self.size
        aspect = W / H
        eye, V, P = camera(t, aspect)
        VP = P @ V
        rot = roty(float(theta(t)))
        bg_lin = [lin(srgb(h)) for h in BG]
        fog = (np.linalg.norm(eye) - 0.4, np.linalg.norm(eye) + 1.6)
        bpos, bm, flaps = bfly_state(sc, t, eye)

        self.fbo_ms.use()
        ctx.viewport = (0, 0, W, H)
        self.fbo_ms.clear(*bg_lin[0], 1.0, depth=1.0)
        ctx.disable(mgl.DEPTH_TEST)
        ctx.disable(mgl.BLEND)
        setu(self.p_bg, "u_c0", tuple(bg_lin[0]))
        setu(self.p_bg, "u_c1", tuple(bg_lin[1]))
        setu(self.p_bg, "u_c2", tuple(bg_lin[2] * 1.15))
        setu(self.p_bg, "u_aspect", aspect)
        self.vao_q["bg"].render(mgl.TRIANGLE_STRIP)
        # stars
        setu(self.p_ov, "u_res", (float(W), float(H)))
        setu(self.p_ov, "u_time", float(t))
        self.draw_ov(self.stars, self.atlas, additive=True)
        ctx.disable(mgl.BLEND)
        # bouquet
        ctx.enable(mgl.DEPTH_TEST)
        for pr in (self.p_glyph, self.p_under):
            setu(pr, "u_vp", VP)
            setu(pr, "u_view", V)
            setu(pr, "u_cam", tuple(eye))
            setu(pr, "u_time", float(t))
            setu(pr, "u_rot", rot)
            setu(pr, "u_fog", fog)
            setu(pr, "u_bg", tuple(bg_lin[1]))
        setu(self.p_under, "u_under", 0.30)
        self.vao_under.render(mgl.TRIANGLES)
        self.atlas.use(0)
        setu(self.p_glyph, "u_atlas", 0)
        setu(self.p_glyph, "u_pass", 0)
        ctx.enable_direct(0x809E)  # GL_SAMPLE_ALPHA_TO_COVERAGE
        self.vao_glyph.render(mgl.TRIANGLE_STRIP, vertices=4, instances=self.n)
        # butterfly
        for pr in (self.p_bf, self.p_bfm):
            setu(pr, "u_vp", VP)
            setu(pr, "u_view", V)
            setu(pr, "u_cam", tuple(eye))
            setu(pr, "u_time", float(t))
            setu(pr, "u_bpos", tuple(bpos))
            setu(pr, "u_bm", bm)
            setu(pr, "u_bs", BF_SCALE)
            setu(pr, "u_flap", tuple(float(f) for f in flaps))
            setu(pr, "u_fog", fog)
            setu(pr, "u_bg", tuple(bg_lin[1]))
        setu(self.p_bf, "u_atlas", 0)
        self.vao_bf.render(mgl.TRIANGLE_STRIP, vertices=4, instances=len(sc.bfly))
        ctx.disable_direct(0x809E)
        self.vao_bfm.render(mgl.TRIANGLES)
        # glowing particles in flight (additive, depth-tested, no depth writes)
        ctx.enable(mgl.BLEND)
        ctx.blend_func = (mgl.ONE, mgl.ONE)
        self.fbo_ms.depth_mask = False
        if t < 12.5:
            setu(self.p_glyph, "u_pass", 1)
            self.vao_glyph.render(mgl.TRIANGLE_STRIP, vertices=4, instances=self.n)
        if 1.8 < t < 13.6:
            setu(self.p_trail, "u_vp", VP)
            setu(self.p_trail, "u_view", V)
            setu(self.p_trail, "u_time", float(t))
            setu(self.p_trail, "u_atlas", 0)
            self.vao_trail.render(mgl.TRIANGLE_STRIP, vertices=4, instances=len(sc.trail))
        self.fbo_ms.depth_mask = True
        ctx.disable(mgl.BLEND)
        ctx.disable(mgl.DEPTH_TEST)
        # resolve + bloom
        ctx.copy_framebuffer(self.fbo_res, self.fbo_ms)
        bw, bh = self.t_b1.size
        self.fbo_b1.use()
        ctx.viewport = (0, 0, bw, bh)
        self.t_res.use(0)
        setu(self.p_bright, "u_src", 0)
        setu(self.p_bright, "u_texel", (1.0 / W, 1.0 / H))
        self.vao_q["bright"].render(mgl.TRIANGLE_STRIP)
        for _ in range(2):
            self.fbo_b2.use()
            self.t_b1.use(0)
            setu(self.p_blur, "u_src", 0)
            setu(self.p_blur, "u_dir", (1.5 / bw, 0.0))
            self.vao_q["blur"].render(mgl.TRIANGLE_STRIP)
            self.fbo_b1.use()
            self.t_b2.use(0)
            setu(self.p_blur, "u_dir", (0.0, 1.5 / bh))
            self.vao_q["blur"].render(mgl.TRIANGLE_STRIP)
        target.use()
        ctx.viewport = (0, 0, W, H)
        self.t_res.use(0)
        self.t_b1.use(1)
        setu(self.p_comp, "u_scene", 0)
        setu(self.p_comp, "u_bloom", 1)
        setu(self.p_comp, "u_res", (float(W), float(H)))
        setu(self.p_comp, "u_bgs", tuple(srgb(BG[1])))
        setu(self.p_comp, "u_bloomk", 0.22)
        m, S = self.m, self.S
        setu(self.p_comp, "u_player", (float(m), float(m), float(S), float(S + 0.13 * H)))
        self.vao_q["comp"].render(mgl.TRIANGLE_STRIP)
        self.draw_ui(t, audio, bars, paused)

    def draw_ui(self, t, audio, bars, paused):
        W, H = self.size
        m, S = self.m, self.S
        setu(self.p_ov, "u_res", (float(W), float(H)))
        setu(self.p_ov, "u_time", float(t))
        # album artwork, generated from the centre outwards
        self.draw_ov(self.album_inst, self.atlas)
        # waveform: 48 mirrored bars of '|' characters, flat '-' line when quiet
        y0 = m + S + round(0.016 * H)
        wh = round(0.034 * H)
        cy = y0 + wh / 2
        nbar = 48
        pitch = S / nbar
        up = self.glyph_uv("|")
        um = self.glyph_uv("-")
        rows = []
        al_ui = float(smooth(0.3, 1.2, t))
        tile = max(4.0, wh * 0.16)
        for j in range(nbar):
            b = bars[int(abs(j - (nbar - 1) / 2))] if bars is not None else 0.0
            hh = float(b) * wh / 2
            x = m + j * pitch
            q = float(smooth(1.0, 3.0, hh))
            dash = 1 - q
            if dash > 0:
                rows.append([x - pitch * 0.35, cy - tile * 0.5, pitch * 1.7, tile, *um, *MINT, 0.85 * dash * al_ui,
                             -10, 0, 0, 0])
            if q > 0:
                k = 0
                yy = 0.0
                while yy < hh and k < 40:
                    frac = min(1.0, (hh - yy) / tile)
                    for sgn in (-1, 1):
                        ty = cy + sgn * (yy + tile / 2) - tile / 2
                        rows.append([x - tile * 0.30, ty, tile * 0.8, tile, *up, *np.minimum(MINT * 1.15, 1),
                                     q * frac * al_ui, -10, 0, 0, 0])
                    yy += tile * 0.8
                    k += 1
        self.draw_ov(rows, self.atlas)
        # track name + timer, same 1-px typewriter face as the reference
        fs = self.f_small
        ty = y0 + wh + round(0.012 * H)
        rows = self.text_rows(fs, "Conspiracy", m, ty, MINT, al_ui)
        mt = audio.music_time(t)
        if mt is None:
            line = "Generating..."
            a = al_ui * (0.75 + 0.25 * math.sin(t * 3.0))
        else:
            sec = int(min(CLIP, max(0.0, mt)) + 1e-6)
            line = f"0:{sec:02d} / 0:13"
            a = 1.0
        rows += self.text_rows(fs, line, m, ty + fs.ch - 2 * fs.pad + 3, MINT, a)
        self.draw_ov(rows, self.t_small)
        # greeting (typewriter) and signature
        fb = self.f_big
        gl = len(GREETING)
        rng = np.random.default_rng(42)
        gaps = 0.08 + 0.04 * rng.random(gl)
        times = T_TYPE + np.concatenate([[0], np.cumsum(gaps[:-1])])
        alphas = np.clip((t - times) / 0.045, 0, 1)
        gw = fb.adv * gl
        gx = (W - gw) / 2
        gy = H - round(0.085 * H) - fb.asc
        done = times[-1] + 0.05
        cols = []
        for i in range(gl):
            hl = 0.0
            if t > done + 0.8:
                pos = ((t - done - 0.8) / 5.5 % 1.0) * (gl + 8) - 4
                hl = 0.22 * math.exp(-((i - pos) / 1.6) ** 2)
            cols.append(np.minimum(PINK * (1 + hl) + hl * 0.1, 1.0))
        if t >= T_TYPE:
            shadow = self.text_rows(fb, GREETING, gx, gy + 2, np.array([0.01, 0.015, 0.03]), alphas * 0.85)
            self.draw_ov(shadow, self.t_big_blur)
            self.draw_ov(self.text_rows(fb, GREETING, gx, gy, np.array(cols), alphas), self.t_big)
            glow = self.text_rows(fb, GREETING, gx, gy, PINK * 0.6, alphas * 0.22)
            self.draw_ov(glow, self.t_big_blur, additive=True)
        fsg = self.f_sig
        st = done + 0.9 + np.arange(len(SIGNATURE)) * 0.11
        sa = np.clip((t - st) / 0.05, 0, 1)
        if t >= st[0]:
            sx = W - m * 1.6 - fsg.adv * len(SIGNATURE)
            sy = H - m * 1.5 - fsg.asc
            self.draw_ov(self.text_rows(fsg, SIGNATURE, sx, sy + 1, np.array([0.01, 0.015, 0.03]), sa * 0.8),
                         self.t_sig_blur)
            self.draw_ov(self.text_rows(fsg, SIGNATURE, sx, sy, PINK_SOFT, sa), self.t_sig)
        if paused:
            self.draw_ov(self.text_rows(fs, "paused", W - m - fs.adv * 6, m, MINT * 0.8, 0.6), self.t_small)


# ------------------------------------------------------------------ app
def enable_dpi_awareness():
    if os.name != "nt":
        return
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def run_app(args):
    enable_dpi_awareness()
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame
    import moderngl
    pygame.mixer.pre_init(44100, -16, 2, 1024)
    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    info = pygame.display.Info()
    dw, dh = info.current_w, info.current_h
    size = (int(dw * 0.8), int(dh * 0.8))
    flags = pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE
    pygame.display.set_mode(size, flags, vsync=1)
    pygame.display.set_caption("Happy Birthday Ruby!")
    ctx = moderngl.create_context()
    ctx.clear(*srgb(BG[1]), 1.0)
    pygame.display.flip()
    win = None
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            win = pygame.Window.from_display_module()
    except Exception:
        pass
    fullscreen = False

    def set_full(on):
        nonlocal fullscreen
        try:
            if win is not None:
                win.set_fullscreen(True) if on else win.set_windowed()
            else:
                pygame.display.toggle_fullscreen()
            fullscreen = on
            pygame.mouse.set_visible(not on)
        except Exception as e:
            print("[display] fullscreen toggle failed:", e)

    scene = Scene()
    print(f"[scene] {len(scene.data):,} bouquet characters, {len(scene.bfly):,} butterfly characters, "
          f"built in {scene.build_time:.1f}s")
    audio = Audio()
    if not args.windowed:
        set_full(True)
    rend = Renderer(ctx, scene, pygame.display.get_window_size())
    t, paused, last = 0.0, False, time.perf_counter()
    frames, fps_t = 0, last
    running = True
    while running:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_SPACE:
                    audio.reset()
                    t = 0.0
                    if paused:
                        paused = False
                        pygame.mixer.unpause()
                elif ev.key == pygame.K_F11:
                    set_full(not fullscreen)
                elif ev.key == pygame.K_m:
                    audio.toggle_mute()
                elif ev.key == pygame.K_p:
                    paused = not paused
                    pygame.mixer.pause() if paused else pygame.mixer.unpause()
        now = time.perf_counter()
        dt = min(now - last, 0.1)
        last = now
        if not paused:
            t += dt
        rend.resize(pygame.display.get_window_size())
        audio.update(t)
        bars = audio.bars(t, 0.0 if paused else dt)
        rend.render(t, audio, bars, ctx.screen, paused)
        pygame.display.flip()
        frames += 1
        if args.autoquit and t > args.autoquit:
            running = False
        if args.fps and now - fps_t > 2:
            print(f"[fps] {frames / (now - fps_t):.1f}")
            frames, fps_t = 0, now
    audio.reset()
    pygame.mixer.quit()
    pygame.quit()


def offscreen(args):
    import moderngl
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    import pygame
    pygame.mixer.init(44100, -16, 2, 1024)
    W, H = (int(v) for v in args.size.lower().split("x"))
    ctx = moderngl.create_standalone_context(require=330)
    scene = Scene()
    print(f"[scene] {len(scene.data):,} bouquet characters, {len(scene.bfly):,} butterfly, "
          f"built in {scene.build_time:.1f}s")
    audio = Audio(use_mixer=False)
    rend = Renderer(ctx, scene, (W, H))
    tex = ctx.texture((W, H), 3)
    out = ctx.framebuffer([tex])
    fps = args.fps_out
    if args.render:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        total = args.seconds
        wav = os.path.splitext(args.render)[0] + "_audio.wav"
        with wave.open(wav, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(audio.sr)
            w.writeframes(audio.wav_track(total).tobytes())
        cmd = [ff, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
               "-i", wav, "-vf", "vflip", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium",
               "-c:a", "aac", "-b:a", "192k", "-shortest", args.render]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        nfr = int(total * fps)
        t0 = time.perf_counter()
        for i in range(nfr):
            t = i / fps
            audio.update(t)
            audio.started_at = T_MUSIC if t >= T_MUSIC else None
            bars = audio.bars(t, 1 / fps)
            rend.render(t, audio, bars, out)
            proc.stdin.write(out.read(components=3))
            if i % (fps * 2) == 0:
                print(f"[render] {t:5.1f}s  ({(time.perf_counter() - t0):.0f}s elapsed)")
        proc.stdin.close()
        proc.wait()
        os.remove(wav)
        print("[render] wrote", args.render)
    if args.snap:
        times = sorted(float(s) for s in args.snap.split(","))
        os.makedirs(args.out, exist_ok=True)
        t = 0.0
        step = 1 / 60
        for ts in times:
            while t + step <= ts:
                t += step
                audio.started_at = T_MUSIC if t >= T_MUSIC else None
                audio.bars(t, step)
            t = ts
            audio.started_at = T_MUSIC if t >= T_MUSIC else None
            bars = audio.bars(t, step)
            t1 = time.perf_counter()
            rend.render(t, audio, bars, out)
            ctx.finish()
            img = Image.frombytes("RGB", (W, H), out.read(components=3)).transpose(Image.FLIP_TOP_BOTTOM)
            fn = os.path.join(args.out, f"frame_{ts:06.2f}.png")
            img.save(fn)
            print(f"[snap] {fn}  ({(time.perf_counter() - t1) * 1000:.0f} ms)")


def main():
    ap = argparse.ArgumentParser(description="Happy Birthday Ruby - procedural character bouquet")
    ap.add_argument("--windowed", action="store_true", help="start in a window instead of fullscreen")
    ap.add_argument("--fps", action="store_true", help="print frame rate to the console")
    ap.add_argument("--lite", action="store_true", help="fewer, larger characters for slower laptops")
    ap.add_argument("--autoquit", type=float, default=0.0, help=argparse.SUPPRESS)
    ap.add_argument("--snap", help="comma separated times to save as PNG (offscreen)")
    ap.add_argument("--out", default=os.path.join(HERE, "frames"))
    ap.add_argument("--render", help="render an MP4 to this path (offscreen, needs imageio-ffmpeg)")
    ap.add_argument("--seconds", type=float, default=34.0)
    ap.add_argument("--fps-out", type=int, default=60)
    ap.add_argument("--size", default="1920x1080")
    args = ap.parse_args()
    os.chdir(HERE)
    if args.snap or args.render:
        offscreen(args)
    else:
        run_app(args)


if __name__ == "__main__":
    main()
