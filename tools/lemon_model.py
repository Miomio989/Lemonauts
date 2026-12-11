"""Lemon colonist: rigged procedural high-density mesh + pose library (walk / idle / dance / eat / work / sleep)."""
import math
import numpy as np
from mbse3d import *

R0 = 0.29        # lemon radius
Z0 = 0.17        # body bottom (above ground)
HB = 0.66        # body height
SCALE = 1.3
TOP = Z0 + HB

def body_radius(z):
    t = np.clip((z - Z0) / HB, 0, 1)
    return R0 * np.sin(np.pi * t) ** 0.9

def smooth_peak(x):
    return np.where((x > 0) & (x < 1), np.sin(np.pi * np.clip(x, 0, 1)) ** 0.6, 0)

# ----------------------------------------------------------------------------- face painting
def _ell(a, z, ca, cz, rx, rz):
    return ((a - ca) / rx) ** 2 + ((z - cz) / rz) ** 2

def paint_face(base, L, expr):
    a = np.arctan2(L[..., 1], L[..., 0]) * 0.30; z = L[..., 2]; front = (L[..., 0] > 0.02) & (np.abs(a) < 0.33)
    out = base.copy(); spec = np.zeros(z.shape)
    zf = Z0 + 0.52 * HB; ez = zf + 0.040; ea = 0.100; rx, rz = 0.056, 0.074
    def blend(col, m, k=1.0):
        nonlocal out
        m = np.clip(m, 0, 1)[..., None] * k * front[..., None]; out = out * (1 - m) + np.asarray(col) * m
    # blush
    for s in (-1, 1):
        g = np.exp(-_ell(a, z, s * 0.155, zf - 0.035, 0.050, 0.030) * 1.6)
        blend((1.0, 0.50, 0.38), g, 0.62)
    for s in (-1, 1):
        if expr in ('arcs', 'chew', 'sleep'):
            u = (a - s * ea) / (rx * 1.15)
            if expr == 'sleep': curve = ez - 0.30 * rz * (1 - u ** 2)
            else: curve = ez - 0.10 * rz + 0.62 * rz * (1 - u ** 2)
            band = (1 - smoothstep(0.0075, 0.0125, np.abs(z - curve))) * (np.abs(u) < 1)
            blend((0.20, 0.08, 0.03), band)
        else:
            e = _ell(a, z, s * ea, ez, rx, rz)
            blend((0.18, 0.08, 0.04), 1 - smoothstep(0.94, 1.0, e))
            iris = 1 - smoothstep(0.62, 0.7, _ell(a, z, s * ea, ez - 0.004, rx * 0.86, rz * 0.88))
            zz = np.clip((z - (ez - rz)) / (2 * rz), 0, 1)
            icol = np.stack([0.30 + 0.35 * (1 - zz), 0.13 + 0.17 * (1 - zz), 0.05 + 0.04 * (1 - zz)], -1)
            m = iris[..., None] * front[..., None]; out = out * (1 - m) + icol * m
            pup = 1 - smoothstep(0.30, 0.38, _ell(a, z, s * ea, ez - 0.006, rx * 0.86, rz * 0.88))
            blend((0.03, 0.015, 0.01), pup)
            hl = 1 - smoothstep(0.55, 0.65, _ell(a, z, s * ea - 0.30 * rx * 0.6 * s * 0 - 0.012, ez + 0.026, rx * 0.34, rz * 0.27))
            blend((1.0, 1.0, 1.0), hl)
            hl2 = 1 - smoothstep(0.5, 0.7, _ell(a, z, s * ea + 0.014, ez - 0.026, rx * 0.17, rz * 0.13))
            blend((1.0, 0.96, 0.9), hl2, 0.9)
            spec = np.maximum(spec, (1 - smoothstep(0.9, 1.0, e)) * front)
    # mouth
    mz = zf - 0.050
    if expr in ('happy', 'open', 'arcs'):
        w = 0.058 if expr != 'happy' else 0.050; h = 0.052 if expr != 'happy' else 0.034
        u = np.clip(a / w, -1, 1); lower = mz - h * (1 - u ** 2) ** 0.85
        m = (z < mz) & (z > lower) & (np.abs(a) < w)
        edge = smoothstep(0.0, 0.006, np.minimum(mz - z, z - lower))
        mm = m * edge
        inner = np.stack([0.50, 0.05, 0.08] * 1 if False else [np.full(z.shape, 0.50), np.full(z.shape, 0.05), np.full(z.shape, 0.09)], -1)
        tg = np.clip(1 - (z - lower) / (h * 0.55 + 1e-6), 0, 1) ** 1.5
        inner = inner * (1 - tg[..., None] * 0.7) + np.array([0.96, 0.42, 0.46]) * (tg[..., None] * 0.7)
        mk = (mm * front)[..., None]; out = out * (1 - mk) + inner * mk
        lipt = (1 - smoothstep(0.0, 0.006, np.abs(z - mz))) * (np.abs(a) < w) * front
        blend((0.25, 0.04, 0.05), lipt, 0.6)
        if expr == 'open':
            teeth = (z < mz) & (z > mz - 0.013) & (np.abs(a) < w * 0.7); blend((1, 0.98, 0.94), teeth * 0.95)
    elif expr == 'chew':
        u = np.clip(a / 0.03, -1, 1); cur = mz - 0.006 - 0.012 * (1 - u ** 2)
        band = (1 - smoothstep(0.004, 0.009, np.abs(z - cur))) * (np.abs(a) < 0.03); blend((0.25, 0.05, 0.05), band)
    else:  # sleep: tiny relaxed smile
        u = np.clip(a / 0.025, -1, 1); cur = mz - 0.010 * (1 - u ** 2)
        band = (1 - smoothstep(0.003, 0.008, np.abs(z - cur))) * (np.abs(a) < 0.025); blend((0.30, 0.06, 0.06), band)
    return out, spec

# ----------------------------------------------------------------------------- body parts
_cache = {}

def peel_color(L, uv, tint=(0.99, 0.83, 0.10)):
    z = L[..., 2]; t = np.clip((z - Z0) / HB, 0, 1)[..., None]
    base = np.array(tint) * (1 - 0.0 * t)
    low = np.array([0.88, 0.86, 0.16]); high = np.array([1.0, 0.76, 0.08])
    c = base + (low - base) * np.clip(1 - t * 2.4, 0, 1) * 0.55 + (high - base) * np.clip((t - 0.7) * 3, 0, 1) * 0.5
    mott = fbm(L * 5.5, 3, 2)[..., None]; c = c * (0.93 + 0.14 * mott)
    pores = smoothstep(0.60, 0.72, noise3(L * 62, 5))[..., None]
    c = c * (1 - 0.10 * pores) + np.array([0.9, 0.55, 0.0]) * 0.05 * pores
    # painterly brush streaks wrapped around the body
    ang = np.arctan2(L[..., 1], L[..., 0])
    st = noise3(np.stack([ang * 5.0, z * 22.0, ang * 0], -1), 9)[..., None]
    c = c * (0.965 + 0.07 * st)
    return c

def make_body(expr):
    key = ('body', expr)
    if key in _cache: return _cache[key]
    nv, nu = 330, 440
    tt = (1 - np.cos(np.linspace(0, np.pi, nv))) / 2
    nub = 0.070 * smooth_peak((tt - 0.87) / 0.13) + 0.020 * smooth_peak((0.075 - tt) / 0.075 if False else (tt) / 0.075)
    r = R0 * np.sin(np.pi * tt) ** 0.9 * (1 + 0.035 * np.sin(np.pi * tt * 2)) + nub
    z = Z0 + HB * tt
    s = lathe(r, z, nu)
    s.color(lambda L, uv: paint_face(peel_color(L, uv), L, expr)[0])
    spec_face = paint_face(np.zeros(s.L.shape), s.L, expr)[1]
    s.mat(spec=0.62 + 0.38 * spec_face, gloss=48 + 60 * spec_face, wrap=0.5, sss=0.4)
    s.bump(30.0, 0.10, 2, 1); s.bump(5.5, 0.05, 2, 4)
    _cache[key] = s; return s

def make_leaves(z=TOP - 0.01, n=3, lscale=1.0):
    key = ('leaves', n, round(z, 3), lscale)
    if key in _cache: return _cache[key]
    out = []
    spec = [(0.0, -0.75, 1.0), (2.3, -0.55, 0.85), (4.0, -0.9, 0.75)][:n]
    for i, (yaw, lift, k) in enumerate(spec):
        lf = leaf(0.23 * k * lscale, 0.082 * k * lscale, 0.7, nu=18, nv=60)
        def col(L, uv):
            t = uv[..., 1:2]; u = uv[..., 0:1]
            base = np.array([0.23, 0.50, 0.08]) * (1 - t) + np.array([0.58, 0.82, 0.20]) * t
            mid = np.exp(-((u - 0.5) / 0.035) ** 2); vein = np.clip(np.sin((np.abs(u - 0.5) * 20 + t * 8)) , 0, 1) ** 8 * 0.5
            return np.clip(base + np.array([0.28, 0.28, 0.08]) * (mid + vein * 0.3), 0, 1)
        lf.color(col).mat(spec=0.45, gloss=45, wrap=0.6, sss=0.55).bump(40.0, 0.15, 2, 8)
        lf.xf(rot(0, lift, yaw), (0, 0, z)); out.append(lf)
    _cache[key] = out; return out

def make_belt():
    key = 'belt'
    if key in _cache: return _cache[key]
    zb = Z0 + 0.140; rb = float(body_radius(zb)) + 0.004
    th = np.linspace(0, 2 * np.pi, 160)
    path = np.stack([rb * np.cos(th), rb * np.sin(th), zb + 0.0 * th], -1)
    t = tube(path, 0.014, nu=22, nv=160, caps=False)
    t.color(lambda L, uv: np.array([0.45, 0.26, 0.11]) * (0.9 + 0.2 * fbm(L * 30, 2, 3)[..., None])).mat(spec=0.35, gloss=30, wrap=0.3).bump(60, 0.4, 2, 5)
    buckle = box_rounded((rb + 0.012, 0, zb), (0.028, 0.075, 0.060), e=0.25, nu=40, nv=32)
    buckle.color((0.95, 0.74, 0.20)).mat(spec=1.0, gloss=120, wrap=0.1)
    plate = box_rounded((rb + 0.026, 0, zb), (0.012, 0.040, 0.034), e=0.3, nu=32, nv=24)
    plate.color((0.45, 0.28, 0.10)).mat(spec=0.5, gloss=60, wrap=0.1)
    _cache[key] = [t, buckle, plate]; return _cache[key]

def make_backpack():
    key = 'pack'
    if key in _cache: return _cache[key]
    bp = box_rounded((-0.275, 0, Z0 + 0.30), (0.150, 0.230, 0.250), e=0.22, nu=64, nv=48)
    bp.color(lambda L, uv: np.array([0.50, 0.27, 0.11]) * (0.88 + 0.24 * fbm(L * 24, 2, 6)[..., None])).mat(spec=0.3, gloss=26, wrap=0.35).bump(46, 0.2, 2, 6)
    flap = box_rounded((-0.285, 0, Z0 + 0.375), (0.160, 0.240, 0.085), e=0.25, nu=48, nv=32)
    flap.color((0.60, 0.33, 0.13)).mat(spec=0.35, gloss=30, wrap=0.3).bump(46, 0.4, 2, 7)
    clasp = box_rounded((-0.368, 0, Z0 + 0.35), (0.020, 0.036, 0.045), e=0.3, nu=24, nv=20)
    clasp.color((0.95, 0.74, 0.20)).mat(spec=1.0, gloss=110)
    _cache[key] = [bp, flap, clasp]; return _cache[key]

def make_hat():
    key = 'hat'
    if key in _cache: return _cache[key]
    # explorer hat: soft dome crown + wide drooping brim, built as one closed lathe profile
    prof = [(0.0, 0.215), (0.07, 0.215), (0.185, 0.205), (0.275, 0.17), (0.335, 0.098), (0.352, 0.0)]  # (radius, z) outer top side from brim edge -> crown top
    rs, zs = [], []
    # brim outer top surface
    brim = [(0.345, 0.020), (0.325, 0.034), (0.28, 0.050), (0.23, 0.064), (0.19, 0.072)]
    crown = [(0.175, 0.080), (0.172, 0.120), (0.165, 0.150), (0.150, 0.176), (0.120, 0.196), (0.075, 0.208), (0.03, 0.213), (0.0, 0.214)]
    under = [(0.345, 0.012), (0.30, 0.020), (0.25, 0.034), (0.20, 0.046), (0.18, 0.050)]
    pts = list(reversed([(0.0, -0.01)] + under[::-1][::-1][:0]))
    # order: center bottom -> underside -> brim edge -> top of brim -> crown -> top center
    seq = [(0.0, 0.049)] + [(0.178, 0.049)] + under[::-1][::-1] if False else None
    outline = [(0.0, 0.049), (0.178, 0.049)] + list(reversed(under)) [:0]
    outline = [(0.0, 0.040), (0.17, 0.046), (0.21, 0.040), (0.26, 0.028), (0.31, 0.018), (0.346, 0.012), (0.352, 0.020)] + list(reversed(brim)) + crown
    P = np.array(outline); sp = cr_spline(np.column_stack([P[:, 0], P[:, 1], np.zeros(len(P))]), 260)
    r = np.maximum(sp[:, 0], 0); z = sp[:, 1]; r[0] = 0; r[-1] = 0
    h = lathe(r, z, 220)
    def col(L, uv):
        base = np.array([0.80, 0.62, 0.36]); r_ = np.hypot(L[..., 0], L[..., 1])[..., None]
        band = ((L[..., 2] > 0.078) & (L[..., 2] < 0.118) & (r_[..., 0] > 0.15))[..., None]
        wv = 0.88 + 0.24 * noise3(np.stack([np.arctan2(L[..., 1], L[..., 0]) * 22, L[..., 2] * 90 + r_[..., 0] * 70, L[..., 2] * 0], -1), 3)[..., None]
        c = base * wv
        return np.where(band, np.array([0.36, 0.22, 0.12]) * wv, c)
    h.color(col).mat(spec=0.18, gloss=14, wrap=0.5).bump(60, 0.18, 2, 11)
    _cache[key] = h; return h

def make_bandana():
    key = 'bandana'
    if key in _cache: return _cache[key]
    zb = Z0 + 0.545; rb = float(body_radius(zb)) + 0.008
    th = np.linspace(0, 2 * np.pi, 200); tilt = 0.10 * np.cos(th)
    path = np.stack([rb * np.cos(th), rb * np.sin(th), zb + tilt * 0.0 + 0.03 * np.cos(th)], -1)
    def col(L, uv):
        ang = np.arctan2(L[..., 1], L[..., 0]); dots = np.sin(ang * 26) * np.sin(L[..., 2] * 150) > 0.78
        c = np.array([0.82, 0.10, 0.10]) * (0.92 + 0.16 * fbm(L * 40, 2, 3)[..., None]); return np.where(dots[..., None], np.array([0.98, 0.93, 0.86]), c)
    band = tube(path, 0.020, nu=22, nv=200, caps=False).color(col).mat(spec=0.2, gloss=14, wrap=0.5).bump(80, 0.3, 2, 2)
    parts = [band]
    for k, (yy, rr) in enumerate(((0.035, -0.3), (-0.035, 0.3))):
        flap = param(lambda U, V, yy=yy, rr=rr: np.stack([-rb - 0.02 - 0.10 * V * 1.0 + 0.0 * U, yy + (U - 0.5) * 0.11 * (0.3 + V) + rr * V * 0.1, zb + 0.03 - 0.14 * V + 0.02 * np.sin(U * 6)], -1), 28, 40, two_sided=True)
        flap.color((0.80, 0.09, 0.09)).mat(spec=0.2, gloss=14, wrap=0.6)
        parts.append(flap)
    knot = ellipsoid((-rb - 0.012, 0, zb + 0.03), (0.034, 0.040, 0.030), 36, 28).color((0.72, 0.07, 0.07)).mat(spec=0.2, gloss=14)
    parts.append(knot)
    _cache[key] = parts; return parts

def make_goggles():
    key = 'goggles'
    if key in _cache: return _cache[key]
    parts = []; zg = Z0 + 0.535; rb = float(body_radius(zg))
    th = np.linspace(0, 2 * np.pi, 200)
    path = np.stack([(rb + 0.012) * np.cos(th), (rb + 0.012) * np.sin(th), zg + 0.02 * np.cos(th)], -1)
    strap = tube(path, 0.022, nu=20, nv=200, caps=False).color((0.30, 0.17, 0.09)).mat(spec=0.3, gloss=24, wrap=0.3).bump(70, 0.4, 2, 1)
    parts.append(strap)
    for s in (-1, 1):
        ang = s * 0.42; cx, cy = (rb + 0.014) * math.cos(ang), (rb + 0.014) * math.sin(ang)
        rg = tube(np.stack([0.058 * np.cos(np.linspace(0, 6.2832, 80)) * 0, 0.058 * np.cos(np.linspace(0, 6.2832, 80)), 0.058 * np.sin(np.linspace(0, 6.2832, 80))], -1), 0.014, nu=16, nv=80, caps=False)
        rg.color((0.95, 0.72, 0.25)).mat(spec=1.0, gloss=100, wrap=0.1)
        rg.xf(rotz(ang), (cx, cy, zg + 0.025)); parts.append(rg)
        lens = ellipsoid((0, 0, 0), (0.014, 0.052, 0.052), 40, 32).color((0.55, 0.88, 0.95)).mat(spec=1.0, gloss=140, wrap=0.2, alpha=0.62)
        lens.xf(rotz(ang), (cx + 0.003 * math.cos(ang), cy + 0.003 * math.sin(ang), zg + 0.025)); parts.append(lens)
    _cache[key] = parts; return parts

# ----------------------------------------------------------------------------- limbs
def glove(pos, d, thumb_side=1, size=1.0):
    d = unit(d); a = np.array([0, 0, 1.0]); v = np.cross(a, d); c = float(a @ d)
    if np.linalg.norm(v) < 1e-6: Rm = np.eye(3) if c > 0 else rotx(np.pi)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); Rm = np.eye(3) + vx + vx @ vx * (1 / (1 + c))
    hand = ellipsoid((0, 0, 0.0), (0.052 * size, 0.046 * size, 0.056 * size), 44, 34)
    hand.color(lambda L, uv: np.array([0.98, 0.98, 1.0]) * (0.94 + 0.08 * fbm(L * 40, 2, 3)[..., None])).mat(spec=0.4, gloss=40, wrap=0.55, sss=0.15)
    th = ellipsoid((0.034 * size * thumb_side * 0 + 0.0, 0.040 * size * thumb_side, 0.012 * size), (0.020 * size, 0.020 * size, 0.032 * size), 28, 22)
    th.color((0.97, 0.97, 1.0)).mat(spec=0.4, gloss=40, wrap=0.55)
    cuff = ellipsoid((0, 0, -0.046 * size), (0.040 * size, 0.040 * size, 0.020 * size), 30, 22).color((0.88, 0.90, 0.96)).mat(spec=0.3, gloss=30, wrap=0.5)
    parts = [hand, th, cuff]
    for p in parts: p.xf(Rm, pos)
    return parts, Rm

def arm(root_side, pitch, abd, elbow, hold=None, color=None):
    """returns (parts, hand_pos, forearm_dir, Rm)  in body-local coords. pitch: forward swing (0 = hanging)"""
    S_ = np.array([0.0, root_side * 0.262, Z0 + 0.375])
    def dirv(p, q): return unit([math.sin(p) * math.cos(q), root_side * math.sin(q), -math.cos(p) * math.cos(q)])
    u = dirv(pitch, abd); f = dirv(pitch + elbow, abd * 0.75)
    E = S_ + u * 0.105; W = E + f * 0.105
    path = cr_spline([S_ - u * 0.06, S_ + u * 0.02, E, W], 40)
    a = tube(path, lambda t: 0.036 - 0.006 * t, nu=22, nv=40)
    a.color(lambda L, uv: peel_color(L, uv) * 0.98).mat(spec=0.4, gloss=30, wrap=0.5, sss=0.3).bump(34, 0.35, 2, 3)
    parts, Rm = glove(W + f * 0.035, f, root_side, 1.2)
    return [a] + parts, W + f * 0.035, f, Rm

def leg_and_boot(side, hip, foot, lift_angle=0.0):
    """two-bone IK in world coords. foot = ankle target."""
    l1 = l2 = 0.135
    d = foot - hip; D = min(np.linalg.norm(d), l1 + l2 - 1e-3); dh = d / np.linalg.norm(d)
    a = (l1 ** 2 - l2 ** 2 + D ** 2) / (2 * D); h = math.sqrt(max(l1 ** 2 - a ** 2, 1e-6))
    fwd = np.array([1.0, 0, 0]); perp = fwd - (fwd @ dh) * dh; perp /= max(np.linalg.norm(perp), 1e-9)
    knee = hip + dh * a + perp * h
    path = cr_spline([hip + (hip - knee) * 0.2, knee, foot + np.array([0, 0, 0.02])], 30)
    lg = tube(path, 0.031, nu=20, nv=30).color(lambda L, uv: peel_color(L, uv) * 0.96).mat(spec=0.35, gloss=26, wrap=0.5).bump(30, 0.3, 2, 9)
    boot = superq((0.045, 0, 0.0), (0.098, 0.062, 0.052), 0.8, 0.75, nu=72, nv=56)
    def bc(L, uv):
        sole = (L[..., 2] < -0.028)[..., None]; toe = np.clip((L[..., 0] - 0.07) * 8, 0, 1)[..., None]
        c = np.array([0.86, 0.62, 0.34]) * (0.95 + 0.08 * fbm(L * 30, 2, 5)[..., None])
        c = c * (1 - 0.25 * toe) + np.array([0.60, 0.45, 0.25]) * 0.25 * toe
        return np.where(sole, np.array([0.30, 0.20, 0.13]), c)
    boot.color(bc).mat(spec=0.45, gloss=40, wrap=0.5).bump(50, 0.10, 2, 12)
    boot.xf(roty(-lift_angle), foot - np.array([0, 0, 0.0]) + np.array([0, 0, 0.0]))
    return [lg, boot]

# ----------------------------------------------------------------------------- tools
def make_tool(name):
    key = ('tool', name)
    if key in _cache: return _cache[key]
    wood = lambda L, uv: np.array([0.55, 0.34, 0.15]) * (0.85 + 0.3 * noise3(np.stack([L[..., 0] * 30, L[..., 1] * 30, L[..., 2] * 5], -1), 4)[..., None])
    steel = (0.72, 0.78, 0.86)
    parts = []
    if name == 'axe':
        parts.append(tube(np.array([[0, 0, -0.10], [0, 0, 0.36]]), 0.020, nu=20, nv=24).color(wood).mat(spec=0.25, gloss=20).bump(40, 0.3, 2, 1))
        head = superq((0.0, 0.0, 0.0), (0.012, 0.075, 0.062), 0.35, 0.35, nu=50, nv=40)
        # wedge: flare the blade side
        head.P[..., 1] = head.P[..., 1] * (1 + 0.35 * (head.P[..., 1] > 0) * np.clip((head.P[..., 1]) / 0.075, 0, 1))
        head.xf(None, (0, 0.045, 0.345)); head.color(steel).mat(spec=1.0, gloss=100, wrap=0.15)
        parts.append(head)
        parts.append(superq((0, -0.02, 0.345), (0.02, 0.03, 0.03), 0.4, 0.4, nu=30, nv=24).color((0.45, 0.50, 0.58)).mat(spec=0.9, gloss=80))
    elif name == 'pick':
        parts.append(tube(np.array([[0, 0, -0.10], [0, 0, 0.38]]), 0.019, nu=20, nv=24).color(wood).mat(spec=0.25, gloss=20).bump(40, 0.3, 2, 1))
        pth = cr_spline([[0, -0.15, 0.34], [0, -0.07, 0.385], [0, 0.0, 0.395], [0, 0.07, 0.385], [0, 0.15, 0.34]], 50)
        hd = tube(pth, lambda t: 0.026 * (1 - (2 * t - 1) ** 2) ** 0.35 + 0.004, nu=20, nv=50, caps=False)
        hd.color(steel).mat(spec=1.0, gloss=100, wrap=0.15); parts.append(hd)
        parts.append(superq((0, 0, 0.385), (0.03, 0.03, 0.03), 0.4, 0.4, nu=28, nv=24).color((0.5, 0.55, 0.62)).mat(spec=0.9, gloss=80))
    elif name == 'hammer':
        parts.append(tube(np.array([[0, 0, -0.08], [0, 0, 0.26]]), 0.018, nu=20, nv=24).color(wood).mat(spec=0.25, gloss=20).bump(40, 0.3, 2, 1))
        parts.append(box_rounded((0, 0, 0.29), (0.07, 0.13, 0.065), e=0.2, nu=44, nv=32).color(steel).mat(spec=1.0, gloss=90, wrap=0.15))
        parts.append(box_rounded((0, 0.075, 0.29), (0.075, 0.03, 0.075), e=0.25, nu=30, nv=24).color((0.55, 0.45, 0.20)).mat(spec=0.8, gloss=70))
    elif name == 'basket':
        r = np.array([0.0, 0.10, 0.125, 0.135, 0.14]); z = np.array([-0.10, -0.095, -0.05, 0.0, 0.04])
        t = np.linspace(0, 1, 50); prof = cr_spline(np.column_stack([r, z, np.zeros(5)]), 50)
        bk = lathe(np.maximum(prof[:, 0], 0), prof[:, 1], 70, cull=False)
        def wick(L, uv):
            ang = np.arctan2(L[..., 1], L[..., 0]); w = (np.sin(ang * 26) * np.sin(L[..., 2] * 120) > 0)[..., None]
            return np.where(w, np.array([0.80, 0.58, 0.28]), np.array([0.62, 0.42, 0.18]))
        bk.color(wick).mat(spec=0.2, gloss=14, wrap=0.4).bump(50, 0.25, 2, 3)
        parts.append(bk)
        hp = cr_spline([[0.14, 0, 0.04], [0.11, 0, 0.17], [0.0, 0, 0.23], [-0.11, 0, 0.17], [-0.14, 0, 0.04]], 40)
        parts.append(tube(hp, 0.012, nu=14, nv=40).color((0.55, 0.36, 0.16)).mat(spec=0.2, gloss=14))
        for i, c in enumerate(((0.8, 0.1, 0.15), (0.15, 0.2, 0.55), (0.9, 0.5, 0.1))):
            parts.append(ellipsoid(((i - 1) * 0.06, 0.02 * (i % 2), 0.05), (0.045, 0.045, 0.045), 28, 22).color(c).mat(spec=0.8, gloss=80, wrap=0.4))
    elif name == 'spear':
        parts.append(tube(np.array([[0, 0, -0.14], [0, 0, 0.42]]), 0.016, nu=18, nv=24).color(wood).mat(spec=0.25, gloss=20).bump(40, 0.3, 2, 1))
        parts.append(tube(np.array([[0, 0, 0.36], [0, 0, 0.41]]), 0.021, nu=16, nv=12).color((0.95, 0.74, 0.22)).mat(spec=1.0, gloss=100, wrap=0.15))
        blade = ellipsoid((0, 0, 0.515), (0.012, 0.044, 0.095), 40, 32)
        blade.color(lambda L, uv: np.array([0.55, 0.88, 0.95]) * (0.9 + 0.2 * fbm(L * 30, 2, 2)[..., None])).mat(spec=1.0, gloss=130, wrap=0.3, emis=0.15, alpha=0.78)
        parts.append(blade)
    elif name == 'candy':
        body = ellipsoid((0, 0, 0), (0.050, 0.050, 0.075), 36, 28).color(lambda L, uv: np.where((np.sin(L[..., 2] * 60 + L[..., 0] * 40) > 0)[..., None], np.array([1.0, 0.38, 0.55]), np.array([1.0, 0.90, 0.92]))).mat(spec=1.0, gloss=100, wrap=0.4)
        parts.append(body)
        for s in (-1, 1):
            w = param(lambda U, V, s=s: np.stack([(U - 0.5) * 0.055 * V * 2, (V) * 0.0 + 0.0 * U + 0.0 * V * 0 + (U - 0.5) * 0.0, s * (0.07 + 0.05 * V)], -1) + np.stack([0 * U, (U - 0.5) * 0.055 * V * 1.6, 0 * U], -1) * 0, 14, 14, two_sided=True)
            w = param(lambda U, V, s=s: np.stack([0 * U, (U - 0.5) * 0.12 * V, s * (0.065 + 0.075 * V)], -1), 16, 14, two_sided=True)
            w.color((1.0, 0.45, 0.62)).mat(spec=0.9, gloss=80, wrap=0.5, sss=0.2); parts.append(w)
    _cache[key] = parts; return parts

# ----------------------------------------------------------------------------- poses
def _lerp(a, b, t): return a + (b - a) * t
def _sm(x): x = max(0.0, min(1.0, x)); return x * x * (3 - 2 * x)

def base_pose(**kw):
    p = dict(bx=0.0, by=0.0, bz=0.0, lean=0.0, roll=0.0, twist=0.0, squash=1.0,
             armL=(0.12, 0.28, 0.25), armR=(0.12, 0.28, 0.25), footL=(0.0, 0.0, 0.0), footR=(0.0, 0.0, 0.0),
             expr='happy', tool=None, tool_hand='R', grip=0.0, prone=False)
    p.update(kw); return p

def foot_cycle(psi, s=0.17, lift=0.07):
    psi = psi % 1.0
    if psi < 0.55:
        k = psi / 0.55; return (s * (1 - 2 * k), 0.0, 0.0)
    k = (psi - 0.55) / 0.45; e = _sm(k)
    return (-s + 2 * s * e, math.sin(math.pi * k) * lift, -0.5 * math.sin(math.pi * k) * 0.9 * (1 - k))

def pose_walk(t):
    ph = 2 * math.pi * t
    fl = foot_cycle(t); fr = foot_cycle(t + 0.5)
    return base_pose(bz=-0.022 * math.cos(4 * math.pi * t) + 0.004, lean=0.10 + 0.02 * math.cos(4 * math.pi * t), twist=0.09 * math.cos(ph), roll=0.04 * math.sin(ph),
                     squash=1 - 0.015 * math.cos(4 * math.pi * t),
                     armL=(-0.75 * math.cos(ph) + 0.1, 0.30, 0.45), armR=(0.75 * math.cos(ph) + 0.1, 0.30, 0.45), footL=fl, footR=fr)

def pose_idle(t):
    ph = 2 * math.pi * t; blink = 'arcs' if int(t * 8) == 6 else 'happy'
    return base_pose(bz=0.007 * math.sin(ph), squash=1 + 0.018 * math.sin(ph - 0.8), roll=0.025 * math.sin(ph), twist=0.04 * math.sin(ph),
                     armL=(0.10 + 0.06 * math.sin(ph + 0.6), 0.30, 0.25), armR=(0.10 - 0.06 * math.sin(ph + 0.6), 0.30, 0.25), expr=blink,
                     footL=(0.02, 0.0, 0.0), footR=(-0.02, 0.0, 0.0))

def pose_dance(t):
    ph = 2 * math.pi * t; hop = abs(math.sin(2 * ph)); air = max(0.0, hop - 0.15)
    tw = 0.55 * math.sin(ph)
    return base_pose(bz=0.12 * hop, squash=1 + 0.12 * (hop - 0.4) * 0.5, roll=0.26 * math.sin(ph), twist=tw, lean=-0.06 + 0.06 * math.sin(2 * ph),
                     armL=(2.55 + 0.45 * math.sin(2 * ph), 0.75, 0.35), armR=(2.55 + 0.45 * math.sin(2 * ph + math.pi), 0.75, 0.35),
                     footL=(0.05, air * 0.18, air * 0.5 * 0.0), footR=(-0.05, air * 0.18, 0.0), expr='open' if int(t * 16) % 8 < 5 else 'arcs')

def pose_eat(t):
    ph = 2 * math.pi * t
    k = int(t * 12)
    up = _sm(min(k, 3) / 3.0) if k < 8 else _sm((11 - k) / 3.0 + 0.0)
    chew = 0.5 + 0.5 * math.sin(ph * 4)
    exp = 'open' if k in (3, 4) else ('chew' if 5 <= k <= 10 else 'happy')
    return base_pose(bz=0.006 * math.sin(ph * 4) * (1 if exp == 'chew' else 0), squash=1 + 0.03 * chew * (exp == 'chew'), roll=0.03 * math.sin(ph * 2),
                     armR=(_lerp(0.3, 1.75, up), _lerp(0.3, 0.35, up), _lerp(0.4, 2.05, up)), armL=(0.35, 0.95, 1.1), footL=(0.03, 0, 0), footR=(-0.03, 0, 0),
                     expr=exp, tool='candy', tool_hand='R', grip=0.0)

def pose_sleep(t):
    ph = 2 * math.pi * t
    return base_pose(bz=0.0, squash=1 + 0.02 * math.sin(ph), expr='sleep', armL=(0.2, 0.5, 0.9), armR=(0.3, 0.4, 0.8), prone=True)

def pose_work(tool, t):
    ph = 2 * math.pi * t
    if tool == 'spear':
        k = t * 12
        if k < 5:                      # windup: spear cocked back
            w = _sm(k / 5.0)
            return base_pose(lean=-0.08 * w, twist=-0.26 * w, bz=0.008 * w,
                             armR=(_lerp(0.3, 2.25, w), 0.22, 0.35), armL=(_lerp(0.2, 0.8, w), 0.5, 0.85),
                             tool='spear', tool_hand='R', grip=_lerp(-2.9, -1.36, w), expr='happy', footL=(0.05, 0, 0), footR=(-0.08, 0, 0))
        if k < 7:                      # thrust
            w = _sm((k - 5) / 2.0)
            return base_pose(lean=_lerp(-0.08, 0.32, w), twist=_lerp(-0.26, 0.20, w), bz=-0.04 * w, squash=1 - 0.035 * w,
                             armR=(_lerp(2.25, 1.45, w), 0.18, 0.15), armL=(0.9, 0.55, 0.95),
                             tool='spear', tool_hand='R', grip=_lerp(-1.36, -0.18, w), expr='open', footL=(0.12, 0, 0), footR=(-0.10, 0, 0))
        w = _sm((k - 7) / 5.0)         # recover
        return base_pose(lean=_lerp(0.32, 0.04, w), twist=_lerp(0.20, 0.0, w), bz=-0.04 * (1 - w),
                         armR=(_lerp(1.45, 0.5, w), 0.22, 0.3), armL=(_lerp(0.9, 0.25, w), 0.4, 0.55),
                         tool='spear', tool_hand='R', grip=_lerp(-0.18, -2.2, w), expr='open' if w < 0.4 else 'happy', footL=(_lerp(0.12, 0.03, w), 0, 0), footR=(-0.08, 0, 0))
    if tool in ('axe', 'pick'):
        k = t * 12
        if k < 6: w = _sm(k / 6.0); s = 0.0
        elif k < 8: w = 1.0 - _sm((k - 6) / 2.0); s = _sm((k - 6) / 2.0)
        else: w = 0.0; s = 1.0 - _sm((k - 8) / 4.0)
        pitch = _lerp(0.7, 2.75, w) if k < 6 else (_lerp(2.75, 0.45, 1 - w) if k < 8 else _lerp(0.45, 0.7, 1 - s))
        lean = _lerp(0.05, -0.12, w) if k < 6 else (0.3 * s + -0.12 * w)
        return base_pose(lean=lean, bz=-0.04 * s, squash=1 - 0.05 * s, twist=-0.18 * w + 0.12 * s, armR=(pitch, 0.25, 0.4), armL=(pitch - 0.1, 0.1, 0.45),
                         tool=tool, tool_hand='R', grip=-0.55, expr='open' if s > 0.5 else 'happy', footL=(0.07, 0, 0), footR=(-0.07, 0, 0))
    if tool == 'hammer':
        k = t * 12; cyc = (k % 6) / 6.0
        w = _sm(cyc / 0.6) if cyc < 0.6 else 1 - _sm((cyc - 0.6) / 0.12)
        pitch = _lerp(1.1, 2.25, w if cyc < 0.6 else (1 - _sm((cyc - 0.6) / 0.12)))
        return base_pose(lean=0.16, bz=-0.015 * (1 - w), armR=(pitch, 0.3, 1.0 - 0.6 * w), armL=(0.9, 0.5, 1.3), tool='hammer', tool_hand='R', grip=-0.35,
                         expr='open' if cyc > 0.65 else 'happy', footL=(0.05, 0, 0), footR=(-0.05, 0, 0))
    if tool == 'basket':
        k = t; dip = math.sin(math.pi * min(1.0, k * 1.0)) ** 1.5
        reach = _sm(min(1, k * 2)) if k < 0.5 else _sm(1 - (k - 0.5) * 2)
        return base_pose(lean=0.12 + 0.55 * dip, bz=-0.07 * dip, squash=1 - 0.05 * dip, armR=(0.4 + 0.9 * reach, 0.2, 0.3 + 0.7 * reach), armL=(0.35, 0.55, 0.5),
                         tool='basket', tool_hand='L', grip=0.0, footL=(0.08, 0, 0), footR=(-0.08, 0, 0), expr='happy')
    return base_pose()

# ----------------------------------------------------------------------------- assemble
VARIANTS = {'zippy': dict(hat=True, bandana=False, goggles=False, leaves=2),
            'tangy': dict(hat=False, bandana=True, goggles=False, leaves=3),
            'pip': dict(hat=False, bandana=False, goggles=True, leaves=3)}

def build_lemon(variant, pose, yaw=0.0, scale=SCALE):
    v = VARIANTS[variant]
    cp = lambda lst: [m.copy() for m in (lst if isinstance(lst, list) else [lst])]
    body_attached = []
    body = cp(make_body(pose['expr'])); body_attached += body
    hat = v['hat']
    lz = Z0 + HB * 0.80 + 0.19 if hat else TOP - 0.01
    body_attached += cp(make_leaves(lz if hat else TOP - 0.01, v['leaves'], 0.9 if hat else 1.0))
    body_attached += cp(make_belt()) + cp(make_backpack())
    if hat:
        h = make_hat().copy(); h.xf(roty(-0.06), (-0.012, 0, Z0 + HB * 0.80), 0.86); body_attached.append(h)
    if v['bandana']: body_attached += cp(make_bandana())
    if v['goggles']: body_attached += cp(make_goggles())
    # arms (local) + tool
    arms = []
    handpos = {}
    for side, key in ((1, 'L'), (-1, 'R')):
        pitch, abd, elbow = pose['armL' if key == 'L' else 'armR']
        parts, hp, f, Rm = arm(side, pitch, abd, elbow)
        arms += parts; handpos[key] = (hp, f, Rm)
    if pose['tool']:
        hp, f, Rm = handpos[pose['tool_hand']]; tl = cp(make_tool(pose['tool']))
        if pose['tool'] in ('axe', 'pick', 'hammer', 'spear'):
            # tool axis along forearm direction rotated by grip about the lateral axis
            d = unit(f)
            lat = np.array([0, 1.0, 0]); g = pose['grip']
            Rg = rot(0, g, 0)
            d2 = Rg @ d
            a = np.array([0, 0, 1.0]); vv = np.cross(a, d2); c = float(a @ d2)
            vx = np.array([[0, -vv[2], vv[1]], [vv[2], 0, -vv[0]], [-vv[1], vv[0], 0]]); Rt = np.eye(3) + vx + vx @ vx * (1 / (1 + c)) if np.linalg.norm(vv) > 1e-6 else np.eye(3)
            for p in tl: p.xf(Rt, hp)
        elif pose['tool'] == 'basket':
            for p in tl: p.xf(None, hp + np.array([0.0, 0.0, -0.18]))
        elif pose['tool'] == 'candy':
            for p in tl: p.xf(rotx(1.2) @ roty(0.4), hp + f * 0.05 + np.array([0.04, 0, 0.03]))
        arms += tl
        # second hand grip support for two-handed tools (draw left glove near same tool)
    # root transform
    R = rot(pose['roll'], pose['lean'], pose['twist'])
    if pose['prone']: R = rot(math.pi / 2 * 0.98, 0.0, 0.0)
    sq = np.diag([1 / math.sqrt(pose['squash']), 1 / math.sqrt(pose['squash']), pose['squash']])
    piv = (0, 0, Z0)
    parts = []
    for m in body_attached + arms:
        m.xf(sq, (0, 0, 0) if False else (0, 0, Z0 * (1 - pose['squash']) * 0.0))
        m.xf(None, -np.array(piv)); m.xf(R, np.array(piv) + np.array([pose['bx'], pose['by'], pose['bz']])); parts.append(m)
    # legs: world space (feet planted)
    if not pose['prone']:
        for side, key in ((1, 'footL'), (-1, 'footR')):
            fx, lift, _ = pose[key]
            hip_l = np.array([0.0, side * 0.085, Z0 + 0.085])
            hip = R @ (hip_l - np.array(piv)) + np.array(piv) + np.array([pose['bx'], pose['by'], pose['bz']])
            foot = np.array([fx + 0.015, side * 0.105, 0.050 + lift])
            parts += leg_and_boot(side, hip, foot, lift_angle=(0.35 if lift > 0.02 else 0.0) * (1 if fx > -0.17 else 0))
    else:
        for side in (1, -1):
            hip = np.array([0.0, side * 0.085, Z0 + 0.085]); hip = R @ (hip - np.array(piv)) + np.array(piv)
            parts += leg_and_boot(side, hip, hip + np.array([0.05, side * 0.03, -0.12 + 0.0]), 0.0)
    # global yaw + scale
    for m in parts: m.xf(rotz(yaw), (0, 0, 0), scale)
    return parts

if __name__ == '__main__':
    import sys, time, os
    t0 = time.time(); out = []
    for var in ('zippy', 'tangy', 'pip'):
        parts = build_lemon(var, pose_idle(0.0), yaw=0.0)
        out.append(render(parts, 128, 136, 64, 112, ss=4))
    for y in (math.pi / 2, math.pi, 1.5 * math.pi):
        out.append(render(build_lemon('zippy', pose_walk(0.15), yaw=y), 128, 136, 64, 112, ss=4))
    out.append(render(build_lemon('tangy', pose_work('axe', 0.55), yaw=0), 128, 136, 64, 112, ss=4))
    out.append(render(build_lemon('pip', pose_dance(0.3), yaw=0.0), 128, 136, 64, 112, ss=4))
    out.append(render(build_lemon('zippy', pose_eat(0.3), yaw=0), 128, 136, 64, 112, ss=4))
    sheet = contact_sheet(out, 4, (128, 136)); sheet = sheet.resize((sheet.width * 2, sheet.height * 2), Image.LANCZOS)
    sheet.save('/tmp/lemon_test.png'); print('ok', time.time() - t0)
