"""World model library: flora, rocks, wagon, buildings, furniture, items, fauna. All coordinates: 1 unit = 1 tile, origin = tile centre on ground."""
import math
import numpy as np
from mbse3d import *
from mbse3d import _hash

RS = np.random.RandomState

def put(model, yaw=0.0, pos=(0, 0, 0), s=1.0, R=None):
    for m in model: m.xf(rotz(yaw) if R is None else R, pos, s)
    return model

def frame_R(d, up=(0, 0, 1.0)):
    """rotation whose +x axis = d, +z as close to `up` as possible"""
    ex = unit(d); ez = np.asarray(up, float) - (np.asarray(up, float) @ ex) * ex
    if np.linalg.norm(ez) < 1e-6: ez = np.array([0, 1.0, 0]) - ex[1] * ex
    ez = unit(ez); ey = np.cross(ez, ex); return np.column_stack([ex, ey, ez])

def zalign_R(d):
    d = unit(d); a = np.array([0, 0, 1.0]); v = np.cross(a, d); c = float(a @ d)
    if np.linalg.norm(v) < 1e-9: return np.eye(3) if c > 0 else rotx(math.pi)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + vx + vx @ vx / (1 + c)

def spots(L, k, rad, seed=0, keep=0.6):
    p = L * k; c = np.floor(p); f = p - c; ci = c.astype(np.int64)
    h = [_hash(ci[..., 0], ci[..., 1], ci[..., 2], seed + j) for j in range(5)]
    cen = np.stack([0.25 + 0.5 * h[0], 0.25 + 0.5 * h[1], 0.25 + 0.5 * h[2]], -1)
    d = np.linalg.norm(f - cen, axis=-1); r = rad * (0.6 + 0.8 * h[3])
    return (h[4] < keep) * (1 - smoothstep(r * 0.75, r, d))

def wood_tex(base=(0.62, 0.40, 0.20), scale=(4, 38, 38), vari=0.34, seed=1):
    sc = np.array(scale, float)
    def f(L, uv):
        n = noise3(L * sc, seed)[..., None]; g = noise3(L * sc * np.array([0.25, 3, 3]), seed + 7)[..., None]
        return np.array(base) * (1 - vari / 2 + vari * (0.55 * n + 0.45 * g))
    return f

def displaced(S_, amp, scale, seed, ridged=False):
    P = S_.P; c = P.reshape(-1, 3).mean(0); n = fbm(P * scale, 3, seed)
    if ridged: n = 1 - np.abs(2 * n - 1) * 1.0
    return P + (P - c) * (amp * (n - 0.5))[..., None]

# ----------------------------------------------------------------------------- flora
def cycad(seed=0, height=1.0, fronds=13):
    """Lush candy-world palm: ringed flared trunk, dense pinnate fronds in three tiers,
    upright crown spears and a glossy candy-coconut cluster. Reads as a full fountain
    silhouette at the 96px tile scale (v0.2 remake; the old sparse spike crown was below bar)."""
    r = RS(seed); out = []
    lean = r.uniform(-0.10, 0.10, 2)
    path = cr_spline([[0, 0, 0], [lean[0] * 0.4, lean[1] * 0.4, height * 0.45], [lean[0] * 0.85, lean[1] * 0.85, height * 0.82], [lean[0], lean[1], height]], 48)
    tr = tube(path, lambda t: 0.150 - 0.040 * t + 0.055 * np.exp(-t * 10), nu=40, nv=56)
    def bark(L, uv):
        z = L[..., 2]; a = np.arctan2(L[..., 1], L[..., 0])
        rings = np.abs(np.sin(z * 24 + 0.7 * np.sin(a * 3 + seed))) ** 0.6
        dia = np.abs(np.sin(a * 8 + z * 9)) * np.abs(np.sin(a * 8 - z * 9))
        c = np.array([0.47, 0.31, 0.18]) * (0.60 + 0.52 * rings[..., None]) + np.array([0.10, 0.06, 0.02]) * dia[..., None]
        return c * (0.88 + 0.24 * fbm(L * 18, 2, seed)[..., None])
    tr.color(bark).mat(spec=0.14, gloss=12, wrap=0.45).bump(46, 0.5, 2, seed); out.append(tr)
    top = path[-1]
    # upright young spears at the crown centre
    for i in range(3):
        yaw = i * 2.1 + r.uniform(-0.3, 0.3)
        lf = leaf(0.36, 0.055, 0.35, nu=8, nv=24, droop=0.18)
        lf.color(lambda L, uv: np.array([0.30, 0.62, 0.14]) * (1 - uv[..., 1:2]) + np.array([0.62, 0.90, 0.28]) * uv[..., 1:2] + np.array([0.22, 0.24, 0.07]) * np.exp(-((uv[..., 0:1] - 0.5) / 0.09) ** 2))
        lf.mat(spec=0.5, gloss=45, wrap=0.6, sss=0.5)
        lf.xf(rot(0, -1.20 + i * 0.14, yaw), top); out.append(lf)
    for i in range(fronds):
        yaw = i * 2 * math.pi / fronds + r.uniform(-0.13, 0.13) + (0.16 if i % 2 else 0)
        tier = i % 3
        elev = (0.85, 0.60, 0.38)[tier] + r.uniform(-0.06, 0.06)
        Ln = r.uniform(0.94, 1.14) * (1.0 + 0.08 * (i % 2))
        t = np.linspace(0, 1, 36)
        droop = 0.60 + 0.22 * (2 - tier) / 2.0
        rach = np.stack([Ln * t, 0 * t, Ln * (elev * t - droop * t ** 2)], -1); rach[:, 2] += 0.05
        rt = tube(rach, lambda tt: 0.020 * (1 - 0.75 * tt) + 0.004, nu=10, nv=36).color((0.34, 0.52, 0.16)).mat(spec=0.25, gloss=22)
        parts = [rt]; T = np.gradient(rach, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        NL = 20
        for k in range(NL):
            tt = 0.06 + 0.92 * k / (NL - 1.0); i0 = min(int(tt * 35), 35); p = rach[i0]; tg = T[i0]
            ll = 0.30 * (1 - 0.72 * tt) ** 0.85 * (0.88 + 0.24 * math.sin(tt * 7 + i)) + 0.05
            wd = 0.042 + 0.022 * (1 - tt)
            for sd in (-1, 1):
                d = unit(np.array([tg[0] * 0.45 + 0.18, sd * 1.0, tg[2] * 0.45 - 0.30]))
                lf = leaf(ll, wd, 0.22, nu=4, nv=10, droop=0.55)
                lf.color(lambda L, uv: np.array([0.16, 0.46, 0.10]) * (1 - uv[..., 1:2]) + np.array([0.52, 0.84, 0.22]) * uv[..., 1:2] + np.array([0.20, 0.22, 0.06]) * np.exp(-((uv[..., 0:1] - 0.5) / 0.10) ** 2))
                lf.mat(spec=0.5, gloss=42, wrap=0.6, sss=0.5)
                Rl = frame_R(d, up=(0, 0, 1)); lf.xf(Rl, p); parts.append(lf)
        put(parts, yaw, top); out += parts
    # candy-coconut cluster tucked under the crown
    for i in range(5):
        a = i * 1.256 + 0.4
        c = ellipsoid((0.135 * math.cos(a) + top[0], 0.135 * math.sin(a) + top[1], top[2] - 0.095 - 0.02 * (i % 2)), (0.062, 0.062, 0.070), 30, 24)
        col = [(0.98, 0.62, 0.12), (0.95, 0.42, 0.16), (1.0, 0.80, 0.20)][i % 3]
        c.color(lambda L, uv, col=col: np.array(col) * (0.90 + 0.20 * fbm(L * 30, 2, seed + i)[..., None])).mat(spec=0.85, gloss=80, wrap=0.45, sss=0.3)
        out.append(c)
    return out

def gumdrop_tree(seed=0, palette=0):
    r = RS(seed + 40); out = []
    pals = [[(1.0, 0.45, 0.70), (1.0, 0.82, 0.25), (0.55, 0.88, 0.35), (1.0, 0.58, 0.20)],
            [(0.42, 0.75, 1.0), (0.75, 0.55, 1.0), (1.0, 0.55, 0.78), (0.60, 0.95, 0.80)],
            [(1.0, 0.35, 0.35), (1.0, 0.70, 0.30), (1.0, 0.90, 0.45), (0.95, 0.50, 0.65)]][palette % 3]
    path = cr_spline([[0, 0, 0], [0.10, -0.05, 0.4], [-0.06, 0.08, 0.85], [0.0, 0.0, 1.25]], 60)
    def stripes(L, uv):
        a = np.arctan2(L[..., 1], L[..., 0]); s = (np.sin(a * 2 + L[..., 2] * 11) > 0)[..., None]
        return np.where(s, np.array([1.0, 0.92, 0.88]), np.array([0.95, 0.45, 0.62]))
    tr = tube(path, lambda t: 0.12 - 0.06 * t + 0.05 * np.exp(-t * 12), nu=30, nv=60).color(stripes).mat(spec=0.7, gloss=70, wrap=0.4, sss=0.2).bump(60, 0.1, 2, 1)
    out.append(tr)
    n = 17
    for i in range(n):
        a = r.uniform(0, 2 * math.pi); e = r.uniform(0.05, 1.25); rad = 0.52 * (0.7 + 0.3 * math.cos(e))
        c = np.array([rad * math.cos(a) * math.cos(e), rad * math.sin(a) * math.cos(e), 1.45 + 0.50 * math.sin(e)])
        if i < 3: c = np.array([0.15 * math.cos(i * 2.1), 0.15 * math.sin(i * 2.1), 1.30 + 0.12 * i])
        sz = r.uniform(0.17, 0.26); col = np.array(pals[r.randint(4)])
        g = superq((0, 0, 0), (sz, sz, sz * 0.95), 0.75, 0.9, nu=64, nv=48)
        g.color(lambda L, uv, col=col: col * (0.92 + 0.16 * fbm(L * 18, 2, 3)[..., None]) + 0.10 * spots(L, 30, 0.2, 4, 0.5)[..., None])
        g.mat(spec=1.0, gloss=110, wrap=0.65, sss=0.8).bump(110, 0.10, 2, i)
        g.xf(rotz(a), c); out.append(g)
        if sz > 0.2 and i % 3 == 0:
            br = tube(cr_spline([[0, 0, 0.9], c * 0.5 + np.array([0, 0, 0.5]), c - np.array([0, 0, sz * 0.5])], 20), 0.025, nu=10, nv=20).color((0.95, 0.60, 0.70)).mat(spec=0.5, gloss=50)
            out.append(br)
    return out

def blueberry_bush(seed=0, ripe=True):
    r = RS(seed + 7); out = []
    core = superq((0, 0, 0.22), (0.34, 0.34, 0.22), 0.8, 0.9, nu=60, nv=40).color((0.16, 0.42, 0.12)).mat(spec=0.1, gloss=10, wrap=0.5)
    out.append(core)
    for i in range(80):
        a = r.uniform(0, 2 * math.pi); e = r.uniform(0.05, 1.3); d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e) * 0.9 + 0.05])
        p = d * np.array([0.30, 0.30, 0.26]) + np.array([0, 0, 0.12]); lf = leaf(0.17, 0.065, 0.3, nu=7, nv=16)
        lf.color(lambda L, uv: np.array([0.20, 0.52, 0.13]) * (1 - uv[..., 1:2]) + np.array([0.55, 0.85, 0.22]) * uv[..., 1:2]).mat(spec=0.4, gloss=40, wrap=0.55, sss=0.4)
        lf.xf(frame_R(d, up=(0, 0, 1)) @ rotx(r.uniform(-0.8, 0.8)), p); out.append(lf)
    if ripe:
        for i in range(22):
            a = r.uniform(0, 2 * math.pi); e = r.uniform(0.1, 1.2)
            d = np.array([math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e)]); p = d * np.array([0.36, 0.36, 0.30]) + np.array([0, 0, 0.13])
            b = ellipsoid((0, 0, 0), (0.052, 0.052, 0.046), 36, 28)
            b.color(lambda L, uv: np.array([0.22, 0.28, 0.72]) * (0.85 + 0.3 * fbm(L * 80, 2, 2)[..., None]) + 0.1 * np.exp(-(np.linalg.norm(L - np.array([0, 0, 0.044]), axis=-1) / 0.02) ** 2)[..., None])
            b.mat(spec=0.6, gloss=60, wrap=0.5, sss=0.4); b.xf(None, p); out.append(b)
    return out

def mushroom(seed=0, kind=0, size=1.0):
    r = RS(seed + 3); out = []
    cap_col = [(0.92, 0.25, 0.40), (1.0, 0.62, 0.18), (0.62, 0.45, 0.95)][kind % 3]
    h = 0.48 * size; tz = np.linspace(0, 1, 40)
    stem = lathe(0.085 * size * (1 + 0.55 * np.exp(-tz * 9)) * (1 - 0.2 * tz) * np.sqrt(np.clip(1 - (1 - tz * 1) ** 40, 0, 1)) + 0.0 * tz, h * tz, 40)
    stem.color(lambda L, uv: np.array([0.96, 0.90, 0.78]) * (0.9 + 0.2 * fbm(L * 14, 2, seed)[..., None])).mat(spec=0.25, gloss=20, wrap=0.5, sss=0.3).bump(40, 0.3, 2, seed)
    out.append(stem)
    Rc = 0.36 * size; u = np.linspace(0, 1, 60)
    rr = Rc * np.sin(u * math.pi / 2) ** 0.8; zz = h + 0.22 * size * np.cos(u * math.pi / 2) ** 0.7 - 0.02
    top = lathe(np.concatenate([rr]), zz, 120)
    top.color(lambda L, uv: np.array(cap_col) * (0.9 + 0.2 * fbm(L * 9, 2, seed)[..., None]) * (1 - spots(L, 11, 0.32, seed + 5, 0.55)[..., None]) + np.array([1.0, 0.96, 0.88]) * spots(L, 11, 0.32, seed + 5, 0.55)[..., None])
    top.mat(spec=0.9, gloss=90, wrap=0.5, sss=0.45).bump(30, 0.1, 2, seed); out.append(top)
    rr2 = np.linspace(Rc, 0.06 * size, 20); zz2 = h - 0.03 + 0.05 * size * (1 - rr2 / Rc)
    under = lathe(rr2, zz2, 100, cull=False).color(lambda L, uv: np.array([0.95, 0.80, 0.62]) * (0.8 + 0.25 * np.abs(np.sin(np.arctan2(L[..., 1], L[..., 0]) * 40)))[..., None]).mat(spec=0.1, gloss=10, wrap=0.5)
    out.append(under); return out

def crystal(c=(0, 0, 0), d=(0, 0, 1), length=0.6, rad=0.11, seed=0, hue=0):
    n = 6; a0 = seed * 0.7; R = zalign_R(d); out = []
    lo, hi = [((0.80, 0.20, 0.58), (1.0, 0.84, 0.94)), ((0.35, 0.55, 0.95), (0.82, 0.93, 1.0)), ((0.55, 0.30, 0.90), (0.92, 0.84, 1.0))][hue % 3]
    h1 = length * 0.74
    ring0 = [np.array([rad * math.cos(a0 + i * 2 * math.pi / n), rad * math.sin(a0 + i * 2 * math.pi / n), 0]) for i in range(n + 1)]
    ring1 = [q * 0.93 + np.array([0, 0, h1]) for q in ring0]; tip = np.array([0.0, 0.0, length])
    def col(L, uv):
        t = np.clip(L[..., 2] / length, 0, 1)[..., None]; base = np.array(lo) * (1 - t) + np.array(hi) * t
        return base * (0.92 + 0.12 * np.sin(L[..., 2] * 40 + 3 * seed)[..., None] ** 2) + 0.05 * fbm(L * 30, 2, seed)[..., None]
    for i in range(n):
        side = Surf(np.stack([np.stack([ring0[i], ring0[i + 1]]), np.stack([ring1[i], ring1[i + 1]])]), two_sided=True)
        tipf = Surf(np.stack([np.stack([ring1[i], ring1[i + 1]]), np.stack([tip, tip + 1e-5])]), two_sided=True)
        for f in (side, tipf):
            f.color(col).mat(spec=1.0, gloss=140, wrap=0.35, sss=0.7, emis=0.0); f.xf(R, c); out.append(f)
    return out

def crystal_cluster(seed=0, hue=0, n=6, big=1.0):
    r = RS(seed + 11); out = []
    base = displaced(ellipsoid((0, 0, 0.02), (0.30 * big, 0.28 * big, 0.12), 60, 40), 0.5, 5, seed)
    b = Surf(base).color(lambda L, uv: np.array([0.80, 0.70, 0.68]) * (0.9 + 0.2 * fbm(L * 12, 3, seed)[..., None])).mat(spec=0.15, gloss=12, wrap=0.5).bump(30, 0.4, 2, seed)
    out.append(b)
    for i in range(n):
        a = r.uniform(0, 2 * math.pi) if i else 0; tilt = r.uniform(0.15, 0.55) if i else 0.05; rr = r.uniform(0.05, 0.22) if i else 0
        d = (math.sin(tilt) * math.cos(a), math.sin(tilt) * math.sin(a), math.cos(tilt))
        ln = (r.uniform(0.55, 0.95) * big) * (1.5 if i == 0 else 1); rd = (r.uniform(0.09, 0.14) * big) * (1.3 if i == 0 else 1)
        out += crystal((rr * math.cos(a), rr * math.sin(a), 0.02), d, ln, rd, seed + i, hue)
    return out

def boulder(seed=0, size=1.0):
    r = RS(seed + 21); e = ellipsoid((0, 0, 0), (0.42 * size, 0.38 * size, 0.30 * size), 120, 80)
    P = displaced(e, 0.9, 3.0, seed, True); P = P + 0 * P; P[..., 2] += 0.22 * size; P[..., 2] = np.maximum(P[..., 2], 0.0)
    s = Surf(P, closed_u=True)
    def col(L, uv):
        band = np.sin(L[..., 2] * 14 + 3 * fbm(L * 3, 2, seed)) * 0.5 + 0.5
        base = np.array([0.93, 0.83, 0.70]) * (1 - band[..., None] * 0.35) + np.array([0.86, 0.60, 0.76]) * band[..., None] * 0.35
        sp = spots(L, 40, 0.3, seed, 0.2)[..., None]; return base * (0.9 + 0.2 * fbm(L * 16, 3, seed + 2)[..., None]) + 0.25 * sp
    s.color(col).mat(spec=0.45, gloss=40, wrap=0.45, sss=0.2).bump(14, 0.4, 3, seed); return [s]

def stump(seed=0):
    out = []; path = np.array([[0, 0, 0], [0, 0, 0.16]])
    t = tube(path, lambda t: 0.16 + 0.04 * (1 - t), nu=40, nv=12, caps=False)
    t.color(lambda L, uv: np.array([0.42, 0.28, 0.16]) * (0.8 + 0.3 * fbm(L * 25, 2, 2)[..., None])).mat(spec=0.1, gloss=10, wrap=0.4).bump(40, 0.4, 2, 3); out.append(t)
    top = ellipsoid((0, 0, 0.16), (0.155, 0.155, 0.012), 40, 16).color(lambda L, uv: np.array([0.90, 0.78, 0.52]) * (0.88 + 0.12 * np.sin(np.hypot(L[..., 0], L[..., 1]) * 90)[..., None])).mat(spec=0.2, gloss=20)
    out.append(top); return out

def grass_tuft(seed=0, flower=None):
    r = RS(seed); out = []
    for i in range(9):
        a = r.uniform(0, 2 * math.pi); d = r.uniform(0, 0.06); L_ = r.uniform(0.12, 0.22)
        lf = leaf(L_, 0.018, 0.8, nu=4, nv=10, droop=0.9)
        lf.color(lambda L, uv: np.array([0.20, 0.55, 0.12]) * (1 - uv[..., 1:2]) + np.array([0.60, 0.88, 0.25]) * uv[..., 1:2]).mat(spec=0.3, gloss=30, wrap=0.6, sss=0.4)
        lf.xf(rot(0, -1.1 + r.uniform(-0.25, 0.2), a), (d * math.cos(a), d * math.sin(a), 0)); out.append(lf)
    if flower is not None:
        col = [(1.0, 0.45, 0.65), (1.0, 0.85, 0.25), (0.6, 0.55, 1.0), (1.0, 1.0, 0.95)][flower % 4]
        st = tube(np.array([[0, 0, 0], [0.01, 0, 0.17]]), 0.006, nu=8, nv=10).color((0.25, 0.55, 0.15)); out.append(st)
        for k in range(6):
            pt = ellipsoid((0.045 * math.cos(k * 1.047), 0.045 * math.sin(k * 1.047), 0.19), (0.035, 0.02, 0.012), 16, 12).color(col).mat(spec=0.5, gloss=50, wrap=0.6, sss=0.4)
            pt.xf(rotz(k * 1.047), (0, 0, 0)); out.append(pt)
        out.append(ellipsoid((0.01, 0, 0.19), (0.02, 0.02, 0.018), 16, 12).color((1.0, 0.8, 0.2)).mat(spec=0.4, gloss=40))
    return out

# ----------------------------------------------------------------------------- wagon
def _weave(L, uv, a=(0.82, 0.60, 0.30), b=(0.58, 0.38, 0.16), k=22):
    ph = ((np.floor((L[..., 0] + L[..., 1]) * k * 0.7) + np.floor(L[..., 2] * k * 1.1)) % 2)[..., None]
    base = np.array(a) * ph + np.array(b) * (1 - ph); return base * (0.88 + 0.24 * fbm(L * 26, 2, 3)[..., None])

def wagon():
    out = []
    A, B = 1.12, 0.66
    body = superq((0, 0, 0.74), (A, B, 0.44), 0.55, 0.42, nu=160, nv=110, cull=False, orient=1)
    # keep the lower part (open top): remap v range to bottom 62%
    def f(U, V):
        th = (U - 0.5) * 2 * math.pi; ph = (V * 0.62 * 0.998 + 0.001 - 0.5) * math.pi
        sg = lambda x, e: np.sign(x) * np.abs(x) ** e; e1, e2 = 0.55, 0.42
        x = sg(np.cos(ph), e1) * sg(np.cos(th), e2); y = sg(np.cos(ph), e1) * sg(np.sin(th), e2); z = sg(np.sin(ph), e1)
        return np.stack([A * x, B * y, 0.74 + 0.44 * z], -1)
    body = param(f, 180, 110, closed_u=True, cull=False, two_sided=True)
    body.color(_weave).mat(spec=0.22, gloss=16, wrap=0.45).bump(24, 0.55, 2, 4)
    out.append(body)
    inner = param(lambda U, V: f(U, V) * np.array([0.93, 0.93, 1.0]) + np.array([0, 0, -0.02]), 120, 70, closed_u=True, two_sided=True, cull=False)
    inner.color((0.42, 0.26, 0.12)).mat(spec=0.1, gloss=10, wrap=0.4); out.append(inner)
    th = np.linspace(0, 2 * math.pi, 220); zr = 0.74 + 0.44 * math.sin((0.62 * 0.998 - 0.5) * math.pi) * 1.0
    cx = lambda t: np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.42; sy = lambda t: np.sign(np.sin(t)) * np.abs(np.sin(t)) ** 0.42
    c_ph = np.cos((0.62 * 0.998 - 0.5) * math.pi) ** 0.55
    rim = tube(np.stack([A * c_ph * cx(th), B * c_ph * sy(th), zr + 0 * th], -1), 0.05, nu=20, nv=220, caps=False)
    rim.color(lambda L, uv: np.array([0.50, 0.30, 0.14]) * (0.85 + 0.3 * fbm(L * 30, 2, 5)[..., None])).mat(spec=0.3, gloss=26).bump(50, 0.4, 2, 7); out.append(rim)
    # chassis + wheels
    for ax_x in (-0.62, 0.62):
        ax = tube(np.array([[ax_x, -0.92, 0.33], [ax_x, 0.92, 0.33]]), 0.04, nu=14, nv=20).color((0.35, 0.22, 0.10)).mat(spec=0.2, gloss=20); out.append(ax)
        for sy_ in (-1, 1):
            yy = sy_ * 0.80; ang = np.linspace(0, 2 * math.pi, 120)
            rimp = np.stack([ax_x + 0.34 * np.cos(ang), yy + 0 * ang, 0.34 + 0.34 * np.sin(ang)], -1)
            w = tube(rimp, 0.055, nu=18, nv=120, caps=False).color(wood_tex((0.60, 0.38, 0.18), (14, 14, 14))).mat(spec=0.35, gloss=30).bump(40, 0.3, 2, 2); out.append(w)
            tire = tube(np.stack([ax_x + 0.375 * np.cos(ang), yy + 0 * ang, 0.34 + 0.375 * np.sin(ang)], -1), 0.014, nu=12, nv=120, caps=False).color((0.92, 0.72, 0.25)).mat(spec=1.0, gloss=100, wrap=0.1); out.append(tire)
            for k in range(8):
                a = k * math.pi / 4; sp = tube(np.array([[ax_x, yy, 0.34], [ax_x + 0.31 * math.cos(a), yy, 0.34 + 0.31 * math.sin(a)]]), 0.024, nu=10, nv=14).color(wood_tex((0.62, 0.40, 0.20), (14, 14, 14))).mat(spec=0.3, gloss=26); out.append(sp)
            hub = ellipsoid((ax_x, yy + sy_ * 0.02, 0.34), (0.075, 0.06, 0.075), 36, 28).color((0.95, 0.74, 0.22)).mat(spec=1.0, gloss=120, wrap=0.2); out.append(hub)
            gem = ellipsoid((ax_x, yy + sy_ * 0.065, 0.34), (0.028, 0.02, 0.028), 20, 16).color((0.2, 0.85, 0.8)).mat(spec=1.0, gloss=140, emis=0.15); out.append(gem)
    # canopy (striped cloth) on the rear half
    def cf(U, V):
        x = -1.0 + 1.15 * U; a = V * math.pi; return np.stack([x, 0.60 * np.cos(a), 0.96 + 0.62 * np.sin(a)], -1)
    can = param(cf, 40, 60, two_sided=True)
    def stripe(L, uv):
        k = (np.floor((L[..., 0] + 1.0) * 5.2) % 3)[..., None]
        c = np.where(k == 0, np.array([1.0, 0.86, 0.25]), np.where(k == 1, np.array([1.0, 0.96, 0.78]), np.array([0.30, 0.82, 0.78])))
        return c * (0.94 + 0.1 * fbm(L * 50, 2, 1)[..., None])
    can.color(stripe).mat(spec=0.18, gloss=14, wrap=0.6, sss=0.3).bump(90, 0.2, 2, 3); out.append(can)
    for hx in (-1.0, -0.62, -0.24, 0.15):
        a = np.linspace(0, math.pi, 40); hp = np.stack([hx + 0 * a, 0.60 * np.cos(a), 0.96 + 0.62 * np.sin(a)], -1)
        out.append(tube(hp, 0.028, nu=12, nv=40).color(wood_tex((0.55, 0.34, 0.16), (20, 20, 5))).mat(spec=0.3, gloss=26))
    # fruit pile at the open front
    r = RS(5)
    fruits = [((0.55, 0.0, 0.96), (0.15, 0.15, 0.14), (0.85, 0.10, 0.12)), ((0.80, 0.22, 0.95), (0.13, 0.13, 0.12), (1.0, 0.55, 0.10)), ((0.82, -0.25, 0.95), (0.12, 0.12, 0.11), (0.9, 0.12, 0.15)),
              ((0.30, -0.28, 0.98), (0.15, 0.15, 0.14), (1.0, 0.58, 0.12)), ((0.28, 0.30, 0.96), (0.13, 0.13, 0.12), (0.95, 0.85, 0.15)), ((0.55, 0.30, 1.08), (0.12, 0.12, 0.11), (0.60, 0.80, 0.25)),
              ((0.55, -0.30, 1.08), (0.12, 0.12, 0.11), (0.88, 0.14, 0.18)), ((0.45, 0.0, 1.10), (0.12, 0.12, 0.11), (1.0, 0.62, 0.15)), ((0.70, 0.0, 1.12), (0.10, 0.10, 0.09), (0.85, 0.12, 0.2))]
    for i, (c, rd, col) in enumerate(fruits):
        fr = superq(c, rd, 0.85, 0.9, nu=64, nv=48).color(lambda L, uv, col=col: np.array(col) * (0.92 + 0.16 * fbm(L * 25, 2, 4)[..., None])).mat(spec=0.9, gloss=80, wrap=0.5, sss=0.4).bump(70, 0.1, 2, i)
        out.append(fr)
        out.append(tube(np.array([[c[0], c[1], c[2] + rd[2] * 0.8], [c[0] + 0.01, c[1], c[2] + rd[2] + 0.05]]), 0.008, nu=8, nv=8).color((0.35, 0.25, 0.1)))
    for i in range(18):
        a = r.uniform(0, 2 * math.pi); cc = (0.68 + 0.18 * math.cos(a) * r.uniform(0.2, 1), 0.04 + 0.34 * math.sin(a) * r.uniform(0, 1), 1.02 + 0.06 * r.uniform(0, 1))
        out.append(ellipsoid(cc, (0.04, 0.04, 0.04), 20, 16).color((0.45, 0.20, 0.65)).mat(spec=1.0, gloss=100, wrap=0.4, sss=0.4))
    # sacks / lemons
    out.append(superq((0.15, 0.0, 1.0), (0.2, 0.28, 0.14), 0.7, 0.8, nu=60, nv=40).color((0.85, 0.78, 0.6)).mat(spec=0.1, gloss=10, wrap=0.5).bump(40, 0.4, 2, 9))
    # front pole, lantern, flags
    out.append(tube(np.array([[0.9, 0.0, 0.36], [1.75, 0.0, 0.28]]), 0.05, nu=14, nv=20).color(wood_tex((0.52, 0.32, 0.16), (4, 20, 20))).mat(spec=0.3, gloss=26))
    out.append(tube(np.array([[1.05, 0.55, 0.78], [1.05, 0.55, 1.45], [1.32, 0.55, 1.52]]), 0.025, nu=10, nv=30).color((0.5, 0.3, 0.14)).mat(spec=0.3, gloss=26))
    lan = ellipsoid((1.32, 0.55, 1.36), (0.07, 0.07, 0.10), 28, 24).color((1.0, 0.82, 0.35)).mat(spec=1.0, gloss=100, emis=0.8, alpha=0.8); out.append(lan)
    out.append(ellipsoid((1.32, 0.55, 1.48), (0.06, 0.06, 0.025), 20, 14).color((0.9, 0.7, 0.2)).mat(spec=1, gloss=100)); out.append(ellipsoid((1.32, 0.55, 1.25), (0.055, 0.055, 0.02), 20, 14).color((0.9, 0.7, 0.2)).mat(spec=1, gloss=100))
    for fx, fy, col in ((-0.75, 0.0, (0.25, 0.80, 0.78)), (0.05, 0.0, (1.0, 0.55, 0.15))):
        out.append(tube(np.array([[fx, fy, 1.5], [fx, fy, 2.15]]), 0.02, nu=10, nv=20).color((0.8, 0.6, 0.2)).mat(spec=0.8, gloss=70))
        fl = param(lambda U, V, fx=fx, fy=fy: np.stack([fx - 0.42 * V * 1.0 + 0.0 * U, fy + 0.04 * np.sin(V * 7 + U * 3) * V, 2.12 - 0.07 * V - (U) * 0.22 * (1 - V)], -1), 16, 24, two_sided=True)
        fl.color(col).mat(spec=0.25, gloss=20, wrap=0.6, sss=0.4); out.append(fl)
        out.append(ellipsoid((fx, fy, 2.17), (0.035, 0.035, 0.035), 16, 12).color((0.95, 0.74, 0.22)).mat(spec=1, gloss=100))
    for sy_ in (-1, 1):
        e = ellipsoid((0.35, sy_ * 0.70, 0.72), (0.27, 0.02, 0.27), 80, 40)
        def slice_col(L, uv):
            a = np.arctan2(L[..., 2] - 0.72, L[..., 0] - 0.35); rr = np.hypot(L[..., 2] - 0.72, L[..., 0] - 0.35)
            seg = np.abs(np.sin(a * 5)); c = np.array([1.0, 0.62, 0.12]) * (0.8 + 0.2 * seg[..., None]) + np.array([1, 0.9, 0.5]) * (0.3 * np.exp(-((rr - 0.14) / 0.02) ** 2))[..., None]
            return np.where((rr > 0.23)[..., None], np.array([0.95, 0.75, 0.18]), c)
        e.color(slice_col).mat(spec=0.9, gloss=90, wrap=0.4, sss=0.4); out.append(e)
    return out

# ----------------------------------------------------------------------------- buildings & furniture
def wall(mask, kind=0):
    """mask bits: 1=+x neighbour, 2=-x, 4=+y, 8=-y"""
    out = []; H = 0.98
    if kind == 0: tex = lambda L, uv: wood_tex((0.64, 0.42, 0.22), (3, 30, 8), 0.4, 3)(L, uv) * (0.78 + 0.22 * (np.abs(np.sin(L[..., 1] * 28)) ** 0.3))[..., None]; cap_c = (0.95, 0.74, 0.22)
    else: tex = lambda L, uv: np.array([0.95, 0.88, 0.80]) * (0.88 + 0.2 * fbm(L * 12, 3, 4)[..., None]) * (0.86 + 0.14 * (np.abs(np.sin(L[..., 2] * 16)) ** 0.3))[..., None] + 0.08 * (np.floor(L[..., 2] * 8) % 2)[..., None] * np.array([0.8, 0.4, 0.6]); cap_c = (0.90, 0.55, 0.75)
    post = box_rounded((0, 0, H / 2), (0.30, 0.30, H), e=0.16, nu=64, nv=48).color(tex).mat(spec=0.25, gloss=24, wrap=0.4).bump(40, 0.35, 2, 3); out.append(post)
    cap = superq((0, 0, H + 0.02), (0.20, 0.20, 0.08), 0.5, 0.5, nu=48, nv=32).color(cap_c).mat(spec=1.0, gloss=100, wrap=0.2); out.append(cap)
    for bit, d in ((1, (1, 0)), (2, (-1, 0)), (4, (0, 1)), (8, (0, -1))):
        if not mask & bit: continue
        ln = 0.5; cx, cy = d[0] * 0.25, d[1] * 0.25; sz = (ln, 0.18, H - 0.06) if d[0] else (0.18, ln, H - 0.06)
        seg = box_rounded((cx, cy, (H - 0.06) / 2 + 0.0), sz, e=0.1, nu=56, nv=44).color(tex).mat(spec=0.25, gloss=24, wrap=0.4).bump(40, 0.3, 2, 5); out.append(seg)
        band = box_rounded((cx, cy, 0.20), (sz[0] + 0.0 if d[1] else 0.5, sz[1] if d[1] else 0.19, 0.07) if False else ((0.5, 0.20, 0.07) if d[0] else (0.20, 0.5, 0.07)), e=0.2, nu=40, nv=24).color((0.38, 0.22, 0.10) if kind == 0 else (0.75, 0.45, 0.62)).mat(spec=0.3, gloss=30)
        out.append(band)
    return out

def door(axis=0):
    out = []; H = 0.98
    for s in (-1, 1):
        p = box_rounded((0.0 if axis == 0 else s * 0.40, s * 0.40 if axis == 0 else 0.0, H / 2), (0.14, 0.14, H), e=0.2, nu=40, nv=32) if False else box_rounded((s * 0.40 if axis == 1 else 0, s * 0.40 if axis == 0 else 0, H / 2), (0.16, 0.16, H), e=0.2, nu=44, nv=36)
        p.color(wood_tex((0.58, 0.36, 0.18), (3, 30, 8))).mat(spec=0.25, gloss=24).bump(40, 0.3, 2, 3); out.append(p)
    lint = box_rounded((0, 0, H - 0.04), (0.2, 0.96, 0.1) if axis == 0 else (0.96, 0.2, 0.1), e=0.2, nu=44, nv=32).color(wood_tex((0.50, 0.30, 0.15), (3, 30, 8))).mat(spec=0.25, gloss=24); out.append(lint)
    ar = cr_spline([[-0.28, 0, 0.0], [-0.28, 0, 0.55], [0.0, 0, 0.78], [0.28, 0, 0.55], [0.28, 0, 0.0]], 40) if False else None
    leafv = param(lambda U, V: np.stack([(U - 0.5) * 0.7 * (axis == 1) * 1.0 + 0 * U, (U - 0.5) * 0.7 * (axis == 0) + 0 * U, 0.05 + V * 0.65 + 0.12 * np.sin(U * math.pi)], -1), 24, 24, two_sided=True)
    leafv.color(lambda L, uv: np.array([0.78, 0.52, 0.26]) * (0.8 + 0.3 * (np.sin(uv[..., 0] * 40) * 0.5 + 0.5))[..., None]).mat(spec=0.2, gloss=20); out.append(leafv)
    return out

def bed(axis=0):
    out = []; L_, W_ = 1.7, 0.86
    fr = box_rounded((0, 0, 0.17), (L_, W_, 0.20), e=0.12, nu=80, nv=48).color(wood_tex((0.60, 0.38, 0.19), (3, 30, 30))).mat(spec=0.3, gloss=28).bump(40, 0.3, 2, 4); out.append(fr)
    for sx in (-1, 1):
        for sy_ in (-1, 1): out.append(box_rounded((sx * 0.80, sy_ * 0.38, 0.08), (0.11, 0.11, 0.17), e=0.2, nu=30, nv=24).color(wood_tex((0.50, 0.30, 0.14), (3, 30, 30))).mat(spec=0.3, gloss=26))
    hd = box_rounded((-0.84, 0, 0.42), (0.10, W_, 0.52), e=0.14, nu=48, nv=36).color(wood_tex((0.56, 0.35, 0.17), (30, 3, 30))).mat(spec=0.3, gloss=28).bump(40, 0.3, 2, 5); out.append(hd)
    def quilt(L, uv):
        ck = ((np.floor(L[..., 0] * 5.5) + np.floor(L[..., 1] * 5.5)) % 2)[..., None]
        return (np.array([0.35, 0.80, 0.70]) * ck + np.array([1.0, 0.86, 0.35]) * (1 - ck)) * (0.92 + 0.12 * fbm(L * 30, 2, 1)[..., None])
    m = box_rounded((0.12, 0, 0.35), (1.28, W_ - 0.1, 0.20), e=0.45, nu=80, nv=48).color(quilt).mat(spec=0.1, gloss=8, wrap=0.7, sss=0.2).bump(50, 0.25, 2, 3); out.append(m)
    pl = superq((-0.55, 0, 0.47), (0.26, 0.32, 0.09), 0.6, 0.7, nu=56, nv=40).color((1.0, 0.95, 0.9)).mat(spec=0.1, gloss=8, wrap=0.7, sss=0.2).bump(40, 0.2, 2, 6); out.append(pl)
    return put(out, 0 if axis == 0 else -math.pi / 2)

def table():
    out = []; top = box_rounded((0, 0, 0.62), (1.5, 0.78, 0.09), e=0.14, nu=80, nv=40).color(wood_tex((0.66, 0.44, 0.22), (3, 34, 34))).mat(spec=0.35, gloss=34).bump(34, 0.3, 2, 2); out.append(top)
    for sx in (-1, 1):
        for sy_ in (-1, 1): out.append(box_rounded((sx * 0.62, sy_ * 0.28, 0.29), (0.10, 0.10, 0.58), e=0.2, nu=30, nv=28).color(wood_tex((0.52, 0.32, 0.15), (30, 30, 3))).mat(spec=0.3, gloss=26))
    bowl = lathe(np.array([0, 0.06, 0.13, 0.17, 0.18]), np.array([0.69, 0.69, 0.74, 0.81, 0.83]), 60, cull=False).color((0.95, 0.90, 0.78)).mat(spec=0.8, gloss=90, wrap=0.4)
    put([bowl], 0, (0.30, 0.05, 0))
    for i, (dx, dy, c) in enumerate(((0.0, 0.0, (0.9, 0.12, 0.15)), (0.07, 0.05, (1.0, 0.6, 0.1)), (-0.06, 0.06, (0.95, 0.85, 0.2)), (0.02, -0.07, (0.6, 0.8, 0.25)))):
        out.append(ellipsoid((0.30 + dx, 0.05 + dy, 0.82), (0.065, 0.065, 0.06), 28, 22).color(c).mat(spec=0.9, gloss=90, wrap=0.4, sss=0.3))
    out += [bowl]
    cl = box_rounded((-0.35, -0.12, 0.70), (0.28, 0.18, 0.06), e=0.3, nu=30, nv=20).color((0.95, 0.35, 0.40)).mat(spec=0.1, gloss=10, wrap=0.6); out.append(cl)
    return out

def crate():
    out = []
    bx = box_rounded((0, 0, 0.26), (0.84, 0.84, 0.52), e=0.1, nu=64, nv=48).color(lambda L, uv: wood_tex((0.64, 0.42, 0.22), (4, 30, 30))(L, uv) * (0.82 + 0.18 * (np.abs(np.sin(L[..., 2] * 26)) ** 0.3))[..., None]).mat(spec=0.28, gloss=26).bump(40, 0.4, 2, 3); out.append(bx)
    for z in (0.03, 0.49):
        out.append(box_rounded((0, 0, z), (0.88, 0.88, 0.06), e=0.2, nu=48, nv=32).color((0.40, 0.24, 0.12)).mat(spec=0.3, gloss=30))
    for sx in (-1, 1):
        for sy_ in (-1, 1): out.append(box_rounded((sx * 0.40, sy_ * 0.40, 0.26), (0.09, 0.09, 0.56), e=0.2, nu=24, nv=24).color((0.42, 0.26, 0.13)).mat(spec=0.3, gloss=30))
    return out

def fire_stone(seed=0):
    """Toasted marshmallow ring stone: cream body, golden-brown toasted crown."""
    e = ellipsoid((0, 0, 0.070), (0.105, 0.092, 0.075), 48, 32)
    P = displaced(e, 0.5, 6, seed); P[..., 2] = np.maximum(P[..., 2], 0.004)
    s = Surf(P, closed_u=True)
    def col(L, uv):
        toast = np.clip((L[..., 2] - 0.045) / 0.095, 0, 1) * (0.5 + 0.5 * fbm(L * 22, 2, seed))
        c = np.array([0.97, 0.93, 0.86]) * (1 - toast[..., None] * 0.8) + np.array([0.74, 0.46, 0.20]) * toast[..., None] * 0.8
        return c * (0.92 + 0.16 * fbm(L * 30, 2, seed + 2)[..., None])
    s.color(col).mat(spec=0.35, gloss=30, wrap=0.55, sss=0.25).bump(40, 0.25, 2, seed)
    return [s]

def campfire():
    out = []; r = RS(2)
    for i in range(9):
        a = i * 2 * math.pi / 9 + r.uniform(-0.1, 0.1)
        b = fire_stone(i); put(b, a * 1.7, (0.42 * math.cos(a), 0.42 * math.sin(a), 0.0), r.uniform(0.9, 1.15)); out += b
    for i in range(4):
        a = i * math.pi / 2 + 0.4
        lg = tube(np.array([[0.30 * math.cos(a), 0.30 * math.sin(a), 0.05], [-0.05 * math.cos(a), -0.05 * math.sin(a), 0.22]]), 0.06, nu=18, nv=20)
        lg.color(wood_tex((0.40, 0.25, 0.13), (3, 20, 20))).mat(spec=0.1, gloss=10).bump(40, 0.5, 2, i)
        out.append(lg)
        out.append(ellipsoid((-0.05 * math.cos(a), -0.05 * math.sin(a), 0.22), (0.058, 0.058, 0.02), 20, 12).color((0.15, 0.08, 0.05)).mat(spec=0.1, emis=0.3))
    ember = ellipsoid((0, 0, 0.08), (0.2, 0.2, 0.08), 40, 24).color((1.0, 0.45, 0.1)).mat(emis=1.0, spec=0.0); out.append(ember)
    return out

def oven():
    out = []
    b = superq((0, 0, 0.42), (0.46, 0.40, 0.44), 0.5, 0.6, nu=100, nv=70).color(lambda L, uv: np.array([0.86, 0.50, 0.32]) * (0.9 + 0.2 * fbm(L * 12, 3, 4)[..., None])).mat(spec=0.25, gloss=22, wrap=0.5).bump(24, 0.4, 3, 4); out.append(b)
    dm = ellipsoid((0, 0, 0.85), (0.34, 0.30, 0.20), 64, 40).color(lambda L, uv: np.array([0.90, 0.56, 0.36]) * (0.9 + 0.2 * fbm(L * 12, 3, 5)[..., None])).mat(spec=0.25, gloss=22, wrap=0.5); out.append(dm)
    ch = tube(np.array([[-0.18, -0.10, 0.9], [-0.18, -0.10, 1.35]]), 0.085, nu=24, nv=20).color((0.55, 0.45, 0.42)).mat(spec=0.2, gloss=20).bump(30, 0.4, 2, 2); out.append(ch)
    mouth = ellipsoid((0.38, 0, 0.30), (0.10, 0.20, 0.17), 40, 30).color((0.95, 0.55, 0.15)).mat(emis=0.9); out.append(mouth)
    ring = tube(np.stack([0.40 + 0 * np.linspace(0, 6.3, 60), 0.23 * np.cos(np.linspace(0, 6.3, 60)), 0.30 + 0.20 * np.sin(np.linspace(0, 6.3, 60))], -1), 0.03, nu=12, nv=60, caps=False).color((0.30, 0.20, 0.14)).mat(spec=0.5, gloss=40); out.append(ring)
    return out

def lantern_post():
    out = [tube(np.array([[0, 0, 0], [0, 0, 1.15]]), 0.04, nu=14, nv=24).color(wood_tex((0.5, 0.3, 0.15), (30, 30, 4))).mat(spec=0.3, gloss=26)]
    out.append(tube(np.array([[0, 0, 1.12], [0.12, 0, 1.22], [0.26, 0, 1.18]]), 0.025, nu=10, nv=20).color((0.5, 0.3, 0.15)))
    out.append(ellipsoid((0.26, 0, 1.06), (0.085, 0.085, 0.12), 30, 24).color((1.0, 0.86, 0.4)).mat(emis=0.85, spec=1.0, gloss=100, alpha=0.82))
    out.append(ellipsoid((0.26, 0, 1.19), (0.07, 0.07, 0.03), 20, 14).color((0.9, 0.7, 0.2)).mat(spec=1, gloss=100))
    return out

# ----------------------------------------------------------------------------- items
def item(kind):
    out = []
    if kind == 'wood':
        for i, (x, y, a) in enumerate(((0, 0, 0.0), (0.02, 0.15, 0.1), (-0.02, 0.075, 0.1))):
            z = 0.06 if i < 2 else 0.17
            lg = tube(np.array([[-0.22, y, z], [0.22, y, z]]), 0.07, nu=24, nv=16).color(wood_tex((0.52, 0.34, 0.18), (20, 30, 30), 0.4, i)).mat(spec=0.1, gloss=10).bump(50, 0.5, 2, i); out.append(lg)
            out.append(ellipsoid((0.225, y, z), (0.012, 0.062, 0.062), 20, 16).color((0.92, 0.78, 0.5)))
            out[-1].mat(spec=0.1)
    elif kind == 'stone':
        for i, (x, y, s) in enumerate(((0, 0, 1.0), (0.17, 0.1, 0.6), (-0.15, 0.12, 0.5))):
            b = boulder(i + 3, 0.34 * s); put(b, i, (x, y, 0)); out += b
        out += put(crystal((0.0, -0.1, 0.0), (0.2, 0.0, 1.0), 0.28, 0.06, 1, 0), 0)
    elif kind == 'berries':
        lf = leaf(0.30, 0.12, 0.35, nu=10, nv=20); lf.color((0.30, 0.62, 0.15)).mat(spec=0.4, gloss=40, wrap=0.55); lf.xf(rotz(0.3), (-0.15, -0.06, 0.02)); out.append(lf)
        r = RS(3)
        for i in range(11):
            a = r.uniform(0, 6.28); d = r.uniform(0, 0.11); z = 0.045 + 0.05 * (1 - d / 0.11)
            b = ellipsoid((d * math.cos(a), d * math.sin(a), z + (0.04 if i > 6 else 0)), (0.048, 0.048, 0.044), 24, 18).color(lambda L, uv: np.array([0.22, 0.28, 0.72]) * (0.85 + 0.3 * fbm(L * 70, 2, 2)[..., None])).mat(spec=0.6, gloss=60, wrap=0.5, sss=0.4); out.append(b)
    elif kind == 'candy':
        for tl in ((0, 0, 0.09, 0.0), (0.15, 0.08, 0.07, 1.0)):
            body = ellipsoid((0, 0, 0), (0.075, 0.075, 0.11), 40, 30).color(lambda L, uv, k=tl[3]: np.where((np.sin(L[..., 2] * 55 + L[..., 0] * 30) > 0)[..., None], np.array([1.0, 0.36, 0.52]) if k < 0.5 else np.array([0.35, 0.85, 0.85]), np.array([1.0, 0.92, 0.95]))).mat(spec=1.0, gloss=110, wrap=0.45)
            wr = [body]
            for s in (-1, 1):
                w = param(lambda U, V, s=s: np.stack([(U - 0.5) * 0.14 * V, 0 * U, s * (0.10 + 0.10 * V)], -1), 14, 12, two_sided=True).color((1.0, 0.5, 0.65) if tl[3] < 0.5 else (0.4, 0.9, 0.9)).mat(spec=0.9, gloss=80, wrap=0.5)
                wr.append(w)
            put(wr, 0.8, (tl[0], tl[1], tl[2]), R=rotz(0.8) @ rotx(math.pi / 2)); out += wr
    elif kind == 'meal':
        bowl = lathe(np.array([0, 0.09, 0.17, 0.21, 0.22]), np.array([0.0, 0.01, 0.07, 0.15, 0.17]), 60, cull=False).color((0.95, 0.88, 0.72)).mat(spec=0.8, gloss=90, wrap=0.4); out.append(bowl)
        out.append(ellipsoid((0, 0, 0.10), (0.19, 0.19, 0.07), 40, 20).color((0.62, 0.40, 0.18)).mat(spec=0.3, gloss=30))
        r = RS(9)
        for i, c in enumerate(((0.9, 0.12, 0.15), (1.0, 0.6, 0.1), (0.95, 0.85, 0.2), (0.4, 0.75, 0.2), (0.7, 0.2, 0.6), (0.9, 0.12, 0.15), (1.0, 0.6, 0.1))):
            a = i * 0.9; d = 0.08 + 0.02 * (i % 2)
            out.append(superq((d * math.cos(a) * (0 if i == 6 else 1), d * math.sin(a) * (0 if i == 6 else 1), 0.19 + (0.03 if i == 6 else 0)), (0.05, 0.05, 0.045), 0.6, 0.6, nu=28, nv=22).color(c).mat(spec=0.9, gloss=80, wrap=0.5, sss=0.4))
    return out

# ----------------------------------------------------------------------------- fauna
def _face_eyes(L, base, ea=0.075, ez=0.0, rx=0.034, rz=0.044, zc=0.0, k=1.0):
    return base

def strawberry(yaw_expr='happy', pose=None):
    p = pose or dict(hop=0.0, squash=1.0, lean=0.0, leaf=0.0)
    tt = np.linspace(0, 1, 120); H = 0.33; R = 0.20
    rr = R * np.sin(math.pi * np.clip(tt, 0, 1) ** 1.15) ** 0.72
    z = 0.06 + H * tt
    body = lathe(rr, z, 150)
    def col(L, uv):
        a = np.arctan2(L[..., 1], L[..., 0]); zz = L[..., 2]
        c = np.array([0.90, 0.10, 0.16]) * (0.85 + 0.3 * fbm(L * 8, 3, 3)[..., None]); c = c * (0.8 + 0.3 * np.clip((zz - 0.05) / H, 0, 1))[..., None] + np.array([0.1, 0, 0])
        row = np.floor((zz) / 0.052); ph = np.where(row % 2 == 0, 0.0, 0.5); aa = (a / (2 * math.pi) * 14 + ph) % 1.0; zz_ = ((zz) / 0.052) % 1.0
        d = ((aa - 0.5) / 0.25) ** 2 + ((zz_ - 0.5) / 0.30) ** 2; seed = (1 - smoothstep(0.7, 1.0, d)) * (L[..., 0] > -0.30)
        face = (L[..., 0] > 0.0)  # keep seeds off the face
        seed = seed * (1 - np.exp(-(((a) / 0.65) ** 2 + ((zz - 0.24) / 0.11) ** 2)))
        pit = (1 - smoothstep(0.9, 1.5, d)) * 0.35
        c = c * (1 - pit[..., None] * 0.5) + np.array([1.0, 0.85, 0.30]) * seed[..., None] * 0.95
        # eyes + smile
        ax = a * 0.2; ez_ = 0.25
        for s in (-1, 1):
            e = ((ax - s * 0.060) / 0.030) ** 2 + ((zz - ez_) / 0.040) ** 2; c = np.where(((e < 1.0) & (L[..., 0] > 0))[..., None], np.array([0.08, 0.03, 0.03]), c)
            hl = ((ax - s * 0.060 + 0.010) / 0.011) ** 2 + ((zz - ez_ - 0.016) / 0.014) ** 2; c = np.where(((hl < 1.0) & (L[..., 0] > 0))[..., None], np.array([1, 1, 1.0]), c)
        u = np.clip(ax / 0.035, -1, 1); cur = 0.185 - 0.016 * (1 - u ** 2); sm = (np.abs(zz - cur) < 0.007) & (np.abs(ax) < 0.035) & (L[..., 0] > 0)
        c = np.where(sm[..., None], np.array([0.30, 0.04, 0.06]), c)
        for s in (-1, 1):
            bl = np.exp(-(((ax - s * 0.115) / 0.032) ** 2 + ((zz - 0.205) / 0.020) ** 2)); c = c * (1 - 0.5 * bl[..., None] * (L[..., 0] > 0)[..., None]) + np.array([1.0, 0.55, 0.60]) * 0.5 * (bl * (L[..., 0] > 0))[..., None]
        return c
    body.color(col).mat(spec=0.9, gloss=70, wrap=0.5, sss=0.5).bump(60, 0.1, 2, 4)
    parts = [body]
    capz = 0.05 + H * 0.99
    for i in range(6):
        lf = leaf(0.15, 0.055, 0.5, nu=8, nv=20).color(lambda L, uv: np.array([0.20, 0.52, 0.10]) * (1 - uv[..., 1:2]) + np.array([0.5, 0.8, 0.2]) * uv[..., 1:2]).mat(spec=0.4, gloss=40, wrap=0.6, sss=0.5)
        lf.xf(rot(0, -0.55 + 0.25 * p['leaf'] * (-1) ** i, i * math.pi / 3), (0, 0, capz)); parts.append(lf)
    parts.append(tube(np.array([[0, 0, capz - 0.02], [0.01, 0, capz + 0.09]]), 0.012, nu=10, nv=10).color((0.3, 0.6, 0.15)))
    out = []
    for m in parts:
        m.xf(np.diag([1 / math.sqrt(p['squash']), 1 / math.sqrt(p['squash']), p['squash']]), (0, 0, 0)); out.append(m)
    for s in (-1, 1):
        ft = ellipsoid((0.06, s * 0.062, 0.035), (0.075, 0.05, 0.04), 28, 20).color((0.95, 0.85, 0.65)).mat(spec=0.3, gloss=30, wrap=0.5)
        ft.xf(None, (0, 0, p.get('foot', 0) * (1 if s > 0 else -1))); out.append(ft)
    for m in out: m.xf(roty(p['lean']), (0, 0, p['hop']))
    return out

def ptero(flap=0.0, size=1.0):
    """flap in [-1,1]: wing angle. Faces +x. Origin = point under the body on the ground; body at z=0.0 relative (translated by caller)."""
    out = []
    body_path = cr_spline([[0.30, 0, 0.04], [0.12, 0, 0.0], [-0.08, 0, -0.03], [-0.30, 0, -0.02], [-0.62, 0, 0.0]], 50)
    def br(t): return 0.12 * np.sin(np.pi * np.clip(t * 0.95 + 0.05, 0, 1)) ** 0.7 * (1 - 0.7 * t ** 2) + 0.01
    tr = tube(body_path, br, nu=36, nv=50)
    tr.color(lambda L, uv: np.where((L[..., 2] < -0.02)[..., None], np.array([1.0, 0.86, 0.55]), np.array([0.96, 0.52, 0.14])) * (0.9 + 0.2 * fbm(L * 40, 2, 3)[..., None])).mat(spec=0.5, gloss=40, wrap=0.5, sss=0.4).bump(60, 0.2, 2, 4); out.append(tr)
    head = ellipsoid((0.42, 0, 0.09), (0.12, 0.085, 0.085), 40, 30).color((0.97, 0.56, 0.16)).mat(spec=0.5, gloss=40, wrap=0.5, sss=0.4).bump(70, 0.2, 2, 5); out.append(head)
    beak = tube(np.array([[0.46, 0, 0.09], [0.66, 0, 0.075]]), lambda t: 0.055 * (1 - 0.8 * t) + 0.012, nu=20, nv=20).color(lambda L, uv: np.array([1.0, 0.82, 0.25]) * (1 - np.clip((L[..., 0] - 0.6) * 20, 0, 1))[..., None] + np.array([0.3, 0.2, 0.1]) * np.clip((L[..., 0] - 0.6) * 20, 0, 1)[..., None]).mat(spec=0.7, gloss=70, wrap=0.4); out.append(beak)
    crest = param(lambda U, V: np.stack([0.40 - 0.28 * V * (0.4 + 0.6 * U) * 1.0, 0 * U, 0.14 + 0.10 * V * (1 - U * 0.5) * 1.0 + 0.0 * U], -1), 12, 24, two_sided=True)
    crest.color(lambda L, uv: np.array([0.95, 0.30, 0.15]) * (1 - uv[..., 1:2]) + np.array([1.0, 0.7, 0.2]) * uv[..., 1:2]).mat(spec=0.5, gloss=40, wrap=0.6, sss=0.5); out.append(crest)
    for s in (-1, 1):
        eye = ellipsoid((0.46, s * 0.065, 0.12), (0.032, 0.025, 0.036), 24, 18).color((0.06, 0.03, 0.02)).mat(spec=1.0, gloss=140); out.append(eye)
        out.append(ellipsoid((0.462, s * 0.082, 0.132), (0.010, 0.006, 0.012), 12, 10).color((1, 1, 1)).mat(emis=0.6))
    tail = tube(cr_spline([[-0.60, 0, 0.0], [-0.80, 0, -0.04], [-1.0, 0, 0.0]], 20), lambda t: 0.04 * (1 - t) + 0.01, nu=14, nv=20).color((0.95, 0.5, 0.14)).mat(spec=0.4, gloss=30); out.append(tail)
    out.append(param(lambda U, V: np.stack([-0.98 - 0.16 * V, (U - 0.5) * 0.12 * (0.3 + V), 0.0 + 0.0 * U], -1), 8, 12, two_sided=True).color((0.95, 0.35, 0.15)).mat(spec=0.4, gloss=30))
    th = flap * 0.9
    for s in (-1, 1):
        def ry(v): c, sn = math.cos(th), math.sin(th); return np.array([v[0], v[1] * c - 0 * sn, v[2] + abs(v[1]) * math.tan(0) + (v[1] * s) * sn * 1.0 * 0 + abs(v[1]) * sn * 1.0])
        # leading edge points in wing-local (before flap)
        S_ = np.array([0.16, s * 0.09, 0.04]); Wr = np.array([0.12, s * 0.62, 0.10]); Tp = np.array([-0.30, s * 1.12, 0.06])
        def flapped(p, k):
            d = p - S_; ang = th * k * s * -1  # rotate about x axis through shoulder
            c, sn = math.cos(ang), math.sin(ang); return S_ + np.array([d[0], d[1] * c - d[2] * sn, d[1] * sn + d[2] * c])
        Wf = flapped(Wr, 1.0); Tf = flapped(Tp, 1.35)
        lead = cr_spline([S_, (S_ + Wf) / 2 + np.array([0.0, 0, 0.02]), Wf, Tf], 40)
        trail_pts = [np.array([-0.30, s * 0.08, 0.0]), flapped(np.array([-0.22, s * 0.60, 0.04]), 1.0), flapped(np.array([-0.38, s * 0.88, 0.04]), 1.2), Tf]
        trail = cr_spline(trail_pts, 40); sc = 0.04 * np.sin(np.linspace(0, 6 * math.pi, 40)) * np.linspace(0, 1, 40); trail[:, 0] -= np.abs(sc)
        mem = param(lambda U, V: lead[np.minimum((V * 39).astype(int), 39)] * (1 - U[..., None]) + trail[np.minimum((V * 39).astype(int), 39)] * U[..., None] + np.stack([0 * U, 0 * U, -0.03 * np.sin(U * 3.14)], -1), 14, 40, two_sided=True)
        # (param passes arrays shaped (nv,nu); indexing with V ok)
        mem.color(lambda L, uv: (np.array([1.0, 0.62, 0.20]) * (1 - uv[..., 0:1]) + np.array([0.98, 0.78, 0.40]) * uv[..., 0:1]) * (0.88 + 0.12 * np.abs(np.sin(uv[..., 1:2] * 50)))).mat(spec=0.2, gloss=18, wrap=0.75, sss=0.9)
        out.append(mem)
        out.append(tube(lead, lambda t: 0.022 * (1 - 0.7 * t) + 0.007, nu=12, nv=40).color((0.9, 0.42, 0.12)).mat(spec=0.4, gloss=30))
    for s in (-1, 1): out.append(tube(np.array([[-0.05, s * 0.04, -0.08], [-0.10, s * 0.06, -0.22]]), 0.018, nu=10, nv=10).color((0.95, 0.5, 0.15)))
    for m in out: m.xf(None, (0, 0, 0), size)
    return out

def amoeba(phase=0.0, face_yaw=0.0):
    out = []; r = RS(1); R_ = 0.42
    def f(U, V):
        th = U * 2 * math.pi; ph = (V * 0.998 + 0.001) * math.pi
        d = np.stack([np.sin(ph) * np.cos(th), np.sin(ph) * np.sin(th), np.cos(ph)], -1)
        ph_ = phase * 2 * math.pi; off = 0.45 * np.array([math.cos(ph_), math.sin(ph_), math.sin(ph_ * 2) * 0.5])
        n = fbm(d * 1.5 + off + 7.0, 3, 5); n2 = fbm(d * 3.2 - off * 1.5, 2, 8)
        rad = R_ * (0.82 + 0.55 * (n - 0.5) + 0.10 * (n2 - 0.5)); sq = np.array([1.0, 1.0, 0.72])
        return d * rad[..., None] * sq + np.array([0, 0, 0.30])
    shell = param(f, 120, 80, closed_u=True, cull=False)
    shell.color(lambda L, uv: np.array([0.35, 0.92, 0.85]) * (0.9 + 0.2 * fbm(L * 6, 2, 3)[..., None])).mat(spec=1.0, gloss=110, wrap=0.6, sss=0.8, alpha=0.46)
    out.append(shell)
    nuc = ellipsoid((0.02, 0, 0.30), (0.14, 0.14, 0.12), 50, 36).color((0.78, 0.30, 0.72)).mat(spec=0.8, gloss=80, wrap=0.55, sss=0.5, emis=0.15).bump(30, 0.1, 2, 1); out.append(nuc)
    out.append(ellipsoid((0.04, 0.0, 0.31), (0.06, 0.06, 0.05), 28, 22).color((1.0, 0.82, 0.4)).mat(spec=0.9, gloss=90, emis=0.25))
    for i, (c, s_, col) in enumerate((((-0.18, 0.12, 0.22), 0.07, (1.0, 0.75, 0.25)), ((0.16, -0.18, 0.28), 0.06, (0.45, 0.85, 0.35)), ((-0.12, -0.17, 0.34), 0.055, (0.95, 0.45, 0.55)),
                                         ((0.22, 0.14, 0.34), 0.05, (0.45, 0.65, 1.0)), ((-0.25, -0.02, 0.38), 0.045, (0.55, 0.95, 0.6)))):
        out.append(ellipsoid(c, (s_, s_, s_ * 0.9), 28, 22).color(col).mat(spec=1.0, gloss=100, wrap=0.5, sss=0.6, emis=0.2))
    for s in (-1, 1):
        out.append(ellipsoid((0.30, s * 0.10, 0.36), (0.050, 0.040, 0.060), 28, 22).color((0.05, 0.03, 0.05)).mat(spec=1.0, gloss=150))
        out.append(ellipsoid((0.335, s * 0.10 - 0.012, 0.385), (0.016, 0.012, 0.020), 14, 10).color((1, 1, 1)).mat(emis=0.7))
    mouth = param(lambda U, V: np.stack([0.34 + 0 * U, (U - 0.5) * 0.12, 0.24 - 0.025 * (1 - (2 * U - 1) ** 2) + 0.0 * V], -1), 16, 4, two_sided=True).color((0.25, 0.05, 0.12)).mat(spec=0.3)
    for m in out: m.xf(rotz(face_yaw), (0, 0, 0))
    return out
