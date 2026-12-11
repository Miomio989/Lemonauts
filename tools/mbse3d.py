"""
mbse3d - MBSE offline sprite renderer (dev tool, NOT shipped in the game runtime).

Pipeline
  parametric high-density meshes (lathes, sweeps, superellipsoids)  ->  procedural normal-map bump
  -> orthographic 2:1 iso camera (az 45deg / el 30deg) -> z-buffered dense surface splatting at 3-4x
  supersampling -> deferred shading (wrap diffuse, hue-shifted painterly shadow ramp, hemisphere
  ambient, normal-aware SSAO, double-lobe specular, back rim-light, fake SSS, emissive, translucent
  glass pass) -> premultiplied box downsample -> RGBA sprite + baked soft ground-shadow sprite.
"""
import math
import numpy as np
from PIL import Image, ImageFilter

# ----------------------------------------------------------------------------- camera
TW = 96                                   # tile width in px (tile = 96x48 diamond)
C45 = math.cos(math.radians(45)); S45 = math.sin(math.radians(45))
EL = math.radians(30)
S = TW / (2 * C45)                        # px per world unit on screen
K1, K2, K3 = C45 * S, S45 * math.sin(EL) * S, math.cos(EL) * S
CAM = np.array([math.cos(EL) * C45, math.cos(EL) * S45, math.sin(EL)])   # towards camera

def project(P):
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    return (x - y) * K1, (x + y) * K2 - z * K3, x * CAM[0] + y * CAM[1] + z * CAM[2]

def unit(v):
    v = np.asarray(v, float); return v / np.linalg.norm(v)

_left = np.array([-C45, C45, 0.0]); _camh = np.array([C45, S45, 0.0])
LIGHT = unit(0.95 * _left + 0.45 * _camh + np.array([0, 0, 1.05]))       # key (sun) - upper left
RIMDIR = unit(-0.8 * _left - 0.9 * _camh + np.array([0, 0, 0.7]))        # back-right rim
KEYTINT = np.array([1.10, 1.01, 0.86]); SHTINT = np.array([0.80, 0.70, 1.0])
SKY = np.array([0.55, 0.72, 1.0]); BOUNCE = np.array([0.95, 0.78, 0.42]); RIMCOL = np.array([0.55, 0.85, 1.0])
SHADOW_L = unit(0.9 * _left + 0.15 * _camh + np.array([0, 0, 1.5]))       # shadow casting light

# ----------------------------------------------------------------------------- math helpers
def hexc(h):
    h = h.lstrip('#'); return np.array([int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])

def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-9), 0, 1); return t * t * (3 - 2 * t)

def mix(a, b, t):
    return a + (b - a) * t

def rotx(a): c, s = math.cos(a), math.sin(a); return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
def roty(a): c, s = math.cos(a), math.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
def rotz(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
def rot(rx=0, ry=0, rz=0): return rotz(rz) @ roty(ry) @ rotx(rx)

def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.uint32) * np.uint32(73856093)) ^ (iy.astype(np.uint32) * np.uint32(19349663)) \
        ^ (iz.astype(np.uint32) * np.uint32(83492791)) ^ np.uint32((seed * 2654435761) % (2 ** 32))
    h ^= h >> np.uint32(13); h *= np.uint32(1274126177); h ^= h >> np.uint32(16)
    return h.astype(np.float64) / 4294967295.0

def noise3(p, seed=0):
    f = np.floor(p); i = f.astype(np.int64); t = p - f; t = t * t * (3 - 2 * t)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (t[..., 0] if dx else 1 - t[..., 0]) * (t[..., 1] if dy else 1 - t[..., 1]) * (t[..., 2] if dz else 1 - t[..., 2])
                out = out + w * _hash(i[..., 0] + dx, i[..., 1] + dy, i[..., 2] + dz, seed)
    return out

def fbm(p, octaves=3, seed=0, gain=0.5, lac=2.03):
    a, tot, out = 1.0, 0.0, 0.0
    for o in range(octaves):
        out = out + a * noise3(p * (lac ** o), seed + o * 17); tot += a; a *= gain
    return out / tot

# ----------------------------------------------------------------------------- surfaces
class Surf:
    def __init__(self, P, uv=None, closed_u=False, two_sided=False, orient=None, cull=True):
        P = np.asarray(P, np.float64)
        self.P = P; self.H, self.W = P.shape[:2]
        self.closed_u = closed_u; self.two_sided = two_sided; self.cull = cull and not two_sided
        if uv is None:
            u = np.linspace(0, 1, self.W, endpoint=not closed_u); v = np.linspace(0, 1, self.H)
            U, V = np.meshgrid(u, v); uv = np.stack([U, V], -1)
        self.uv = uv; self.L = P.copy()
        self.N = self._normals(orient)
        self.alb = np.full(P.shape, 0.7)
        self.m = np.zeros(P.shape[:2] + (5,)); self.m[..., 0] = .25; self.m[..., 1] = 24; self.m[..., 2] = .3
        self.alpha = 1.0

    def _normals(self, orient):
        P = self.P
        du = (np.roll(P, -1, 1) - np.roll(P, 1, 1)) if self.closed_u else np.gradient(P, axis=1)
        dv = np.gradient(P, axis=0)
        n = np.cross(du, dv); l = np.linalg.norm(n, axis=-1, keepdims=True)
        c = P.reshape(-1, 3).mean(0)
        rad = P - c; rad /= np.maximum(np.linalg.norm(rad, axis=-1, keepdims=True), 1e-12)
        n = np.where(l < 1e-13, rad, n / np.maximum(l, 1e-13))
        if orient is None:
            if np.sum(n * (P - c)) < 0: n = -n
        else:
            n = n * orient
        return n

    # --- appearance
    def color(self, c):
        if callable(c): c = c(self.L, self.uv)
        self.alb = np.broadcast_to(np.asarray(c, np.float64), self.P.shape).copy(); return self

    def mat(self, spec=None, gloss=None, wrap=None, emis=None, sss=None, alpha=None):
        for k, v in enumerate((spec, gloss, wrap, emis, sss)):
            if v is None: continue
            if callable(v): v = v(self.L, self.uv)
            self.m[..., k] = v
        if alpha is not None: self.alpha = alpha
        return self

    def bump(self, scale=8.0, amp=0.25, octaves=3, seed=0, aniso=(1, 1, 1)):
        a = np.array(aniso, float); p = self.L * scale * a; e = 0.02
        g = np.zeros_like(p)
        for k in range(3):
            d = np.zeros(3); d[k] = e
            g[..., k] = (fbm(p + d, octaves, seed) - fbm(p - d, octaves, seed)) / (2 * e) * scale * a[k]
        g = g - np.sum(g * self.N, -1, keepdims=True) * self.N
        n = self.N - amp * g * 0.08
        self.N = n / np.linalg.norm(n, axis=-1, keepdims=True); return self

    def shade_albedo(self, fn):
        self.alb = np.clip(fn(self.alb, self.L, self.uv), 0, 1.6); return self

    def xf(self, R=None, t=(0, 0, 0), s=1.0):
        R = np.eye(3) if R is None else R
        self.P = (self.P * s) @ R.T + np.asarray(t, float)
        Ni = np.linalg.inv(R).T; n = self.N @ Ni.T
        self.N = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12); return self

    def copy(self):
        import copy as _c; return _c.deepcopy(self)

def xf_all(model, R=None, t=(0, 0, 0), s=1.0, pivot=(0, 0, 0)):
    """rotate model about pivot, then translate"""
    pv = np.asarray(pivot, float); R = np.eye(3) if R is None else R
    for m in model:
        m.xf(None, -pv); m.xf(R, pv + np.asarray(t, float), s)
    return model

# ----------------------------------------------------------------------------- mesh builders
def param(fn, nu, nv, u0=0.0, u1=1.0, v0=0.0, v1=1.0, closed_u=False, **kw):
    u = np.linspace(u0, u1, nu, endpoint=not closed_u); v = np.linspace(v0, v1, nv)
    U, V = np.meshgrid(u, v)
    return Surf(fn(U, V), closed_u=closed_u, **kw)

def lathe(r, z, nu=96, **kw):
    r = np.asarray(r, float); z = np.asarray(z, float)
    th = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    P = np.stack([r[:, None] * np.cos(th)[None], r[:, None] * np.sin(th)[None], np.repeat(z[:, None], nu, 1)], -1)
    return Surf(P, closed_u=True, **kw)

def ellipsoid(c=(0, 0, 0), r=(1, 1, 1), nu=96, nv=64, **kw):
    def f(U, V):
        th = U * 2 * math.pi; ph = (V * 0.998 + 0.001) * math.pi
        return np.stack([c[0] + r[0] * np.sin(ph) * np.cos(th), c[1] + r[1] * np.sin(ph) * np.sin(th), c[2] + r[2] * np.cos(ph)], -1)
    return param(f, nu, nv, closed_u=True, **kw)

def _arc_t(fx, fy, n, t0, t1, closed=False, N=3000):
    t = np.linspace(t0, t1, N); x, y = fx(t), fy(t)
    sa = np.concatenate([[0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))]); sa /= sa[-1]
    q = np.linspace(0, 1, n + 1 if closed else n)
    if closed: q = q[:-1]
    return np.interp(q, sa, t)

def superq(c=(0, 0, 0), r=(1, 1, 1), e1=0.3, e2=0.3, nu=96, nv=64, **kw):
    """superellipsoid / rounded box, parameters resampled to uniform arc length so flat faces are sampled evenly."""
    sg = lambda x, e: np.sign(x) * np.abs(x) ** e
    if e1 < 0.35 or e2 < 0.35: nu, nv = int(nu * 1.6), int(nv * 1.6)
    th = _arc_t(lambda t: r[0] * sg(np.cos(t), e2), lambda t: r[1] * sg(np.sin(t), e2), nu, -math.pi, math.pi, closed=True)
    ravg = 0.5 * (r[0] + r[1]); eps = 0.0
    ph = _arc_t(lambda t: ravg * sg(np.cos(t), e1), lambda t: r[2] * sg(np.sin(t), e1), nv, -math.pi / 2 + eps, math.pi / 2 - eps)
    TH, PH = np.meshgrid(th, ph)
    x = sg(np.cos(PH), e1) * sg(np.cos(TH), e2); y = sg(np.cos(PH), e1) * sg(np.sin(TH), e2); z = sg(np.sin(PH), e1)
    P = np.stack([c[0] + r[0] * x, c[1] + r[1] * y, c[2] + r[2] * z], -1)
    return Surf(P, closed_u=True, **kw)

def cr_spline(pts, n):
    pts = np.asarray(pts, float); p = np.vstack([2 * pts[0] - pts[1], pts, 2 * pts[-1] - pts[-2]])
    segs = len(pts) - 1; t = np.linspace(0, segs, n); i = np.minimum(t.astype(int), segs - 1); f = (t - i)[:, None]
    p0, p1, p2, p3 = p[i], p[i + 1], p[i + 2], p[i + 3]
    return 0.5 * ((2 * p1) + (-p0 + p2) * f + (2 * p0 - 5 * p1 + 4 * p2 - p3) * f ** 2 + (-p0 + 3 * p1 - 3 * p2 + p3) * f ** 3)

def tube(path, radius, nu=28, nv=None, caps=True, **kw):
    """sweep a circle along a path (n,3). radius: float or callable(t). hemispherical caps."""
    path = np.asarray(path, float)
    if nv is None: nv = max(24, len(path))
    seg = np.linalg.norm(np.diff(path, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)]); Lp = cum[-1]
    tt = (1 - np.cos(np.linspace(0, math.pi, nv))) / 2
    pts = np.stack([np.interp(tt * Lp, cum, path[:, k]) for k in range(3)], -1)
    rf = radius if callable(radius) else (lambda t, r=radius: r + 0 * t)
    r = np.asarray(rf(tt), float) * np.ones(nv)
    if caps:
        s = tt * Lp; r0, r1 = r[0], r[-1]
        c0 = np.sqrt(np.clip(1 - ((r0 - s) / max(r0, 1e-6)) ** 2, 0, 1)); c0 = np.where(s < r0, c0, 1)
        c1 = np.sqrt(np.clip(1 - ((r1 - (Lp - s)) / max(r1, 1e-6)) ** 2, 0, 1)); c1 = np.where(Lp - s < r1, c1, 1)
        r = r * c0 * c1
    T = np.gradient(pts, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12)
    a = np.array([0, 0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    Nn = np.zeros_like(pts); Bn = np.zeros_like(pts); n = np.cross(T[0], a); n /= np.linalg.norm(n)
    for i in range(nv):
        n = n - np.dot(n, T[i]) * T[i]; n /= np.linalg.norm(n); Nn[i] = n; Bn[i] = np.cross(T[i], n)
    th = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    P = pts[:, None, :] + r[:, None, None] * (np.cos(th)[None, :, None] * Nn[:, None, :] + np.sin(th)[None, :, None] * Bn[:, None, :])
    uv = np.stack(np.meshgrid(np.linspace(0, 1, nu, endpoint=False), tt), -1)
    return Surf(P, uv=uv, closed_u=True, **kw)

def leaf(length=0.3, width=0.12, curl=0.5, twist=0.0, nu=14, nv=40, droop=0.4, **kw):
    """two-sided leaf blade lying along +x, rising in z; midrib curved."""
    def f(U, V):
        t = V; w = width * np.sin(np.pi * np.clip(t, 0, 1) ** 0.8) ** 0.9 * (1 - 0.25 * t)
        x = length * t; z = curl * length * (t - droop * t ** 2) ; y = (U - 0.5) * 2 * w
        z = z - 0.18 * np.abs(y) * 1.0 + 0.0 * twist  # V-fold along the midrib
        return np.stack([x, y, z], -1)
    s = param(f, nu, nv, two_sided=True, **kw); return s

class Multi:
    """group of Surf behaving like one (chained material calls apply to all parts)"""
    def __init__(self, parts): self.parts = parts
    def _each(self, name, *a, **k):
        for p in self.parts: getattr(p, name)(*a, **k)
        return self
    def color(self, *a, **k): return self._each('color', *a, **k)
    def mat(self, *a, **k): return self._each('mat', *a, **k)
    def bump(self, *a, **k): return self._each('bump', *a, **k)
    def xf(self, *a, **k): return self._each('xf', *a, **k)
    def shade_albedo(self, *a, **k): return self._each('shade_albedo', *a, **k)
    def copy(self): return Multi([p.copy() for p in self.parts])

def flat(lst):
    out = []
    for s in lst: out.extend(flat(s.parts) if isinstance(s, Multi) else [s])
    return out

def box_rounded(c, size, e=0.12, nu=0, nv=0, **kw):
    """box = 6 dense flat faces + 12 rounded edge tubes (robust, hole-free)"""
    hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2; h = np.array([hx, hy, hz]); c = np.asarray(c, float); parts = []
    for k in range(3):
        a, b = [i for i in range(3) if i != k]
        for sgn in (-1, 1):
            ua = np.linspace(-1, 1, 26); ub = np.linspace(-1, 1, 26); A, B = np.meshgrid(ua, ub); P = np.zeros(A.shape + (3,))
            P[..., k] = sgn * h[k]; P[..., a] = A * h[a]; P[..., b] = B * h[b]
            parts.append(Surf(P + c, two_sided=True))
    r = max(0.006, min(size) * 0.06)
    for k in range(3):
        a, b = [i for i in range(3) if i != k]
        for sa in (-1, 1):
            for sb in (-1, 1):
                p0 = np.zeros(3); p1 = np.zeros(3); p0[k] = -h[k]; p1[k] = h[k]; p0[a] = p1[a] = sa * h[a]; p0[b] = p1[b] = sb * h[b]
                parts.append(tube(np.array([p0 + c, p1 + c]), r, nu=10, nv=24, caps=True))
    return Multi(parts)

def dens(size_world, ss=4, k=1.8):
    return int(max(12, size_world * S * ss * k))

# ----------------------------------------------------------------------------- rendering
def _up(a, fu, fv, closed):
    if a.ndim == 2: a = a[..., None]
    H, W = a.shape[:2]
    if fv > 1:
        idx = np.linspace(0, H - 1, (H - 1) * fv + 1); i0 = np.minimum(np.floor(idx).astype(int), H - 2); f = (idx - i0)[:, None, None]
        a = a[i0] * (1 - f) + a[i0 + 1] * f
    if fu > 1:
        if closed:
            idx = np.arange(W * fu) / fu; i0 = np.floor(idx).astype(int); i1 = (i0 + 1) % W
        else:
            idx = np.linspace(0, W - 1, (W - 1) * fu + 1); i0 = np.minimum(np.floor(idx).astype(int), W - 2); i1 = i0 + 1
        f = (idx - i0)[None, :, None]; a = a[:, i0] * (1 - f) + a[:, i1] * f
    return a

def _prep(s, ss, full=True, target=0.42):
    """auto-upsample the surface grid so every cell is < `target` supersampled pixels."""
    sx, sy, _ = project(s.P)
    def cell(axis):
        if s.P.shape[axis] < 2: return 0.0
        d = np.hypot(np.diff(sx, axis=axis), np.diff(sy, axis=axis))[::3, ::3] * ss
        return float(np.percentile(d, 98.5)) if d.size else 0.0
    fu = int(min(16, max(1, math.ceil(cell(1) / target)))); fv = int(min(16, max(1, math.ceil(cell(0) / target))))
    while s.H * fv * s.W * fu > 4.5e6 and (fu > 1 or fv > 1):
        if fu >= fv: fu -= 1
        else: fv -= 1
    P = _up(s.P, fu, fv, s.closed_u).astype(np.float32)
    if not full: return P.reshape(-1, 3), None, None, None
    N = _up(s.N, fu, fv, s.closed_u).astype(np.float32); N /= np.maximum(np.linalg.norm(N, axis=-1, keepdims=True), 1e-9)
    A = _up(s.alb, fu, fv, s.closed_u).astype(np.float32); M = _up(s.m, fu, fv, s.closed_u).astype(np.float32)
    return P.reshape(-1, 3), N.reshape(-1, 3), A.reshape(-1, 3), M.reshape(-1, 5)

NA = 15

def _splat(surfs, Hs, Ws, axs, ays, ss, Zref=None):
    G = np.zeros((Hs * Ws, NA), np.float32); Z = np.full(Hs * Ws, -1e9, np.float32)
    for s in surfs:
        P, Np, Alb, Mm = _prep(s, ss); sx, sy, d = project(P)
        ix = np.floor(sx * ss + axs).astype(np.int64); iy = np.floor(sy * ss + ays).astype(np.int64)
        ok = (ix >= 0) & (ix < Ws) & (iy >= 0) & (iy < Hs)
        if s.cull: ok &= (Np @ CAM) > -0.4
        if not ok.any(): continue
        src_all = np.nonzero(ok)[0]; idx = (iy * Ws + ix)[ok]; z = d[ok]
        order = np.argsort(z, kind='stable'); idx = idx[order]; src_all = src_all[order]
        tmp = np.full(Hs * Ws, -1, np.int64); tmp[idx] = src_all
        pix = np.nonzero(tmp >= 0)[0]; src = tmp[pix]; zz = d[src]
        ref = Z[pix] if Zref is None else np.maximum(Z[pix], Zref[pix])
        win = zz > ref; pix = pix[win]; src = src[win]
        if len(pix) == 0: continue
        Z[pix] = zz[win]
        N = Np[src]
        if s.two_sided:
            back = (N @ CAM) < 0; N = np.where(back[:, None], -N, N)
        a = np.empty((len(src), NA), np.float32)
        a[:, 0:3] = N; a[:, 3:6] = Alb[src]; a[:, 6:11] = Mm[src]
        a[:, 11] = s.alpha; a[:, 12:15] = P[src]
        G[pix] = a
    return G.reshape(Hs, Ws, NA), Z.reshape(Hs, Ws)

def _holefill(G, Z):
    cov = Z > -1e8; cnt = np.zeros(Z.shape); bz = np.full(Z.shape, -1e9, np.float32); bg = np.zeros_like(G)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0: continue
            Zs = np.roll(np.roll(Z, dy, 0), dx, 1); Gs = np.roll(np.roll(G, dy, 0), dx, 1)
            cnt += Zs > -1e8; up = Zs > bz; bz = np.where(up, Zs, bz); bg = np.where(up[..., None], Gs, bg)
    holes = (~cov) & (cnt >= 5)
    G[holes] = bg[holes]; Z[holes] = bz[holes]; return G, Z

def _ao(G, Z, ss, radius=0.13, nsamp=14):
    cov = Z > -1e8; P = G[..., 12:15]; N = G[..., 0:3]; occ = np.zeros(Z.shape, np.float32)
    rpx = radius * S * ss; rng = np.random.RandomState(3); tot = 0
    for k in range(nsamp):
        ang = 2 * math.pi * (k / nsamp) + 0.7 * (k % 3); rr = rpx * (0.3 + 0.7 * ((k * 0.618) % 1.0))
        dx, dy = int(round(math.cos(ang) * rr)), int(round(math.sin(ang) * rr))
        if dx == 0 and dy == 0: continue
        Ps = np.roll(np.roll(P, dy, 0), dx, 1); cs = np.roll(np.roll(cov, dy, 0), dx, 1)
        d = Ps - P; dist = np.linalg.norm(d, axis=-1) + 1e-6
        cosang = np.sum(N * d, -1) / dist
        o = np.clip(cosang - 0.12, 0, 1) * np.clip(1 - dist / (radius * 1.6), 0, 1) * cs
        occ += o; tot += 1
    return np.clip(1 - 1.9 * occ / max(tot, 1), 0, 1)

def _shade(G, Z, ss, ao=True, light=LIGHT):
    N = G[..., 0:3].astype(np.float64); alb = G[..., 3:6].astype(np.float64)
    spec = G[..., 6]; gloss = G[..., 7]; wrap = G[..., 8]; emis = G[..., 9]; sss = G[..., 10]
    nl = np.sum(N * light, -1); d = np.clip((nl + wrap) / (1 + wrap), 0, 1)
    shadowcol = (np.clip(alb, 0, 1) ** 1.5) * SHTINT * 0.78
    litcol = alb * KEYTINT
    t = smoothstep(0.04, 0.72, d)[..., None]
    base = shadowcol + (litcol * (0.92 + 0.14 * d[..., None]) - shadowcol) * t
    nz = N[..., 2:3]
    base = base + alb * SKY * (0.5 + 0.5 * nz) * 0.16 + alb * BOUNCE * (0.5 - 0.5 * nz) * 0.14
    aoterm = _ao(G, Z, ss) if ao else np.ones(Z.shape)
    base = base * (SHTINT * 0.35 + 0.65 + (1 - SHTINT * 0.35 - 0.65) * aoterm[..., None]) * (0.45 + 0.55 * aoterm[..., None])
    ndv = np.clip(N @ CAM, 0, 1); rim = (1 - ndv) ** 2.4
    rl = np.clip(np.sum(N * RIMDIR, -1) + 0.25, 0, 1)
    base = base + RIMCOL * (rim * rl * 0.55)[..., None] * (0.55 + 0.45 * np.clip(alb, 0, 1))
    base = base * (1 - 0.20 * ((1 - ndv) ** 3) * (1 - rl))[..., None]
    ss_t = np.clip(1 - np.abs(d - 0.28) * 3.2, 0, 1) * sss
    base = base + (alb * np.array([1.0, 0.55, 0.35]) * ss_t[..., None]) * 0.7
    Hv = unit(light + CAM); nh = np.clip(N @ Hv, 0, 1)
    sp = (nh ** gloss) * 1.0 + (nh ** np.maximum(gloss * 0.16, 2)) * 0.16
    sp = sp * spec * smoothstep(0.0, 0.25, d) * (0.4 + 0.6 * aoterm)
    base = base + np.array([1.0, 0.97, 0.9]) * sp[..., None]
    e = emis[..., None]; base = base * (1 - e) + (alb * 1.35) * e
    return base, aoterm

def _softclip(c):
    return np.where(c < 0.82, c, 0.82 + 0.18 * np.tanh((c - 0.82) / 0.18))

def render(surfs, W, H, ax, ay, ss=4, ao=True, light=LIGHT, bg=None):
    """Render list of Surf -> PIL RGBA (W x H). (ax,ay)=pixel position of world origin."""
    surfs = flat(surfs)
    Hs, Ws = H * ss, W * ss; axs, ays = ax * ss, ay * ss
    solid = [s for s in surfs if s.alpha >= 0.999]; glass = [s for s in surfs if s.alpha < 0.999]
    G, Z = _splat(solid, Hs, Ws, axs, ays, ss); G, Z = _holefill(G, Z)
    col, aoterm = _shade(G, Z, ss, ao, light); cov = (Z > -1e8).astype(np.float64)
    col = _softclip(col)
    rgb = col * cov[..., None]; A = cov
    if glass:
        G2, Z2 = _splat(glass, Hs, Ws, axs, ays, ss, Zref=Z.reshape(-1)); g2 = Z2 > -1e8
        if g2.any():
            c2, _ = _shade(G2, Z2, ss, False, light); c2 = _softclip(c2)
            N2 = G2[..., 0:3]; fres = (1 - np.clip(N2 @ CAM, 0, 1)) ** 1.6
            a = np.clip(G2[..., 11] + (1 - G2[..., 11]) * fres * 0.9, 0, 1) * g2
            rgb = c2 * a[..., None] + rgb * (1 - a[..., None]); A = a + A * (1 - a)
    A_b = A.reshape(H, ss, W, ss).mean((1, 3)); rgb_b = rgb.reshape(H, ss, W, ss, 3).mean((1, 3))
    out = np.where(A_b[..., None] > 1e-4, rgb_b / np.maximum(A_b[..., None], 1e-4), 0)
    img = np.dstack([np.clip(out, 0, 1), A_b]); return Image.fromarray((img * 255 + 0.5).astype(np.uint8), 'RGBA')

def render_shadow(surfs, W, H, ax, ay, ss=2, blur=2.6, alpha=0.5, contact=0.5, L=SHADOW_L):
    """soft baked ground shadow sprite (violet) + contact occlusion."""
    surfs = flat(surfs)
    Hs, Ws = H * ss, W * ss; m = np.zeros(Hs * Ws, np.float32); c = np.zeros(Hs * Ws, np.float32)
    for s in surfs:
        if s.alpha < 0.5: continue
        P = _prep(s, ss, full=False, target=0.7)[0].astype(np.float64); z = np.maximum(P[:, 2], 0)
        Pg = P - L * (z / L[2])[:, None]; Pg[:, 2] = 0
        sx, sy, _ = project(Pg); ix = np.floor(sx * ss + ax * ss).astype(int); iy = np.floor(sy * ss + ay * ss).astype(int)
        ok = (ix >= 0) & (ix < Ws) & (iy >= 0) & (iy < Hs); m[(iy * Ws + ix)[ok]] = 1
        lo = ok & (P[:, 2] < 0.10)
        sx2, sy2, _ = project(np.where(np.array([1, 1, 0])[None] > 0, P, 0))
        ix2 = np.floor(sx2 * ss + ax * ss).astype(int); iy2 = np.floor(sy2 * ss + ay * ss).astype(int)
        ok2 = (ix2 >= 0) & (ix2 < Ws) & (iy2 >= 0) & (iy2 < Hs) & (P[:, 2] < 0.12)
        c[(iy2 * Ws + ix2)[ok2]] = 1
    def blurred(a, r):
        im = Image.fromarray((a.reshape(Hs, Ws) * 255).astype(np.uint8), 'L')
        im = im.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.GaussianBlur(r * ss)); return np.asarray(im, np.float32) / 255.0
    sh = blurred(m, blur) * alpha; ct = blurred(c, blur * 0.55) * contact
    a = np.clip(1 - (1 - sh) * (1 - ct), 0, 1)
    a = a.reshape(H, ss, W, ss).mean((1, 3)); rgb = np.zeros((H, W, 3)); rgb[...] = np.array([0.16, 0.10, 0.30])
    img = np.dstack([rgb, a]); return Image.fromarray((img * 255 + 0.5).astype(np.uint8), 'RGBA')

# ----------------------------------------------------------------------------- misc helpers
def contact_sheet(images, cols, cell, bg=(92, 140, 84, 255), pad=4):
    rows = (len(images) + cols - 1) // cols
    sheet = Image.new('RGBA', (cols * (cell[0] + pad) + pad, rows * (cell[1] + pad) + pad), bg)
    for i, im in enumerate(images):
        x = pad + (i % cols) * (cell[0] + pad); y = pad + (i // cols) * (cell[1] + pad)
        sheet.alpha_composite(im.convert('RGBA'), (x, y))
    return sheet

def checker_bg(size, a=(118, 160, 104, 255), b=(104, 148, 92, 255), n=32):
    im = Image.new('RGBA', size, a); px = im.load()
    for y in range(size[1]):
        for x in range(size[0]):
            if ((x // n) + (y // n)) % 2: px[x, y] = b
    return im
