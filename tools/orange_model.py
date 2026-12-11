"""Ouran Republic raider: rigged procedural orange soldier.
War-paint scowl, leaf mohawk, leather pauldron + belt, citrus-slice shield, candy-glass spear.
Shares the lemon rig helpers (IK legs, glove geometry) re-textured for the Ouran war kit.
Poses: walk / idle / attack (spear thrust) / downed.  Dev tool only — renders to sprites."""
import math
import numpy as np
from mbse3d import *
import lemon_model as lm

R0 = 0.300          # slightly stockier than a lemon
Z0 = 0.160
HB = 0.615
SCALE = 1.3
TOP = Z0 + HB

def body_radius(z):
    t = np.clip((z - Z0) / HB, 0, 1)
    return R0 * np.sin(np.pi * t) ** 0.82

# ----------------------------------------------------------------------------- peel & face
def orange_peel(L, uv, tint=(0.965, 0.52, 0.075)):
    z = L[..., 2]; t = np.clip((z - Z0) / HB, 0, 1)[..., None]
    base = np.array(tint)
    low = np.array([0.90, 0.60, 0.10]); high = np.array([0.98, 0.42, 0.06])
    c = base + (low - base) * np.clip(1 - t * 2.6, 0, 1) * 0.5 + (high - base) * np.clip((t - 0.72) * 3, 0, 1) * 0.55
    mott = fbm(L * 6.0, 3, 12)[..., None]; c = c * (0.92 + 0.15 * mott)
    pores = smoothstep(0.56, 0.72, noise3(L * 52, 7))[..., None]
    c = c * (1 - 0.16 * pores) + np.array([0.75, 0.34, 0.02]) * 0.08 * pores
    ang = np.arctan2(L[..., 1], L[..., 0])
    st = noise3(np.stack([ang * 5.0, z * 20.0, ang * 0], -1), 19)[..., None]
    return c * (0.96 + 0.08 * st)

def _ell(a, z, ca, cz, rx, rz):
    return ((a - ca) / rx) ** 2 + ((z - cz) / rz) ** 2

def paint_face(base, L, expr):
    """expr: glower | blink | grit | ko"""
    a = np.arctan2(L[..., 1], L[..., 0]) * 0.30; z = L[..., 2]
    front = (L[..., 0] > 0.02) & (np.abs(a) < 0.34)
    out = base.copy(); spec = np.zeros(z.shape)
    zf = Z0 + 0.52 * HB; ez = zf + 0.034; ea = 0.098; rx, rz = 0.050, 0.062
    def blend(col, m, k=1.0):
        nonlocal out
        m = np.clip(m, 0, 1)[..., None] * k * front[..., None]; out = out * (1 - m) + np.asarray(col) * m
    # red war stripes across the cheeks
    for s in (-1, 1):
        band = (1 - smoothstep(0.010, 0.017, np.abs(z - (zf - 0.052) - s * 0.0))) * (np.abs(a) > 0.085) * (np.abs(a) < 0.235)
        blend((0.72, 0.10, 0.07), band, 0.9)
        band2 = (1 - smoothstep(0.006, 0.011, np.abs(z - (zf - 0.082)))) * (np.abs(a) > 0.10) * (np.abs(a) < 0.21)
        blend((0.72, 0.10, 0.07), band2, 0.75)
    for s in (-1, 1):
        if expr == 'ko':
            for d in (-1, 1):
                u = (a - s * ea) / rx
                cur = ez + d * 0.55 * rz * u
                band = (1 - smoothstep(0.006, 0.011, np.abs(z - cur))) * (np.abs(u) < 0.85)
                blend((0.16, 0.06, 0.02), band)
        elif expr == 'blink':
            u = (a - s * ea) / (rx * 1.1)
            cur = ez - 0.12 * rz * (1 - u ** 2)
            band = (1 - smoothstep(0.006, 0.011, np.abs(z - cur))) * (np.abs(u) < 1)
            blend((0.16, 0.06, 0.02), band)
        else:
            e = _ell(a, z, s * ea, ez, rx, rz)
            blend((0.16, 0.06, 0.02), 1 - smoothstep(0.92, 1.0, e))
            iris = 1 - smoothstep(0.58, 0.68, _ell(a, z, s * ea, ez - 0.006, rx * 0.84, rz * 0.86))
            m = iris[..., None] * front[..., None]; out = out * (1 - m) + np.array([0.34, 0.16, 0.05]) * m
            pup = 1 - smoothstep(0.26, 0.36, _ell(a, z, s * ea, ez - 0.008, rx * 0.8, rz * 0.8))
            blend((0.03, 0.012, 0.008), pup)
            hl = 1 - smoothstep(0.5, 0.62, _ell(a, z, s * ea - 0.011, ez + 0.020, rx * 0.30, rz * 0.24))
            blend((1.0, 0.98, 0.94), hl)
            spec = np.maximum(spec, (1 - smoothstep(0.88, 1.0, e)) * front)
        # angry brow: slopes down toward the nose
        u = (a - s * ea) / rx
        brow = ez + rz * 1.42 + 0.021 * u * s
        band = (1 - smoothstep(0.008, 0.014, np.abs(z - brow))) * (np.abs(u) < 1.35)
        blend((0.24, 0.09, 0.02), band)
    # mouth
    mz = zf - 0.058
    if expr == 'grit':
        w, h = 0.052, 0.030
        u = np.clip(a / w, -1, 1); lower = mz - h * (1 - u ** 2) ** 0.9
        m = (z < mz) & (z > lower) & (np.abs(a) < w)
        mk = (m * front)[..., None]; out = out * (1 - mk) + np.array([0.30, 0.04, 0.05]) * mk
        teeth = (z < mz) & (z > mz - 0.011) & (np.abs(a) < w * 0.8); blend((1, 0.97, 0.92), teeth * 0.95)
    elif expr == 'ko':
        u = np.clip(a / 0.030, -1, 1); cur = mz - 0.004 + 0.007 * (1 - u ** 2)
        band = (1 - smoothstep(0.004, 0.009, np.abs(z - cur))) * (np.abs(a) < 0.030); blend((0.24, 0.05, 0.05), band)
    else:  # scowl
        u = np.clip(a / 0.036, -1, 1); cur = mz + 0.012 * (1 - u ** 2)
        band = (1 - smoothstep(0.004, 0.009, np.abs(z - cur))) * (np.abs(a) < 0.036); blend((0.24, 0.05, 0.05), band)
    return out, spec

_cache = {}

def make_body(expr):
    key = ('obody', expr)
    if key in _cache: return _cache[key]
    nv, nu = 300, 400
    tt = (1 - np.cos(np.linspace(0, np.pi, nv))) / 2
    nub = 0.045 * lm.smooth_peak((tt - 0.90) / 0.10)
    r = R0 * np.sin(np.pi * tt) ** 0.82 * (1 + 0.028 * np.sin(np.pi * tt * 2)) + nub
    z = Z0 + HB * tt
    s = lathe(r, z, nu)
    s.color(lambda L, uv: paint_face(orange_peel(L, uv), L, expr)[0])
    spec_face = paint_face(np.zeros(s.L.shape), s.L, expr)[1]
    s.mat(spec=0.55 + 0.4 * spec_face, gloss=42 + 55 * spec_face, wrap=0.5, sss=0.35)
    s.bump(26.0, 0.16, 2, 3); s.bump(5.5, 0.05, 2, 6)
    _cache[key] = s; return s

def make_mohawk():
    key = 'mohawk'
    if key in _cache: return _cache[key]
    out = []
    for i in range(5):
        x = 0.135 - i * 0.072
        k = 1.0 - 0.14 * abs(i - 1.5)
        lf = leaf(0.20 * k, 0.052, 0.30, nu=8, nv=22, droop=0.30)
        def col(L, uv):
            t = uv[..., 1:2]
            base = np.array([0.16, 0.40, 0.10]) * (1 - t) + np.array([0.42, 0.72, 0.18]) * t
            tip = np.clip((t - 0.72) * 3.6, 0, 1)
            return base * (1 - tip) + np.array([0.80, 0.22, 0.10]) * tip
        lf.color(col).mat(spec=0.45, gloss=40, wrap=0.6, sss=0.45).bump(38, 0.15, 2, 8 + i)
        lf.xf(rot(0, -1.35 + 0.10 * (i - 2), 0.0), (x, 0, TOP - 0.015 - 0.012 * abs(i - 2)))
        out.append(lf)
    zb = TOP - 0.045; rb = float(body_radius(zb)) + 0.006
    th = np.linspace(0, 2 * math.pi, 160)
    band = tube(np.stack([rb * np.cos(th), rb * np.sin(th), zb + 0.012 * np.cos(th)], -1), 0.016, nu=16, nv=160, caps=False)
    band.color(lambda L, uv: np.array([0.36, 0.20, 0.10]) * (0.88 + 0.24 * fbm(L * 40, 2, 4)[..., None])).mat(spec=0.25, gloss=20, wrap=0.4)
    out.append(band)
    _cache[key] = out; return out

def make_pauldron():
    key = 'pauldron'
    if key in _cache: return _cache[key]
    pd = superq((0.02, 0.262, Z0 + 0.415), (0.150, 0.125, 0.095), 0.55, 0.6, nu=64, nv=48)
    pd.color(lambda L, uv: np.array([0.42, 0.24, 0.11]) * (0.86 + 0.28 * fbm(L * 26, 2, 9)[..., None])).mat(spec=0.3, gloss=24, wrap=0.4).bump(48, 0.3, 2, 9)
    parts = [pd]
    for i, dx in enumerate((-0.05, 0.02, 0.09)):
        st = ellipsoid((0.02 + dx, 0.335, Z0 + 0.435), (0.016, 0.012, 0.016), 20, 16)
        st.color((0.95, 0.74, 0.22)).mat(spec=1.0, gloss=110, wrap=0.15); parts.append(st)
    _cache[key] = parts; return parts

def make_belt():
    key = 'obelt'
    if key in _cache: return _cache[key]
    parts = [m.copy() for m in lm.make_belt()]
    parts[0].color(lambda L, uv: np.array([0.30, 0.17, 0.08]) * (0.88 + 0.24 * fbm(L * 34, 2, 5)[..., None]))
    _cache[key] = parts; return parts

def make_spear():
    key = ('otool', 'spear')
    if key in _cache: return _cache[key]
    wood = lambda L, uv: np.array([0.50, 0.31, 0.14]) * (0.85 + 0.3 * noise3(np.stack([L[..., 0] * 30, L[..., 1] * 30, L[..., 2] * 5], -1), 4)[..., None])
    parts = [tube(np.array([[0, 0, -0.16], [0, 0, 0.46]]), 0.017, nu=18, nv=24).color(wood).mat(spec=0.25, gloss=20).bump(40, 0.3, 2, 1)]
    bind = tube(np.array([[0, 0, 0.40], [0, 0, 0.45]]), 0.023, nu=16, nv=12).color((0.95, 0.74, 0.22)).mat(spec=1.0, gloss=100, wrap=0.15)
    parts.append(bind)
    blade = ellipsoid((0, 0, 0.565), (0.013, 0.048, 0.105), 40, 32)
    blade.color(lambda L, uv: np.array([1.0, 0.45, 0.16]) * (0.9 + 0.2 * fbm(L * 30, 2, 2)[..., None])).mat(spec=1.0, gloss=130, wrap=0.3, emis=0.18, alpha=0.78)
    parts.append(blade)
    _cache[key] = parts; return parts

def make_shield():
    """citrus-slice round shield, built facing +z, attached to the left forearm."""
    key = 'shield'
    if key in _cache: return _cache[key]
    R = 0.165
    prof_r = np.array([0.0, R * 0.55, R * 0.92, R, R, R * 0.92, R * 0.55, 0.0])
    prof_z = np.array([0.030, 0.026, 0.018, 0.010, -0.010, -0.018, -0.026, -0.030])
    disc = lathe(prof_r, prof_z, 96, cull=False)
    def col(L, uv):
        r = np.hypot(L[..., 0], L[..., 1]); ang = np.arctan2(L[..., 1], L[..., 0])
        frontm = L[..., 2] > 0
        seg = (ang % (2 * math.pi / 8)) / (2 * math.pi / 8)
        pith = (np.minimum(seg, 1 - seg) < 0.075) | (r > R * 0.86)
        flesh = np.array([1.0, 0.60, 0.14]) * (0.90 + 0.20 * np.abs(np.sin(r * 90 + ang * 3)))[..., None]
        face = np.where(pith[..., None], np.array([0.99, 0.93, 0.78]), flesh)
        peel = np.array([0.94, 0.52, 0.10]) * (0.9 + 0.2 * fbm(L * 40, 2, 3)[..., None])
        face = np.where((r > R * 0.93)[..., None], peel, face)
        back = np.array([0.46, 0.28, 0.13]) * (0.85 + 0.3 * fbm(L * 26, 2, 6)[..., None])
        return np.where(frontm[..., None], face, back)
    disc.color(col).mat(spec=0.5, gloss=50, wrap=0.5, sss=0.25).bump(50, 0.12, 2, 3)
    rim = tube(np.stack([R * np.cos(np.linspace(0, 2 * math.pi, 120)), R * np.sin(np.linspace(0, 2 * math.pi, 120)), 0 * np.linspace(0, 1, 120)], -1), 0.014, nu=12, nv=120, caps=False)
    rim.color((0.55, 0.34, 0.15)).mat(spec=0.35, gloss=30, wrap=0.4)
    boss = ellipsoid((0, 0, 0.035), (0.035, 0.035, 0.028), 28, 22).color((0.95, 0.74, 0.22)).mat(spec=1.0, gloss=110, wrap=0.15)
    _cache[key] = [disc, rim, boss]; return _cache[key]

# ----------------------------------------------------------------------------- limbs (re-textured lemon rig)
def o_arm(root_side, pitch, abd, elbow):
    parts, hp, f, Rm = lm.arm(root_side, pitch, abd, elbow)
    parts[0].color(lambda L, uv: orange_peel(L, uv) * 0.97)
    leather = lambda L, uv: np.array([0.38, 0.22, 0.11]) * (0.9 + 0.2 * fbm(L * 44, 2, 7)[..., None])
    for p in parts[1:]: p.color(leather)
    return parts, hp, f, Rm

def o_leg(side, hip, foot, lift_angle=0.0):
    parts = lm.leg_and_boot(side, hip, foot, lift_angle)
    parts[0].color(lambda L, uv: orange_peel(L, uv) * 0.95)
    def boot(L, uv):
        sole = (L[..., 2] < -0.028)[..., None]
        c = np.array([0.34, 0.19, 0.10]) * (0.9 + 0.2 * fbm(L * 34, 2, 8)[..., None])
        return np.where(sole, np.array([0.16, 0.09, 0.05]), c)
    parts[1].color(boot)
    return parts

# ----------------------------------------------------------------------------- poses
def base_pose(**kw):
    p = dict(bx=0.0, by=0.0, bz=0.0, lean=0.0, roll=0.0, twist=0.0, squash=1.0,
             armL=(0.15, 0.30, 0.35), armR=(0.15, 0.25, 0.30), footL=(0.0, 0.0, 0.0), footR=(0.0, 0.0, 0.0),
             expr='glower', spear=True, grip=-2.99, shield=True, prone=False)
    p.update(kw); return p

def pose_walk(t):
    ph = 2 * math.pi * t
    fl = lm.foot_cycle(t, s=0.16, lift=0.06); fr = lm.foot_cycle(t + 0.5, s=0.16, lift=0.06)
    return base_pose(bz=-0.016 * math.cos(4 * math.pi * t), lean=0.13 + 0.02 * math.cos(4 * math.pi * t),
                     twist=0.07 * math.cos(ph), roll=0.035 * math.sin(ph), squash=1 - 0.012 * math.cos(4 * math.pi * t),
                     armL=(-0.55 * math.cos(ph) + 0.12, 0.34, 0.42), armR=(0.22 * math.cos(ph) + 0.14, 0.24, 0.34),
                     footL=fl, footR=fr, grip=-2.99 + 0.06 * math.cos(ph))

def pose_idle(t):
    ph = 2 * math.pi * t; blink = 'blink' if int(t * 8) == 5 else 'glower'
    return base_pose(bz=0.006 * math.sin(ph), squash=1 + 0.015 * math.sin(ph - 0.7), roll=0.02 * math.sin(ph),
                     twist=0.03 * math.sin(ph), armL=(0.12 + 0.04 * math.sin(ph + 0.5), 0.32, 0.35),
                     armR=(0.13, 0.24, 0.30), expr=blink, footL=(0.025, 0, 0), footR=(-0.025, 0, 0))

def pose_attack(t):
    k = t * 12
    if k < 5:                      # windup: spear cocked back, weight rear
        w = lm._sm(k / 5.0)
        return base_pose(lean=-0.10 * w, twist=-0.30 * w, bz=0.01 * w,
                         armR=(lm._lerp(0.14, 2.30, w), 0.22, 0.35), armL=(lm._lerp(0.15, 0.85, w), 0.55, 0.9),
                         grip=lm._lerp(-2.99, -1.36, w), expr='glower', footL=(0.06, 0, 0), footR=(-0.09, 0, 0))
    if k < 7:                      # thrust!
        w = lm._sm((k - 5) / 2.0)
        return base_pose(lean=lm._lerp(-0.10, 0.36, w), twist=lm._lerp(-0.30, 0.24, w), bz=-0.05 * w, squash=1 - 0.04 * w,
                         armR=(lm._lerp(2.30, 1.45, w), 0.18, 0.15), armL=(0.95, 0.6, 1.0),
                         grip=lm._lerp(-1.36, -0.18, w), expr='grit', footL=(0.13, 0, 0), footR=(-0.11, 0, 0))
    w = lm._sm((k - 7) / 5.0)      # recover to guard
    return base_pose(lean=lm._lerp(0.36, 0.05, w), twist=lm._lerp(0.24, 0.0, w), bz=-0.05 * (1 - w),
                     armR=(lm._lerp(1.45, 0.6, w), 0.22, 0.3), armL=(lm._lerp(0.95, 0.3, w), 0.45, 0.6),
                     grip=lm._lerp(-0.18, -2.2, w), expr='grit' if w < 0.4 else 'glower', footL=(lm._lerp(0.13, 0.04, w), 0, 0), footR=(-0.09, 0, 0))

def pose_downed(t):
    ph = 2 * math.pi * t
    return base_pose(squash=1 + 0.02 * math.sin(ph), expr='ko', armL=(0.2, 0.5, 0.9), armR=(0.3, 0.4, 0.8),
                     spear=False, shield=False, prone=True)

# ----------------------------------------------------------------------------- assemble
def build_orange(pose, yaw=0.0, scale=SCALE):
    cp = lambda lst: [m.copy() for m in (lst if isinstance(lst, list) else [lst])]
    body_attached = cp(make_body(pose['expr'])) + cp(make_mohawk()) + cp(make_pauldron()) + cp(make_belt())
    arms = []; handpos = {}
    for side, key in ((1, 'L'), (-1, 'R')):
        pitch, abd, elbow = pose['armL' if key == 'L' else 'armR']
        parts, hp, f, Rm = o_arm(side, pitch, abd, elbow)
        arms += parts; handpos[key] = (hp, f, Rm)
    if pose['spear']:
        hp, f, Rm = handpos['R']; tl = cp(make_spear())
        d = unit(f); g = pose['grip']; d2 = rot(0, g, 0) @ d
        a = np.array([0, 0, 1.0]); vv = np.cross(a, d2); c = float(a @ d2)
        if np.linalg.norm(vv) > 1e-6:
            vx = np.array([[0, -vv[2], vv[1]], [vv[2], 0, -vv[0]], [-vv[1], vv[0], 0]])
            Rt = np.eye(3) + vx + vx @ vx * (1 / (1 + c))
        else: Rt = np.eye(3) if c > 0 else rotx(math.pi)
        for p in tl: p.xf(Rt, hp)
        arms += tl
    if pose['shield']:
        hp, f, Rm = handpos['L']; sh = cp(make_shield())
        Rs = rotz(0.12) @ rotx(-math.pi / 2 + 0.18)
        for p in sh: p.xf(Rs, hp + np.array([0.01, 0.055, -0.02]))
        arms += sh
    R = rot(pose['roll'], pose['lean'], pose['twist'])
    if pose['prone']: R = rot(math.pi / 2 * 0.98, 0.0, 0.0)
    sq = np.diag([1 / math.sqrt(pose['squash']), 1 / math.sqrt(pose['squash']), pose['squash']])
    piv = (0, 0, Z0)
    parts = []
    for m in body_attached + arms:
        m.xf(sq, (0, 0, 0))
        m.xf(None, -np.array(piv)); m.xf(R, np.array(piv) + np.array([pose['bx'], pose['by'], pose['bz']])); parts.append(m)
    if not pose['prone']:
        for side, key in ((1, 'footL'), (-1, 'footR')):
            fx, lift, _ = pose[key]
            hip_l = np.array([0.0, side * 0.088, Z0 + 0.085])
            hip = R @ (hip_l - np.array(piv)) + np.array(piv) + np.array([pose['bx'], pose['by'], pose['bz']])
            foot = np.array([fx + 0.015, side * 0.108, 0.050 + lift])
            parts += o_leg(side, hip, foot, lift_angle=(0.35 if lift > 0.02 else 0.0) * (1 if fx > -0.17 else 0))
    else:
        for side in (1, -1):
            hip = np.array([0.0, side * 0.088, Z0 + 0.085]); hip = R @ (hip - np.array(piv)) + np.array(piv)
            parts += o_leg(side, hip, hip + np.array([0.05, side * 0.03, -0.12]), 0.0)
    for m in parts: m.xf(rotz(yaw), (0, 0, 0), scale)
    return parts

if __name__ == '__main__':
    import time
    t0 = time.time(); out = []
    for pose in (pose_idle(0.0), pose_walk(0.15), pose_attack(0.5), pose_attack(0.15), pose_downed(0.0)):
        out.append(render(build_orange(pose, 0.0), 150, 160, 75, 130, ss=3))
    for y in (math.pi / 2, math.pi, 1.5 * math.pi):
        out.append(render(build_orange(pose_walk(0.3), y), 150, 160, 75, 130, ss=3))
    sheet = contact_sheet(out, 4, (150, 160)); sheet.save('/tmp/orange_test.png'); print('ok', round(time.time() - t0, 1))
