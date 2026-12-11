"""UI / VFX / icon asset generator (heightfield-lit gold frames, candy buttons, gem medallions, 3D icons, flames, clouds)."""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from mbse3d import *
import lemon_model as lm
import world_models as wm

OUT = os.path.join(os.path.dirname(__file__), '..', 'assets', 'ui')
os.makedirs(OUT, exist_ok=True)

def gblur(a, r):
    if r < 0.3: return a
    n = int(math.ceil(r * 3)); k = np.exp(-(np.arange(-n, n + 1) ** 2) / (2 * r * r)); k /= k.sum()
    p = np.pad(a, [(n, n), (n, n)] + [(0, 0)] * (a.ndim - 2), mode='edge'); H, W = a.shape[:2]
    t = sum(k[i] * p[i:i + H] for i in range(2 * n + 1)); return sum(k[j] * t[:, j:j + W] for j in range(2 * n + 1))

def rrect(W, H, x0, y0, x1, y1, r):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
    qx = np.abs(xx - cx) - (hx - r); qy = np.abs(yy - cy) - (hy - r)
    d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    return np.clip(0.5 - d, 0, 1)

def disc(W, H, cx, cy, r, soft=1.0):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5; return np.clip((r - np.hypot(xx - cx, yy - cy)) / soft + 0.5, 0, 1)

def ramp(t, keys):
    t = np.clip(t, 0, 1); ks = [k[0] for k in keys]; return np.stack([np.interp(t, ks, [k[1][c] for k in keys]) for c in range(3)], -1)

GOLD = [(0.0, (1.0, 0.97, 0.75)), (0.22, (1.0, 0.84, 0.32)), (0.45, (0.82, 0.55, 0.12)), (0.58, (0.42, 0.24, 0.06)), (0.78, (0.92, 0.68, 0.20)), (1.0, (0.62, 0.38, 0.08))]

def normals(mask, r, strength=1.4):
    h = gblur(mask, r); gy, gx = np.gradient(h)
    n = np.stack([-gx * r * strength, -gy * r * strength, np.ones_like(h)], -1); return n / np.linalg.norm(n, axis=-1, keepdims=True), h

def metal(mask, r, keys=GOLD, strength=1.5):
    N, h = normals(mask, r, strength); t = 0.5 + 0.5 * (N[..., 1] * 1.05 + N[..., 0] * 0.35)
    c = ramp(t, keys); L = unit([-0.4, -0.7, 0.6]); sp = np.clip(N @ unit(L + np.array([0, 0, 1.0])), 0, 1) ** 40
    return np.clip(c + sp[..., None] * 0.55, 0, 1)

def over(dst, src_rgb, a):
    return dst * (1 - a[..., None]) + src_rgb * a[..., None]

def to_img(rgb, a):
    return Image.fromarray((np.dstack([np.clip(rgb, 0, 1), np.clip(a, 0, 1)]) * 255 + 0.5).astype(np.uint8), 'RGBA')

def gem(W, H, cx, cy, r, base, glow=0.0):
    d = disc(W, H, cx, cy, r); yy, xx = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
    ry = np.clip((yy - cy) / r, -1, 1); rx = np.clip((xx - cx) / r, -1, 1); rr = np.clip(np.hypot(rx, ry), 0, 1)
    b = np.array(base); c = b[None, None] * (1.12 - 0.55 * rr[..., None] * (0.6 + 0.4 * ry[..., None])) + 0.12 * (1 - rr[..., None])
    hl = np.exp(-(((xx - cx + r * 0.32) / (r * 0.42)) ** 2 + ((yy - cy + r * 0.38) / (r * 0.26)) ** 2)); c = c + hl[..., None] * 0.75
    low = np.exp(-(((xx - cx) / (r * 0.7)) ** 2 + ((yy - cy - r * 0.62) / (r * 0.22)) ** 2)); c = c + low[..., None] * np.array(base) * 0.35
    return np.clip(c, 0, 1.2), d

def leaf_poly(p0, ang, ln, wd, n=24):
    t = np.linspace(0, 1, n); axis = np.stack([t * ln * math.cos(ang), t * ln * math.sin(ang)], -1) + np.array(p0)
    bend = np.stack([-math.sin(ang), math.cos(ang)]) * (0.12 * ln * np.sin(t * math.pi))[:, None]; axis = axis + bend
    w = wd * np.sin(math.pi * t ** 0.8) ** 0.9; nrm = np.array([-math.sin(ang), math.cos(ang)])
    return [tuple(p) for p in (axis + nrm * w[:, None])] + [tuple(p) for p in (axis - nrm * w[:, None])[::-1]]

def poly_mask(W, H, polys, ss=4):
    im = Image.new('L', (W * ss, H * ss), 0); d = ImageDraw.Draw(im)
    for p in polys: d.polygon([(x * ss, y * ss) for x, y in p], fill=255)
    return np.asarray(im.resize((W, H), Image.LANCZOS), np.float64) / 255.0

def corner_orn(W, H, sx, sy, ox, oy, size=36):
    """gold leaf flourishes + gem boss in a corner. (ox,oy) = corner origin, (sx,sy)=+-1 directions"""
    polys = []
    for a0, ln, wd in ((0.0, 34, 4.6), (math.pi / 2, 34, 4.6), (math.pi / 4, 26, 5.5)):
        a = a0
        dx, dy = sx * math.cos(a), sy * math.sin(a)
        polys.append(leaf_poly((ox + sx * 12, oy + sy * 12), math.atan2(dy, dx), ln, wd))
    return polys

def make_panel(S=192, border=36, name='panel', fill=((0.20, 0.11, 0.15), (0.09, 0.05, 0.10)), alpha=0.93, gemc=(0.30, 0.90, 0.80)):
    W = H = S; rw = 10.0
    outer = rrect(W, H, 1, 1, W - 1, H - 1, 22); inner = rrect(W, H, 1 + rw, 1 + rw, W - 1 - rw, H - 1 - rw, 14)
    ring = np.clip(outer - inner, 0, 1)
    fr = metal(ring, 3.6)
    # inner lacquer
    yy = np.linspace(0, 1, H)[:, None, None]; base = np.array(fill[0]) * (1 - yy) + np.array(fill[1]) * yy; base = np.repeat(base, W, 1)
    pat = (np.sin((np.arange(W)[None, :] + np.arange(H)[:, None]) * 0.35) * 0.5 + 0.5)[..., None] * 0.025
    base = base + pat
    sh = gblur(outer - inner, 7)[..., None]; base = base * (1 - np.clip(sh * 1.1, 0, 0.65) * (inner[..., None] > 0))
    line = np.clip(rrect(W, H, 1 + rw + 4, 1 + rw + 4, W - 1 - rw - 4, H - 1 - rw - 4, 10) - rrect(W, H, 1 + rw + 6, 1 + rw + 6, W - 1 - rw - 6, H - 1 - rw - 6, 8), 0, 1)
    lm_ = metal(line, 1.2)
    rgb = np.zeros((H, W, 3)); rgb = over(rgb, base, inner); rgb = over(rgb, lm_ * 0.8, line * 0.8); rgb = over(rgb, fr, ring)
    A = np.clip(outer * (alpha + (1 - alpha) * ring), 0, 1) * 1.0
    # ornaments
    orn_m = np.zeros((H, W)); gems = []
    for sx, sy, ox, oy in ((1, 1, 2, 2), (-1, 1, W - 2, 2), (1, -1, 2, H - 2), (-1, -1, W - 2, H - 2)):
        orn_m = np.maximum(orn_m, poly_mask(W, H, corner_orn(W, H, sx, sy, ox, oy)))
        gems.append((ox + sx * 11, oy + sy * 11))
    rgb = over(rgb, metal(orn_m, 2.0), orn_m); A = np.maximum(A, orn_m)
    for cx, cy in gems:
        boss = disc(W, H, cx, cy, 10.5); rgb = over(rgb, metal(boss, 4.0), boss); A = np.maximum(A, boss)
        g, d = gem(W, H, cx, cy, 6.4, gemc); rgb = over(rgb, g, d)
    img = to_img(rgb, A); img.save(os.path.join(OUT, name + '.png')); return img

def make_button(color, state, W=160, H=48, name=None):
    cols = dict(lemon=((1.0, 0.95, 0.42), (0.98, 0.70, 0.10)), leaf=((0.70, 0.98, 0.45), (0.20, 0.68, 0.20)), berry=((1.0, 0.60, 0.72), (0.80, 0.14, 0.38)), sky=((0.65, 0.92, 1.0), (0.14, 0.52, 0.88)), stone=((0.80, 0.78, 0.84), (0.42, 0.40, 0.52)))[color]
    outer = rrect(W, H, 1, 1, W - 1, H - 1, 15); inner = rrect(W, H, 4.5, 4.5, W - 4.5, H - 4.5, 11.5); ring = np.clip(outer - inner, 0, 1)
    keys = GOLD if state != 'disabled' else [(0, (0.8, 0.8, 0.82)), (0.5, (0.45, 0.45, 0.5)), (1, (0.7, 0.7, 0.74))]
    fr = metal(ring, 1.9)
    t = np.linspace(0, 1, H)[:, None]; top, bot = np.array(cols[0]), np.array(cols[1])
    if state == 'down': t = 1 - t * 0.8; 
    body = (top[None, None] * (1 - t[..., None]) + bot[None, None] * t[..., None]); body = np.repeat(body, W, 1)
    if state == 'hover': body = np.clip(body * 1.12 + 0.07, 0, 1.2)
    if state == 'down': body = body * 0.86
    if state == 'disabled': g = body.mean(-1, keepdims=True); body = g * 0.7 + 0.18
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64) + 0.5
    gloss = rrect(W, H, 7, 6, W - 7, H * 0.52, 8) * np.clip(1 - (yy - 6) / (H * 0.46), 0, 1) ** 0.6 * 0.55
    body = body + gloss[..., None] * np.array([1.0, 1.0, 0.95])
    rim = np.clip(gblur(inner, 3) - inner * 0 , 0, 1); inner_sh = np.clip(1 - gblur(inner, 2.5), 0, 1)
    body = body * (1 - 0.35 * inner_sh[..., None]) + np.exp(-((yy - (H - 7)) / 3.0) ** 2)[..., None] * np.array(cols[0]) * 0.25
    rgb = over(np.zeros((H, W, 3)), body, inner); rgb = over(rgb, fr, ring)
    img = to_img(rgb, outer); img.save(os.path.join(OUT, name or f'btn_{color}_{state}.png')); return img

def make_orb(color, state, S=64, name=None):
    cols = dict(lemon=(1.0, 0.82, 0.15), leaf=(0.30, 0.82, 0.25), berry=(0.95, 0.25, 0.50), sky=(0.25, 0.62, 1.0), violet=(0.62, 0.40, 0.95), stone=(0.65, 0.62, 0.72))[color]
    W = H = S; c = S / 2; ring = np.clip(disc(W, H, c, c, S / 2 - 1) - disc(W, H, c, c, S / 2 - 8), 0, 1)
    out_ = disc(W, H, c, c, S / 2 - 1); fr = metal(ring, 3.0); g, d = gem(W, H, c, c, S / 2 - 8.5, cols)
    if state == 'hover': g = np.clip(g * 1.15 + 0.06, 0, 1.2)
    if state == 'down': g = g * 0.8
    rgb = over(np.zeros((H, W, 3)), g, d); rgb = over(rgb, fr, ring)
    glow = np.zeros((S + 0, S + 0))
    img = to_img(rgb, out_)
    if state == 'active':
        ring2 = np.clip(disc(W, H, c, c, S / 2 - 0.2) - disc(W, H, c, c, S / 2 - 3.2), 0, 1); rgb2 = over(rgb, np.array([1.0, 1.0, 0.7]), ring2 * 0.8); img = to_img(rgb2, np.maximum(out_, ring2))
    img.save(os.path.join(OUT, name or f'orb_{color}_{state}.png')); return img

def make_bars():
    W, H = 160, 22; outer = rrect(W, H, 1, 1, W - 1, H - 1, 10); inner = rrect(W, H, 3.5, 3.5, W - 3.5, H - 3.5, 7.5); ring = np.clip(outer - inner, 0, 1)
    tr = np.array([0.10, 0.06, 0.09]) * (1 - 0.5 * gblur(1 - inner, 2)[..., None]); rgb = over(np.zeros((H, W, 3)), tr * 1.0 + 0.0, inner); rgb = over(rgb, metal(ring, 1.7), ring)
    to_img(rgb, outer).save(os.path.join(OUT, 'bar_frame.png'))
    for nm, (a, b) in dict(green=((0.65, 1.0, 0.35), (0.14, 0.62, 0.14)), orange=((1.0, 0.85, 0.35), (0.92, 0.45, 0.08)), blue=((0.65, 0.92, 1.0), (0.14, 0.45, 0.85)), red=((1.0, 0.55, 0.45), (0.75, 0.10, 0.12)), yellow=((1.0, 1.0, 0.55), (0.95, 0.72, 0.10)), pink=((1.0, 0.7, 0.85), (0.85, 0.2, 0.5))).items():
        h = 14; t = np.linspace(0, 1, h)[:, None, None]; c = np.array(a) * (1 - t) + np.array(b) * t; c = np.repeat(c, 8, 1)
        gl = np.clip(1 - np.abs(np.linspace(0, 1, h) - 0.28) / 0.22, 0, 1)[:, None, None] * 0.5; c = c + gl; c[-2:] *= 0.8
        to_img(c, np.ones((h, 8))).save(os.path.join(OUT, f'bar_{nm}.png'))

def make_logo():
    path = pygame_font(); f = ImageFont.truetype(path, 150); text = 'Lemonauts'
    im = Image.new('L', (1100, 280), 0); d = ImageDraw.Draw(im); d.text((40, 40), text, font=f, fill=255); bb = im.getbbox(); im = im.crop((bb[0] - 30, bb[1] - 30, bb[2] + 30, bb[3] + 40))
    m = np.asarray(im, np.float64) / 255.0; H, W = m.shape; Wd = W
    big = np.asarray(im.filter(ImageFilter.MaxFilter(15)), np.float64) / 255.0; big = gblur(big, 2.0)
    # gold outline
    gold = metal(big, 5.0, strength=1.6)
    N, h = normals(m, 7.0, 1.6); yy = np.linspace(0, 1, H)[:, None]
    base = ramp(1 - yy * np.ones((1, W)), [(0, (0.98, 0.55, 0.08)), (0.45, (1.0, 0.86, 0.15)), (1.0, (1.0, 0.98, 0.62))])
    L = unit([-0.5, -0.7, 0.55]); dif = np.clip(N @ L, 0, 1); sp = np.clip(N @ unit(L + np.array([0, 0, 1.0])), 0, 1) ** 28
    face = base * (0.55 + 0.7 * dif[..., None]) + sp[..., None] * 0.7
    sh = np.roll(np.roll(gblur(big, 5), 8, 0), 6, 1)
    rgb = np.zeros((H, W, 3)); a_sh = np.clip(sh * 0.55, 0, 1); rgb = over(rgb, np.array([0.15, 0.05, 0.2]), a_sh)
    rgb = over(rgb, gold, big); rgb = over(rgb, face, m)
    A = np.maximum(big, a_sh)
    # sprout leaf on the 'o'
    lp = np.zeros((H, W))
    ln, _ = normals(lp, 3.0, 1.2); lc = ramp(np.linspace(0, 1, W)[None, :] * 0 + 0.5, [(0, (0.3, 0.75, 0.2)), (1, (0.5, 0.9, 0.3))]) * (0.6 + 0.6 * np.clip(ln @ L, 0, 1)[..., None])
    rgb = over(rgb, lc, lp); A = np.maximum(A, lp)
    to_img(rgb, A).save(os.path.join(OUT, 'logo.png'))

def pygame_font():
    import pygame; return os.path.join(os.path.dirname(pygame.__file__), pygame.font.get_default_font())

# ----------------------------------------------------------------------------- icons from 3D
def icon3d(name, parts, size=64, R=None, ss=4):
    parts = flat(parts)
    for p in parts: p.xf(R if R is not None else np.eye(3), (0, 0, 0))
    pts = np.vstack([p.P.reshape(-1, 3)[::7] for p in parts]); sx, sy, _ = project(pts)
    w, h = sx.max() - sx.min(), sy.max() - sy.min(); k = (size - 10) / max(w, h)
    for p in parts: p.xf(None, (0, 0, 0), k)
    pts = np.vstack([p.P.reshape(-1, 3)[::7] for p in parts]); sx, sy, _ = project(pts)
    ax = size / 2 - (sx.max() + sx.min()) / 2; ay = size / 2 - (sy.max() + sy.min()) / 2
    img = render(parts, size, size, ax, ay, ss=ss); img.save(os.path.join(OUT, f'icon_{name}.png')); return img

def make_icons():
    Rt = rot(0, -0.9, 0.7)
    for t in ('axe', 'pick', 'hammer', 'basket', 'spear'): icon3d(t, [m.copy() for m in lm.make_tool(t)], R=(Rt if t != 'basket' else rot(0, 0, 0)))
    import orange_model as om
    icon3d('raider', om.build_orange(om.pose_idle(0.0), 0.0, 1.0), R=np.eye(3))
    icon3d('crate', wm.crate(), R=np.eye(3)); icon3d('bed', wm.bed(0), R=np.eye(3)); icon3d('table', wm.table(), R=np.eye(3)); icon3d('campfire', wm.campfire(), R=np.eye(3)); icon3d('oven', wm.oven(), R=np.eye(3))
    icon3d('wall', wm.wall(5, 0), R=np.eye(3)); icon3d('door', wm.door(0), R=np.eye(3)); icon3d('lantern', wm.lantern_post(), R=np.eye(3))
    for k in ('wood', 'stone', 'berries', 'candy', 'meal'): icon3d(k, wm.item(k), R=np.eye(3))
    icon3d('crystal', wm.crystal_cluster(1, 0, 5, 1.0), R=np.eye(3)); icon3d('tree', wm.gumdrop_tree(0, 0), R=np.eye(3)); icon3d('mushroom', wm.mushroom(0, 0, 1.0), R=np.eye(3))
    icon3d('lemon', lm.build_lemon('tangy', lm.pose_idle(0.0), 0.0, 1.0), R=np.eye(3))
    icon3d('wagon', wm.wagon(), R=np.eye(3), size=72)

def glyph_icons():
    # glossy status glyphs drawn from polygons + bevel light
    S = 40
    def shape(name, polys, base, extra=None):
        m = poly_mask(S, S, polys, 6); rgb = metal(m, 2.2, keys=[(0, tuple(np.clip(np.array(base) * 1.5, 0, 1))), (0.5, base), (1, tuple(np.array(base) * 0.55))], strength=1.4)
        to_img(rgb, m).save(os.path.join(OUT, f'glyph_{name}.png'))
    hp = []
    for t in np.linspace(0, 2 * math.pi, 80):
        hp.append((20 + 16 * math.sin(t) ** 3 * 0.95, 19 - (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)) * 0.95 + 1))
    shape('heart', [hp], (0.95, 0.2, 0.4))
    shape('cross', [[(9, 6), (14, 6), (20, 14), (26, 6), (31, 6), (31, 11), (24, 20), (31, 29), (31, 34), (26, 34), (20, 26), (14, 34), (9, 34), (9, 29), (16, 20), (9, 11)]], (0.9, 0.2, 0.2))
    shape('play', [[(11, 7), (33, 20), (11, 33)]], (0.4, 0.9, 0.4)); shape('pause', [[(10, 7), (17, 7), (17, 33), (10, 33)], [(23, 7), (30, 7), (30, 33), (23, 33)]], (0.95, 0.85, 0.3))
    shape('fast', [[(5, 8), (19, 20), (5, 32)], [(20, 8), (34, 20), (20, 32)]], (0.4, 0.9, 0.4)); shape('fast3', [[(2, 8), (13, 20), (2, 32)], [(13, 8), (24, 20), (13, 32)], [(24, 8), (35, 20), (24, 32)]], (0.95, 0.6, 0.2))
    gp = []
    for i in range(16):
        a0 = i * math.pi / 8; r = 17 if i % 2 == 0 else 12
        for a in (a0 - 0.12, a0 + 0.12): gp.append((20 + r * math.cos(a), 20 + r * math.sin(a)))
    gear = poly_mask(S, S, [gp], 6) * (1 - disc(S, S, 20, 20, 5.5)); rgb = metal(gear, 2.2, strength=1.4); to_img(rgb, gear).save(os.path.join(OUT, 'glyph_gear.png'))
    shape('note', [[(14, 28), (14, 8), (30, 4), (30, 24), (26, 24), (26, 11), (18, 13), (18, 28)], [(7, 29), (11, 25), (18, 27), (18, 31), (12, 34), (7, 33)], [(23, 25), (27, 22), (34, 25), (34, 28), (28, 31), (23, 29)]], (0.95, 0.8, 0.25))

# ----------------------------------------------------------------------------- VFX
def make_flames(n=10, W=72, H=112):
    """Stylized layered flame: white-hot core only at the low centre, gold body,
    orange-red edges and tongues, a swaying tip plus a detached ember. (v0.2 remake:
    the old ramp mapped every dense pixel to near-white, reading as a steam puff.)"""
    for k in range(n):
        ph = 2 * math.pi * k / n; yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        x = (xx - W / 2) / (W / 2); y = 1 - (yy + 0.5) / (H * 0.96)
        yc = np.clip(y, 0, 1)
        nz = fbm(np.stack([x * 2.0 + math.cos(ph) * 0.7, y * 2.4 + math.sin(ph) * 0.7, np.zeros_like(x) + 1.0], -1), 3, 4)
        sway = 0.16 * np.sin(ph + yc * 5.2) * yc ** 1.2 + (nz - 0.5) * 0.34 * yc
        w = (0.62 * (1 - yc) ** 0.72 + 0.10) * (0.86 + 0.28 * nz) * (1 + 0.10 * np.sin(ph * 2 + yc * 3))
        d = np.abs(x - sway) / np.maximum(w, 1e-3)
        body = np.clip(1 - d, 0, 1) ** 0.65
        tip = np.clip((1 - yc) * 4, 0, 1) ** 0.5 * (1 - yc ** 2.2)
        dens = np.clip(body * tip * (y > 0), 0, 1)
        ex = sway * 1.4 + 0.10 * math.sin(ph * 3); ey = 0.86 + 0.05 * math.sin(ph * 2)
        emb = np.clip(1 - np.hypot((x - ex) / 0.16, (yc - ey) / 0.10), 0, 1) ** 1.2 * 0.9
        dens = np.maximum(dens, emb)
        core = np.clip(1 - d * 1.6, 0, 1) * np.clip(1 - yc * 1.9, 0, 1)
        heat = np.clip(0.62 * (1 - yc) + 0.55 * core - 0.30 * d + 0.12 * (nz - 0.5), 0, 1)
        col = ramp(1 - heat, [(0, (1.0, 0.99, 0.88)), (0.28, (1.0, 0.86, 0.30)), (0.55, (1.0, 0.52, 0.10)), (0.8, (0.92, 0.24, 0.05)), (1.0, (0.70, 0.10, 0.04))])
        to_img(col, np.clip(dens * 1.25, 0, 1)).save(os.path.join(OUT, f'flame_{k}.png'))

def radial(S, power=2.0, col=(1, 1, 1)):
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float64); r = np.hypot(xx - S / 2 + 0.5, yy - S / 2 + 0.5) / (S / 2); a = np.clip(1 - r, 0, 1) ** power
    return to_img(np.ones((S, S, 3)) * np.array(col), a)

def make_misc():
    radial(256, 2.2, (1.0, 0.82, 0.5)).save(os.path.join(OUT, 'glow.png')); radial(64, 1.6, (1, 1, 1)).save(os.path.join(OUT, 'soft.png'))
    S = 48; yy, xx = np.mgrid[0:S, 0:S].astype(np.float64); x = (xx - S / 2 + 0.5) / (S / 2); y = (yy - S / 2 + 0.5) / (S / 2)
    star = np.clip(1 - (np.abs(x) ** 0.5 + np.abs(y) ** 0.5) * 0.95, 0, 1) ** 1.5 + np.exp(-(x ** 2 + y ** 2) * 18) * 0.9
    to_img(np.ones((S, S, 3)) * np.array([1.0, 0.96, 0.7]), np.clip(star, 0, 1)).save(os.path.join(OUT, 'sparkle.png'))
    for i in range(3):
        S = 64; yy, xx = np.mgrid[0:S, 0:S].astype(np.float64); r = np.hypot(xx - 31.5, yy - 31.5) / 30.0
        nz = fbm(np.stack([xx * 0.12, yy * 0.12, np.zeros_like(xx) + i * 3.0], -1), 3, 8 + i); a = np.clip(1 - r - (nz - 0.5) * 0.7, 0, 1) ** 1.2 * 0.8
        c = np.ones((S, S, 3)) * (0.86 + 0.1 * nz[..., None]); to_img(c, a).save(os.path.join(OUT, f'puff_{i}.png'))
    for i in range(4):
        W, H = 420, 170; img = np.zeros((H, W)); rng = np.random.RandomState(i + 5); yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        for j in range(9):
            cx = 70 + j * 36 + rng.randint(-10, 10); cy = 105 - 36 * math.sin(j / 8 * math.pi) * rng.uniform(0.6, 1.1); r = rng.uniform(28, 52) * (0.7 + 0.5 * math.sin(j / 8 * math.pi))
            img = np.maximum(img, np.clip(1 - np.hypot((xx - cx) / 1.25, yy - cy) / r, 0, 1))
        nz = fbm(np.stack([xx * 0.04, yy * 0.04, np.zeros_like(xx) + i], -1), 3, 2); a = np.clip((img - 0.15 + (nz - 0.5) * 0.35) * 3.0, 0, 1) * (yy < 150)
        t = np.clip((yy - 40) / 100, 0, 1)[..., None]; c = np.array([1.0, 0.99, 0.97]) * (1 - t) + np.array([0.78, 0.80, 0.97]) * t
        to_img(c, a * 0.95).save(os.path.join(OUT, f'cloud_{i}.png'))
    # selection ring (soft gold) + zone diamond highlight
    S = 96; W, H = S, S // 2; yy, xx = np.mgrid[0:H * 4, 0:W * 4].astype(np.float64); a = (xx - W * 2) / (W * 2); b = (yy - H * 2) / (H * 2); d = np.abs(a) + np.abs(b)
    ring = np.clip(1 - np.abs(d - 0.93) / 0.07, 0, 1); fill = np.clip(1 - d, 0, 1) > 0
    im = to_img(np.ones((H * 4, W * 4, 3)) * np.array([1.0, 0.95, 0.5]), np.clip(ring + fill * 0.12, 0, 1)).resize((W, H), Image.LANCZOS); im.save(os.path.join(OUT, 'tile_sel.png'))

if __name__ == '__main__':
    import time; t0 = time.time()
    make_panel(192, 36, 'panel'); make_panel(192, 36, 'panel_green', fill=((0.07, 0.22, 0.16), (0.03, 0.12, 0.10)), gemc=(1.0, 0.85, 0.2))
    make_panel(192, 36, 'panel_alert', fill=((0.32, 0.07, 0.08), (0.15, 0.03, 0.05)), gemc=(1.0, 0.78, 0.2))
    for c in ('lemon', 'leaf', 'berry', 'sky', 'stone'):
        for s in ('normal', 'hover', 'down', 'disabled'): make_button(c, s)
    for c in ('lemon', 'leaf', 'berry', 'sky', 'violet', 'stone'):
        for s in ('normal', 'hover', 'down', 'active'): make_orb(c, s)
    make_bars(); make_logo(); print('frames', round(time.time() - t0), flush=True)
    make_icons(); glyph_icons(); make_flames(); make_misc()
    # preview sheet
    files = sorted(os.listdir(OUT)); ims = [Image.open(os.path.join(OUT, f)).convert('RGBA') for f in files if f.endswith('.png') and not f.startswith(('flame', 'cloud', 'glow', 'soft', 'puff', 'tile_sel', 'logo', 'panel'))]
    pv = os.path.join(os.path.dirname(__file__), '..', 'visual-preview'); os.makedirs(pv, exist_ok=True)
    sheet = contact_sheet(ims[:84], 14, (96, 96), bg=(44, 30, 40, 255)); sheet.save(os.path.join(pv, 'ui_assets_preview.png'))
    big = Image.new('RGBA', (900, 480), (60, 90, 70, 255)); big.alpha_composite(Image.open(os.path.join(OUT, 'panel.png')).convert('RGBA'), (10, 10)); big.alpha_composite(Image.open(os.path.join(OUT, 'panel_green.png')).convert('RGBA'), (220, 10))
    lg = Image.open(os.path.join(OUT, 'logo.png')).convert('RGBA'); lg.thumbnail((640, 200)); big.alpha_composite(lg, (240, 220))
    for i in range(10): big.alpha_composite(Image.open(os.path.join(OUT, f'flame_{i}.png')).convert('RGBA').resize((54, 84)), (430 + i * 44 - 60, 10 + 0))
    big.save(os.path.join(pv, 'ui_key_preview.png')); print('done', round(time.time() - t0))
