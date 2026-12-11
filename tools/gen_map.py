"""Meadow Basin map generator + ground baker.
Outputs: assets/map.json, assets/ground/ground.png (RGBA baked island incl. cliffs), water overlay frames, floor tiles."""
import json, math, os, sys, time
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from mbse3d import noise3, fbm, smoothstep

N = 40
TWd, THd = 96, 48
OX = N * TWd // 2                 # screen x of the island's top vertex
OY = 150                          # headroom above the diamond for tall objects
CW = N * TWd
CLIFF = 150
CH = OY + N * THd + CLIFF
OUT = os.path.join(os.path.dirname(__file__), '..', 'assets')
VOID, GRASS, DIRT, SAND, WATER, STONE = 0, 1, 2, 3, 4, 5

def n2(x, y, seed=0, octaves=3):
    return fbm(np.stack([x, y, np.zeros_like(x) + seed * 3.7], -1), octaves, seed)

# ------------------------------------------------------------------ layout
def layout():
    r = np.random.RandomState(11)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64); cx = cy = N / 2 - 0.5
    ang = np.arctan2(yy - cy, xx - cx)
    rad = np.hypot(xx - cx, yy - cy) / (N / 2 - 1.5)
    edge = 0.86 + 0.16 * (n2(xx * 0.22, yy * 0.22, 3) - 0.5) * 2.0 + 0.07 * np.sin(ang * 5 + 1.0)
    land = rad < edge
    T = np.full((N, N), VOID, np.int8); T[land] = GRASS
    # pond
    px, py = 27.5, 13.5
    d = np.hypot((xx - px) / 5.6, (yy - py) / 4.0) + 0.28 * (n2(xx * 0.4, yy * 0.4, 5) - 0.5)
    water = (d < 1.0) & land
    sand = (d < 1.38) & land
    T[sand] = SAND; T[water] = WATER
    # sugar-stone shelf
    sx, sy = 9.5, 27.0
    ds = np.hypot((xx - sx) / 5.0, (yy - sy) / 4.2) + 0.3 * (n2(xx * 0.35, yy * 0.35, 7) - 0.5)
    T[(ds < 1.0) & land & (T == GRASS)] = STONE
    # trampled dirt around the embark wagon + a path to the pond
    dd = np.hypot(xx - 19.5, yy - 19.5) + 1.2 * (n2(xx * 0.5, yy * 0.5, 9) - 0.5) * 2
    T[(dd < 4.4) & land & (T == GRASS)] = DIRT
    for t in np.linspace(0, 1, 40):
        x = 19.5 + (27 - 19.5) * t; y = 19.5 + (16.5 - 19.5) * t + 1.3 * math.sin(t * 5)
        for ox in (-0.5, 0.5):
            i, j = int(round(x + ox)), int(round(y)); 
            if 0 <= i < N and 0 <= j < N and T[j, i] == GRASS: T[j, i] = DIRT
    # tidy: lone void pixels; keep a margin
    return T, edge, rad

def features(T):
    r = np.random.RandomState(5); F = []; occ = np.zeros((N, N), bool)
    def free(x, y, rad=0, allowed=(GRASS, DIRT, SAND, STONE)):
        for j in range(max(0, y - rad), min(N, y + rad + 1)):
            for i in range(max(0, x - rad), min(N, x + rad + 1)):
                if occ[j, i] or T[j, i] not in allowed: return False
        return True
    def put(kind, var, x, y, block=True, foot=1):
        F.append([kind, var, x, y]); 
        if block: occ[y, x] = True
    # wagon footprint 3x2 centred 19..21 x 19..20 (kept empty)
    for j in range(17, 23):
        for i in range(17, 24): occ[j, i] = True
    # trees: clustered by noise density, away from the camp
    yy, xx = np.mgrid[0:N, 0:N]; dens = n2(xx * 0.18, yy * 0.18, 21, 3)
    tries = 0; trees = 0
    while trees < 46 and tries < 4000:
        tries += 1; x, y = r.randint(2, N - 2), r.randint(2, N - 2)
        if T[y, x] != GRASS or occ[y, x] or math.hypot(x - 19.5, y - 19.5) < 6.5: continue
        if r.rand() > dens[y, x] * 1.5 - 0.35: continue
        if not free(x, y, 0): continue
        # keep trees from touching each other
        if any(abs(f[2] - x) + abs(f[3] - y) < 2 and f[0] in ('cycad', 'gumdrop') for f in F): continue
        if r.rand() < 0.62: put('cycad', int(r.randint(0, 3)), x, y)
        else: put('gumdrop', int(r.randint(0, 3)), x, y)
        trees += 1
    # blueberry bushes
    n = 0; tries = 0
    while n < 11 and tries < 3000:
        tries += 1; x, y = r.randint(3, N - 3), r.randint(3, N - 3); d = math.hypot(x - 19.5, y - 19.5)
        if T[y, x] == GRASS and not occ[y, x] and 6 < d < 13: put('bush', int(r.randint(0, 2)), x, y); n += 1
    # mushrooms (shady SW + scattered)
    n = 0; tries = 0
    while n < 9 and tries < 3000:
        tries += 1; x, y = r.randint(3, N - 3), r.randint(3, N - 3)
        if T[y, x] == GRASS and not occ[y, x] and (x < 16 and y > 22 or r.rand() < 0.04) and math.hypot(x - 19.5, y - 19.5) > 6: put('mushroom', int(r.randint(0, 3)), x, y); n += 1
    # crystals + boulders: stone shelf & rim
    n = 0; tries = 0
    while n < 9 and tries < 3000:
        tries += 1; x, y = r.randint(2, N - 2), r.randint(2, N - 2)
        if T[y, x] == STONE and not occ[y, x]: put('crystal', int(r.randint(0, 3)), x, y); n += 1
    n = 0; tries = 0
    while n < 12 and tries < 4000:
        tries += 1; x, y = r.randint(2, N - 2), r.randint(2, N - 2)
        if T[y, x] in (STONE, GRASS) and not occ[y, x] and math.hypot(x - 19.5, y - 19.5) > 7 and (T[y, x] == STONE or r.rand() < 0.05): put('boulder', int(r.randint(0, 3)), x, y); n += 1
    # decoration (non blocking)
    deco = 0; tries = 0
    while deco < 260 and tries < 8000:
        tries += 1; x, y = r.randint(1, N - 1), r.randint(1, N - 1)
        if T[y, x] in (GRASS,) and not any(f[2] == x and f[3] == y for f in F):
            kind = 'flower' if r.rand() < 0.22 else 'grass'; F.append([kind, int(r.randint(0, 4)), x, y, round(float(r.uniform(0.15, 0.85)), 2), round(float(r.uniform(0.15, 0.85)), 2)]); deco += 1
    return F

# ------------------------------------------------------------------ baking helpers
def up(a, size, mode='F'):
    im = Image.fromarray(a.astype(np.float32), 'F'); return np.asarray(im.resize(size, Image.BICUBIC), np.float32)

def bilin(grid, wx, wy):
    g = np.pad(grid.astype(np.float32), 2, mode='edge'); x = wx - 0.5 + 2; y = wy - 0.5 + 2
    x0 = np.clip(np.floor(x).astype(int), 0, g.shape[1] - 2); y0 = np.clip(np.floor(y).astype(int), 0, g.shape[0] - 2)
    fx = np.clip(x - x0, 0, 1); fy = np.clip(y - y0, 0, 1)
    return (g[y0, x0] * (1 - fx) * (1 - fy) + g[y0, x0 + 1] * fx * (1 - fy) + g[y0 + 1, x0] * (1 - fx) * fy + g[y0 + 1, x0 + 1] * fx * fy)

def bake(T, F):
    F_ = 4; cw, ch = CW // F_, CH // F_
    sxc = (np.arange(cw) + 0.5) * F_; syc = (np.arange(ch) + 0.5) * F_
    SX, SY = np.meshgrid(sxc, syc); a = (SX - OX) / (TWd / 2); b = (SY - OY) / (THd / 2)
    WX = ((a + b) / 2).astype(np.float64); WY = ((b - a) / 2).astype(np.float64)
    warp = 0.40; WXw = WX + warp * (n2(WX * 0.6, WY * 0.6, 31) - 0.5) * 2; WYw = WY + warp * (n2(WX * 0.6 + 40, WY * 0.6, 32) - 0.5) * 2
    ind = lambda m: bilin((T == m), WXw, WYw)
    land_g = (T != VOID); land_c = bilin(land_g, WXw, WYw)
    masks = {k: up(v, (CW, CH)) for k, v in dict(land=land_c, water=ind(WATER), sand=ind(SAND) + ind(WATER), dirt=ind(DIRT), stone=ind(STONE)).items()}
    fields = {k: up(n2(WX * s, WY * s, sd, o), (CW, CH)) for k, (s, sd, o) in dict(big=(0.16, 41, 3), mid=(0.7, 42, 3), fine=(2.8, 43, 2), patch=(0.35, 44, 2)).items()}
    land = masks['land'] > 0.5
    print('fields done', flush=True)
    H, W = CH, CW; rng = np.random.RandomState(2)
    # world coords at full res (for textures)
    sx = np.arange(W, dtype=np.float32)[None, :]; sy = np.arange(H, dtype=np.float32)[:, None]
    wxf = ((sx - OX) / 48 + (sy - OY) / 24) / 2; wyf = ((sy - OY) / 24 - (sx - OX) / 48) / 2
    # ---- base colours
    big, mid, fine, patch = fields['big'], fields['mid'], fields['fine'], fields['patch']
    white = rng.rand(H, W).astype(np.float32)
    g_lo = np.array([0.24, 0.58, 0.18], np.float32); g_mid = np.array([0.42, 0.76, 0.22], np.float32); g_hi = np.array([0.70, 0.90, 0.30], np.float32)
    t1 = smoothstep(0.30, 0.70, big)[..., None]; col = g_lo + (g_mid - g_lo) * np.clip(t1 * 1.6, 0, 1) ; col = col + (g_hi - col) * (smoothstep(0.52, 0.72, mid * 0.6 + patch * 0.5)[..., None] * 0.7)
    col = col * (0.93 + 0.14 * fine[..., None]) * (0.95 + 0.10 * white[..., None])
    sand_c = np.array([0.97, 0.88, 0.62], np.float32) * (0.92 + 0.16 * mid[..., None]) * (0.96 + 0.08 * white[..., None])
    dirt_c = np.array([0.68, 0.48, 0.28], np.float32) * (0.86 + 0.28 * mid[..., None]) * (0.94 + 0.12 * white[..., None])
    stone_c = np.array([0.93, 0.82, 0.74], np.float32) * (0.9 + 0.2 * fine[..., None]); band = (np.sin((wxf + wyf) * 1.3 + 4 * mid) * 0.5 + 0.5)[..., None]
    stone_c = stone_c * (1 - 0.18 * band) + np.array([0.80, 0.60, 0.78], np.float32) * 0.18 * band
    # tile-ish stone pavers
    gx = np.abs(((wxf * 1.0) % 1.0) - 0.5); gy = np.abs(((wyf * 1.0) % 1.0) - 0.5); grout = (1 - smoothstep(0.455, 0.5, np.maximum(gx, gy)))[..., None] * 0 + smoothstep(0.46, 0.5, np.maximum(gx, gy))[..., None]
    stone_c = stone_c * (1 - 0.22 * grout * (masks['stone'][..., None] > 0.5))
    jit = lambda m, th, w: smoothstep(th - w, th + w, m + (fine - 0.5) * 0.35)
    col = col + (dirt_c - col) * jit(masks['dirt'], 0.5, 0.18)[..., None]
    col = col + (stone_c - col) * jit(masks['stone'], 0.5, 0.12)[..., None]
    col = col + (sand_c - col) * jit(masks['sand'], 0.5, 0.15)[..., None]
    # ---- water
    wmask = jit(masks['water'], 0.5, 0.06); wm = wmask > 0.5
    wb = np.asarray(Image.fromarray((wm * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(22)), np.float32) / 255.0
    depth = np.clip((wb - 0.25) / 0.55, 0, 1)[..., None]
    wcol = np.array([0.42, 0.93, 0.86], np.float32) * (1 - depth) + np.array([0.06, 0.44, 0.72], np.float32) * depth
    wcol = wcol * (0.92 + 0.16 * mid[..., None]); wcol = wcol + 0.08 * np.sin((wxf * 3 + 5 * big) * 2.2)[..., None] * (1 - depth)
    edge_in = np.asarray(Image.fromarray((wm * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2.2)), np.float32) / 255.0
    foam = np.clip(1 - np.abs(edge_in - 0.5) * 5.0, 0, 1) * (0.6 + 0.4 * fine)
    col = col * (1 - wmask[..., None]) + wcol * wmask[..., None]
    col = col + (np.array([1.0, 1.0, 0.96], np.float32) - col) * (foam * 0.55)[..., None]
    # wet sand ring darker
    ring = np.clip(1 - np.abs(wb - 0.12) * 7, 0, 1) * (1 - wmask) * (masks['sand'] > 0.5)
    col = col * (1 - 0.12 * ring[..., None])
    # painterly light: broad soft light from upper-left and gentle vignette toward the island rim
    lightv = 0.97 + 0.06 * np.clip(((sx - OX) / (W / 2)) * -0.5 + 0.0, -0.5, 0.5) + 0.0 * sy
    col = col * lightv[..., None] if lightv.ndim == 3 else col * lightv[..., None]
    print('colour done', flush=True)
    # ---- brush strokes (grass blades, pebbles, cracks) painted with PIL
    img = Image.fromarray((np.clip(col, 0, 1) * 255).astype(np.uint8), 'RGB').convert('RGBA')
    ov = Image.new('RGBA', (W, H), (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)
    grass_m = land & (masks['dirt'] < 0.4) & (masks['sand'] < 0.4) & (masks['stone'] < 0.4) & (~wm)
    sand_m = land & (masks['sand'] > 0.55) & (~wm); dirt_m = land & (masks['dirt'] > 0.55); stone_m = land & (masks['stone'] > 0.55)
    npts = 420000; px = rng.randint(0, W, npts); py = rng.randint(0, H, npts)
    for i in range(npts):
        x, y = px[i], py[i]
        if grass_m[y, x]:
            l = rng.randint(4, 9); bend = rng.uniform(-3, 3); tone = rng.rand()
            c = (int(30 + 60 * tone), int(110 + 90 * tone), int(25 + 30 * tone), 150) if tone < 0.5 else (int(150 + 80 * tone - 80), int(215), int(70), 120)
            dr.line([(x, y), (x + bend * 0.4, y - l * 0.55), (x + bend, y - l)], fill=c, width=1)
        elif i % 4 == 0:
            if sand_m[y, x]: dr.point((x, y), fill=(190, 150, 90, 130))
            elif dirt_m[y, x]:
                s = rng.randint(1, 3); dr.ellipse([x, y, x + s, y + s * 0.6], fill=(120, 85, 55, 150) if rng.rand() < 0.6 else (210, 175, 130, 140))
            elif stone_m[y, x] and i % 8 == 0:
                dr.line([(x, y), (x + rng.randint(-5, 6), y + rng.randint(-2, 3))], fill=(160, 110, 140, 90), width=1)
    img = Image.alpha_composite(img, ov)
    arr = np.asarray(img, np.float32) / 255.0; col = arr[..., :3]
    print('strokes done', flush=True)
    # ---- cliffs
    landu = land.copy(); alpha = landu.astype(np.float32)
    colr = np.zeros_like(col); filled = landu.copy(); depth_map = np.zeros((H, W), np.int16)
    xcol = np.arange(W); hl = 78 + 110 * (n2(xcol.astype(np.float64) * 0.012, np.zeros(W), 51, 3)) ** 1.3 + 22 * np.abs(np.sin(xcol * 0.21 + 3 * n2(xcol * 0.02, np.zeros(W), 52, 2)))
    hl = hl.astype(np.float32)[None, :]
    blur_land = np.asarray(Image.fromarray((landu * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(7)), np.float32) / 255.0
    gradx = np.zeros_like(blur_land); gradx[:, 4:-4] = blur_land[:, 8:] - blur_land[:, :-8]
    cliff = np.zeros((H, W), bool)
    for d in range(1, CLIFF):
        sh = np.zeros_like(landu); sh[d:] = landu[:-d]
        new = sh & (~filled) & (d <= hl)
        if new.any(): depth_map[new] = d; cliff |= new; filled |= new
    print('cliff depth done', flush=True)
    dm = depth_map.astype(np.float32); hlf = np.broadcast_to(hl, (H, W))
    tt = np.clip(dm / np.maximum(hlf, 1), 0, 1)
    strata = np.sin(dm * 0.33 + 5 * big + 3 * mid) * 0.5 + 0.5; strata2 = np.sin(dm * 0.9 + 9 * mid) * 0.5 + 0.5
    rock = np.array([0.74, 0.55, 0.36], np.float32) * (1 - strata[..., None] * 0.30) + np.array([0.52, 0.34, 0.30], np.float32) * (strata[..., None] * 0.30)
    rock = rock * (0.90 + 0.16 * strata2[..., None] * (0.5 + fine[..., None])) * (0.92 + 0.14 * white[..., None])
    deep = np.array([0.36, 0.26, 0.42], np.float32); rock = rock * (1 - tt[..., None] * 0.65) + deep * (tt[..., None] * 0.65)
    soil = np.array([0.38, 0.25, 0.14], np.float32); rock = rock + (soil - rock) * (1 - smoothstep(0, 9, dm))[..., None] * 0.9
    shade = 1.0 + 0.30 * np.clip(gradx * 6, -1, 1); rock = rock * shade[..., None] * (1 - 0.18 * (1 - tt)[..., None] * 0)
    # vertical crack streaks
    dmc = dm[F_ // 2::F_, F_ // 2::F_][:ch, :cw].astype(np.float64)
    streak = up(noise3(np.stack([SX[:dmc.shape[0], :dmc.shape[1]] * 0.35, dmc * 0.04, np.zeros_like(dmc)], -1), 61), (W, H))
    rock = rock * (0.9 + 0.2 * streak[..., None])
    del streak, dmc
    cal = np.clip(1 - (tt - 0.80) * 5, 0, 1)
    out = np.where(landu[..., None], col, rock)
    a_out = np.where(landu, 1.0, np.where(cliff, cal * 1.0, 0.0)).astype(np.float32)
    # grass lip highlight / soil under-edge on the land rim
    below = np.zeros_like(landu); below[7:] = landu[:-7]; rim = landu & ~below
    rimsoft = np.asarray(Image.fromarray((rim * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.5)), np.float32)[..., None] / 255.0
    out = out + (np.array([0.80, 0.95, 0.42], np.float32) - out) * rimsoft * 0.35 * landu[..., None]
    rim2 = landu & ~np.concatenate([landu[2:], np.zeros((2, W), bool)]); out = np.where(rim2[..., None], out * 0.62, out)
    final = np.dstack([np.clip(out, 0, 1), a_out])
    res = Image.fromarray((final * 255 + 0.5).astype(np.uint8), 'RGBA')
    # soft-anti-alias cliff silhouette alpha
    a = res.getchannel('A').filter(ImageFilter.GaussianBlur(0.8)); res.putalpha(a)
    return res, wm, depth

def water_frames(wm, depth, n=8):
    ys, xs = np.nonzero(wm); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    sub = wm[y0:y1, x0:x1]; dp = depth[y0:y1, x0:x1, 0]; H, W = sub.shape
    sx = np.arange(x0, x1, dtype=np.float64)[None, :].repeat(H, 0); sy = np.arange(y0, y1, dtype=np.float64)[:, None].repeat(W, 1)
    frames = []
    for k in range(n):
        ph = 2 * math.pi * k / n
        a = np.stack([sx * 0.045 + np.cos(ph) * 1.1, sy * 0.11 + np.sin(ph) * 1.1, np.zeros_like(sx)], -1); b = np.stack([sx * 0.05 - np.sin(ph) * 1.1, sy * 0.13 + np.cos(ph) * 0.9, np.zeros_like(sx) + 5], -1)
        c = np.abs(noise3(a, 3) - noise3(b, 9)); caust = np.clip(1 - c * 7.0, 0, 1) ** 3
        spark = (noise3(np.stack([sx * 0.2, sy * 0.4, np.zeros_like(sx) + ph * 1.3], -1), 7) > 0.84) * 0.9
        al = np.clip(caust * 0.55 * (1 - dp * 0.6) + spark * 0.8, 0, 1) * sub
        rgba = np.dstack([np.ones_like(al) * np.array([0.92, 1.0, 1.0])[None, None, :][..., 0], np.ones_like(al), np.ones_like(al), al]) if False else np.dstack([np.full(al.shape, 0.93), np.full(al.shape, 1.0), np.full(al.shape, 1.0), al])
        frames.append(Image.fromarray((rgba * 255).astype(np.uint8), 'RGBA'))
    return frames, (int(x0), int(y0))

def floor_tile(kind, var, SS=4):
    W, H = TWd * SS, THd * SS; yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    a = (xx - W / 2) / (W / 2); b = (yy - H / 2) / (H / 2); u = (a + b) / 2 + 0.5; v = (b - a) / 2 + 0.5   # tile coords 0..1
    inside = (np.abs(a) + np.abs(b)) <= 1.0
    rng = np.random.RandomState(var + 3)
    if kind == 'wood':
        n_pl = 5; pi = np.floor(v * n_pl); pf = (v * n_pl) % 1.0; off = np.array([rng.rand() for _ in range(n_pl + 1)])
        grain = noise3(np.stack([(u + off[pi.astype(int) % n_pl]) * 6, v * 70, pi * 3.1], -1), var + 4)
        base = np.array([0.72, 0.48, 0.26]) * (0.80 + 0.35 * grain[..., None]) * (0.92 + 0.12 * ((pi % 2)))[..., None]
        seam = smoothstep(0.0, 0.07, pf) * smoothstep(0.0, 0.07, 1 - pf); base = base * (0.45 + 0.55 * seam)[..., None]
        butt = (np.abs(((u + off[pi.astype(int) % n_pl] * 1.7) % 1.0) - 0.0) < 0.012)[..., None]; base = np.where(butt, base * 0.6, base)
    else:
        cx = np.floor(u * 2); cy = np.floor(v * 2); chk = ((cx + cy) % 2)[..., None]; fx = (u * 2) % 1.0; fy = (v * 2) % 1.0
        gr = smoothstep(0.0, 0.05, np.minimum(np.minimum(fx, 1 - fx), np.minimum(fy, 1 - fy)))
        base = (np.array([0.96, 0.90, 0.82]) * (1 - chk) + np.array([0.90, 0.80, 0.88]) * chk) * (0.93 + 0.1 * noise3(np.stack([u * 14, v * 14, u * 0 + var], -1), 5)[..., None])
        base = base * (0.65 + 0.35 * gr)[..., None]
    # bevel at tile borders + soft light
    edge = np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)); bev = smoothstep(0.0, 0.05, edge)[..., None]
    hi = np.clip((0.5 - u) * 0.8 + (0.5 - v) * 0.4, -0.3, 0.3)[..., None] * (1 - bev)
    out = base * (0.75 + 0.25 * bev) + hi * 0.5
    al = inside.astype(np.float64); img = np.dstack([np.clip(out, 0, 1), al])
    im = Image.fromarray((img * 255).astype(np.uint8), 'RGBA').resize((TWd, THd), Image.LANCZOS); return im

if __name__ == '__main__':
    t0 = time.time(); os.makedirs(os.path.join(OUT, 'ground'), exist_ok=True)
    T, edge, rad = layout(); F = features(T)
    meta = dict(size=N, tile=[TWd, THd], origin=[OX, OY], terrain=[''.join('.GDSWR'[v] for v in row) for row in T], features=F,
                spawn=[[19, 21], [20, 21], [21, 21]], wagon=[19, 19], canvas=[CW, CH])
    json.dump(meta, open(os.path.join(OUT, 'map.json'), 'w'), separators=(',', ':'))
    print('layout', round(time.time() - t0), 'features', len(F), flush=True)
    res, wm, depth = bake(T, F); res.save(os.path.join(OUT, 'ground', 'ground.png'), optimize=True); print('ground', res.size, round(time.time() - t0), flush=True)
    frames, org = water_frames(wm, depth)
    for i, f in enumerate(frames): f.save(os.path.join(OUT, 'ground', f'water_{i}.png'))
    json.dump(dict(origin=org, frames=len(frames)), open(os.path.join(OUT, 'ground', 'water.json'), 'w'))
    for kind in ('wood', 'tile'):
        for v in range(3): floor_tile(kind, v).save(os.path.join(OUT, 'ground', f'floor_{kind}_{v}.png'))
    pv = Image.new('RGB', res.size, (122, 190, 235)); pv.paste(res, (0, 0), res); pv = pv.resize((pv.width // 3, pv.height // 3), Image.LANCZOS)
    pv.save('/tmp/lemonauts/visual-preview/ground_preview.jpg', quality=88); print('done', round(time.time() - t0))
