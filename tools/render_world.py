"""Render all static world sprites + fauna -> assets/sprites/{world,fauna}.png/json (+ *_shadow). usage: render_world.py [test|all]"""
import math, os, sys, time, traceback
from multiprocessing import Pool
from mbse3d import *
import world_models as wm
import atlas

OUT = os.path.join(os.path.dirname(__file__), '..', 'assets', 'sprites')
D8 = [k * math.pi / 4 for k in range(8)]

def auto_canvas(surfs, shadow=True, margin=8):
    pts = []; surfs = flat(surfs)
    for s in surfs:
        P = s.P.reshape(-1, 3)[::max(1, s.P.size // 3 // 4000)]; pts.append(P)
        if shadow and s.alpha > 0.5:
            Pg = P - SHADOW_L * (np.maximum(P[:, 2], 0) / SHADOW_L[2])[:, None]; Pg[:, 2] = 0; pts.append(Pg)
    P = np.vstack(pts); sx, sy, _ = project(P)
    x0, x1, y0, y1 = sx.min() - margin, sx.max() + margin, sy.min() - margin, sy.max() + margin
    return int(math.ceil(x1 - x0)), int(math.ceil(y1 - y0)), -x0, -y0

def job_list(mode):
    J = []
    def add(name, fn, args=(), ss=3, shadow=True, group='world'): J.append((name, fn, args, ss, shadow, group))
    test = mode == 'test'
    for i in range(1 if test else 3): add(f'cycad_{i}', 'cycad', (i, 0.85 + 0.17 * i, 11 + i))
    for i in range(1 if test else 3): add(f'gumdrop_{i}', 'gumdrop_tree', (i, i))
    for i in range(1 if test else 2):
        add(f'bush_ripe_{i}', 'blueberry_bush', (i, True)); add(f'bush_empty_{i}', 'blueberry_bush', (i, False))
    for i in range(1 if test else 3): add(f'mushroom_{i}', 'mushroom', (i, i, [1.0, 1.25, 0.8][i]))
    for i in range(1 if test else 3): add(f'crystal_{i}', 'crystal_cluster', (i, i, [6, 5, 7][i], [1.0, 0.85, 1.15][i]))
    for i in range(1 if test else 3): add(f'boulder_{i}', 'boulder', (i, [1.0, 0.8, 1.2][i]))
    add('stump', 'stump', (0,))
    for i in range(1 if test else 4):
        add(f'grass_{i}', 'grass_tuft', (i, None), shadow=False); add(f'flower_{i}', 'grass_tuft', (i + 10, i), shadow=False)
    add('wagon', 'wagon', ())
    for kind in (0, 1):
        for m in range(16 if not test else 1): add(f'wall_{kind}_{m}', 'wall', (m, kind))
    for a in (0, 1): add(f'door_{a}', 'door', (a,)); add(f'bed_{a}', 'bed', (a,)); add(f'table_{a}', 'table_r', (a,))
    for n, fn in (('crate', 'crate'), ('campfire', 'campfire'), ('oven', 'oven'), ('lantern', 'lantern_post')): add(n, fn, ())
    for k in ('wood', 'stone', 'berries', 'candy', 'meal'): add(f'item_{k}', 'item', (k,), ss=4)
    for d in range(8 if not test else 1):
        for f in range(8 if not test else 1):
            t = f / 8.0; hop = abs(math.sin(math.pi * t)) ; sq = 1 + 0.10 * (math.cos(2 * math.pi * t) * 0.5 - 0.1)
            add(f'strawberry_{d}_{f}', 'strawberry_pose', (D8[d], dict(hop=0.12 * hop, squash=1 + 0.12 * math.cos(2 * math.pi * t), lean=0.12 * math.sin(2 * math.pi * t), leaf=math.sin(2 * math.pi * t), foot=0.03 * math.sin(2 * math.pi * t))), ss=4, shadow=False, group='fauna')
    for d in range(8 if not test else 1):
        for f in range(12 if not test else 1):
            add(f'ptero_{d}_{f}', 'ptero_pose', (D8[d], math.sin(2 * math.pi * f / 12)), ss=3, shadow=False, group='fauna')
    for d in range(4 if not test else 1):
        for f in range(12 if not test else 1):
            add(f'amoeba_{d}_{f}', 'amoeba_pose', (f / 12.0, d * math.pi / 2), ss=3, shadow=False, group='fauna')
    return J

def build(fn, args):
    if fn == 'table_r': return wm.put(wm.table(), 0 if args[0] == 0 else -math.pi / 2)
    if fn == 'strawberry_pose': return wm.put(wm.strawberry(pose=args[1]), args[0], s=1.45)
    if fn == 'ptero_pose': return wm.put(wm.ptero(args[1], 1.0), args[0], (0, 0, 0.0), s=1.25)
    if fn == 'amoeba_pose': return wm.put(wm.amoeba(args[0], args[1]), 0, s=1.55)
    return getattr(wm, fn)(*args)

def run(job):
    name, fn, args, ss, shadow, group = job
    try:
        surfs = build(fn, args); W, H, ax, ay = auto_canvas(surfs, shadow)
        img = render(surfs, W, H, ax, ay, ss=ss); sh = render_shadow(surfs, W, H, ax, ay, ss=2, blur=2.6, alpha=0.50, contact=0.6) if shadow else None
        return name, group, img, sh, (ax, ay), None
    except Exception:
        return name, group, None, None, None, traceback.format_exc()

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'; os.makedirs(OUT, exist_ok=True); t0 = time.time()
    J = job_list(mode); res = {'world': {}, 'fauna': {}, 'world_shadow': {}}; prev = []
    with Pool(4) as p:
        for name, group, img, sh, anc, err in p.imap_unordered(run, J):
            if err: print('ERR', name, err[-600:], flush=True); continue
            res[group][name] = (img, anc)
            if sh is not None: res['world_shadow'][name] = (sh, anc)
            print(name, round(time.time() - t0), flush=True)
    if mode == 'test':
        names = sorted(res['world']) + sorted(res['fauna']); im = []
        for n in names:
            g = res['world'] if n in res['world'] else res['fauna']; i = g[n][0]
            sh = res['world_shadow'].get(n); base = Image.new('RGBA', i.size, (0, 0, 0, 0))
            if sh: base.alpha_composite(sh[0])
            base.alpha_composite(i); im.append(base)
        import tempfile
        cell = (max(i.width for i in im), max(i.height for i in im)); sheet = contact_sheet(im, 6, cell); sheet.save(os.path.join(tempfile.gettempdir(), 'lemonauts_world_test.png')); print('test sheet', sheet.size)
    else:
        for g in ('world', 'fauna', 'world_shadow'): atlas.pack(res[g], os.path.join(OUT, g + '.png'), os.path.join(OUT, g + '.json'))
        names = [n for n in ('cycad_0', 'cycad_1', 'gumdrop_0', 'gumdrop_1', 'gumdrop_2', 'bush_ripe_0', 'bush_empty_0', 'mushroom_0', 'mushroom_1', 'crystal_0', 'crystal_1', 'boulder_0', 'wagon', 'bed_0', 'table_0', 'crate', 'campfire', 'oven', 'lantern', 'door_0', 'stump', 'flower_0', 'wall_0_15', 'wall_1_15', 'wall_0_5', 'item_wood', 'item_stone', 'item_berries', 'item_candy', 'item_meal') if n in res['world']]
        im = []
        for n in names:
            i = res['world'][n][0]; base = Image.new('RGBA', i.size, (0, 0, 0, 0))
            if n in res['world_shadow']: base.alpha_composite(res['world_shadow'][n][0])
            base.alpha_composite(i); im.append(base)
        pv = os.path.join(os.path.dirname(__file__), '..', 'visual-preview'); os.makedirs(pv, exist_ok=True)
        cell = (max(i.width for i in im), max(i.height for i in im)); contact_sheet(im, 6, cell).save(os.path.join(pv, 'world_props_preview.png'))
        fa = [res['fauna'][n][0] for n in ('strawberry_0_0', 'strawberry_0_3', 'strawberry_2_4', 'ptero_0_0', 'ptero_0_3', 'ptero_2_6', 'amoeba_0_0', 'amoeba_0_6', 'amoeba_1_3') if n in res['fauna']]
        contact_sheet(fa, 5, (max(i.width for i in fa), max(i.height for i in fa))).save(os.path.join(pv, 'fauna_preview.png')); print('done', round(time.time() - t0))
