"""Render the lemon spear combat loop (work_spear 4 dirs x 12 frames x 3 variants) and merge it
into the existing lemon atlases without re-rendering the other 1416 frames. Refreshes the preview."""
import math, os, time
from multiprocessing import Pool
from mbse3d import *
import lemon_model as lm
import atlas

CELL = (136, 150); ANCH = (68, 122); SS = 3
OUT = os.path.join(os.path.dirname(__file__), '..', 'assets', 'sprites')
DIR4 = [k * math.pi / 2 for k in range(4)]

def run(v):
    res = {}
    for d, yaw in enumerate(DIR4):
        for f in range(12):
            parts = lm.build_lemon(v, lm.pose_work('spear', f / 12.0), yaw)
            img = render(parts, CELL[0], CELL[1], ANCH[0], ANCH[1], ss=SS)
            res[f'work_spear_{d}_{f}'] = (img, ANCH)
    return v, res

if __name__ == '__main__':
    t0 = time.time(); added = {}
    with Pool(3) as p:
        for v, res in p.imap_unordered(run, lm.VARIANTS):
            png = os.path.join(OUT, f'lemon_{v}.png'); js = os.path.join(OUT, f'lemon_{v}.json')
            frames = atlas.unpack(png, js); frames.update(res)
            atlas.pack(frames, png, js, extra={'cell': CELL, 'anchor': ANCH})
            added[v] = res; print(v, 'merged', len(res), round(time.time() - t0), flush=True)
    # refresh colonist preview: walk row + idle + dance + all five work tools incl. spear
    fr = {v: atlas.unpack(os.path.join(OUT, f'lemon_{v}.png'), os.path.join(OUT, f'lemon_{v}.json')) for v in lm.VARIANTS}
    prev = [fr['zippy'][f'walk_{d}_3'][0] for d in range(8)] + [fr['tangy'][f'idle_{d}_0'][0] for d in (0, 2, 4, 6)] + \
           [fr['pip'][f'dance_0_{k}'][0] for k in (0, 4, 8, 12)] + \
           [fr['zippy'][f'work_{t}_1_{k}'][0] for t in ('axe', 'pick', 'hammer', 'basket', 'spear') for k in (2, 7)]
    pv = os.path.join(os.path.dirname(__file__), '..', 'visual-preview'); os.makedirs(pv, exist_ok=True)
    contact_sheet(prev, 8, CELL).save(os.path.join(pv, 'lemon_colonists_preview.png'))
    print('done', round(time.time() - t0))
