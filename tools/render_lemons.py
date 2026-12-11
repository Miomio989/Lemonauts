"""Render all lemon colonist animation frames (3 variants) -> assets/sprites/lemon_<variant>.png/json"""
import math, sys, os, time
from multiprocessing import Pool
from mbse3d import *
import lemon_model as lm
import atlas

CELL = (136, 150); ANCH = (68, 122); SS = 3
OUT = os.path.join(os.path.dirname(__file__), '..', 'assets', 'sprites')
DIR8 = [k * math.pi / 4 for k in range(8)]; DIR4 = [k * math.pi / 2 for k in range(4)]
JOBS = []   # (variant, anim, tool, ndirs, nframes)
def jobs_for(v):
    J = [('walk', None, 8, 12), ('idle', None, 8, 8), ('dance', None, 4, 16), ('eat', None, 4, 12), ('sleep', None, 2, 4)]
    for t in ('axe', 'pick', 'hammer', 'basket'): J.append(('work', t, 4, 12))
    return [(v,) + j for j in J]

def pose_for(anim, tool, f, n):
    t = f / n
    return {'walk': lm.pose_walk, 'idle': lm.pose_idle, 'dance': lm.pose_dance, 'eat': lm.pose_eat, 'sleep': lm.pose_sleep}[anim](t) if anim != 'work' else lm.pose_work(tool, t)

def run(job):
    v, anim, tool, nd, nf = job; res = {}
    dirs = DIR8 if nd == 8 else DIR4 if nd == 4 else [0.0, math.pi / 2]
    for d, yaw in enumerate(dirs):
        for f in range(nf):
            parts = lm.build_lemon(v, pose_for(anim, tool, f, nf), yaw)
            img = render(parts, CELL[0], CELL[1], ANCH[0], ANCH[1], ss=SS)
            res[f"{anim}{'_' + tool if tool else ''}_{d}_{f}"] = (img, ANCH)
    return v, res

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    jobs = [j for v in lm.VARIANTS for j in jobs_for(v)]
    out = {v: {} for v in lm.VARIANTS}
    with Pool(4) as p:
        for v, res in p.imap_unordered(run, jobs):
            out[v].update(res); print(v, len(out[v]), round(time.time() - t0), flush=True)
    for v in lm.VARIANTS:
        atlas.pack(out[v], os.path.join(OUT, f'lemon_{v}.png'), os.path.join(OUT, f'lemon_{v}.json'), extra={'cell': CELL, 'anchor': ANCH})
    # generic baked shadow from idle pose
    parts = lm.build_lemon('tangy', lm.pose_idle(0.0), 0.0)
    sh = render_shadow(parts, 200, 120, 100, 60, ss=3, blur=2.0, alpha=0.55, contact=0.7)
    sh.save(os.path.join(OUT, 'lemon_shadow.png'))
    # preview sheet
    prev = [out['zippy'][f'walk_{d}_3'][0] for d in range(8)] + [out['tangy'][f'idle_{d}_0'][0] for d in range(0, 8, 2)] + [out['pip'][f'dance_0_{k}'][0] for k in (0, 4, 8, 12)] + [out['zippy'][f'work_{t}_1_{k}'][0] for t in ('axe', 'pick', 'hammer', 'basket') for k in (2, 7)]
    pv = os.path.join(os.path.dirname(__file__), '..', 'visual-preview'); os.makedirs(pv, exist_ok=True)
    sheet = contact_sheet(prev, 8, CELL); sheet.save(os.path.join(pv, 'lemon_colonists_preview.png')); print('done', round(time.time() - t0))
