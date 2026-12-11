"""Render Ouran raider animation frames -> assets/sprites/raid_orange.png/json + shadow + preview.
walk 8x12, idle 8x8, attack 4x12, downed 2x4  (216 frames; 16-frame cap respected)."""
import math, os, time
from multiprocessing import Pool
from mbse3d import *
import orange_model as om
import atlas

CELL = (170, 170); ANCH = (85, 140); SS = 3
OUT = os.path.join(os.path.dirname(__file__), '..', 'assets', 'sprites')
DIR8 = [k * math.pi / 4 for k in range(8)]; DIR4 = [k * math.pi / 2 for k in range(4)]
JOBS = [('walk', 8, 12), ('idle', 8, 8), ('attack', 4, 12), ('downed', 2, 4)]

def pose_for(anim, f, n):
    t = f / n
    return {'walk': om.pose_walk, 'idle': om.pose_idle, 'attack': om.pose_attack, 'downed': om.pose_downed}[anim](t)

def run(job):
    anim, nd, nf = job; res = {}
    dirs = DIR8 if nd == 8 else DIR4 if nd == 4 else [0.0, math.pi / 2]
    for d, yaw in enumerate(dirs):
        for f in range(nf):
            parts = om.build_orange(pose_for(anim, f, nf), yaw)
            img = render(parts, CELL[0], CELL[1], ANCH[0], ANCH[1], ss=SS)
            res[f'{anim}_{d}_{f}'] = (img, ANCH)
    return anim, res

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    out = {}
    with Pool(4) as p:
        for anim, res in p.imap_unordered(run, JOBS):
            out.update(res); print(anim, len(out), round(time.time() - t0), flush=True)
    atlas.pack(out, os.path.join(OUT, 'raid_orange.png'), os.path.join(OUT, 'raid_orange.json'), extra={'cell': CELL, 'anchor': ANCH})
    parts = om.build_orange(om.pose_idle(0.0), 0.0)
    sh = render_shadow(parts, 220, 130, 110, 65, ss=3, blur=2.0, alpha=0.55, contact=0.7)
    sh.save(os.path.join(OUT, 'raider_shadow.png'))
    prev = [out[f'walk_{d}_3'][0] for d in range(8)] + [out[f'idle_{d}_0'][0] for d in (0, 2, 4, 6)] + \
           [out[f'attack_0_{k}'][0] for k in (1, 3, 5, 6, 7, 10)] + [out[f'downed_0_{k}'][0] for k in (0, 2)]
    pv = os.path.join(os.path.dirname(__file__), '..', 'visual-preview'); os.makedirs(pv, exist_ok=True)
    contact_sheet(prev, 8, CELL).save(os.path.join(pv, 'orange_raiders_preview.png'))
    print('done', round(time.time() - t0))
