"""Headless integration test: drives the real UI handlers with synthetic input, then runs a long accelerated simulation."""
import os, sys, random, traceback
os.environ['SDL_VIDEODRIVER'] = 'dummy'; os.environ['SDL_AUDIODRIVER'] = 'dummy'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pygame as pg
import lemo
from game import sim

def click(g, pos, up=True):
    g.mouse = pos; g.handle(pg.event.Event(pg.MOUSEBUTTONDOWN, button=1, pos=pos))
    if up: g.handle(pg.event.Event(pg.MOUSEBUTTONUP, button=1, pos=pos))
def hot_click(g, idx):
    g.draw(); r, cb, tip = g.hot[idx]; click(g, r.center)

pg.init(); screen = pg.display.set_mode((lemo.W, lemo.H)); random.seed(3); g = lemo.Game(screen)
g.draw(); g.hot[0][1]() if g.hot else None             # menu -> start
assert g.mode == 'play', 'embark failed'
w = g.world; g.draw()
labels = [t for _, _, t in g.hot]; print('hot regions', len(g.hot))
# open Orders tab, choose chop, drag over a tree cluster
tr = sorted([t for t, n in w.nodes.items() if n.kind in ('cycad', 'gumdrop')], key=lambda t: (t[0] - 20) ** 2 + (t[1] - 20) ** 2)[:5]
for i, (r, cb, tip) in enumerate(g.hot):
    if tip == 'Orders (designate work)': cb(); break
g.draw()
for r, cb, tip in g.hot:
    if tip == 'Chop trees': cb(); break
g.tool = 'chop'
for t in tr:
    sx, sy = g.w2s(t[0] + 0.5, t[1] + 0.5); g.cam[:] = [lemo.OX + (t[0] - t[1]) * 48, lemo.OY + (t[0] + t[1]) * 24]; sx, sy = g.w2s(t[0] + 0.5, t[1] + 0.5)
    click(g, (int(sx), int(sy) - 10), up=False); g.handle(pg.event.Event(pg.MOUSEBUTTONUP, button=1, pos=(int(sx), int(sy) - 10)))
print('designations', len(w.desig))
# zone drag
g.tool = 'zone'; a = g.w2s(24.5, 22.5); b = g.w2s(27.5, 23.5); g.cam[:] = [lemo.OX + 24, lemo.OY + 20.5 * 48 - 40]; a = g.w2s(24.5, 22.5); b = g.w2s(27.5, 23.5)
click(g, (int(a[0]), int(a[1])), up=False); g.handle(pg.event.Event(pg.MOUSEBUTTONUP, button=1, pos=(int(b[0]), int(b[1])))); print('zone tiles', len(w.zone))
# build things
for kind, (x, y) in (('bed', (15, 23)), ('table', (17, 25)), ('oven', (22, 24)), ('campfire', (18, 21)), ('lantern', (17, 19)), ('floor_wood', (14, 24)), ('door', (13, 21))):
    print('place', kind, w.place(kind, x, y, 0))
for x in range(10, 14): w.place('wall0', x, 20)
# also exercise tool handlers: harvest, mine, cancel, build ghost drawing, work panel, selection
for t, n in list(w.nodes.items()):
    if n.kind in ('bush', 'mushroom'): w.designate(t[0], t[1], 'harvest')
    elif n.kind in ('crystal', 'boulder'): w.designate(t[0], t[1], 'mine')
g.tool = 'b:wall0'; g.draw(); g.tool = 'b:bed'; g.draw(); g.tool = None; g.sel = w.pawns[0]; g.show_work = True; g.tab = 'build'; g.draw(); g.tab = 'zones'; g.draw(); g.tab = 'orders'; g.draw(); g.show_work = False; g.tab = None
for k in (pg.K_SPACE, pg.K_SPACE, pg.K_1, pg.K_2, pg.K_3, pg.K_r, pg.K_h, pg.K_TAB): g.handle(pg.event.Event(pg.KEYDOWN, key=k))
g.handle(pg.event.Event(pg.MOUSEWHEEL, x=0, y=-1)); g.handle(pg.event.Event(pg.MOUSEWHEEL, x=0, y=1)); w.speed = 1
errs = 0; stat = []
for sec in range(0, 1500):
    try:
        for _ in range(30): w.step(1 / 30.0); g.t += 1 / 30.0
        g.consume_events()
        if sec % 20 == 0: g.draw()
    except Exception: traceback.print_exc(); errs += 1; break
    if sec % 150 == 0:
        print('t=%4ds day %d %02d:00 inv=%s zone=%d  mood=%s  needs_min=%.2f jobs=%s' % (sec, w.day, w.hour, {k: w.count(k) for k in sim.RES}, len(w.zone), [round(p.mood, 2) for p in w.pawns], min(min(p.needs.values()) for p in w.pawns), [p.label for p in w.pawns]))
print('buildings done:', sorted(b.kind for b in set(w.build.values()) if b.done), 'sites', len(w.sites), 'desig left', len(w.desig), 'errors', errs)
g.zi = 1; g.draw(); g.zi = 2; g.draw(); g.mode = 'menu'; g.draw(); print('TEST OK' if errs == 0 else 'TEST FAILED')
