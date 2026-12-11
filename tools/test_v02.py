"""Headless v0.2 integration test: raid director + combat, save/load round-trip, migrants,
compact colonist HUD, work-panel paging, F5/F9 keys, zoom + menu draws."""
import os, sys, random
os.environ['SDL_VIDEODRIVER'] = 'dummy'; os.environ['SDL_AUDIODRIVER'] = 'dummy'
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import pygame as pg
import lemo
from game import sim

pg.init(); screen = pg.display.set_mode((lemo.W, lemo.H)); random.seed(11)
g = lemo.Game(screen); g.start_game(); w = g.world

# --- force a raid on day 2
w.next_raid = 0.01; w.time_h = 30.0
for _ in range(60): w.step(1 / 30)
assert w.raiders, 'raid did not spawn'
print('raid spawned:', len(w.raiders), 'raiders; colony wealth', w.wealth())
g.consume_events(); g.draw()                      # alert banner + raiders on screen

seen_clash = seen_ko = False
for sec in range(300):
    for _ in range(30): w.step(1 / 30)
    for ev in w.events:
        if ev[0] == 'clash': seen_clash = True
        if ev[0] in ('downed', 'rout'): seen_ko = True
    g.consume_events()
    if sec % 30 == 0: g.draw()
    if not w.raiders: break
print('combat clashes:', seen_clash, '| knockouts/routs:', seen_ko, '| raiders left:', len(w.raiders), '| raid_t %.0fs' % w.raid_t)
assert seen_clash, 'no combat occurred'

# --- save / load round-trip
w.inv['candy'] = 77
sim.save_game(w, '/tmp/lemo_test_save.json')
w2 = sim.load_game('/tmp/lemo_test_save.json')
assert w2.inv['candy'] == 77 and abs(w2.time_h - w.time_h) < 1e-6
assert len(w2.pawns) == len(w.pawns) and len(w2.raiders) == len(w.raiders)
assert set(w2.zone) == set(w.zone) and len(w2.build) == len(w.build)
assert len(w2.nodes) == len(w.nodes) and len(w2.items) == len(w.items)
for _ in range(120): w2.step(1 / 30)
print('save/load round-trip OK; resumed sim OK')

# --- migrants (mood is recomputed from needs each tick, so seed the needs too)
w2.raiders.clear(); w2.next_migrant = 0.01
for p in w2.pawns: p.needs = dict(food=0.9, rest=0.9, joy=0.9); p.mood = 0.9
w2.inv['meal'] = 20; w2.inv['berries'] = 12
n0 = len(w2.pawns)
for _ in range(300): w2.step(1 / 30)
assert len(w2.pawns) > n0, 'migrant did not join'
print('migrant joined ->', [p.name for p in w2.pawns])

# --- compact HUD + work paging with a bigger colony
while len(w2.pawns) < 12:
    ex, ey = w2.edge_tile_near(0, 20)
    w2.pawns.append(sim.Pawn('Test%d' % len(w2.pawns), 'pip', ex + 0.5, ey + 0.5))
g.world = w2; g.sel = w2.pawns[0]; g.show_work = True; g.draw()
g.work_page = 1; g.draw(); g.show_work = False; g.draw()

# --- F5 / F9 through the real key handler
g.handle(pg.event.Event(pg.KEYDOWN, key=pg.K_F5))
g.handle(pg.event.Event(pg.KEYDOWN, key=pg.K_F9))
assert g.mode == 'play' and g.world is not None
g.zi = 1; g.draw(); g.zi = 2; g.draw(); g.zi = 0
g.mode = 'menu'; g.draw()                          # Continue button path
print('TEST V02 OK')
