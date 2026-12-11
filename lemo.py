#!/usr/bin/env python3
"""Lemonauts - isometric colony sim (PyGame).  Run:  python lemo.py
Dev options:  --shot out.png [--sim SECONDS] [--zoom 0|1|2] [--demo] [--hour H] [--select N] [--menu]"""
import math, os, random, sys, time
if '--shot' in sys.argv:
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy'); os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
import pygame as pg
from game.assets import Atlas, ui_img, nine, text, draw_text, Audio, A
from game import sim
from game.sim import N, BUILD, NODE, RES, RES_NAME

W, H = 1280, 720
OX, OY = N * 96 // 2, 150
ZOOMS = [1.0, 0.75, 0.5]
GOLD = (255, 214, 92); CREAM = (255, 246, 214); GREY = (190, 176, 190)

def lerp(a, b, t): return a + (b - a) * t
def lerpc(a, b, t): return tuple(int(lerp(x, y, t)) for x, y in zip(a, b))

TINTS = [(0.0, (86, 98, 168)), (4.5, (92, 104, 172)), (5.8, (255, 170, 140)), (7.2, (255, 255, 255)), (16.5, (255, 255, 255)), (18.3, (255, 188, 128)), (19.8, (200, 130, 160)), (21.3, (96, 108, 176)), (24.0, (86, 98, 168))]
def tint_for(h):
    for (h0, c0), (h1, c1) in zip(TINTS, TINTS[1:]):
        if h0 <= h <= h1: return lerpc(c0, c1, (h - h0) / (h1 - h0))
    return (255, 255, 255)

class Game:
    def __init__(self, screen):
        self.screen = screen; self.clock = pg.time.Clock(); t0 = time.time()
        self.lem = {v: Atlas('lemon_' + v) for v in ('zippy', 'tangy', 'pip')}
        self.world_a = Atlas('world'); self.shadow_a = Atlas('world_shadow'); self.fauna = Atlas('fauna')
        self.raid_a = Atlas('raid_orange'); self.rshadow = pg.image.load(A('sprites', 'raider_shadow.png')).convert_alpha()
        self.ground_raw = pg.image.load(A('ground', 'ground.png')).convert_alpha(); self.ground_cache = {}
        self.lshadow = pg.image.load(A('sprites', 'lemon_shadow.png')).convert_alpha()
        import json
        wm = json.load(open(A('ground', 'water.json'))); self.water_org = wm['origin']
        self.water_raw = [pg.image.load(A('ground', f'water_{i}.png')).convert_alpha() for i in range(wm['frames'])]; self.water_cache = {}
        self.flames = [pg.image.load(A('ui', f'flame_{i}.png')).convert_alpha() for i in range(10)]
        self.clouds = [pg.image.load(A('ui', f'cloud_{i}.png')).convert_alpha() for i in range(4)]
        self.sparkle = ui_img('sparkle'); self.puffs = [ui_img(f'puff_{i}') for i in range(3)]
        self.tile_sel = ui_img('tile_sel'); self.tint_cache = {}; self.scaled_ui = {}
        self.glow = self.make_glow(256); self.glow_cache = {}
        self.floor_raw = {(k, v): pg.image.load(A('ground', f'floor_{k}_{v}.png')).convert_alpha() for k in ('wood', 'tile') for v in range(3)}; self.floor_cache = {}
        self.sky = pg.Surface((W, H)); 
        for y in range(H): self.sky.fill(lerpc((88, 160, 236), (206, 232, 252), min(1, y / (H * 0.85))), (0, y, W, 1))
        self.cloud_state = [[random.uniform(-200, W), random.uniform(20, 480), random.uniform(0.4, 1.0), random.randint(0, 3), random.uniform(6, 16)] for _ in range(9)]
        self.audio = Audio(); self.mode = 'menu'; self.world = None; self.cam = [OX, OY + N * 12]; self.zi = 0; self.mouse = (0, 0)
        self.hot = []; self.tool = None; self.tab = None; self.sel = None; self.drag = None; self.fx = []; self.tip = None; self.axis = 0; self.show_work = False
        self.help_t = 14.0; self.mdrag = None; self.last_click = 0; self.ambient_t = 0; self.t = 0.0; self.fps_t = 0; self.shots = 0
        self.last_day = 1; self.alert_t = 0.0; self.work_page = 0
        print('assets loaded in %.1fs' % (time.time() - t0))
    # ------------------------------------------------------------------ helpers
    @property
    def z(self): return ZOOMS[self.zi]
    def make_glow(self, S):
        s = pg.Surface((S, S)); s.fill((0, 0, 0))
        for r in range(S // 2, 0, -2):
            k = (1 - r / (S / 2)) ** 2.0; c = int(255 * k); pg.draw.circle(s, (c, int(c * 0.78), int(c * 0.46)), (S // 2, S // 2), r)
        return s
    def glow_s(self, size, k):
        key = (size, int(k * 16)); r = self.glow_cache.get(key)
        if r is None:
            r = pg.transform.smoothscale(self.glow, (size, size)).copy(); r.fill((int(255 * k),) * 3, special_flags=pg.BLEND_RGB_MULT); self.glow_cache[key] = r
        return r
    def ground_z(self):
        z = self.z
        if z not in self.ground_cache:
            self.ground_cache[z] = self.ground_raw if z == 1.0 else pg.transform.smoothscale(self.ground_raw, (round(self.ground_raw.get_width() * z), round(self.ground_raw.get_height() * z)))
        return self.ground_cache[z]
    def w2s(self, x, y):
        z = self.z; return ((OX + (x - y) * 48 - self.cam[0]) * z + W / 2, (OY + (x + y) * 24 - self.cam[1]) * z + H / 2)
    def s2w(self, sx, sy):
        z = self.z; px = (sx - W / 2) / z + self.cam[0]; py = (sy - H / 2) / z + self.cam[1]; a = (px - OX) / 48; b = (py - OY) / 24; return (a + b) / 2, (b - a) / 2
    def tinted(self, key, surf, col):
        k = (key, col, self.z)
        if k not in self.tint_cache:
            s = surf.copy(); s.fill(col + (255,), special_flags=pg.BLEND_RGBA_MULT); z = self.z
            self.tint_cache[k] = s if z == 1.0 else pg.transform.smoothscale(s, (max(1, round(s.get_width() * z)), max(1, round(s.get_height() * z))))
        return self.tint_cache[k]
    def uiscaled(self, name, size):
        k = (name, size)
        if k not in self.scaled_ui: self.scaled_ui[k] = pg.transform.smoothscale(ui_img(name), size)
        return self.scaled_ui[k]
    # ------------------------------------------------------------------ main loop
    def start_game(self):
        self.world = sim.World(); self.mode = 'play'; self.cam = [OX + 24, OY + 20.5 * 48 - 40]; self.sel = None; self.last_day = 1; self.audio.music_play('day')
    def save_path(self, auto=False):
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'saves', 'auto.json' if auto else 'quick.json')
    def quick_save(self, auto=False):
        if not self.world: return
        sim.save_game(self.world, self.save_path(auto))
        self.world.say('Autosaved at dawn.' if auto else 'Game saved (F9 to load).', 'info')
        if not auto: self.audio.play('confirm', 0.3)
    def quick_load(self):
        path = self.save_path()
        if not os.path.exists(path): path = self.save_path(True)
        if not os.path.exists(path):
            if self.world: self.world.say('No save found yet.', 'bad')
            return
        self.world = sim.load_game(path); self.mode = 'play'; self.sel = None; self.tool = None; self.tab = None; self.fx = []
        self.last_day = self.world.day; self.cam = [OX + 24, OY + 20.5 * 48 - 40]
        self.audio.music_play('night' if self.world.is_night() else 'day'); self.audio.play('confirm', 0.4)
        self.world.say('Game loaded.', 'info')
    def run(self):
        while True:
            dt = min(self.clock.tick(60) / 1000.0, 0.05); self.t += dt
            for e in pg.event.get():
                if e.type == pg.QUIT: return
                if self.handle(e) == 'quit': return
            self.update(dt); self.draw(); pg.display.flip()
    def update(self, dt):
        self.mouse = pg.mouse.get_pos()
        for c in self.cloud_state: c[0] += c[4] * dt; c[0] = c[0] if c[0] < W + 100 else -460
        if self.mode != 'play': return
        w = self.world; w.update(dt)
        if w.day != self.last_day: self.last_day = w.day; self.quick_save(auto=True)
        self.alert_t = max(0, self.alert_t - dt)
        keys = pg.key.get_pressed(); sp = 700 * dt / self.z; mx, my = self.mouse
        dx = (keys[pg.K_d] or keys[pg.K_RIGHT]) - (keys[pg.K_a] or keys[pg.K_LEFT]); dy = (keys[pg.K_s] or keys[pg.K_DOWN]) - (keys[pg.K_w] or keys[pg.K_UP])
        if pg.mouse.get_focused() and not self.mdrag:
            if mx < 4: dx -= 1
            if mx > W - 5: dx += 1
            if my < 4: dy -= 1
            if my > H - 5: dy += 1
        self.cam[0] += dx * sp; self.cam[1] += dy * sp * 0.7
        self.cam[0] = max(OX - 1700, min(OX + 1700, self.cam[0])); self.cam[1] = max(OY - 100, min(OY + 1250, self.cam[1]))
        self.consume_events(); self.help_t = max(0, self.help_t - dt)
        self.audio.music_play('night' if w.is_night() else 'day')
        self.audio.loop('wind_loop', 0.10)
        if any(b.kind == 'campfire' for b in w.building('campfire')): self.audio.loop('fire_loop', 0.22)
        self.ambient_t -= dt
        if self.ambient_t <= 0:
            self.ambient_t = random.uniform(6, 14)
            if not w.is_night(): self.audio.play('bird_%d' % random.randint(0, 2), 0.25)
        for f in self.fx: f['age'] += dt
        self.fx = [f for f in self.fx if f['age'] < f['life']]
    def consume_events(self):
        w = self.world
        for ev in w.events:
            k = ev[0]
            if k == 'pop': self.fx.append(dict(kind='pop', x=ev[1][0] + 0.5, y=ev[1][1] + 0.5, text=ev[2], age=0, life=1.8)); self.audio.play('place' if 'built' in ev[2] else 'confirm', 0.25)
            elif k == 'burst':
                for i in range(7): a = random.random() * 6.28; self.fx.append(dict(kind='spark', x=ev[1][0] + 0.5, y=ev[1][1] + 0.5, vx=math.cos(a) * 0.9, vy=math.sin(a) * 0.9, vz=random.uniform(30, 90), age=0, life=0.9))
            elif k == 'hit':
                t, kind = ev[1], ev[2]; self.audio.play({'chop': 'chop', 'mine': 'mine', 'harvest': 'harvest', 'build': 'hammer', 'cook': 'hammer'}[kind], 0.35)
                for i in range(3): a = random.random() * 6.28; self.fx.append(dict(kind='chip', x=ev[3].x + math.cos(ev[3].facing) * 0.6, y=ev[3].y + math.sin(ev[3].facing) * 0.6, vx=math.cos(a) * 0.7, vy=math.sin(a) * 0.7, vz=random.uniform(40, 90), age=0, life=0.6, c=(150, 210, 110) if kind == 'harvest' else (250, 235, 200) if kind == 'mine' else (200, 150, 90)))
            elif k == 'raid': self.alert_t = 6.0; self.audio.play('alarm', 0.6)
            elif k == 'clash':
                self.audio.play('clash' if ev[2] != 'steal' else 'cancel', 0.4)
                col = (255, 150, 40) if ev[2] == 'raider' else (255, 230, 90) if ev[2] == 'lemon' else (200, 150, 90)
                for i in range(5): a = random.random() * 6.28; self.fx.append(dict(kind='chip', x=ev[1][0], y=ev[1][1], vx=math.cos(a) * 0.8, vy=math.sin(a) * 0.8, vz=random.uniform(50, 110), age=0, life=0.55, c=col))
                self.fx.append(dict(kind='spark', x=ev[1][0], y=ev[1][1], vx=0, vy=0, vz=60, age=0, life=0.4))
            elif k == 'downed': self.audio.play('whimper', 0.5)
            elif k == 'rout':
                self.audio.play('confirm', 0.3)
                for i in range(8): a = random.random() * 6.28; self.fx.append(dict(kind='spark', x=ev[1][0], y=ev[1][1], vx=math.cos(a) * 1.1, vy=math.sin(a) * 1.1, vz=random.uniform(40, 100), age=0, life=0.8))
            elif k == 'smash':
                self.audio.play('thud', 0.6)
                for i in range(6): self.fx.append(dict(kind='puff', x=ev[1][0] + random.uniform(-0.3, 0.3), y=ev[1][1] + random.uniform(-0.3, 0.3), age=0, life=0.9))
            elif k == 'raid_end': self.audio.play('fanfare', 0.55); self.alert_t = 0
            elif k == 'migrant': self.audio.play('chime', 0.5)
            elif k == 'heart': self.audio.play('giggle_%d' % random.randint(0, 2), 0.3); self.fx.append(dict(kind='glyph', g='heart', x=ev[1][0], y=ev[1][1], age=0, life=1.6))
            elif k == 'note': self.fx.append(dict(kind='glyph', g='note', x=ev[1][0] + random.uniform(-0.3, 0.3), y=ev[1][1], age=0, life=1.8))
        w.events.clear()
    # ------------------------------------------------------------------ input
    def tile_at(self, pos):
        x, y = self.s2w(*pos); return int(math.floor(x)), int(math.floor(y))
    def handle(self, e):
        if e.type == pg.KEYDOWN:
            if e.key == pg.K_F12: self.screenshot(); return
            if e.key == pg.K_F5 and self.mode == 'play': self.quick_save(); return
            if e.key == pg.K_F9: self.quick_load(); return
            if self.mode == 'menu':
                if e.key in (pg.K_RETURN, pg.K_SPACE): self.start_game()
                if e.key == pg.K_ESCAPE: return 'quit'
                return
            w = self.world
            if e.key == pg.K_SPACE: w.paused = not w.paused
            elif e.key == pg.K_1: w.speed = 1; w.paused = False
            elif e.key == pg.K_2: w.speed = 2; w.paused = False
            elif e.key == pg.K_3: w.speed = 3; w.paused = False
            elif e.key == pg.K_r: self.axis ^= 1
            elif e.key == pg.K_h: self.help_t = 14 if self.help_t <= 0 else 0
            elif e.key == pg.K_TAB and w.pawns: i = (w.pawns.index(self.sel) + 1) % len(w.pawns) if self.sel in w.pawns else 0; self.sel = w.pawns[i]
            elif e.key == pg.K_ESCAPE:
                if self.tool or self.tab or self.show_work: self.tool = None; self.tab = None; self.show_work = False
                else: self.mode = 'menu'
            elif e.key == pg.K_m:
                if self.audio.ok: pg.mixer.music.set_volume(0.0 if pg.mixer.music.get_volume() > 0.1 else 0.45)
        elif e.type == pg.MOUSEWHEEL and self.mode == 'play':
            old = self.s2w(*self.mouse); self.zi = max(0, min(len(ZOOMS) - 1, self.zi - e.y))
            nw = self.s2w(*self.mouse); self.cam[0] += ((nw[0] - old[0]) - (nw[1] - old[1])) * 48 * -1 * 0; 
        elif e.type == pg.MOUSEBUTTONDOWN:
            if e.button == 1:
                for r, cb, tip in reversed(self.hot):
                    if r.collidepoint(e.pos): self.audio.play('click', 0.4); cb(); return
                if self.mode == 'play': self.world_click(e.pos)
            elif e.button == 3 and self.mode == 'play':
                if self.tool or self.tab: self.tool = None; self.tab = None
                else: self.sel = None
            elif e.button == 2: self.mdrag = (e.pos, list(self.cam))
        elif e.type == pg.MOUSEBUTTONUP:
            if e.button == 1 and self.drag: self.finish_drag(e.pos)
            if e.button == 2: self.mdrag = None
        elif e.type == pg.MOUSEMOTION and self.mdrag:
            (sx, sy), c0 = self.mdrag; self.cam[0] = c0[0] - (e.pos[0] - sx) / self.z; self.cam[1] = c0[1] - (e.pos[1] - sy) / self.z
    def world_click(self, pos):
        w = self.world
        if self.tool:
            self.drag = (self.tile_at(pos), pos); return
        best = None; bd = 34 * 34
        for p in w.pawns:
            sx, sy = self.w2s(p.x, p.y); d = (sx - pos[0]) ** 2 + (sy - 28 * self.z - pos[1]) ** 2
            if d < bd: bd, best = d, p
        self.sel = best
    def drag_tiles(self, a, b):
        x0, x1 = sorted((a[0], b[0])); y0, y1 = sorted((a[1], b[1])); return [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    def finish_drag(self, pos):
        w = self.world; a = self.drag[0]; b = self.tile_at(pos); self.drag = None; tool = self.tool; n = 0
        if not tool: return
        tiles = self.drag_tiles(a, b)
        if tool in ('chop', 'mine', 'harvest'):
            for t in tiles: n += w.designate(t[0], t[1], tool)
            self.audio.play('confirm' if n else 'error', 0.4)
        elif tool == 'cancel':
            for t in tiles: n += w.cancel_at(*t)
            self.audio.play('cancel', 0.4)
        elif tool == 'zone':
            for t in tiles:
                if w.inb(*t) and w.T[t[1]][t[0]] not in '.W' and t not in w.wagon_tiles: w.zone.add(t); n += 1
            self.audio.play('place', 0.4)
        elif tool.startswith('b:'):
            kind = tool[2:]
            if kind.startswith('wall') or kind.startswith('floor'):
                if kind.startswith('wall') and len(tiles) > 1:
                    if abs(b[0] - a[0]) >= abs(b[1] - a[1]): tiles = [(x, a[1]) for x in range(min(a[0], b[0]), max(a[0], b[0]) + 1)]
                    else: tiles = [(a[0], y) for y in range(min(a[1], b[1]), max(a[1], b[1]) + 1)]
            else: tiles = [a]
            res = None
            for t in tiles:
                r = w.place(kind, t[0], t[1], self.axis); res = r if r else res; n += (r is True)
            if n: self.audio.play('place', 0.5)
            elif res == 'cost': self.audio.play('error', 0.5); w.say('Not enough materials for that.', 'bad')
            else: self.audio.play('error', 0.4)
    def screenshot(self):
        os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'screenshots'), exist_ok=True); self.shots += 1
        pg.image.save(self.screen, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'screenshots', 'shot_%d_%03d.png' % (int(time.time()), self.shots)))
    # ------------------------------------------------------------------ drawing: world
    def pawn_sprite(self, p):
        v = p.variant; a = self.lem[v]; d8 = int(round(p.facing / (math.pi / 4))) % 8; d4 = int(round(p.facing / (math.pi / 2))) % 4
        an = p.anim
        if p.downed: return a, 'sleep_0_%d' % (int(p.t * 1.5) % 4)
        if an == 'walk': return a, 'walk_%d_%d' % (d8, int(p.walk / 0.804 * 12) % 12)
        if an == 'dance': return a, 'dance_%d_%d' % (0, int(p.t * 12) % 16)
        if an == 'eat': return a, 'eat_%d_%d' % (0, int(p.t * 8) % 12)
        if an == 'sleep':
            b = p.job['bed'] if p.job and p.job.get('bed') else None; ax = b.axis if b else 0
            return a, 'sleep_%d_%d' % (1 if ax == 0 else 0, int(p.t * 1.5) % 4)
        if an.startswith('work_'): return a, '%s_%d_%d' % (an, d4, int(p.t * 10) % 12)
        return a, 'idle_%d_%d' % (d8, int(p.t * 6) % 8)
    def wall_mask(self, x, y):
        w = self.world; m = 0
        for bit, (dx, dy) in ((1, (1, 0)), (2, (-1, 0)), (4, (0, 1)), (8, (0, -1))):
            b = w.build.get((x + dx, y + dy))
            if b and (b.kind.startswith('wall') or b.kind == 'door'): m |= bit
        return m
    def sprite_of_building(self, b):
        k = b.kind
        if k.startswith('wall'): return 'wall_%s_%d' % (k[-1], self.wall_mask(b.x, b.y)), b.x + 0.5, b.y + 0.5
        if k == 'door':
            m = self.wall_mask(b.x, b.y); ax = 1 if (m & 3) else 0; return 'door_%d' % ax, b.x + 0.5, b.y + 0.5
        if k in ('bed', 'table'): return '%s_%d' % (k, b.axis), (b.x + 1 if b.axis == 0 else b.x + 0.5), (b.y + 0.5 if b.axis == 0 else b.y + 1)
        return k, b.x + 0.5, b.y + 0.5
    def draw_world(self):
        S = self.screen; z = self.z; w = self.world; hour = w.hour
        S.blit(self.sky, (0, 0))
        for cx, cy, sc, ci, sp in self.cloud_state:
            c = self.clouds[ci]; S.blit(c, (cx - cx * 0 + (self.cam[0] - OX) * -0.05, cy - (self.cam[1] - OY) * 0.02))
        g = self.ground_z(); gx0 = int(self.cam[0] * z - W / 2); gy0 = int(self.cam[1] * z - H / 2)
        src = pg.Rect(gx0, gy0, W, H).clip(g.get_rect())
        if src.w > 0 and src.h > 0: S.blit(g, (src.x - gx0, src.y - gy0), src)
        # water shimmer
        fi = int(self.t * 5) % len(self.water_raw); wk = (fi, z)
        if wk not in self.water_cache:
            s = self.water_raw[fi]; self.water_cache[wk] = s if z == 1.0 else pg.transform.smoothscale(s, (max(1, round(s.get_width() * z)), max(1, round(s.get_height() * z))))
        S.blit(self.water_cache[wk], ((self.water_org[0] - self.cam[0]) * z + W / 2, (self.water_org[1] - self.cam[1]) * z + H / 2))
        # floors
        for (x, y), kind in w.floors.items():
            sx, sy = self.w2s(x + 0.5, y + 0.5)
            if -60 < sx < W + 60 and -40 < sy < H + 40:
                key = (kind, (x * 7 + y * 13) % 3, z)
                if key not in self.floor_cache:
                    im = self.floor_raw[(kind, key[1])]; self.floor_cache[key] = im if z == 1.0 else pg.transform.smoothscale(im, (round(96 * z), round(48 * z)))
                S.blit(self.floor_cache[key], (sx - 48 * z, sy - 24 * z))
        # zone / designation overlays
        zt = self.tinted('zone', self.tile_sel, (120, 230, 255)); dt_ = self.tinted('desig', self.tile_sel, (255, 150, 60))
        for (x, y) in w.zone:
            sx, sy = self.w2s(x + 0.5, y + 0.5)
            if -60 < sx < W + 60 and -40 < sy < H + 40: S.blit(zt, (sx - zt.get_width() / 2, sy - zt.get_height() / 2))
        for (x, y), k in w.desig.items():
            sx, sy = self.w2s(x + 0.5, y + 0.5); S.blit(dt_, (sx - dt_.get_width() / 2, sy - dt_.get_height() / 2))
        # drag preview
        if self.drag and self.tool:
            col = {'cancel': (255, 80, 80), 'zone': (120, 230, 255)}.get(self.tool, (255, 230, 110)); pt = self.tinted('prev' + self.tool, self.tile_sel, col)
            b = self.tile_at(self.mouse)
            for (x, y) in self.drag_tiles(self.drag[0], b):
                sx, sy = self.w2s(x + 0.5, y + 0.5); S.blit(pt, (sx - pt.get_width() / 2, sy - pt.get_height() / 2))
        # shadows
        dl = []; sa = self.shadow_a; wa = self.world_a
        def in_view(sx, sy, m=170): return -m < sx < W + m and -m < sy < H + m + 120
        wx, wy = w.wagon_pos; sx, sy = self.w2s(wx, wy)
        if in_view(sx, sy): sa.draw(S, 'wagon', sx, sy, z); dl.append((wx + wy + 0.9, 'wagon', 'wagon', wx, wy))
        for (x, y), n in w.nodes.items():
            sx, sy = self.w2s(x + 0.5, y + 0.5)
            if not in_view(sx, sy): continue
            nm = {'bush': ('bush_ripe_%d' if n.full else 'bush_empty_%d') % (n.var % 2)}.get(n.kind, '%s_%d' % (n.kind, n.var % 3))
            if sa.has(nm): sa.draw(S, nm, sx, sy, z)
            dl.append((x + y + 1, 'node', nm, x + 0.5, y + 0.5))
        for (x, y) in w.stumps:
            sx, sy = self.w2s(x + 0.5, y + 0.5)
            if in_view(sx, sy): sa.draw(S, 'stump', sx, sy, z); dl.append((x + y + 1, 'node', 'stump', x + 0.5, y + 0.5))
        for f in w.decor:
            x, y = f[2] + f[4], f[3] + f[5]; sx, sy = self.w2s(x, y)
            if in_view(sx, sy, 60): dl.append((x + y, 'node', '%s_%d' % (f[0], f[1] % 4), x, y))
        for b in set(w.build.values()):
            nm, x, y = self.sprite_of_building(b); sx, sy = self.w2s(x, y)
            if not in_view(sx, sy): continue
            if b.done and sa.has(nm): sa.draw(S, nm, sx, sy, z)
            dl.append((x + y + (0.2 if b.kind.startswith(('wall', 'door')) else 0.0) + 0.5, 'bld', nm, x, y, b))
        for (x, y), (k, c) in w.items.items():
            sx, sy = self.w2s(x + 0.5, y + 0.5)
            if in_view(sx, sy, 60): sa.draw(S, 'item_' + k, sx, sy, z); dl.append((x + y + 1, 'item', 'item_' + k, x + 0.5, y + 0.5, c))
        for p in w.pawns:
            sx, sy = self.w2s(p.x, p.y)
            if p.anim != 'sleep' or not (p.job and p.job.get('bed')):
                sh = self.lshadow if z == 1.0 else self.tinted('lsh', self.lshadow, (255, 255, 255)); S.blit(sh, (sx - sh.get_width() / 2 * (1 if z == 1.0 else 1), sy - sh.get_height() * 0.5))
            dl.append((p.x + p.y + 0.02, 'pawn', None, p.x, p.y, p))
        for c in w.critters: dl.append((c.x + c.y, 'crit', None, c.x, c.y, c))
        for r in w.raiders:
            sx, sy = self.w2s(r.x, r.y)
            if in_view(sx, sy):
                if not r.downed:
                    sh = self.rshadow if z == 1.0 else self.tinted('rsh', self.rshadow, (255, 255, 255)); S.blit(sh, (sx - sh.get_width() / 2, sy - sh.get_height() * 0.5))
                dl.append((r.x + r.y + 0.03, 'raider', None, r.x, r.y, r))
        dl.sort(key=lambda d: d[0])
        for d in dl:
            kind = d[1]; sx, sy = self.w2s(d[3], d[4])
            if kind == 'wagon': wa.draw(S, 'wagon', sx, sy, z)
            elif kind == 'node': wa.draw(S, d[2], sx, sy, z)
            elif kind == 'item':
                wa.draw(S, d[2], sx, sy, z)
                if d[5] > 1: draw_text(S, str(d[5]), (sx + 8 * z, sy - 4 * z), 18, CREAM)
            elif kind == 'bld': self.draw_building(d, sx, sy)
            elif kind == 'pawn': self.draw_pawn(d[5], sx, sy)
            elif kind == 'crit': self.draw_critter(d[5], sx, sy)
            elif kind == 'raider': self.draw_raider(d[5], sx, sy)
        # flames + lights
        lights = []
        for b in w.building('campfire'):
            x, y = b.x + 0.5, b.y + 0.5; sx, sy = self.w2s(x, y); fl = self.flames[int(self.t * 12 + b.x * 3) % 10]; s = self.tinted('flame%d' % (int(self.t * 12 + b.x * 3) % 10), fl, (255, 255, 255)); S.blit(s, (sx - s.get_width() / 2 + 0 * z, sy - s.get_height() + 12 * z)); lights.append((sx, sy - 16 * z, 2.6, 0.72))
        for b in w.building('oven'): sx, sy = self.w2s(b.x + 0.5, b.y + 0.5); lights.append((sx + 14 * z, sy - 14 * z, 1.6, 0.8))
        for b in w.building('lantern'): sx, sy = self.w2s(b.x + 0.5, b.y + 0.5); lights.append((sx + 14 * z, sy - 62 * z, 2.6, 0.9))
        wx, wy = w.wagon_pos; sx, sy = self.w2s(wx, wy); lights.append((sx + 92 * z, sy - 70 * z, 3.0, 0.9))
        # pterodactyl
        q = w.ptero
        if q:
            ang = math.atan2(q['vy'], q['vx']); d8 = int(round(ang / (math.pi / 4))) % 8; sx, sy = self.w2s(q['x'], q['y'])
            sh = pg.Surface((int(120 * z), int(46 * z)), pg.SRCALPHA); pg.draw.ellipse(sh, (30, 20, 60, 70), sh.get_rect()); S.blit(sh, (sx - sh.get_width() / 2, sy - sh.get_height() / 2))
            self.fauna.draw(S, 'ptero_%d_%d' % (d8, int(q['t'] * 12) % 12), sx, sy - q['alt'] * 59 * z - 40 * z, z)
        # build ghost
        if self.tool and self.tool.startswith('b:') and not self.drag:
            kind = self.tool[2:]; tx, ty = self.tile_at(self.mouse); ok = w.can_place(kind, tx, ty, self.axis)
            b = sim.Building(kind, tx, ty, self.axis)
            if kind.startswith('floor'): pt = self.tinted('ghost' + ('1' if ok else '0'), self.tile_sel, (120, 255, 140) if ok else (255, 90, 90)); sx, sy = self.w2s(tx + 0.5, ty + 0.5); S.blit(pt, (sx - pt.get_width() / 2, sy - pt.get_height() / 2))
            else:
                nm, x, y = self.sprite_of_building(b)
                if kind.startswith('wall'): nm = 'wall_%s_%d' % (kind[-1], self.wall_mask(tx, ty))
                sx, sy = self.w2s(x, y); self.world_a.draw(S, nm, sx, sy, z, 120 if ok else 70)
                for t in b.tiles:
                    pt = self.tinted('ghost' + ('1' if ok else '0'), self.tile_sel, (120, 255, 140) if ok else (255, 90, 90)); px, py = self.w2s(t[0] + 0.5, t[1] + 0.5); S.blit(pt, (px - pt.get_width() / 2, py - pt.get_height() / 2))
        # day/night grading
        tn = tint_for(hour)
        if tn != (255, 255, 255): S.fill(tn, special_flags=pg.BLEND_RGB_MULT)
        dark = 1 - sum(tn) / 765.0
        if dark > 0.06:
            for sx, sy, r, k in lights:
                fl = 0.88 + 0.12 * math.sin(self.t * 11 + sx)
                size = int(r * 96 * z * (0.97 + 0.05 * math.sin(self.t * 7 + sy))); s = self.glow_s(max(8, size // 4 * 4), min(1.0, dark * 1.9) * k * fl); S.blit(s, (sx - s.get_width() / 2, sy - s.get_height() / 2), special_flags=pg.BLEND_RGB_ADD)
        # particles
        for f in self.fx: self.draw_fx(f)
    def draw_building(self, d, sx, sy):
        b = d[5]; z = self.z; S = self.screen
        if b.done: self.world_a.draw(S, d[2], sx, sy, z); 
        else:
            self.world_a.draw(S, d[2], sx, sy, z, 105)
            if b.progress > 0: pg.draw.rect(S, (30, 20, 20), (sx - 22 * z, sy - 70 * z, 44 * z, 6)); pg.draw.rect(S, (120, 230, 110), (sx - 21 * z, sy - 69 * z, 42 * z * b.progress, 4))
        if b.kind == 'oven' and b.done and (b.claim is None): pass
    def draw_pawn(self, p, sx, sy):
        S = self.screen; z = self.z; a, nm = self.pawn_sprite(p)
        oy = 0
        if p.anim == 'sleep' and p.job and p.job.get('bed'):
            bb = p.job['bed']; cx, cy = (bb.x + 1, bb.y + 0.5) if bb.axis == 0 else (bb.x + 0.5, bb.y + 1); dx, dy = (-0.32, 0) if bb.axis == 0 else (0, -0.32); sx, sy = self.w2s(cx + dx, cy + dy); oy = 24 * z
        if not a.has(nm): nm = 'idle_0_0'
        if self.sel is p:
            r = self.tinted('sel', self.tile_sel, (255, 240, 120)); S.blit(r, (sx - r.get_width() / 2, sy - r.get_height() / 2))
        a.draw(S, nm, sx, sy - oy, z)
        if p.carry:
            k, c = p.carry; self.world_a.draw(S, 'item_' + k, sx, sy - 82 * z, z * 1.0)
        # name tag + mood
        ty = sy - (64 if p.anim == 'sleep' else 104) * z - oy; mood = p.mood; col = (120, 235, 110) if mood > 0.6 else (250, 210, 80) if mood > 0.35 else (255, 90, 80)
        t = text(p.name, 20, CREAM); S.blit(t, (sx - t.get_width() / 2, ty - 6)); pg.draw.rect(S, (30, 18, 22), (sx - 22, ty + 15, 44, 6), border_radius=3); pg.draw.rect(S, col, (sx - 21, ty + 16, int(42 * mood), 4), border_radius=2)
        if p.hp < p.maxhp or p.downed:
            pg.draw.rect(S, (30, 18, 22), (sx - 22, ty + 23, 44, 5), border_radius=2); pg.draw.rect(S, (255, 90, 70), (sx - 21, ty + 24, int(42 * max(0, p.hp / p.maxhp)), 3), border_radius=2)
        if p.needs['food'] < 0.25: self.glyph(S, 'heart', sx + 26, ty, 0.5, (255, 255, 255)) if False else draw_text(S, '!', (sx + 30, ty - 2), 26, (255, 120, 90))
    def draw_raider(self, r, sx, sy):
        S = self.screen; z = self.z; a = self.raid_a
        d8 = int(round(r.facing / (math.pi / 4))) % 8; d4 = int(round(r.facing / (math.pi / 2))) % 4
        if r.downed: nm = 'downed_0_%d' % (int(r.t * 1.5) % 4)
        elif r.state == 'fight': nm = 'attack_%d_%d' % (d4, int(r.t * 10) % 12)
        elif r.path: nm = 'walk_%d_%d' % (d8, int(r.walk / 0.804 * 12) % 12)
        else: nm = 'idle_%d_%d' % (d8, int(r.t * 6) % 8)
        if not a.has(nm): nm = 'idle_0_0'
        a.draw(S, nm, sx, sy, z)
        ty = sy - (76 if r.downed else 122) * z
        t = text(r.name, 18, (255, 190, 150)); S.blit(t, (sx - t.get_width() / 2, ty))
        pg.draw.rect(S, (30, 18, 22), (sx - 22, ty + 20, 44, 6), border_radius=3)
        pg.draw.rect(S, (255, 90, 70), (sx - 21, ty + 21, int(42 * max(0, r.hp / r.maxhp)), 4), border_radius=2)
    def draw_critter(self, c, sx, sy):
        S = self.screen; z = self.z
        sh = pg.Surface((int(54 * z), int(24 * z)), pg.SRCALPHA); pg.draw.ellipse(sh, (30, 20, 60, 80), sh.get_rect()); S.blit(sh, (sx - sh.get_width() / 2, sy - sh.get_height() / 2))
        if c.kind == 'strawberry':
            d8 = int(round(c.facing / (math.pi / 4))) % 8; f = int(c.walk / 0.28 * 8) % 8 if c.path else 0
            self.fauna.draw(S, 'strawberry_%d_%d' % (d8, f), sx, sy, z)
        else:
            d4 = int(round(c.facing / (math.pi / 2))) % 4; self.fauna.draw(S, 'amoeba_%d_%d' % (d4, int(c.t * 7) % 12), sx, sy, z)
        t = text(c.name, 18, (255, 220, 240)); S.blit(t, (sx - t.get_width() / 2, sy - 70 * z))
    def glyph(self, S, name, x, y, k=1.0, col=None):
        im = ui_img('glyph_' + name); s = pg.transform.smoothscale(im, (int(im.get_width() * k), int(im.get_height() * k))); S.blit(s, (x - s.get_width() / 2, y - s.get_height() / 2))
    def draw_fx(self, f):
        S = self.screen; z = self.z; a = f['age'] / f['life']
        if f['kind'] == 'pop':
            sx, sy = self.w2s(f['x'], f['y']); t = text(f['text'], 22, (255, 250, 170)); t = t.copy(); t.set_alpha(int(255 * (1 - a ** 2))); S.blit(t, (sx - t.get_width() / 2, sy - 60 * z - a * 46))
        elif f['kind'] in ('spark', 'chip'):
            x = f['x'] + f['vx'] * f['age']; y = f['y'] + f['vy'] * f['age']; zz = f['vz'] * f['age'] - 160 * f['age'] ** 2; sx, sy = self.w2s(x, y)
            if f['kind'] == 'spark':
                s = self.sparkle; s = pg.transform.smoothscale(s, (int(26 * (1 - a * 0.6)), int(26 * (1 - a * 0.6)))); S.blit(s, (sx - s.get_width() / 2, sy - zz * z - 30 * z - s.get_height() / 2), special_flags=pg.BLEND_RGB_ADD)
            else: pg.draw.circle(S, f['c'], (int(sx), int(sy - zz * z - 18 * z)), max(1, int(3 * (1 - a))))
        elif f['kind'] == 'glyph':
            sx, sy = self.w2s(f['x'], f['y']); im = ui_img('glyph_' + f['g']); s = im.copy(); s.set_alpha(int(255 * (1 - a ** 2))); s = pg.transform.smoothscale(s, (28, 28)); S.blit(s, (sx - 14 + math.sin(a * 9) * 6, sy - 96 * z - a * 50))
        elif f['kind'] == 'puff':
            sx, sy = self.w2s(f['x'], f['y']); im = self.puffs[int(f['age'] * 6) % 3]; k = (0.6 + a * 0.9) * z; s = pg.transform.smoothscale(im, (max(2, int(im.get_width() * k)), max(2, int(im.get_height() * k)))); s = s.copy(); s.set_alpha(int(200 * (1 - a))); S.blit(s, (sx - s.get_width() / 2, sy - 30 * z - a * 26 - s.get_height() / 2))
    # ------------------------------------------------------------------ drawing: UI
    def draw(self):
        S = self.screen; self.hot = []; self.tip = None
        if self.mode == 'menu': self.draw_menu(); return
        self.draw_world(); self.draw_ui()
        if self.tip: self.draw_tip(self.tip)
    def btn(self, rect, label, color='lemon', cb=None, tip=None, size=24, active=False):
        r = pg.Rect(rect); hov = r.collidepoint(self.mouse); st = 'down' if hov and pg.mouse.get_pressed()[0] else 'hover' if hov or active else 'normal'
        self.screen.blit(nine(f'btn_{color}_{st}', r.w, r.h, 16), r.topleft); draw_text(self.screen, label, r.center, size, (60, 34, 12) if color == 'lemon' else (255, 255, 255), (255, 240, 190) if color == 'lemon' else (40, 30, 30), 'c')
        if cb: self.hot.append((r, cb, tip))
        if hov and tip: self.tip = tip
        return hov
    def orb(self, x, y, size, color, icon, cb, tip, active=False, glyph=False):
        r = pg.Rect(x, y, size, size); hov = r.collidepoint(self.mouse); st = 'active' if active else 'down' if hov and pg.mouse.get_pressed()[0] else 'hover' if hov else 'normal'
        self.screen.blit(self.uiscaled(f'orb_{color}_{st}', (size, size)), r.topleft)
        ic = ui_img(('glyph_' if glyph else 'icon_') + icon); k = size * 0.62 / max(ic.get_size()); s = pg.transform.smoothscale(ic, (max(1, int(ic.get_width() * k)), max(1, int(ic.get_height() * k)))); self.screen.blit(s, s.get_rect(center=(r.centerx, r.centery - 1)))
        self.hot.append((r, cb, tip))
        if hov: self.tip = tip
    def bar(self, x, y, w_, h_, frac, color):
        self.screen.blit(nine('bar_frame', w_, h_, 10), (x, y)); f = max(0, min(1, frac)); iw = int((w_ - 8) * f)
        if iw > 0: self.screen.blit(pg.transform.smoothscale(ui_img('bar_' + color), (iw, h_ - 8)), (x + 4, y + 4))
    def draw_ui(self):
        S = self.screen; w = self.world
        # ---- top bar
        S.blit(nine('bar_frame', W, 50, 10), (0, -4))
        x = 18
        for k in RES:
            ic = self.uiscaled('icon_' + k, (34, 34)); S.blit(ic, (x, 6)); n = w.count(k); draw_text(S, str(n), (x + 38, 24), 26, CREAM if n > 0 else (255, 130, 110), anchor='ml')
            r = pg.Rect(x - 4, 2, 112, 40)
            if r.collidepoint(self.mouse): self.tip = ['%s: %d' % (RES_NAME[k], n), 'Stored in the wagon and stockpile zones.']
            x += 116
        lg = self.uiscaled('logo', (int(ui_img('logo').get_width() * 36 / ui_img('logo').get_height()), 36)); S.blit(lg, (W // 2 - lg.get_width() // 2 + 40, 6))
        hr = w.hour; hh = int(hr); mm = int((hr - hh) * 60); night = w.is_night()
        draw_text(S, 'Day %d   %02d:%02d' % (w.day, hh, mm), (W - 240, 24), 26, CREAM, anchor='mr')
        cx, cy = W - 222, 24
        if night: pg.draw.circle(S, (230, 230, 255), (cx, cy), 10); pg.draw.circle(S, (40, 36, 90), (cx + 5, cy - 3), 9)
        else: pg.draw.circle(S, (255, 220, 90), (cx, cy), 10); [pg.draw.line(S, (255, 220, 90), (cx + math.cos(i * 0.785) * 13, cy + math.sin(i * 0.785) * 13), (cx + math.cos(i * 0.785) * 17, cy + math.sin(i * 0.785) * 17), 2) for i in range(8)]
        for i, (g, sp, tip) in enumerate((('pause', 0, 'Pause (Space)'), ('play', 1, 'Normal speed (1)'), ('fast', 2, 'Fast (2)'), ('fast3', 3, 'Ultra fast (3)'))):
            act = (w.paused and sp == 0) or (not w.paused and w.speed == sp and sp > 0)
            self.orb(W - 190 + i * 44, 6, 38, 'lemon', g, (lambda sp=sp: self.set_speed(sp)), tip, act, True)
        # ---- colonist bar (cards up to 5, compact portraits beyond — supports the 30-lemon cap)
        if len(w.pawns) <= 5:
            for i, p in enumerate(w.pawns):
                r = pg.Rect(12 + i * 218, 56, 208, 62); S.blit(nine('bar_frame', r.w, r.h, 10), r.topleft)
                if self.sel is p: pg.draw.rect(S, (255, 235, 120), r.inflate(2, 2), 2, border_radius=10)
                a = self.lem[p.variant]; sp, ox, oy = a.get('idle_0_0', 0.62); pr = pg.Surface((60, 58), pg.SRCALPHA); pr.blit(sp, (30 + ox, 54 + oy)); S.blit(pr, (r.x + 6, r.y + 2))
                draw_text(S, p.name, (r.x + 70, r.y + 6), 24, CREAM); draw_text(S, p.label[:22], (r.x + 70, r.y + 27), 17, GREY)
                self.bar(r.x + 70, r.y + 44, 130, 14, p.mood, 'green' if p.mood > 0.6 else 'yellow' if p.mood > 0.35 else 'red')
                self.hot.append((r, (lambda p=p: self.select_pawn(p)), None))
                if r.collidepoint(self.mouse): self.tip = [p.name + ' the Lemon', p.label, 'Mood %d%%   HP %d/%d' % (int(p.mood * 100), int(p.hp), int(p.maxhp)), 'Click: select   Double-click: jump to']
        else:
            shown = w.pawns[:21]
            for i, p in enumerate(shown):
                r = pg.Rect(12 + i * 57, 56, 53, 62); S.blit(nine('bar_frame', r.w, r.h, 10), r.topleft)
                if self.sel is p: pg.draw.rect(S, (255, 235, 120), r.inflate(2, 2), 2, border_radius=8)
                a = self.lem[p.variant]; sp, ox, oy = a.get('idle_0_0', 0.42); pr = pg.Surface((50, 44), pg.SRCALPHA); pr.blit(sp, (25 + ox, 40 + oy)); S.blit(pr, (r.x + 2, r.y + 1))
                self.bar(r.x + 5, r.y + 48, 43, 10, p.mood, 'green' if p.mood > 0.6 else 'yellow' if p.mood > 0.35 else 'red')
                if p.downed: draw_text(S, '!', (r.x + 44, r.y + 4), 20, (255, 110, 90))
                self.hot.append((r, (lambda p=p: self.select_pawn(p)), None))
                if r.collidepoint(self.mouse): self.tip = [p.name + ' the Lemon', p.label, 'Mood %d%%   HP %d/%d' % (int(p.mood * 100), int(p.hp), int(p.maxhp))]
            if len(w.pawns) > 21: draw_text(S, '+%d more (Tab)' % (len(w.pawns) - 21), (12 + 21 * 57 + 6, 86), 18, GREY)
        # ---- raid alert banner
        if w.raiders:
            bw = 470; br = pg.Rect(W // 2 - bw // 2, 126, bw, 56)
            S.blit(nine('panel_alert', br.w, br.h, 30), br.topleft)
            ic = self.uiscaled('icon_raider', (44, 44)); S.blit(ic, (br.x + 16, br.y + 6))
            pulse = 0.75 + 0.25 * math.sin(self.t * 6)
            draw_text(S, 'OURAN RAID!  %d raider%s' % (len(w.raiders), 's' if len(w.raiders) != 1 else ''), (br.centerx + 24, br.centery - 8), 26, (255, int(200 * pulse), int(120 * pulse)), anchor='c')
            draw_text(S, 'Lemons are defending the basin', (br.centerx + 24, br.centery + 14), 16, (255, 210, 170), anchor='c')
        if self.alert_t > 0:
            al = int(90 * min(1, self.alert_t / 2.0) * (0.6 + 0.4 * math.sin(self.t * 8)))
            ov = pg.Surface((W, H), pg.SRCALPHA)
            for th in range(0, 26, 2): pg.draw.rect(ov, (255, 60, 40, max(0, al - th * 3)), (th, th, W - 2 * th, H - 2 * th), 2)
            S.blit(ov, (0, 0))
        # ---- log (bottom-left, clear of the Architect tray)
        r = pg.Rect(12, H - 196, 320, 118); S.blit(nine('bar_frame', r.w, r.h, 10), r.topleft)
        msgs = w.log[-4:]
        for i, (t, m, kind) in enumerate(msgs):
            col = {'good': (170, 255, 150), 'bad': (255, 140, 120)}.get(kind, CREAM); draw_text(S, m if len(m) <= 42 else m[:41] + '…', (r.x + 14, r.y + 10 + i * 24), 18, col)
        # ---- toolbar
        S.blit(nine('bar_frame', W, 78, 10), (0, H - 74))
        tabs = (('orders', 'axe', 'Orders (designate work)'), ('zones', 'crate', 'Zones'), ('build', 'hammer', 'Architect (build)'))
        for i, (tid, ic, tip) in enumerate(tabs):
            self.orb(18 + i * 78, H - 70, 52, 'lemon' if self.tab != tid else 'leaf', ic, (lambda tid=tid: self.set_tab(tid)), tip, self.tab == tid)
            draw_text(S, tid.title(), (18 + i * 78 + 26, H - 14), 18, CREAM, anchor='c')
        self.orb(18 + 3 * 78, H - 70, 52, 'sky', 'gear', self.toggle_work, 'Work priorities', self.show_work, True); draw_text(S, 'Work', (18 + 3 * 78 + 26, H - 14), 18, CREAM, anchor='c')
        if self.tab:
            opts = {'orders': [('chop', 'axe', 'Chop trees', 'berry'), ('mine', 'pick', 'Mine rock candy', 'sky'), ('harvest', 'basket', 'Harvest plants', 'leaf'), ('cancel', 'cross', 'Cancel / deconstruct', 'stone')],
                    'zones': [('zone', 'crate', 'Stockpile zone (drag)', 'sky'), ('cancel', 'cross', 'Remove zone / cancel', 'stone')],
                    'build': [('b:' + k, v[4], '%s  (%s)' % (v[0], ', '.join('%d %s' % (n, RES_NAME[r]) for r, n in v[1].items())), 'lemon') for k, v in BUILD.items()]}[self.tab]
            bx = 18 + 4 * 78 + 24; pw = len(opts) * 62 + 24; S.blit(nine('panel', pw, 92, 30), (bx - 12, H - 176))
            for i, (tool, ic, tip, col) in enumerate(opts):
                glyph = ic == 'cross'
                self.orb(bx + i * 62, H - 160, 56, col, ic, (lambda tool=tool: self.set_tool(tool)), tip, self.tool == tool, glyph)
        if self.tool: draw_text(S, 'Tool: %s   (right-click or Esc to cancel%s)' % (self.tool.replace('b:', 'build '), ' - R rotates' if self.tool in ('b:bed', 'b:table', 'b:door') else ''), (W // 2, H - 96), 20, (255, 236, 150), anchor='c')
        # ---- selection panel
        if self.sel in w.pawns: self.draw_sel(self.sel)
        if self.show_work: self.draw_work()
        # ---- hover info
        tx, ty = self.tile_at(self.mouse)
        if w.inb(tx, ty) and not any(r.collidepoint(self.mouse) for r, _, _ in self.hot) and not self.tool:
            n = w.nodes.get((tx, ty)); it = w.items.get((tx, ty)); ter = {'G': 'Meadow grass', 'D': 'Trampled dirt', 'S': 'Sandy shore', 'W': 'Pond water', 'R': 'Sugar-stone shelf', '.': 'Open sky'}[w.T[ty][tx]]
            lines = [ter]
            if n: lines.insert(0, NODE[n.kind]['label'] + ('' if n.full else ' (regrowing)') + '  - ' + NODE[n.kind]['act'])
            if it: lines.insert(0, '%d x %s' % (it[1], RES_NAME[it[0]]))
            if (tx, ty) in w.wagon_tiles: lines.insert(0, 'Fruit-basket wagon (home & storage)')
            self.tip = lines
        if w.paused: draw_text(S, 'PAUSED', (W // 2, 120), 54, (255, 240, 140), anchor='c')
        if self.help_t > 0:
            al = min(1, self.help_t / 2.0); s = nine('panel', 470, 218, 30).copy(); s.set_alpha(int(240 * al)); S.blit(s, (W // 2 - 235, 150))
            lines = ['Welcome to Meadow Basin!', 'Orders (axe): drag over trees / bushes / crystals.', 'Zones: drag a stockpile; lemons haul goods there.', 'Architect: build beds, walls, oven, campfire...',
                     'Ouran oranges raid from day 2 - lemons fight back!', 'WASD scroll   Wheel zoom   Space pause   1-2-3 speed', 'Tab next lemon   F5 save   F9 load   F12 screenshot']
            for i, l in enumerate(lines): t = text(l, 23 if i else 30, GOLD if i == 0 else CREAM).copy(); t.set_alpha(int(255 * al)); S.blit(t, (W // 2 - t.get_width() // 2, 176 + i * 29))
    def set_speed(self, sp):
        w = self.world
        if sp == 0: w.paused = not w.paused
        else: w.paused = False; w.speed = sp
    def set_tab(self, t): self.tab = None if self.tab == t else t; self.tool = None; self.show_work = False
    def set_tool(self, t): self.tool = None if self.tool == t else t
    def toggle_work(self): self.show_work = not self.show_work; self.tab = None; self.tool = None
    def select_pawn(self, p):
        now = time.time()
        if self.sel is p and now - self.last_click < 0.4:
            self.cam[0] = OX + (p.x - p.y) * 48; self.cam[1] = OY + (p.x + p.y) * 24
        self.sel = p; self.last_click = now
    def draw_sel(self, p):
        S = self.screen; r = pg.Rect(W - 300, 126, 288, 342); S.blit(nine('panel', r.w, r.h, 30), r.topleft)
        draw_text(S, p.name + ' the Lemon', (r.x + 34, r.y + 28), 30, GOLD); draw_text(S, p.label, (r.x + 34, r.y + 58), 21, CREAM)
        y = r.y + 88
        for k, nm, col in (('food', 'Food', 'orange'), ('rest', 'Rest', 'blue'), ('joy', 'Joy', 'pink')):
            draw_text(S, nm, (r.x + 34, y + 1), 20, CREAM); self.bar(r.x + 96, y, 150, 18, p.needs[k], col); y += 24
        draw_text(S, 'Health', (r.x + 34, y + 1), 20, CREAM); self.bar(r.x + 96, y, 150, 18, p.hp / p.maxhp, 'red'); y += 24
        draw_text(S, 'Mood', (r.x + 34, y + 1), 20, GOLD); self.bar(r.x + 96, y, 150, 18, p.mood, 'green' if p.mood > 0.6 else 'yellow' if p.mood > 0.35 else 'red'); y += 28
        for t, v in p.thoughts[:4]:
            draw_text(S, '%s  %+d' % (t, int(v * 100)), (r.x + 34, y), 18, (170, 255, 150) if v > 0 else (255, 150, 130)); y += 19
        if p.carry: draw_text(S, 'Carrying %d %s' % (p.carry[1], RES_NAME[p.carry[0]]), (r.x + 34, y + 2), 18, CREAM)
        yb = r.y + r.h - 56
        for i, wk in enumerate(('build', 'cook', 'harvest', 'chop', 'mine', 'haul')):
            bx = r.x + 30 + (i % 3) * 82; by = yb + (i // 3) * 28
            self.btn((bx, by, 78, 25), wk.title(), 'leaf' if p.enabled[wk] else 'stone', (lambda p=p, wk=wk: p.enabled.__setitem__(wk, not p.enabled[wk])), 'Toggle %s work for %s' % (wk, p.name), 18)
    def draw_work(self):
        S = self.screen; w = self.world; cols = ('build', 'cook', 'harvest', 'chop', 'mine', 'haul')
        per = 6; pages = max(1, (len(w.pawns) + per - 1) // per); self.work_page = max(0, min(pages - 1, self.work_page))
        rows = w.pawns[self.work_page * per:(self.work_page + 1) * per]
        r = pg.Rect(W // 2 - 270, 140, 540, 130 + len(rows) * 44); S.blit(nine('panel', r.w, r.h, 30), r.topleft)
        draw_text(S, 'Work priorities', (r.centerx, r.y + 30), 32, GOLD, anchor='c')
        for j, c in enumerate(cols): draw_text(S, c.title(), (r.x + 180 + j * 56, r.y + 64), 17, CREAM, anchor='c')
        for i, p in enumerate(rows):
            y = r.y + 90 + i * 44; draw_text(S, p.name, (r.x + 44, y + 8), 24, CREAM)
            for j, c in enumerate(cols): self.btn((r.x + 180 + j * 56 - 22, y, 44, 32), 'X' if p.enabled[c] else '-', 'leaf' if p.enabled[c] else 'stone', (lambda p=p, c=c: p.enabled.__setitem__(c, not p.enabled[c])), None, 22)
        if pages > 1:
            self.btn((r.x + 40, r.bottom - 44, 70, 30), '< Prev', 'sky', (lambda: self.__setattr__('work_page', self.work_page - 1)), None, 18)
            self.btn((r.right - 110, r.bottom - 44, 70, 30), 'Next >', 'sky', (lambda: self.__setattr__('work_page', self.work_page + 1)), None, 18)
            draw_text(S, 'Page %d / %d' % (self.work_page + 1, pages), (r.centerx, r.bottom - 28), 18, CREAM, anchor='c')
        else: draw_text(S, 'Lemons pick tasks left to right. Click to toggle.', (r.centerx, r.bottom - 28), 18, GREY, anchor='c')
    def draw_tip(self, lines):
        S = self.screen
        if isinstance(lines, str): lines = [lines]
        ts = [text(l, 21 if i == 0 else 18, CREAM if i == 0 else GREY) for i, l in enumerate(lines)]
        w_ = max(t.get_width() for t in ts) + 36; h_ = sum(t.get_height() for t in ts) + 20; x, y = self.mouse[0] + 18, self.mouse[1] + 18
        x = min(x, W - w_ - 4); y = min(y, H - h_ - 4); S.blit(nine('bar_frame', w_, h_, 10), (x, y)); yy = y + 10
        for t in ts: S.blit(t, (x + 18, yy)); yy += t.get_height()
    def draw_menu(self):
        S = self.screen; S.blit(self.sky, (0, 0))
        for cx, cy, sc, ci, sp in self.cloud_state: S.blit(self.clouds[ci], (cx, cy))
        gw = 980; gh = int(gw * self.ground_raw.get_height() / self.ground_raw.get_width()); key = ('menu', gw)
        if key not in self.ground_cache: self.ground_cache[key] = pg.transform.smoothscale(self.ground_raw, (gw, gh))
        S.blit(self.ground_cache[key], (W // 2 - gw // 2 + 60, 210 + math.sin(self.t * 0.8) * 6))
        lg = ui_img('logo'); k = 560 / lg.get_width(); lg = pg.transform.smoothscale(lg, (560, int(lg.get_height() * k))); S.blit(lg, (W // 2 - 280, 28 + math.sin(self.t * 1.3) * 4))
        draw_text(S, 'A fruity colony sim of lemons, candy and mischief', (W // 2, 168), 28, (255, 250, 220), anchor='c')
        self.btn((W // 2 - 130, 486, 260, 62), 'Embark!', 'lemon', self.start_game, None, 40)
        if os.path.exists(self.save_path()) or os.path.exists(self.save_path(True)):
            self.btn((W // 2 - 130, 560, 260, 52), 'Continue', 'leaf', self.quick_load, 'Load the latest save', 30)
        self.btn((W // 2 - 90, 624, 180, 44), 'Quit', 'berry', lambda: pg.event.post(pg.event.Event(pg.QUIT)), None, 28)
        draw_text(S, 'MBSE  -  v0.2.0  -  Enter to embark, Esc to quit', (W // 2, H - 26), 20, (255, 250, 230), anchor='c')

def main():
    a = sys.argv[1:]; head = '--shot' in a
    pg.init(); pg.display.set_caption('Lemonauts'); screen = pg.display.set_mode((W, H), 0 if head else pg.SCALED)
    random.seed(7); g = Game(screen)
    if head:
        arg = lambda n, d=None: (a[a.index(n) + 1] if n in a else d)
        if '--menu' in a: g.draw(); pg.image.save(screen, arg('--shot')); return
        g.start_game(); w = g.world; g.zi = int(arg('--zoom', 0))
        if '--demo' in a: w.demo_orders()
        if '--pawns' in a:
            for k in range(int(arg('--pawns')) - len(w.pawns)):
                for _ in range(40):
                    t = (20 + random.randint(-6, 6), 21 + random.randint(-5, 5))
                    if w.passable(*t):
                        p = sim.Pawn(sim.MIGRANT_NAMES[k % len(sim.MIGRANT_NAMES)], ('zippy', 'tangy', 'pip')[k % 3], t[0] + 0.5, t[1] + 0.5)
                        w.pawns.append(p); break
        if '--raid' in a:
            w.time_h = 30.0; w.next_raid = 0.01; w.step(1 / 30.0)
            for k, r in enumerate(w.raiders):      # stage the fight on-camera for screenshots
                ang = -0.6 + k * 0.6; r.x = 20.5 + math.cos(ang) * 5.5; r.y = 20.0 + math.sin(ang) * 5.5
        w.time_h = float(arg('--hour', w.time_h)); sim_s = float(arg('--sim', 0)); n = int(sim_s * 30)
        for i in range(n): w.step(1 / 30.0); g.t += 1 / 30.0; g.consume_events(); g.fx = [f for f in g.fx if (f.__setitem__('age', f['age'] + 1 / 30.0) or f['age'] < f['life'])]
        if '--select' in a: g.sel = w.pawns[int(arg('--select'))]
        if '--tab' in a: g.tab = arg('--tab')
        if '--tool' in a: g.tool = arg('--tool')
        if '--cam' in a: cx, cy = map(float, arg('--cam').split(',')); g.cam = [OX + (cx - cy) * 48, OY + (cx + cy) * 24]
        g.help_t = 0 if '--nohelp' in a else g.help_t; g.mouse = (640, 360); g.draw(); pg.image.save(screen, arg('--shot')); print('saved', arg('--shot')); return
    g.run()

if __name__ == '__main__':
    main()
