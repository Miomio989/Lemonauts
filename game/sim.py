"""Lemonauts simulation: colony sim core (RimWorld-style jobs/needs/designations, one small map).
v0.2: Ouran raid director + melee combat + health/downed, persistence, migrant growth."""
import heapq, json, math, os, random
from .assets import A

N = 40
HOUR = 10.0                                   # real seconds per game hour at 1x
D8 = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
D4 = [(1, 0), (0, 1), (-1, 0), (0, -1)]
RES = ('wood', 'stone', 'berries', 'meal', 'candy')
RES_NAME = {'wood': 'Timber', 'stone': 'Rock Candy', 'berries': 'Blueberries', 'meal': 'Fruit Salad', 'candy': 'Candy'}
STACK = 40

NODE = {'cycad': dict(act='chop', work=6.0, out='wood', amt=(5, 8), block=True, label='Cycad Palm'),
        'gumdrop': dict(act='chop', work=6.5, out='wood', amt=(5, 8), block=True, label='Gumdrop Tree'),
        'bush': dict(act='harvest', work=2.6, out='berries', amt=(3, 5), block=False, label='Blueberry Bush'),
        'mushroom': dict(act='harvest', work=1.8, out='berries', amt=(2, 3), block=False, label='Giant Mushroom'),
        'crystal': dict(act='mine', work=7.0, out='stone', amt=(4, 7), block=True, label='Rock Candy Crystal'),
        'boulder': dict(act='mine', work=8.0, out='stone', amt=(5, 9), block=True, label='Sugar Boulder')}
TOOL = {'chop': 'axe', 'mine': 'pick', 'harvest': 'basket', 'build': 'hammer', 'cook': 'hammer', 'bake': 'hammer', 'fight': 'spear'}
RES_VALUE = {'wood': 1, 'stone': 2, 'berries': 1, 'meal': 4, 'candy': 5}
LEMON_HP = 30.0
OURAN_NAMES = ('Sourface', 'Brine', 'Pith', 'Rind', 'Seg', 'Pulp', 'Zestor', 'Bitter', 'Acid', 'Tangor', 'Grit', 'Sourpuss')
MIGRANT_NAMES = ('Sunny', 'Citron', 'Zest', 'Tart', 'Marmalade', 'Peel', 'Squirt', 'Grove', 'Blossom', 'Honey', 'Nectar', 'Zing', 'Pucker', 'Sorbet', 'Sherbet', 'Mellow', 'Goldie', 'Sunbeam', 'Limon', 'Dulce', 'Candor', 'Fizz', 'Twist', 'Spritz', 'Aurora', 'Breeze', 'Coral')

# kind: (label, cost, work seconds, footprint (w,h), icon, blocks)
BUILD = {'wall0': ('Wooden Wall', {'wood': 2}, 3.0, (1, 1), 'wall', True), 'wall1': ('Sugar-Brick Wall', {'stone': 2}, 4.0, (1, 1), 'stone', True),
         'door': ('Door', {'wood': 3}, 3.5, (1, 1), 'door', False), 'floor_wood': ('Wood Floor', {'wood': 1}, 1.2, (1, 1), 'wood', False),
         'floor_tile': ('Candy Tile Floor', {'stone': 1}, 1.6, (1, 1), 'stone', False), 'bed': ('Leaf Bed', {'wood': 6}, 6.0, (2, 1), 'bed', False),
         'table': ('Table', {'wood': 5}, 5.0, (2, 1), 'table', True), 'campfire': ('Campfire', {'wood': 3}, 3.0, (1, 1), 'campfire', True),
         'oven': ('Sugar Oven', {'stone': 4, 'wood': 2}, 7.0, (1, 1), 'oven', True), 'lantern': ('Lantern Post', {'wood': 2, 'candy': 1}, 3.0, (1, 1), 'lantern', True)}

class Node:
    def __init__(s, kind, var, x, y): s.kind, s.var, s.x, s.y = kind, var, x, y; s.full = True; s.regrow = 0.0
class Building:
    def __init__(s, kind, x, y, axis=0):
        s.kind, s.x, s.y, s.axis = kind, x, y, axis; s.done = False; s.progress = 0.0; s.claim = None; s.occupant = None; s.hp = 80.0
        w, h = BUILD[kind][3]; s.tiles = [(x + i, y) for i in range(w)] if axis == 0 else [(x, y + i) for i in range(w)]
        if h != 1: s.tiles = [(x, y)]
    @property
    def work(s): return BUILD[s.kind][2]
class Pawn:
    def __init__(s, name, variant, x, y):
        s.name, s.variant, s.x, s.y = name, variant, x, y; s.path = []; s.job = None; s.facing = 0.0; s.walk = 0.0; s.t = random.random() * 5
        s.needs = dict(food=0.9, rest=0.95, joy=0.75); s.carry = None; s.mood = 0.8; s.thoughts = []; s.anim = 'idle'; s.next_think = 0.0
        s.enabled = dict(build=True, cook=True, harvest=True, chop=True, mine=True, haul=True); s.speed = 1.75; s.label = 'Idle'; s.bed = None; s.faint = False
        s.hp = LEMON_HP; s.maxhp = LEMON_HP; s.downed = False; s.down_t = 0.0; s.atk_cd = 0.0; s.migrant = False
class Raider:
    def __init__(s, x, y, tier=0):
        s.x, s.y = x + 0.5, y + 0.5; s.path = []; s.facing = 0.0; s.walk = 0.0; s.t = random.random() * 5
        s.maxhp = 46.0 + tier * 8; s.hp = s.maxhp; s.dmg = (4 + tier, 7 + tier); s.speed = 1.55
        s.atk_cd = 0.8; s.state = 'advance'; s.downed = False; s.down_t = 0.0; s.loot = {}; s.repath = 0.0; s.steals = 0
        s.name = random.choice(OURAN_NAMES)
class Critter:
    def __init__(s, kind, name, x, y): s.kind, s.name, s.x, s.y = kind, name, x, y; s.facing = random.random() * 6.28; s.t = random.random() * 9; s.path = []; s.wait = 0.0; s.walk = 0.0; s.speed = 1.0

class World:
    def __init__(self, snapshot=None):
        m = json.load(open(A('map.json'))); self.m = m
        self.T = [list(r) for r in m['terrain']]; self.nodes = {}; self.decor = []; self.items = {}; self.build = {}; self.floors = {}; self.zone = set()
        self.desig = {}; self.claims = {}; self.sites = []; self.events = []; self.log = []; self.time_h = 8.0; self.day = 1; self.ticks = 0
        for f in m['features']:
            if f[0] in NODE: self.nodes[(f[2], f[3])] = Node(f[0], f[1], f[2], f[3])
            else: self.decor.append(f)
        self.stumps = []
        self.wagon_tiles = {(x, y) for x in (19, 20, 21) for y in (19, 20)}; self.wagon_pos = (20.5, 20.0)
        self.inv = {'wood': 10, 'stone': 6, 'berries': 28, 'meal': 4, 'candy': 8}
        names = (('Zippy', 'zippy'), ('Tangy', 'tangy'), ('Pip', 'pip')); sp = m['spawn']
        self.pawns = [Pawn(n, v, sp[i][0] + 0.5, sp[i][1] + 0.5) for i, (n, v) in enumerate(names)]
        self.pawns[0].needs.update(food=0.8, rest=0.9, joy=0.6); self.pawns[1].needs.update(food=0.9, rest=0.85, joy=0.8); self.pawns[2].needs.update(food=0.75, rest=0.95, joy=0.7)
        self.critters = [Critter('strawberry', 'Berry', 21.5, 22.5), Critter('amoeba', 'Blobbo', 25.5, 17.5)]
        self.ptero = None; self.next_ptero = 40.0; self.speed = 1; self.paused = False; self.real_t = 0.0
        self.raiders = []; self.raid_no = 0; self.next_raid = HOUR * 30; self.raid_t = 0.0; self.raid_size0 = 0
        self.next_migrant = HOUR * 28
        self.say('The wagon has landed in Meadow Basin. Three lemons begin their new life!')
        if snapshot: self.apply_snapshot(snapshot)
    # ------------------------------------------------------------------ helpers
    def say(self, s, kind='info'): self.log.append((self.real_t, s, kind)); self.log = self.log[-60:]
    @property
    def hour(self): return self.time_h % 24
    def is_night(self): return self.hour >= 21 or self.hour < 5
    def inb(self, x, y): return 0 <= x < N and 0 <= y < N
    def terrain(self, x, y): return self.T[y][x] if self.inb(x, y) else '.'
    def solid(self, x, y):
        if not self.inb(x, y) or self.T[y][x] in '.W': return True
        n = self.nodes.get((x, y))
        if n and NODE[n.kind]['block']: return True
        if (x, y) in self.wagon_tiles: return True
        b = self.build.get((x, y))
        return bool(b and b.done and BUILD[b.kind][5])
    def passable(self, x, y): return not self.solid(x, y)
    def count(self, k):
        return self.inv.get(k, 0) + sum(c for t, (kk, c) in self.items.items() if kk == k and t in self.zone)
    def take(self, k, n):
        g = min(n, self.inv.get(k, 0)); self.inv[k] -= g; n -= g
        for t in list(self.items):
            if n <= 0: break
            kk, c = self.items[t]
            if kk == k and t in self.zone:
                g = min(c, n); n -= g
                if c - g <= 0: del self.items[t]
                else: self.items[t][1] = c - g
        return n <= 0
    def drop_item(self, k, n, x, y):
        """drop n items near (x,y); merges into stacks"""
        for r in range(0, 6):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    if max(abs(dx), abs(dy)) != r: continue
                    t = (x + dx, y + dy)
                    if not self.inb(*t) or self.solid(*t) and t not in self.wagon_tiles: continue
                    if t in self.wagon_tiles: continue
                    cur = self.items.get(t)
                    if cur is None: self.items[t] = [k, min(n, STACK)]; n -= min(n, STACK)
                    elif cur[0] == k and cur[1] < STACK: g = min(n, STACK - cur[1]); cur[1] += g; n -= g
                    if n <= 0: return
    # ------------------------------------------------------------------ pathing
    def path_to(self, start, goals):
        goals = set(g for g in goals if self.passable(*g))
        if not goals: return None
        if start in goals: return []
        dist = {start: 0.0}; prev = {}; pq = [(0.0, start)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]: continue
            if u in goals:
                p = []
                while u != start: p.append(u); u = prev[u]
                return p[::-1]
            for dx, dy in D8:
                v = (u[0] + dx, u[1] + dy)
                if not self.passable(*v): continue
                if dx and dy and not (self.passable(u[0] + dx, u[1]) and self.passable(u[0], u[1] + dy)): continue
                nd = d + (1.4142 if dx and dy else 1.0) + (0.15 if self.T[v[1]][v[0]] == 'S' else 0)
                if nd < dist.get(v, 1e9): dist[v] = nd; prev[v] = u; heapq.heappush(pq, (nd, v))
        return None
    def stand_for(self, tiles):
        g = set()
        for (x, y) in tiles:
            if self.passable(x, y) and (x, y) not in self.wagon_tiles: g.add((x, y))
            for dx, dy in D4:
                t = (x + dx, y + dy)
                if self.passable(*t): g.add(t)
        return g - set(tiles) if any(not self.passable(*t) for t in tiles) else g
    # ------------------------------------------------------------------ orders
    def designate(self, x, y, kind):
        n = self.nodes.get((x, y))
        if n and NODE[n.kind]['act'] == kind and (n.full or NODE[n.kind]['act'] != 'harvest') and (x, y) not in self.desig: self.desig[(x, y)] = kind; return True
        return False
    def cancel_at(self, x, y):
        done = False
        if (x, y) in self.desig: del self.desig[(x, y)]; self.claims.pop(('d', x, y), None); done = True
        if (x, y) in self.zone: self.zone.discard((x, y)); done = True
        b = self.build.get((x, y))
        if b:
            for t in b.tiles: self.build.pop(t, None)
            if b in self.sites: self.sites.remove(b)
            cost = BUILD[b.kind][1]
            for k, v in cost.items(): self.inv[k] = self.inv.get(k, 0) + (v if not b.done else v // 2)
            if b.claim: b.claim.job = None
            done = True
        if (x, y) in self.floors: del self.floors[(x, y)]; done = True
        return done
    def can_place(self, kind, x, y, axis=0):
        if kind.startswith('floor'): return self.inb(x, y) and self.T[y][x] not in '.W' and (x, y) not in self.floors and (x, y) not in self.wagon_tiles and (x, y) not in self.build
        b = Building(kind, x, y, axis)
        for t in b.tiles:
            if not self.inb(*t) or self.T[t[1]][t[0]] in '.W' or t in self.build or t in self.wagon_tiles: return False
            n = self.nodes.get(t)
            if n and NODE[n.kind]['block']: return False
        return True
    def place(self, kind, x, y, axis=0):
        cost = BUILD[kind][1]
        if not self.can_place(kind, x, y, axis): return False
        if any(self.count(k) < v for k, v in cost.items()): return 'cost'
        for k, v in cost.items(): self.take(k, v)
        b = Building(kind, x, y, axis); self.sites.append(b)
        for t in b.tiles: self.build[t] = b
        return True
    # ------------------------------------------------------------------ jobs
    def claimed(self, key, p): c = self.claims.get(key); return c is not None and c is not p
    def mkjob(self, typ, p, **kw): j = dict(type=typ, stage=0, **kw); return j
    def job_goto(self, p, goals, **job):
        path = self.path_to((int(p.x), int(p.y)), goals)
        if path is None: return None
        p.path = path; return job
    def job_work(self, p, kind):
        best = None; bd = 1e9
        for t, k in self.desig.items():
            if k != kind or self.claimed(('d',) + t, p): continue
            d = abs(t[0] - p.x) + abs(t[1] - p.y)
            if d < bd: bd, best = d, t
        # try a few nearest
        cands = sorted([t for t, k in self.desig.items() if k == kind and not self.claimed(('d',) + t, p)], key=lambda t: abs(t[0] - p.x) + abs(t[1] - p.y))[:6]
        for t in cands:
            n = self.nodes.get(t)
            if not n: del self.desig[t]; continue
            j = self.job_goto(p, self.stand_for([t]), type='work', kind=kind, target=t, left=NODE[n.kind]['work'], stage=0)
            if j: self.claims[('d',) + t] = p; return j
        return None
    def job_chop(self, p): return self.job_work(p, 'chop')
    def job_mine(self, p): return self.job_work(p, 'mine')
    def job_harvest(self, p): return self.job_work(p, 'harvest')
    def job_build(self, p):
        for b in sorted([s for s in self.sites if not s.done], key=lambda b: abs(b.x - p.x) + abs(b.y - p.y)):
            if b.claim is not None and b.claim is not p: continue
            j = self.job_goto(p, self.stand_for(b.tiles), type='work', kind='build', target=(b.x, b.y), left=b.work * (1 - b.progress), stage=0, b=b)
            if j: b.claim = p; return j
        return None
    def building(self, kind):
        return [b for b in set(self.build.values()) if b.kind == kind and b.done]
    def job_cook(self, p):
        for ov in self.building('oven'):
            if self.claimed(('o', ov.x, ov.y), p): continue
            recipe = None
            if self.count('berries') >= 3 and self.count('meal') < 14: recipe = ('meal', {'berries': 3}, 1, 6.0)
            elif self.count('stone') >= 1 and self.count('berries') >= 1 and self.count('candy') < 12: recipe = ('candy', {'stone': 1, 'berries': 1}, 2, 5.0)
            if not recipe: continue
            j = self.job_goto(p, self.stand_for(ov.tiles), type='work', kind='cook', target=(ov.x, ov.y), left=recipe[3], stage=0, recipe=recipe)
            if j:
                for k, v in recipe[1].items(): self.take(k, v)
                self.claims[('o', ov.x, ov.y)] = p; return j
        return None
    def job_haul(self, p):
        loose = [t for t, (k, c) in self.items.items() if t not in self.zone and not self.claimed(('i',) + t, p)]
        loose.sort(key=lambda t: abs(t[0] - p.x) + abs(t[1] - p.y))
        for t in loose[:4]:
            k, c = self.items[t]
            dest = None; bd = 1e9
            for z in self.zone:
                cur = self.items.get(z)
                if (cur is None and not self.claimed(('z',) + z, p)) or (cur and cur[0] == k and cur[1] < STACK):
                    if self.claimed(('z',) + z, p): continue
                    d = abs(z[0] - t[0]) + abs(z[1] - t[1])
                    if d < bd: bd, dest = d, z
            j = self.job_goto(p, [t], type='haul', item=t, stage=0, dest=dest)
            if j: self.claims[('i',) + t] = p; (self.claims.__setitem__(('z',) + dest, p) if dest else None); return j
        return None
    def food_source(self, p, kinds):
        for k in kinds:
            if self.inv.get(k, 0) > 0: return k, 'wagon', None
            for t, (kk, c) in self.items.items():
                if kk == k and c > 0 and not self.claimed(('i',) + t, p): return k, 'tile', t
        return None
    def job_eat(self, p, joy=False):
        src = self.food_source(p, ('candy',) if joy else ('meal', 'berries', 'candy'))
        if not src: return None
        k, where, t = src
        goals = self.stand_for(self.wagon_tiles) if where == 'wagon' else [t]
        j = self.job_goto(p, goals, type='eat', food=k, where=where, tile=t, stage=0, left=3.0 if k != 'berries' else 1.6)
        if j and t: self.claims[('i',) + t] = p
        return j
    def job_sleep(self, p):
        beds = [b for b in self.building('bed') if (b.claim is None or b.claim is p)]
        if beds:
            b = min(beds, key=lambda b: abs(b.x - p.x) + abs(b.y - p.y)); j = self.job_goto(p, [b.tiles[0]], type='sleep', bed=b, stage=0)
            if j: b.claim = p; return j
        p.path = []; return dict(type='sleep', bed=None, stage=1)
    def job_joy(self, p):
        if self.inv.get('candy', 0) > 0 and random.random() < 0.5:
            j = self.job_eat(p, True)
            if j: return j
        cx, cy = 20, 22
        for _ in range(12):
            t = (cx + random.randint(-5, 5), cy + random.randint(-4, 4))
            if self.passable(*t):
                j = self.job_goto(p, [t], type='dance', stage=0, left=random.uniform(9, 14)); 
                if j: return j
        return None
    def job_wander(self, p):
        for _ in range(10):
            t = (int(p.x) + random.randint(-4, 4), int(p.y) + random.randint(-4, 4))
            if self.passable(*t) and math.hypot(t[0] - 20, t[1] - 21) < 9:
                j = self.job_goto(p, [t], type='wander', stage=0, left=random.uniform(1.5, 5)); 
                if j: return j
        return dict(type='wander', stage=1, left=2.0)
    def find_job(self, p):
        n = p.needs
        if self.raiders:
            j = self.job_fight(p)
            if j: return j
        if n['food'] < 0.28:
            j = self.job_eat(p)
            if j: return j
        if n['rest'] < 0.22 or (self.is_night() and n['rest'] < 0.7): return self.job_sleep(p)
        if n['joy'] < 0.18:
            j = self.job_joy(p)
            if j: return j
        for w in ('build', 'cook', 'harvest', 'chop', 'mine', 'haul'):
            if p.enabled[w]:
                j = getattr(self, 'job_' + w)(p)
                if j: return j
        if n['food'] < 0.55:
            j = self.job_eat(p)
            if j: return j
        if n['joy'] < 0.5 or random.random() < 0.25:
            j = self.job_joy(p)
            if j: return j
        return self.job_wander(p)
    def end_job(self, p):
        j = p.job
        if j:
            for k in [k for k, v in self.claims.items() if v is p]: del self.claims[k]
            b = j.get('b')
            if b and b.claim is p: b.claim = None
            if j['type'] == 'sleep' and j.get('bed') and j['bed'].claim is p: j['bed'].claim = None
            if j['type'] == 'work' and j['kind'] == 'build' and j.get('b'): pass
        p.job = None; p.path = []; p.anim = 'idle'
    # ------------------------------------------------------------------ completion
    def complete_work(self, p, j):
        kind = j['kind']
        if kind in ('chop', 'mine', 'harvest'):
            t = j['target']; n = self.nodes.get(t)
            if n:
                d = NODE[n.kind]; amt = random.randint(*d['amt']); self.drop_item(d['out'], amt, t[0], t[1])
                self.events.append(('pop', t, '+%d %s' % (amt, RES_NAME[d['out']]))); self.events.append(('burst', t, n.kind))
                if n.kind in ('bush',): n.full = False; n.regrow = HOUR * 16
                elif n.kind == 'mushroom': del self.nodes[t]
                else:
                    del self.nodes[t]
                    if n.kind in ('cycad', 'gumdrop'): self.stumps.append(t)
            self.desig.pop(t, None)
        elif kind == 'build':
            b = j['b']; b.done = True; b.progress = 1.0
            if b in self.sites: self.sites.remove(b)
            if b.kind.startswith('floor'):
                for t in b.tiles: self.floors[t] = b.kind[6:]; self.build.pop(t, None)
            self.events.append(('pop', (b.x, b.y), BUILD[b.kind][0] + ' built')); self.say('%s finished building a %s.' % (p.name, BUILD[b.kind][0].lower()), 'good')
        elif kind == 'cook':
            out, _, n, _ = j['recipe']; ov = self.build.get(j['target']); 
            self.drop_item(out, n, j['target'][0], j['target'][1] + 1 if self.passable(j['target'][0], j['target'][1] + 1) else j['target'][1] - 1)
            self.events.append(('pop', j['target'], '+%d %s' % (n, RES_NAME[out]))); p.needs['joy'] = min(1, p.needs['joy'] + 0.05)
        if kind in ('chop', 'mine', 'harvest', 'cook'): self.say_once = None
    # ------------------------------------------------------------------ per-tick pawn logic
    def move_along(self, o, dt, speed):
        if not o.path: return False
        tx, ty = o.path[0][0] + 0.5, o.path[0][1] + 0.5; dx, dy = tx - o.x, ty - o.y; d = math.hypot(dx, dy)
        st = speed * dt
        if d <= st: o.x, o.y = tx, ty; o.path.pop(0); o.walk += d
        else: o.x += dx / d * st; o.y += dy / d * st; o.walk += st
        if d > 1e-4: o.facing = math.atan2(dy, dx)
        return True
    def update_pawn(self, p, dt):
        n = p.needs; hrs = dt / HOUR
        sleeping = p.job and p.job['type'] == 'sleep' and p.job['stage'] >= 1
        n['food'] = max(0, n['food'] - 0.040 * hrs * (0.6 if sleeping else 1)); n['joy'] = max(0, n['joy'] - 0.030 * hrs)
        if sleeping: n['rest'] = min(1, n['rest'] + (0.17 if p.job.get('bed') else 0.09) * hrs)
        else: n['rest'] = max(0, n['rest'] - 0.040 * hrs)
        p.t += dt; p.faint = n['food'] <= 0
        # mood
        th = []; m = 0.40 * n['food'] + 0.30 * n['rest'] + 0.30 * n['joy']
        if n['food'] < 0.25: th.append(('Hungry', -0.1))
        if n['rest'] < 0.25: th.append(('Exhausted', -0.1))
        if n['joy'] < 0.25: th.append(('Bored', -0.08))
        if getattr(p, 'slept_bed', 0) > 0: th.append(('Slept in a comfy bed', 0.08)); m += 0.08
        if getattr(p, 'ate_meal', 0) > 0: th.append(('Ate a fine fruit salad', 0.08)); m += 0.08
        if getattr(p, 'danced', 0) > 0: th.append(('Danced happily', 0.1)); m += 0.1
        if getattr(p, 'candy', 0) > 0: th.append(('Ate sweet candy', 0.1)); m += 0.1
        if getattr(p, 'defended', 0) > 0: th.append(('Defended the colony', 0.12)); m += 0.12
        if getattr(p, 'joined', 0) > 0: th.append(('Joined a happy colony', 0.1)); m += 0.1
        for a in ('slept_bed', 'ate_meal', 'danced', 'candy', 'defended', 'joined'): setattr(p, a, max(0, getattr(p, a, 0) - hrs / 8))
        p.mood = max(0, min(1, m)); p.thoughts = th
        if p.downed:
            p.down_t -= dt; p.anim = 'sleep'; p.label = 'Downed'
            if p.job: self.end_job(p)
            if p.down_t <= 0: p.downed = False; p.hp = p.maxhp * 0.45; p.joined = getattr(p, 'joined', 0)
            return
        if p.hp < p.maxhp and n['food'] > 0.3: p.hp = min(p.maxhp, p.hp + 0.6 * hrs)
        if p.faint: p.anim = 'sleep'; p.label = 'Fainted from hunger'; p.job and self.end_job(p); return
        if p.migrant:
            if p.job is None:
                p.job = self.job_goto(p, self.stand_for(self.wagon_tiles), type='arrive', stage=0)
                if p.job is None: p.migrant = False; p.joined = 1
            if p.job and p.path:
                p.anim = 'walk'; self.move_along(p, dt, p.speed); p.label = 'Joining the colony'; return
            if p.job and not p.path:
                p.migrant = False; p.joined = 1; self.end_job(p)
                self.events.append(('pop', (int(p.x), int(p.y)), '%s joined!' % p.name))
            return
        if self.raiders and p.job and p.job['type'] not in ('fight', 'arrive'):
            if any(math.hypot(r.x - p.x, r.y - p.y) < 4.5 for r in self.raiders if not r.downed): self.end_job(p)
        if p.job is None:
            p.next_think -= dt
            if p.next_think <= 0:
                p.job = self.find_job(p); p.next_think = 0.5 + random.random() * 0.5; p.anim = 'idle'; p.label = 'Idle'
            if p.job is None: return
        j = p.job; ty = j['type']
        if ty == 'sleep' and j['stage'] == 1: pass
        elif p.path:
            p.anim = 'walk'; self.move_along(p, dt, p.speed * (0.8 if (p.carry) else 1.0) * (0.55 if p.needs['rest'] < 0.15 else 1))
            p.label = {'work': 'Going to work', 'haul': 'Hauling', 'eat': 'Going to eat', 'sleep': 'Going to bed', 'dance': 'Heading out to dance', 'wander': 'Wandering', 'fight': 'Running to battle', 'arrive': 'Joining the colony'}.get(ty, 'Walking')
            return
        # arrived
        if ty == 'fight':
            r = j.get('r')
            if r is None or r.downed or r not in self.raiders: self.end_job(p); return
            d = math.hypot(r.x - p.x, r.y - p.y)
            if d > 1.3:
                j['repath'] = j.get('repath', 0) - dt
                if j['repath'] <= 0:
                    j['repath'] = 0.5
                    path = self.path_to((int(p.x), int(p.y)), self.stand_for([(int(r.x), int(r.y))]))
                    if path: p.path = path
                if not p.path: self.end_job(p)
                return
            p.facing = math.atan2(r.y - p.y, r.x - p.x); p.anim = 'work_spear'; p.label = 'Fighting!'
            p.atk_cd -= dt
            if p.atk_cd <= 0:
                p.atk_cd = 1.15; self.damage_raider(r, random.randint(4, 7), p)
            return
        if ty == 'work':
            if j['stage'] == 0:
                j['stage'] = 1; tx, ty_ = j['target']; p.facing = math.atan2(ty_ + 0.5 - p.y, tx + 0.5 - p.x)
                if j['kind'] == 'build': b = j['b']; p.facing = math.atan2(b.y + 0.5 - p.y, b.x + 0.5 - p.x)
            kind = j['kind']
            if kind == 'build' and j['b'] not in self.sites: self.end_job(p); return
            p.anim = 'work_' + TOOL[kind]; p.label = {'chop': 'Chopping', 'mine': 'Mining rock candy', 'harvest': 'Harvesting', 'build': 'Building', 'cook': 'Cooking'}[kind]
            j['left'] -= dt * (1.0 + (p.mood - 0.5) * 0.4)
            if kind == 'build': j['b'].progress = 1 - max(0, j['left']) / j['b'].work
            if int(p.t * 1.7) != int(getattr(p, '_lt', 0)): self.events.append(('hit', (int(p.x + math.cos(p.facing)), int(p.y + math.sin(p.facing))), kind, p))
            p._lt = p.t * 1.7
            if j['left'] <= 0: self.complete_work(p, j); self.end_job(p)
        elif ty == 'haul':
            if j['stage'] == 0:
                t = j['item']; st = self.items.get(t)
                if not st: self.end_job(p); return
                p.carry = tuple(st); del self.items[t]; j['stage'] = 1
                dest = j['dest']
                if dest: path = self.path_to((int(p.x), int(p.y)), [dest])
                else: path = self.path_to((int(p.x), int(p.y)), self.stand_for(self.wagon_tiles))
                if path is None: self.drop_item(p.carry[0], p.carry[1], int(p.x), int(p.y)); p.carry = None; self.end_job(p); return
                p.path = path
            else:
                k, c = p.carry; dest = j['dest']
                if dest:
                    cur = self.items.get(dest)
                    if cur is None: self.items[dest] = [k, c]
                    elif cur[0] == k: g = min(c, STACK - cur[1]); cur[1] += g; c -= g; (self.drop_item(k, c, dest[0], dest[1]) if c else None)
                    else: self.drop_item(k, c, dest[0], dest[1])
                else: self.inv[k] = self.inv.get(k, 0) + c
                self.events.append(('pop', (int(p.x), int(p.y)), 'stored %d %s' % (c if False else p.carry[1], RES_NAME[k]))); p.carry = None; self.end_job(p)
        elif ty == 'eat':
            if j['stage'] == 0:
                k = j['food']; ok = False
                if j['where'] == 'wagon' and self.inv.get(k, 0) > 0: self.inv[k] -= 1; ok = True
                elif j['where'] == 'tile':
                    st = self.items.get(j['tile'])
                    if st and st[0] == k: st[1] -= 1; ok = True; (self.items.pop(j['tile']) if st[1] <= 0 else None)
                if not ok: self.end_job(p); return
                j['stage'] = 1; j['eating'] = k; p.facing = (math.pi / 4) * 0
            p.anim = 'eat'; p.label = 'Eating ' + RES_NAME[j['eating']].lower(); j['left'] -= dt
            if j['left'] <= 0:
                k = j['eating']
                if k == 'meal': n['food'] = min(1, n['food'] + 0.75); n['joy'] = min(1, n['joy'] + 0.08); p.ate_meal = 1
                elif k == 'berries': n['food'] = min(1, n['food'] + 0.20)
                else: n['food'] = min(1, n['food'] + 0.08); n['joy'] = min(1, n['joy'] + 0.45); p.candy = 1
                self.events.append(('heart', (p.x, p.y))); self.end_job(p)
        elif ty == 'sleep':
            if j['stage'] == 0: j['stage'] = 1; (setattr(j['bed'], 'occupant', p) if j['bed'] else None)
            p.anim = 'sleep'; p.label = 'Sleeping' + (' in a bed' if j['bed'] else ' on the ground')
            if j['bed']: p.slept_bed = 1
            if n['rest'] >= 0.98 or (not self.is_night() and n['rest'] > 0.85) or n['food'] < 0.05:
                if j['bed']: j['bed'].occupant = None
                self.end_job(p)
        elif ty == 'dance':
            p.anim = 'dance'; p.label = 'Dancing'; j['left'] -= dt; n['joy'] = min(1, n['joy'] + 0.05 * dt); p.danced = 1
            if int(p.t * 0.9) != int(getattr(p, '_dt', 0)) and random.random() < 0.7: self.events.append(('note', (p.x, p.y)))
            p._dt = p.t * 0.9
            if j['left'] <= 0: self.end_job(p)
        elif ty == 'wander':
            p.anim = 'idle'; p.label = 'Relaxing'; j['left'] -= dt
            if j['left'] <= 0: self.end_job(p)
    def update_critter(self, c, dt):
        c.t += dt
        if c.path: self.move_along(c, dt, 0.8 if c.kind == 'strawberry' else 0.45); return
        c.wait -= dt
        if c.wait <= 0:
            c.wait = random.uniform(1.5, 5)
            ax, ay = (self.pawns[0].x, self.pawns[0].y) if c.kind == 'strawberry' else (26.5, 17.5)
            for _ in range(8):
                t = (int(c.x + random.randint(-3, 3)), int(c.y + random.randint(-3, 3)))
                if self.passable(*t) and math.hypot(t[0] - ax, t[1] - ay) < (6 if c.kind == 'strawberry' else 8):
                    p = self.path_to((int(c.x), int(c.y)), [t]); 
                    if p: c.path = p; break
    # ------------------------------------------------------------------ main update
    def update(self, dt_real):
        if self.paused: return
        for _ in range(self.speed if self.speed < 4 else 3):
            self.step(dt_real)
    def step(self, dt):
        self.real_t += dt; self.time_h += dt / HOUR; self.day = int(self.time_h // 24) + 1
        for p in self.pawns: self.update_pawn(p, dt)
        for c in self.critters: self.update_critter(c, dt)
        if self.raiders:
            self.raid_t += dt
            for r in list(self.raiders): self.update_raider(r, dt)
            if not self.raiders:
                self.events.append(('raid_end',)); self.say('The raid is over! Meadow Basin stands.', 'good')
                for p in self.pawns: p.defended = 1
                self.next_raid = HOUR * random.uniform(26, 40)
        else:
            self.next_raid -= dt
            if self.next_raid <= 0 and self.day >= 2: self.spawn_raid()
        self.next_migrant -= dt
        if self.next_migrant <= 0:
            self.next_migrant = HOUR * random.uniform(24, 36)
            if len(self.pawns) < 30 and self.migrant_ok(): self.spawn_migrant()
        for n in self.nodes.values():
            if not n.full:
                n.regrow -= dt
                if n.regrow <= 0: n.full = True
        # wildlife events
        self.next_ptero -= dt
        if self.ptero:
            q = self.ptero; q['x'] += q['vx'] * dt; q['y'] += q['vy'] * dt; q['t'] += dt
            if not (-6 < q['x'] < N + 6 and -6 < q['y'] < N + 6): self.ptero = None
        elif self.next_ptero <= 0:
            a = random.random() * 6.28; sx, sy = N / 2 + math.cos(a) * 30, N / 2 + math.sin(a) * 30; tx, ty = N / 2 + random.uniform(-8, 8), N / 2 + random.uniform(-8, 8)
            d = math.hypot(tx - sx, ty - sy); self.ptero = dict(x=sx, y=sy, vx=(tx - sx) / d * 2.4, vy=(ty - sy) / d * 2.4, t=0.0, alt=2.2); self.next_ptero = random.uniform(70, 130); self.say('A pterodactyl glides over Meadow Basin.', 'info')
    # ------------------------------------------------------------------ combat & raids
    def wealth(self):
        v = sum(self.inv.get(k, 0) * RES_VALUE[k] for k in RES)
        v += sum(c * RES_VALUE.get(k, 1) for t, (k, c) in self.items.items() if t in self.zone)
        v += 8 * len(set(b for b in self.build.values() if b.done)) + 12 * len(self.pawns)
        return v
    def edge_tile_near(self, x, y):
        cands = [(i, j) for j in range(N) for i in range(N) if self.passable(i, j) and math.hypot(i - 20, j - 20) > 13]
        if not cands: return (20, 20)
        return min(cands, key=lambda t: (t[0] - x) ** 2 + (t[1] - y) ** 2)
    def spawn_raid(self):
        self.raid_no += 1; self.raid_t = 0.0
        n = max(1, min(8, 1 + self.wealth() // 70 + (self.raid_no - 1) // 2))
        tier = (self.raid_no - 1) // 3
        corner = random.choice([(0, 20), (N - 1, 20), (20, 0), (20, N - 1)])
        ex, ey = self.edge_tile_near(*corner)
        spots = [(i, j) for j in range(ey - 2, ey + 3) for i in range(ex - 2, ex + 3) if self.passable(i, j)] or [(ex, ey)]
        for k in range(n):
            t = spots[k % len(spots)]; self.raiders.append(Raider(t[0], t[1], tier))
        self.raid_size0 = n
        self.events.append(('raid', n)); self.say('Ouran raiders spotted! %d oranges storm the basin.' % n, 'bad')
    def damage_pawn(self, p, dmg, src):
        if p.downed: return
        p.hp -= dmg; self.events.append(('clash', (p.x, p.y), 'lemon'))
        if p.hp <= 0:
            p.hp = 0; p.downed = True; p.down_t = 22.0
            if p.carry: self.drop_item(p.carry[0], p.carry[1], int(p.x), int(p.y)); p.carry = None
            self.end_job(p); self.events.append(('downed', (p.x, p.y))); self.say('%s is down! They need time to recover.' % p.name, 'bad')
    def damage_raider(self, r, dmg, p):
        if r.downed: return
        r.hp -= dmg; self.events.append(('clash', (r.x, r.y), 'raider'))
        if r.hp <= 0:
            r.hp = 0; r.downed = True; r.down_t = 5.0; r.path = []
            self.say('%s the raider is knocked out!' % r.name, 'good')
    def damage_building(self, b, dmg):
        b.hp -= dmg; self.events.append(('clash', (b.x + 0.5, b.y + 0.5), 'bld'))
        if b.hp <= 0:
            for t in b.tiles: self.build.pop(t, None)
            if b in self.sites: self.sites.remove(b)
            if b.claim: b.claim.job = None
            self.events.append(('smash', (b.x, b.y))); self.say('Raiders smashed a %s!' % BUILD[b.kind][0].lower(), 'bad')
    def job_fight(self, p):
        alive = [r for r in self.raiders if not r.downed]
        if not alive: return None
        r = min(alive, key=lambda q: (q.x - p.x) ** 2 + (q.y - p.y) ** 2)
        if math.hypot(r.x - p.x, r.y - p.y) > 7.5: return None
        j = self.job_goto(p, self.stand_for([(int(r.x), int(r.y))]), type='fight', r=r, stage=0, repath=0.0)
        return j
    def update_raider(self, r, dt):
        r.t += dt
        if r.downed:
            r.down_t -= dt
            if r.down_t <= 0:
                for k, v in r.loot.items(): self.drop_item(k, v, int(r.x), int(r.y))
                self.drop_item('candy', random.randint(1, 2), int(r.x), int(r.y))
                self.events.append(('rout', (r.x, r.y))); self.raiders.remove(r)
            return
        if r.state == 'flee':
            if not r.path:
                edge = self.edge_tile_near(r.x, r.y)
                r.path = self.path_to((int(r.x), int(r.y)), [edge]) or []
                if not r.path: self.raiders.remove(r); return
            self.move_along(r, dt, r.speed * 1.25)
            if not r.path: self.raiders.remove(r)
            return
        if self.raid_t > 100: r.state = 'flee'; r.path = []; return
        tgt = None; kind = None
        cand = [p for p in self.pawns if not p.downed and not p.migrant]
        if cand:
            p = min(cand, key=lambda q: (q.x - r.x) ** 2 + (q.y - r.y) ** 2)
            if math.hypot(p.x - r.x, p.y - r.y) < 7.5: tgt, kind = p, 'pawn'
        if tgt is None:
            bs = [b for b in set(self.build.values()) if b.done and not b.kind.startswith('floor')]
            if bs:
                b = min(bs, key=lambda q: (q.x + 0.5 - r.x) ** 2 + (q.y + 0.5 - r.y) ** 2)
                if math.hypot(b.x + 0.5 - r.x, b.y + 0.5 - r.y) < 6: tgt, kind = b, 'bld'
        if tgt is None: tgt, kind = self.wagon_pos, 'wagon'
        tx, ty = (tgt.x, tgt.y) if kind == 'pawn' else (tgt.x + 0.5, tgt.y + 0.5) if kind == 'bld' else tgt
        d = math.hypot(tx - r.x, ty - r.y)
        if d > 1.25:
            r.state = 'advance'; r.repath -= dt
            if not r.path or r.repath <= 0:
                r.repath = 0.8
                goals = [(int(tx), int(ty))] if kind == 'pawn' else self.stand_for([(int(tx), int(ty))])
                path = self.path_to((int(r.x), int(r.y)), goals)
                if path: r.path = path
            self.move_along(r, dt, r.speed)
        else:
            r.state = 'fight'; r.path = []; r.facing = math.atan2(ty - r.y, tx - r.x); r.atk_cd -= dt
            if r.atk_cd <= 0:
                r.atk_cd = 1.6
                if kind == 'pawn': self.damage_pawn(tgt, random.randint(*r.dmg), r)
                elif kind == 'bld': self.damage_building(tgt, max(1, random.randint(*r.dmg) // 2))
                else:
                    stolen = False
                    for k in ('candy', 'berries', 'meal'):
                        if self.inv.get(k, 0) > 0:
                            n = min(self.inv[k], 2); self.inv[k] -= n; r.loot[k] = r.loot.get(k, 0) + n; stolen = True
                            self.events.append(('clash', (r.x, r.y), 'steal')); break
                    r.steals += 1
                    if not stolen or r.steals >= 2: r.state = 'flee'; r.path = []
    # ------------------------------------------------------------------ migrants
    def migrant_ok(self):
        if not self.pawns: return False
        return sum(p.mood for p in self.pawns) / len(self.pawns) > 0.55 and self.count('meal') + self.count('berries') >= 10
    def spawn_migrant(self):
        used = {p.name for p in self.pawns}
        pool = [n for n in MIGRANT_NAMES if n not in used] or MIGRANT_NAMES
        name = random.choice(pool); var = random.choice(('zippy', 'tangy', 'pip'))
        ex, ey = self.edge_tile_near(*random.choice([(0, 20), (N - 1, 20), (20, 0), (20, N - 1)]))
        p = Pawn(name, var, ex + 0.5, ey + 0.5); p.migrant = True; p.needs = dict(food=0.85, rest=0.9, joy=0.8)
        self.pawns.append(p)
        self.events.append(('migrant', (p.x, p.y))); self.say('%s the lemon has come to join the colony!' % name, 'good')
    # ------------------------------------------------------------------ persistence
    def to_dict(self):
        return dict(v=2, time_h=self.time_h, day=self.day, real_t=self.real_t, inv=self.inv,
            nodes=[[n.kind, n.var, x, y, n.full, n.regrow] for (x, y), n in self.nodes.items()],
            stumps=self.stumps, items={'%d,%d' % t: v for t, v in self.items.items()},
            build=[[b.kind, b.x, b.y, b.axis, b.done, b.progress, b.hp] for b in set(self.build.values())],
            floors={'%d,%d' % t: k for t, k in self.floors.items()}, zone=list(self.zone), desig={'%d,%d' % t: k for t, k in self.desig.items()},
            pawns=[dict(name=p.name, variant=p.variant, x=p.x, y=p.y, needs=p.needs, mood=p.mood, enabled=p.enabled, hp=p.hp, downed=p.downed, down_t=p.down_t, carry=p.carry, migrant=p.migrant) for p in self.pawns],
            raiders=[dict(x=r.x, y=r.y, hp=r.hp, maxhp=r.maxhp, dmg=r.dmg, state=r.state, downed=r.downed, down_t=r.down_t, loot=r.loot, name=r.name) for r in self.raiders],
            raid_no=self.raid_no, next_raid=self.next_raid, next_migrant=self.next_migrant, raid_t=self.raid_t,
            critters=[[c.kind, c.name, c.x, c.y] for c in self.critters], log=self.log[-12:], speed=self.speed, paused=self.paused)
    def apply_snapshot(self, d):
        self.time_h = d['time_h']; self.day = d['day']; self.real_t = d['real_t']; self.inv = d['inv']
        self.nodes = {}
        for kind, var, x, y, full, regrow in d['nodes']:
            n = Node(kind, var, x, y); n.full, n.regrow = full, regrow; self.nodes[(x, y)] = n
        self.stumps = [tuple(t) for t in d['stumps']]
        self.items = {tuple(map(int, k.split(','))): v for k, v in d['items'].items()}
        self.build = {}; self.sites = []; self.floors = {tuple(map(int, k.split(','))): v for k, v in d['floors'].items()}
        for kind, x, y, axis, done, prog, hp in d['build']:
            b = Building(kind, x, y, axis); b.done, b.progress, b.hp = done, prog, hp
            for t in b.tiles: self.build[t] = b
            if not done: self.sites.append(b)
        self.zone = set(map(tuple, d['zone'])); self.desig = {tuple(map(int, k.split(','))): v for k, v in d['desig'].items()}
        self.pawns = []
        for pd in d['pawns']:
            p = Pawn(pd['name'], pd['variant'], pd['x'], pd['y']); p.needs = pd['needs']; p.mood = pd['mood']; p.enabled = pd['enabled']
            p.hp = pd['hp']; p.downed = pd['downed']; p.down_t = pd['down_t']; p.carry = tuple(pd['carry']) if pd['carry'] else None; p.migrant = pd['migrant']
            self.pawns.append(p)
        self.raiders = []
        for rd in d['raiders']:
            r = Raider(rd['x'] - 0.5, rd['y'] - 0.5); r.hp = rd['hp']; r.maxhp = rd['maxhp']; r.dmg = tuple(rd['dmg']); r.state = rd['state']
            r.downed = rd['downed']; r.down_t = rd['down_t']; r.loot = rd['loot']; r.name = rd['name']; self.raiders.append(r)
        self.raid_no = d['raid_no']; self.next_raid = d['next_raid']; self.next_migrant = d['next_migrant']; self.raid_t = d['raid_t']
        self.critters = [Critter(k, n, x, y) for k, n, x, y in d['critters']]
        self.log = [tuple(l) for l in d['log']]; self.speed = d['speed']; self.paused = d['paused']
        self.claims = {}; self.events = []
    # ------------------------------------------------------------------ dev helper
    def demo_orders(self):
        trees = sorted([t for t, n in self.nodes.items() if n.kind in ('cycad', 'gumdrop')], key=lambda t: (t[0] - 20) ** 2 + (t[1] - 20) ** 2)[:7]
        for t in trees: self.designate(t[0], t[1], 'chop')
        for t in sorted([t for t, n in self.nodes.items() if n.kind == 'bush'], key=lambda t: (t[0] - 20) ** 2 + (t[1] - 20) ** 2)[:4]: self.designate(t[0], t[1], 'harvest')
        for t in sorted([t for t, n in self.nodes.items() if n.kind in ('crystal', 'boulder')], key=lambda t: (t[0] - 20) ** 2 + (t[1] - 20) ** 2)[:3]: self.designate(t[0], t[1], 'mine')
        for x in range(23, 27):
            for y in range(21, 23): self.zone.add((x, y))
        self.place('bed', 15, 23, 0); self.place('campfire', 17, 21); self.place('table', 24, 19, 0); self.place('oven', 18, 24)
        for x in range(14, 18): self.place('wall0', x, 22 + 0) if False else None

# ---------------------------------------------------------------------- save files
def save_game(w, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f: json.dump(w.to_dict(), f)

def load_game(path):
    with open(path) as f: return World(snapshot=json.load(f))
