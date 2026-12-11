"""Asset loading: sprite atlases (trimmed, with anchor offsets), zoom-scaled caches, 9-slice panels, outlined text, audio."""
import json, os
import pygame

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
A = lambda *p: os.path.join(ROOT, 'assets', *p)

class Atlas:
    def __init__(self, name):
        self.img = pygame.image.load(A('sprites', name + '.png')).convert_alpha()
        with open(A('sprites', name + '.json')) as f: self.meta = json.load(f)
        self.cache = {}
    def has(self, n): return n in self.meta
    def get(self, n, z=1.0):
        k = (n, z); r = self.cache.get(k)
        if r is None:
            x, y, w, h, ox, oy = self.meta[n][:6]; s = self.img.subsurface((x, y, w, h))
            if z != 1.0: s = pygame.transform.smoothscale(s, (max(1, round(w * z)), max(1, round(h * z))))
            r = self.cache[k] = (s, round(ox * z), round(oy * z))
        return r
    def draw(self, dst, n, sx, sy, z=1.0, alpha=None):
        s, ox, oy = self.get(n, z)
        if alpha is not None and alpha < 255:
            s = s.copy(); s.set_alpha(alpha)
        dst.blit(s, (int(sx) + ox, int(sy) + oy))

_imgs = {}
def ui_img(name):
    if name not in _imgs: _imgs[name] = pygame.image.load(A('ui', name + '.png')).convert_alpha()
    return _imgs[name]

_nine = {}
def nine(name, w, h, b):
    k = (name, w, h, b)
    if k in _nine: return _nine[k]
    img = ui_img(name); iw, ih = img.get_size(); w = max(w, 2 * b); h = max(h, 2 * b)
    s = pygame.Surface((w, h), pygame.SRCALPHA); sub = img.subsurface
    for (sx, sy, sw, sh, dx, dy, dw, dh) in ((0, 0, b, b, 0, 0, b, b), (iw - b, 0, b, b, w - b, 0, b, b), (0, ih - b, b, b, 0, h - b, b, b), (iw - b, ih - b, b, b, w - b, h - b, b, b),
                                             (b, 0, iw - 2 * b, b, b, 0, w - 2 * b, b), (b, ih - b, iw - 2 * b, b, b, h - b, w - 2 * b, b), (0, b, b, ih - 2 * b, 0, b, b, h - 2 * b),
                                             (iw - b, b, b, ih - 2 * b, w - b, b, b, h - 2 * b), (b, b, iw - 2 * b, ih - 2 * b, b, b, w - 2 * b, h - 2 * b)):
        if dw <= 0 or dh <= 0: continue
        p = sub((sx, sy, sw, sh)); s.blit(p if (sw, sh) == (dw, dh) else pygame.transform.smoothscale(p, (dw, dh)), (dx, dy))
    if len(_nine) > 400: _nine.clear()
    _nine[k] = s; return s

_fonts = {}; _txt = {}
def font(size):
    if size not in _fonts: _fonts[size] = pygame.font.Font(None, size)
    return _fonts[size]

def text(s, size=22, color=(255, 246, 214), outline=(48, 26, 12), shadow=True):
    k = (s, size, color, outline)
    r = _txt.get(k)
    if r is None:
        f = font(size); base = f.render(s, True, color); w, h = base.get_size(); o = 2 if size >= 26 else 1
        r = pygame.Surface((w + 2 * o + 1, h + 2 * o + 1), pygame.SRCALPHA); ol = f.render(s, True, outline)
        for dx in range(-o, o + 1):
            for dy in range(-o, o + 1):
                if dx or dy: r.blit(ol, (o + dx, o + dy))
        r.blit(base, (o, o))
        if len(_txt) > 1500: _txt.clear()
        _txt[k] = r
    return r

def draw_text(dst, s, pos, size=22, color=(255, 246, 214), outline=(48, 26, 12), anchor='tl'):
    t = text(s, size, color, outline); x, y = pos; w, h = t.get_size()
    if anchor == 'c': x -= w // 2; y -= h // 2
    elif anchor == 'tr': x -= w
    elif anchor == 'tc': x -= w // 2
    elif anchor == 'ml': y -= h // 2
    elif anchor == 'mr': x -= w; y -= h // 2
    dst.blit(t, (x, y)); return t.get_width()

class Audio:
    def __init__(self):
        self.ok = False; self.snd = {}
        try:
            pygame.mixer.init(32000, -16, 2, 512); self.ok = True
        except Exception: return
        for f in os.listdir(A('audio')):
            if f.endswith('.wav') and not f.startswith('music'):
                try: self.snd[f[:-4]] = pygame.mixer.Sound(A('audio', f))
                except Exception: pass
        self.music = None; self.chan_loops = {}
    def play(self, n, vol=0.7):
        if self.ok and n in self.snd: s = self.snd[n]; s.set_volume(vol); s.play()
    def loop(self, n, vol):
        if not (self.ok and n in self.snd): return
        c = self.chan_loops.get(n)
        if c is None or not c.get_busy(): c = self.chan_loops[n] = self.snd[n].play(-1)
        if c: c.set_volume(vol)
    def music_play(self, which):
        if not self.ok or which == self.music: return
        try:
            pygame.mixer.music.load(A('audio', f'music_{which}.wav')); pygame.mixer.music.set_volume(0.45); pygame.mixer.music.play(-1, fade_ms=2500); self.music = which
        except Exception: pass
