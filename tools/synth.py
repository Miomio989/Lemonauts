"""MBSE audio lab: additive / FM / modal synthesis, stereo convolution reverb, chorus. Renders SFX + music to assets/audio/*.wav (32 kHz, 16 bit)."""
import math, os, wave
import numpy as np

SR = 32000
OUT = os.path.join(os.path.dirname(__file__), '..', 'assets', 'audio'); os.makedirs(OUT, exist_ok=True)
RS = np.random.RandomState(7)

def t_(d): return np.arange(int(d * SR)) / SR
def env(n, a=0.005, d=0.2, s=0.0, r=0.1, hold=None):
    t = np.arange(n) / SR; e = np.minimum(t / max(a, 1e-4), 1.0) * (s + (1 - s) * np.exp(-t / max(d, 1e-4)))
    rel = int(r * SR)
    if rel > 0 and rel < n: e[-rel:] *= np.linspace(1, 0, rel) ** 2
    return e
def lp(x, fc):
    a = math.exp(-2 * math.pi * fc / SR); y = np.zeros_like(x); 
    # one-pole via recursive filter using cumulative trick in blocks (fast enough via lfilter-like loop on blocks)
    from_ = 0.0
    out = np.empty_like(x); acc = 0.0
    for i in range(0, len(x), 1):
        acc = a * acc + (1 - a) * x[i]; out[i] = acc
    return out
def fast_lp(x, fc, order=2):
    # FFT brickwall-ish smooth low pass (zero phase) - fast for long buffers
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR); H = 1 / (1 + (f / fc) ** (2 * order)); return np.fft.irfft(X * H, len(x))
def fast_hp(x, fc, order=2):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR) + 1e-9; H = 1 - 1 / (1 + (f / fc) ** (2 * order)); return np.fft.irfft(X * H, len(x))
def fast_bp(x, lo, hi): return fast_lp(fast_hp(x, lo), hi)
def mtof(m): return 440.0 * 2 ** ((m - 69) / 12)

def marimba(freq, dur=1.2, vel=1.0):
    t = t_(dur); sig = np.zeros_like(t)
    for k, (r, a, dk) in enumerate(((1.0, 1.0, 0.55), (3.99, 0.42, 0.16), (9.2, 0.14, 0.07), (15.3, 0.05, 0.04))):
        if freq * r < SR / 2.2: sig += a * np.sin(2 * math.pi * freq * r * t + 0.3 * k) * np.exp(-t / (dk * (1.2 if freq < 400 else 0.9)))
    sig += 0.08 * RS.randn(len(t)) * np.exp(-t / 0.012)
    return sig * vel * np.minimum(t / 0.002, 1)
def pluck(freq, dur=1.4, vel=1.0, bright=0.6):
    t = t_(dur); sig = np.zeros_like(t)
    for k in range(1, 15):
        if freq * k > SR / 2.2: break
        dk = 0.9 / (1 + 0.55 * k) * (1 + 0.6 * bright); sig += (1 / k ** 1.15) * np.sin(2 * math.pi * freq * k * t * (1 + 0.0004 * k * k) + 0.7 * k) * np.exp(-t / dk)
    sig += 0.05 * RS.randn(len(t)) * np.exp(-t / 0.006)
    return sig * vel * np.minimum(t / 0.0015, 1) * 0.8
def bass(freq, dur=0.7, vel=1.0):
    t = t_(dur); f = freq * (1 + 0.04 * np.exp(-t / 0.03))
    return (np.sin(2 * math.pi * np.cumsum(f) / SR) + 0.35 * np.sin(4 * math.pi * np.cumsum(f) / SR) * np.exp(-t / 0.25)) * np.exp(-t / 0.5) * vel * np.minimum(t / 0.004, 1)
def pad(freq, dur=4.0, vel=1.0):
    t = t_(dur); sig = np.zeros_like(t)
    for det in (-0.006, 0.0, 0.007):
        for k in range(1, 7): sig += np.sin(2 * math.pi * freq * (1 + det) * k * t + RS.rand() * 6) / (k ** 1.6)
    return sig * vel * np.minimum(t / (dur * 0.35), 1) * np.minimum((dur - t) / (dur * 0.35), 1) * 0.35
def bell(freq, dur=2.2, vel=1.0):
    t = t_(dur); sig = np.zeros_like(t)
    for r, a, dk in ((1, 1, 1.2), (2.76, 0.5, 0.7), (5.4, 0.3, 0.4), (8.93, 0.15, 0.25)):
        if freq * r < SR / 2.2: sig += a * np.sin(2 * math.pi * freq * r * t) * np.exp(-t / dk)
    return sig * vel * np.minimum(t / 0.001, 1) * 0.7
def noise_hit(dur, fc_lo, fc_hi, decay):
    t = t_(dur); n = fast_bp(RS.randn(len(t)), fc_lo, fc_hi); return n * np.exp(-t / decay)
def kick(dur=0.35, vel=1.0):
    t = t_(dur); f = 45 + 90 * np.exp(-t / 0.035); return np.sin(2 * math.pi * np.cumsum(f) / SR) * np.exp(-t / 0.13) * vel
def fm(fc, fm_, idx, dur, decay):
    t = t_(dur); return np.sin(2 * math.pi * fc * t + idx * np.exp(-t / (decay * 0.6)) * np.sin(2 * math.pi * fm_ * t)) * np.exp(-t / decay)

class Sig(np.ndarray):
    """1-D signal that zero-pads to the longer operand when added"""
    def __new__(cls, a): return np.asarray(a, float).view(cls)
    def __add__(self, o):
        if isinstance(o, np.ndarray) and o.ndim == 1 and len(o) != len(self):
            n = max(len(self), len(o)); a = np.zeros(n); a[:len(self)] = self; b = np.zeros(n); b[:len(o)] = o; return Sig(a + b)
        return Sig(np.add(np.asarray(self), o))
    __radd__ = __add__
for _n in ('fm', 'noise_hit', 'bell', 'marimba', 'pluck', 'bass', 'kick'):
    globals()[_n] = (lambda f: (lambda *a, **k: Sig(f(*a, **k))))(globals()[_n])

def reverb_ir(sec=1.8, damp=3500, pre=0.012):
    n = int(sec * SR); t = np.arange(n) / SR; irs = []
    for ch in range(2):
        nz = RS.randn(n) * np.exp(-t / (sec / 5.5)); nz = fast_lp(nz, damp, 1); nz[: int(pre * SR)] = 0
        for d, a in ((0.019, 0.5), (0.031, 0.4), (0.047, 0.3)): nz[int((d + 0.003 * ch) * SR)] += a * 8
        irs.append(nz / np.sqrt((nz ** 2).sum()) * 0.9)
    return irs
def conv(x, ir):
    n = len(x) + len(ir); N = 1 << (n - 1).bit_length(); return np.fft.irfft(np.fft.rfft(x, N) * np.fft.rfft(ir, N), N)[:n]
def reverb(stereo, wet=0.25, sec=1.8, damp=3500):
    irs = reverb_ir(sec, damp); L = len(stereo[0]); out = []
    for ch in range(2):
        w = conv(stereo[0] * 0.5 + stereo[1] * 0.5, irs[ch]); out.append(stereo[ch] * (1 - wet * 0.4) + w[:L] * wet + 0 * w[:L]); tail = w[L:]
        out[ch][:len(tail)] += tail * wet * 0 + 0 if False else 0
        if len(tail) > 0:
            k = min(len(tail), L); out[ch][:k] += tail[:k] * wet   # fold the tail into the start => seamless loop
    return out

class Mix:
    def __init__(self, dur): self.L = int(dur * SR); self.b = [np.zeros(self.L), np.zeros(self.L)]
    def add(self, t0, sig, gain=1.0, pan=0.0):
        i = int(t0 * SR); n = min(len(sig), self.L - i)
        if n <= 0: return
        gl = math.cos((pan + 1) * math.pi / 4); gr = math.sin((pan + 1) * math.pi / 4)
        self.b[0][i:i + n] += sig[:n] * gain * gl; self.b[1][i:i + n] += sig[:n] * gain * gr
        if len(sig) > n:  # wrap tail for seamless loops
            r = min(len(sig) - n, self.L); self.b[0][:r] += sig[n:n + r] * gain * gl; self.b[1][:r] += sig[n:n + r] * gain * gr

def save(name, st, gain=0.9, fade=0.0):
    x = np.stack(st, 1); pk = np.abs(x).max() + 1e-9; x = x / pk * gain
    if fade > 0:
        n = int(fade * SR); x[:n] *= np.linspace(0, 1, n)[:, None] ** 0.5; x[-n:] *= np.linspace(1, 0, n)[:, None] ** 0.5
    with wave.open(os.path.join(OUT, name + '.wav'), 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
def mono(name, x, gain=0.85, fade=0.004):
    x = x / (np.abs(x).max() + 1e-9) * gain; n = int(fade * SR); (x.__setitem__(slice(-n, None), x[-n:] * np.linspace(1, 0, n)) if n > 0 else None); save(name, [x, x], 1.0)

# ----------------------------------------------------------------------------- SFX
def sfx():
    m = lambda n, s, g=0.85: mono(n, s, g)
    m('click', fm(1800, 900, 2, 0.07, 0.025) * 0.8 + noise_hit(0.05, 3000, 9000, 0.008) * 0.3)
    m('hover', fm(2400, 1200, 1, 0.05, 0.02) * 0.5, 0.5)
    m('confirm', np.concatenate([bell(mtof(79), 0.5) * 0.9, np.zeros(1)])[: int(0.5 * SR)] + np.pad(bell(mtof(84), 0.5), (int(0.07 * SR), 0))[: int(0.5 * SR)] * 0.9)
    m('cancel', fm(300, 150, 3, 0.18, 0.07))
    chop = noise_hit(0.35, 150, 2500, 0.03) * 0.9 + fm(110, 55, 2, 0.25, 0.06) * 1.2 + Sig(np.pad(noise_hit(0.2, 2500, 8000, 0.02), (int(0.01 * SR), 0))) * 0.25
    m('chop', chop)
    mine = fm(2100, 3170, 4, 0.5, 0.09) * 0.7 + fm(1250, 1900, 3, 0.5, 0.12) * 0.5 + noise_hit(0.5, 2000, 12000, 0.01) * 0.4
    m('mine', mine)
    m('harvest', noise_hit(0.25, 800, 5000, 0.07) * 0.5 + fm(520, 780, 1.5, 0.25, 0.06) * 0.6 + np.pad(fm(780, 1170, 1.5, 0.2, 0.05), (int(0.06 * SR), 0))[:int(0.25 * SR)] * 0.5)
    m('hammer', fm(190, 95, 2.5, 0.22, 0.05) + noise_hit(0.22, 1500, 6000, 0.012) * 0.7 + fm(1500, 2300, 3, 0.22, 0.03) * 0.25)
    cr = np.zeros(int(0.45 * SR))
    for k in range(4): s = int(k * 0.09 * SR); h = noise_hit(0.12, 400, 4500, 0.025) * (1 - k * 0.15); cr[s:s + len(h)] += h[:len(cr) - s]
    m('eat', cr)
    m('step', noise_hit(0.12, 200, 1200, 0.03) * 0.7 + fm(90, 60, 1, 0.12, 0.04) * 0.5, 0.5)
    nb = np.zeros(int(1.4 * SR))
    for i, n in enumerate((72, 76, 79, 84)):
        b = bell(mtof(n), 1.0); s = int(i * 0.11 * SR); nb[s:s + len(b)] += b[:len(nb) - s]
    m('notify', nb)
    d = np.zeros(int(1.6 * SR))
    for i, n in enumerate((72, 74, 76, 79, 81, 79, 76, 74, 72, 76, 79, 84)): s = int(i * 0.115 * SR); mm = marimba(mtof(n), 0.5); d[s:s + len(mm)] += mm[:len(d) - s]
    m('dance', d)
    m('error', fm(160, 80, 4, 0.25, 0.1) + fm(150, 75, 4, 0.25, 0.1) * 0.8)
    m('place', fm(420, 210, 2, 0.14, 0.05) + noise_hit(0.14, 800, 3000, 0.02) * 0.4)
    # loops
    n = int(5.0 * SR); fire = RS.randn(n); fire = fast_bp(fire, 120, 900) * 0.6 + fast_bp(RS.randn(n), 1500, 6000) * 0.12
    for i in range(70):
        s = RS.randint(0, n - 4000); h = noise_hit(0.12, 1000, 9000, 0.006) * RS.uniform(0.2, 1.2); fire[s:s + len(h)] += h[:n - s] * 0.6
    fire *= 0.8 + 0.2 * fast_lp(RS.randn(n), 6, 1) / 0.3; fire[:2000] *= np.linspace(0, 1, 2000); fire[-2000:] *= np.linspace(1, 0, 2000)
    mono('fire_loop', fire, 0.6, 0.0)
    n = int(6.0 * SR); wind = fast_bp(RS.randn(n), 180, 1400) * (0.5 + 0.5 * np.sin(np.arange(n) / SR * 2 * math.pi / 6.0 * 1) ** 2); wind += 0.15 * fast_bp(RS.randn(n), 2000, 5000) * (0.5 + 0.5 * np.sin(np.arange(n) / SR * 2 * math.pi / 3.0 + 1))
    mono('wind_loop', wind, 0.35, 0.0)
    for k in range(3):
        n = int(1.3 * SR); t = t_(1.3); ch = np.zeros(n)
        for j in range(3 + k):
            s = int((0.08 + j * (0.11 + 0.02 * k)) * SR); f0 = 3200 + 500 * k + RS.randint(-300, 300); tt = t_(0.09); f = f0 * (1 + 0.35 * np.sin(math.pi * tt / 0.09))
            ch[s:s + len(tt)] += np.sin(2 * math.pi * np.cumsum(f) / SR) * np.sin(math.pi * tt / 0.09) * 0.7
        mono(f'bird_{k}', ch, 0.35)
    # lemon giggle: quick chirped marimba trills
    for k in range(3):
        g = np.zeros(int(0.5 * SR))
        for j, nn in enumerate([(76, 81, 84, 81), (79, 83, 86, 83), (74, 79, 83, 79)][k]): s = int(j * 0.07 * SR); mm = marimba(mtof(nn + 12), 0.25) * 0.9; g[s:s + len(mm)] += mm[:len(g) - s]
        mono(f'giggle_{k}', g, 0.6)

def sfx_combat():
    """v0.2 combat kit: raid horn, spear clash, body thud, victory fanfare, migrant chime, downed whimper."""
    m = lambda n, s, g=0.85: mono(n, s, g)
    horn = np.zeros(int(1.5 * SR))
    for f0, t0 in ((233, 0.0), (311, 0.55)):
        t = t_(0.7); f = f0 * (1 + 0.06 * np.exp(-t / 0.08))
        sig = np.sin(2 * math.pi * np.cumsum(f) / SR + 2.2 * np.exp(-t / 0.25) * np.sin(2 * math.pi * f0 * 2 * t))
        sig += 0.4 * np.sin(2 * math.pi * np.cumsum(f * 2) / SR) * np.exp(-t / 0.4)
        e = np.minimum(t / 0.05, 1) * np.exp(-t / 0.5)
        s = int(t0 * SR); horn[s:s + len(t)] += sig * e
    k = kick(0.5, 1.2); horn[:len(k)] += k * 0.5
    m('alarm', horn, 0.8)
    m('clash', fm(1750, 2620, 5, 0.3, 0.05) * 0.8 + fm(900, 1350, 3, 0.25, 0.07) * 0.5 + noise_hit(0.2, 2500, 10000, 0.015) * 0.5 + fm(140, 70, 2, 0.2, 0.06) * 0.6)
    m('thud', fm(150, 75, 2.5, 0.25, 0.07) + noise_hit(0.2, 200, 900, 0.04) * 0.6)
    fan = np.zeros(int(1.8 * SR))
    for i, n in enumerate((72, 76, 79, 84)):
        s = int(i * 0.13 * SR); b = bell(mtof(n), 1.2) * 0.9 + marimba(mtof(n), 0.6) * 0.5; fan[s:s + len(b)] += b[:len(fan) - s]
    s = int(0.55 * SR); ch = bell(mtof(72), 1.4) + bell(mtof(76), 1.4) + bell(mtof(79), 1.4) + bell(mtof(84), 1.4)
    fan[s:s + len(ch)] += ch[:len(fan) - s] * 0.4
    m('fanfare', fan, 0.8)
    chime = bell(mtof(84), 0.8) * 0.8 + np.pad(bell(mtof(88), 0.8), (int(0.12 * SR), 0)) * 0.8 + np.pad(bell(mtof(91), 0.9), (int(0.24 * SR), 0)) * 0.7
    m('chime', chime[:int(1.1 * SR)], 0.7)
    wh = np.zeros(int(0.6 * SR))
    for i, (n0, n1) in enumerate(((76, 72), (74, 69))):
        t = t_(0.22); f = mtof(n0) * (1 + (mtof(n1) / mtof(n0) - 1) * t / 0.22)
        s = int(i * 0.24 * SR); wh[s:s + len(t)] += np.sin(2 * math.pi * np.cumsum(f) / SR) * np.sin(math.pi * t / 0.22) * 0.7
    m('whimper', wh, 0.6)

# ----------------------------------------------------------------------------- Music
def music_day():
    bpm = 104; beat = 60 / bpm; bars = 32; dur = bars * 4 * beat; M = Mix(dur); rs = np.random.RandomState(3)
    chords = [(48, (60, 64, 67)), (45, (57, 60, 64)), (41, (57, 60, 65)), (43, (59, 62, 67))]
    scale = [60, 62, 64, 67, 69, 72, 74, 76, 79, 81]  # C pentatonic
    motifs = [[0, 2, 4, 2, 3, 2, 1, 0], [4, 5, 4, 2, 3, 2, 0, 1], [2, 4, 5, 7, 5, 4, 2, 3], [0, 1, 2, 4, 2, 1, 0, 0]]
    for bar in range(bars):
        root, tri = chords[(bar // 2) % 4]; t0 = bar * 4 * beat; sect = bar // 8
        # bass: root-fifth bounce
        for i, (off, n) in enumerate(((0, root), (1.5, root + 7), (2, root), (3.5, root + 12 if bar % 2 else root + 7))):
            M.add(t0 + off * beat, bass(mtof(n - 12 + 12), 0.6), 0.55, -0.1)
        # ukulele strum: down/up pattern
        for i, off in enumerate((0.0, 1.0, 1.5, 2.5, 3.0)):
            for j, n in enumerate(tri): M.add(t0 + off * beat + j * 0.012, pluck(mtof(n), 0.9, 0.5 if off % 1 == 0 else 0.35), 0.17, -0.35 + 0.1 * j)
        # shaker / soft kick
        for i in range(8):
            M.add(t0 + i * beat / 2, noise_hit(0.07, 5000, 12000, 0.02), 0.10 * (1.0 if i % 2 else 0.6), 0.3)
        if bar % 2 == 0: M.add(t0, kick(), 0.35); M.add(t0 + 2 * beat, kick(), 0.25)
        # marimba melody (enters at bar 4; octave variety)
        if bar >= 4:
            mot = motifs[(bar + sect) % 4]
            for i, d in enumerate(mot):
                if rs.rand() < 0.12: continue
                n = scale[min(d + (2 if sect % 2 else 0), len(scale) - 1)]; M.add(t0 + i * beat / 2, marimba(mtof(n), 0.9, 0.9 if i % 2 == 0 else 0.7), 0.30, 0.25)
        if bar >= 16 and bar % 2 == 1:   # counter-melody bells
            M.add(t0 + 3 * beat, bell(mtof(tri[1] + 24), 1.6), 0.10, -0.4)
    # warm pad
    for bar in range(0, bars, 2): root, tri = chords[(bar // 2) % 4]; [M.add(bar * 4 * beat, pad(mtof(n - 12), 8 * beat + 0.5), 0.10, 0.0) for n in tri]
    st = reverb(M.b, 0.22, 1.6, 4500); save('music_day', st, 0.85, 0.0)
def music_night():
    bpm = 70; beat = 60 / bpm; bars = 24; dur = bars * 4 * beat; M = Mix(dur); rs = np.random.RandomState(9)
    chords = [(45, (57, 60, 64)), (41, (53, 57, 60)), (36, (55, 60, 64)), (43, (55, 59, 62))]
    scale = [57, 60, 62, 64, 67, 69, 72, 74, 76]
    for bar in range(bars):
        root, tri = chords[(bar // 2) % 4]; t0 = bar * 4 * beat
        M.add(t0, bass(mtof(root), 1.4), 0.45); M.add(t0 + 2 * beat, bass(mtof(root + 7), 1.0), 0.3)
        for i in range(8):
            n = tri[i % 3] + (12 if i % 4 == 3 else 0); M.add(t0 + i * beat / 2, pluck(mtof(n), 1.2, 0.5, 0.3), 0.14, -0.3 + 0.1 * (i % 3))
        if bar >= 2:
            for i in range(4):
                if rs.rand() < 0.65: M.add(t0 + (i + rs.choice([0, 0.5])) * beat, bell(mtof(scale[rs.randint(2, 9)] + 12), 2.4), 0.12, rs.uniform(-0.6, 0.6))
    for bar in range(0, bars, 2): root, tri = chords[(bar // 2) % 4]; [M.add(bar * 4 * beat, pad(mtof(n - 12), 8 * beat + 1.0), 0.16, 0.0) for n in tri]
    st = reverb(M.b, 0.35, 2.4, 3200); save('music_night', st, 0.8, 0.0)

if __name__ == '__main__':
    import sys, time, traceback; t0 = time.time()
    fns = (sfx_combat,) if 'combat' in sys.argv else (music_day, music_night, sfx)
    for fn in fns:
        try: fn(); print(fn.__name__, round(time.time() - t0), flush=True)
        except Exception: traceback.print_exc()
