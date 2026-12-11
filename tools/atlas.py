"""trim + shelf-pack sprites into an atlas PNG + JSON {name: [x,y,w,h,ox,oy]} (ox,oy = offset of trimmed rect from anchor)"""
import json
from PIL import Image

def unpack(png_path, json_path):
    """inverse of pack(): {name: (trimmed RGBA image, anchor)} so new frames can be merged in and re-packed."""
    img = Image.open(png_path).convert('RGBA'); meta = json.load(open(json_path))
    frames = {}
    for k, v in meta.items():
        if k == '_meta': continue
        x, y, w, h, ox, oy = v[:6]
        frames[k] = (img.crop((x, y, x + w, y + h)), (-ox, -oy))
    return frames

def pack(frames, png_path, json_path, width=2048, pad=1, extra=None):
    items = []
    for name, (img, anchor) in frames.items():
        bb = img.getchannel('A').point(lambda a: 255 if a > 6 else 0).getbbox()
        if bb is None: bb = (0, 0, 1, 1)
        items.append((name, img.crop(bb), (bb[0] - anchor[0], bb[1] - anchor[1])))
    items.sort(key=lambda t: -t[1].height)
    x = y = rowh = 0; place = {}
    for name, im, off in items:
        if x + im.width + pad > width: x = 0; y += rowh + pad; rowh = 0
        place[name] = (x, y, im.width, im.height, off[0], off[1]); x += im.width + pad; rowh = max(rowh, im.height)
    H = y + rowh + pad; sheet = Image.new('RGBA', (width, H), (0, 0, 0, 0))
    for name, im, off in items:
        p = place[name]; sheet.paste(im, (p[0], p[1]))
    sheet.save(png_path, optimize=True)
    data = {k: list(v) for k, v in place.items()}
    if extra: data['_meta'] = extra
    json.dump(data, open(json_path, 'w'), separators=(',', ':'))
    return sheet
