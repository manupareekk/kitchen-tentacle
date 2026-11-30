"""Overlay HUD + chat onto recorder frames and encode the vertical video.
python tools/compose.py /tmp/rec out.mp4 [--fps 30]"""
import argparse, json, os, subprocess
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('out'); ap.add_argument('--fps', type=int, default=30)
ap.add_argument('--speed', default='')
ap.add_argument('--title', default='Octopus arm on a ceiling rail'); ap.add_argument('--sub', default='MuJoCo physics in a Gaussian-splat kitchen')
a = ap.parse_args()
F = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; FB = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
f_title, f_sub, f_hud, f_hudb, f_msg = ImageFont.truetype(FB, 52), ImageFont.truetype(F, 30), ImageFont.truetype(F, 34), ImageFont.truetype(FB, 34), ImageFont.truetype(F, 38)
meta = [json.loads(l) for l in open(os.path.join(a.dir, 'frames.jsonl'))]
msgs = json.load(open(os.path.join(a.dir, 'msgs.json')))
COL = {'you': (255, 255, 255), 'brain': (159, 211, 160), 'bot': (255, 200, 154)}
NAMES = {'stove_on': 'turning burner on', 'stove_off': 'turning burner off', 'lid_off': 'lid off', 'lid_on': 'lid on',
         'stir': 'stirring', 'salt': 'salting', 'home': 'parking', 'stove + lid | fetch salt': 'stove, lid, salt',
         'stove off': 'burner off', 'park': 'parking'}

def wrap(d, text, font, w):
    out, line = [], ''
    for word in text.split():
        t = (line + ' ' + word).strip()
        if d.textlength(t, font=font) > w and line: out.append(line); line = word
        else: line = t
    return out + [line]

def rr(d, box, r, fill): d.rounded_rectangle(box, r, fill=fill)

tmp = os.path.join(a.dir, 'c'); os.makedirs(tmp, exist_ok=True)
for m in meta:
    im = Image.open(os.path.join(a.dir, f"f{m['i']:05d}.jpg")).convert('RGB'); W, H = im.size
    ov = Image.new('RGBA', im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
    # top gradient for legibility
    for y in range(360): d.line([(0, y), (W, y)], fill=(0, 0, 0, int(150 * (1 - y / 360))))
    d.text((40, 48), a.title, font=f_title, fill='white')
    d.text((40, 114), a.sub, font=f_sub, fill=(220, 220, 220))
    s = m['state']; x0, y0 = W - 400, 170
    rr(d, (x0, y0, W - 36, y0 + 250), 22, (15, 15, 15, 190))
    rows = [('Burner', 'on' if s['stove'] else 'off', (255, 138, 92) if s['stove'] else 'white'),
            ('Pot', f"{round(s['temp'])}°C" + (' boil' if s['boiling'] else ''), (255, 120, 90) if s['boiling'] else 'white'),
            ('Lid', 'on' if s['lid'] else 'off', 'white'),
            ('Arm', NAMES.get(s['task'], s['task']) if s['task'] else 'idle', 'white')]
    for k, (lab, val, c) in enumerate(rows):
        yy = y0 + 22 + k * 56
        d.text((x0 + 24, yy), lab, font=f_hud, fill=(200, 200, 200)); d.text((W - 60 - d.textlength(val, font=f_hudb), yy), val, font=f_hudb, fill=c)
    frac = max(0, min(1, (s['temp'] - 20) / 80)); bx = (x0 + 24, y0 + 84 + 22, W - 60, y0 + 84 + 30)
    rr(d, (bx[0], bx[1] - 4, bx[2], bx[3] - 4), 4, (60, 60, 60, 255))
    if frac > 0: rr(d, (bx[0], bx[1] - 4, bx[0] + (bx[2] - bx[0]) * frac, bx[3] - 4), 4, (230, 110 + int(60 * (1 - frac)), 60, 255))
    if a.speed: rr(d, (40, 170, 160, 226), 16, (15, 15, 15, 190)); d.text((60, 176), a.speed, font=f_hud, fill='white')
    # chat: last 4 messages visible at this time
    vis = [x for x in msgs[:m['nmsg']]][-4:]
    y = H - 160
    for x in reversed(vis):
        lines = wrap(d, x['text'], f_msg, W - 180); h = 22 + 48 * len(lines)
        tw = max(d.textlength(l, font=f_msg) for l in lines) + 48
        right = x['who'] == 'you'
        bx0 = W - 40 - tw if right else 40
        rr(d, (bx0, y - h, bx0 + tw, y), 26, (40, 90, 170, 235) if right else (18, 18, 18, 200))
        for j, l in enumerate(lines): d.text((bx0 + 24, y - h + 12 + 48 * j), l, font=f_msg, fill=COL.get(x['who'], 'white'))
        y -= h + 14
    Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB').save(os.path.join(tmp, f"c{m['i']:05d}.jpg"), quality=92)
subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-framerate', str(a.fps), '-i', os.path.join(tmp, 'c%05d.jpg'),
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', '-preset', 'medium', '-movflags', '+faststart', a.out], check=True)
print('wrote', a.out, len(meta), 'frames')
