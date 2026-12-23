"""Container. Contact sheets of rendered cases for the visual check: overlay (crown on neighbours + margin) | crown | opposite | buccal-side views.
python pipeline/contact_sheet.py --source extracted --out data/sheets"""
import argparse, glob, json, os
import cv2
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--source', default='extracted'); ap.add_argument('--out', default='data/sheets'); ap.add_argument('--per', type=int, default=24); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
K = [k for k in sorted(os.listdir('data/scene')) if json.load(open(f'data/scene/{k}/meta.json'))['source'] == a.source and os.path.exists(f'data/render/{k}/cam.json')]; rd = lambda k, n: cv2.resize(cv2.imread(f'data/render/{k}/{n}_rgb.png'), (200, 200), interpolation=cv2.INTER_AREA)


def tile(k):
    c, j, o = rd(k, 'crown_0'), rd(k, 'adjacent_margin_0'), rd(k, 'opposite_0')[:, ::-1]; ov = np.where(c.max(2, keepdims=True) > 30, (c * .75 * [.5, 1, 1]).astype(np.uint8), j)
    t = np.hstack([ov, c[40:160, 40:160].repeat(2, 0).repeat(2, 1)[20:220, 20:220], o, rd(k, 'crown_2')[40:160, 40:160].repeat(2, 0).repeat(2, 1)[20:220, 20:220]]); cv2.putText(t, k, (4, 14), 0, .5, (0, 255, 255), 1); return cv2.copyMakeBorder(t, 0, 2, 0, 6, cv2.BORDER_CONSTANT, value=(80, 80, 80))


for i in range(0, len(K), a.per):
    T = [tile(k) for k in K[i:i + a.per]]; T += [T[0] * 0] * (-len(T) % 2); cv2.imwrite(f'{a.out}/{a.source}_{i // a.per:02d}.jpg', np.vstack([np.hstack(T[r:r + 2]) for r in range(0, len(T), 2)]), [1, 88])
print(len(K), 'cases')
