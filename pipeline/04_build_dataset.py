"""Container. Renders -> training images: EXR to 16-bit PNG, multi-view warping (preprocess/rgbd_warp.py, vectorised),
left-right mirrored copies for the training split, and metadata jsonl files.

Mirroring is exact: light is uniform, and the mirror image of view azimuth a is view (180 - a), which is in the set.
The opposite image is flipped so that its pixels line up with the crown image.
"""
import argparse, collections, glob, json, os, random
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
import OpenEXR, Imath

NEAR, FAR = 0.3, 2.1
FLIP = {1: 2, 2: 1, 3: 4, 4: 3}


def exr(p):
    f = OpenEXR.InputFile(p); w = f.header()['dataWindow']; n = w.max.x - w.min.x + 1; c = list(f.header()['channels'])
    return np.clip(np.frombuffer(f.channel('R' if 'R' in c else c[0], Imath.PixelType(Imath.PixelType.FLOAT)), np.float32).reshape(-1, n), 0, 1).copy()


def K(w): return np.array([[w * 35 / 32, 0, w / 2], [0, w * 35 / 32, w / 2], [0, 0, 1.]])


def lift(rgb, dep, E, it):
    m = cv2.erode((dep < 1).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=it) > 0
    v, u = np.nonzero(m); w = dep.shape[1]; z = dep[m] * (FAR - NEAR) + NEAR
    p = (np.linalg.inv(K(w)) @ np.stack([u + .5, v + .5, np.ones_like(u)])) * z
    R, t = E[:, :3], E[:, 3:]; return (R.T @ (p - t)).T, rgb[m]


def splat(P, C, E, w=128):
    q = E[:, :3] @ P.T + E[:, 3:]; uv = (K(w) @ q)[:2] / q[2]; u, v = np.floor(uv).astype(int)
    k = (u >= 0) & (u < w) & (v >= 0) & (v < w) & (q[2] > 0); u, v, z, C = u[k], v[k], q[2][k], C[k]
    o = np.argsort(-z); dep = np.ones((w, w), np.float32); rgb = np.zeros((w, w, 3), np.float32)
    dep[v[o], u[o]] = (z[o] - NEAR) / (FAR - NEAR); rgb[v[o], u[o]] = C[o]; return rgb, dep.clip(0, 1)


def warp_view(P, C, E, margin):
    """Partial crown seen from the next view, with the margin merged by depth."""
    rgb, dep = splat(P, C, E); m = cv2.medianBlur((dep < 1).astype(np.uint8), 3) > 0
    hole = m & (dep >= 1); d2 = cv2.erode(dep, np.ones((3, 3), np.uint8)); c2 = cv2.dilate(rgb, np.ones((3, 3), np.uint8))
    dep = np.where(hole, d2, np.where(m, dep, 1)).astype(np.float32); rgb = np.where(hole[..., None], c2, rgb * m[..., None])
    mr, md = margin; f = md < dep; dep = np.where(f, md, dep); rgb = np.where(f[..., None], mr, rgb); return rgb, dep


def save(stem, rgb, dep):
    cv2.imwrite(stem + '-rgb.png', (rgb[..., ::-1] * 255).round().clip(0, 255).astype(np.uint8))
    cv2.imwrite(stem + '-depth.png', (dep * 65535).round().astype(np.uint16))


def one(job):
    src, key, meta, split, root = job; cam = json.load(open(f'{src}/cam.json')); E = {int(k): np.array(v) for k, v in cam['E'].items()}
    def rd(n, j):
        dep = exr(glob.glob(f'{src}/{n}_{j}_depth_*.exr')[0]); rgb = cv2.imread(f'{src}/{n}_{j}_rgb.png')[..., ::-1].astype(np.float32) / 255
        rgb[dep >= 1] = 0; return rgb, dep
    I = {(n, 0): rd(n, 0) for n in ('crown', 'adjacent_margin', 'opposite')}
    I.update({(n, j): rd(n, j) for n in ('crown', 'adjacent', 'margin') for j in range(1, 7)})
    I['opposite', 0] = tuple(x[:, ::-1] for x in I['opposite', 0]); occ, sur = [], []
    for mir in ((False, True) if split == 'train' else (False,)):
        fdi = meta['fdi']; J = I
        if mir:
            fdi = FLIP[fdi // 10] * 10 + fdi % 10
            J = {(n, j): tuple(x[:, ::-1] for x in I[n, j if j == 0 else (3 - (j - 1)) % 6 + 1]) for n, j in I}
        out = f"{root}/images/{key}{'_m' if mir else ''}"; os.makedirs(out, exist_ok=True); text = f'tooth {fdi}'
        for n in ('crown', 'adjacent_margin', 'opposite'): save(f'{out}/{n}-0', *J[n, 0])
        r = dict(key=key, fdi=fdi, mirrored=mir, source=meta['source'], text=text)
        occ.append(dict(r, **{f'{n}_{t}': f'{out}/{n}-0-{t}.png' for n in ('crown', 'adjacent_margin', 'opposite') for t in ('rgb', 'depth')}))
        P, C = lift(*J['crown', 0], E[0], 3)
        for j in range(1, 7):
            wr, wd = warp_view(P, C, E[j], J['margin', j]); save(f'{out}/warp-{j}', wr, wd)
            save(f'{out}/crown-{j}', *J['crown', j]); save(f'{out}/adjacent-{j}', *J['adjacent', j])
            sur.append(dict(r, view=j, crown_depth=f'{out}/crown-{j}-depth.png', crown_rgb=f'{out}/crown-{j}-rgb.png', warp_merge_depth=f'{out}/warp-{j}-depth.png',
                            warp_rgb=f'{out}/warp-{j}-rgb.png', adjacent_depth=f'{out}/adjacent-{j}-depth.png', adjacent_rgb=f'{out}/adjacent-{j}-rgb.png'))
            p, c = lift(*J['crown', j], E[j], 1); P, C = np.vstack([P, p]), np.vstack([C, c])
    return split, occ, sur


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--render', default='data/render'); ap.add_argument('--scenes', default='data/scene')
    ap.add_argument('--out', default='/workspace/data/train'); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--split', default='data/split.json', help='json {key: split}, or the word train to use every case for training'); a = ap.parse_args()
    split = None if a.split == 'train' else json.load(open(a.split)); jobs = []
    for d in sorted(glob.glob(a.render + '/*/cam.json')):
        key = os.path.basename(os.path.dirname(d)); m = json.load(open(f'{a.scenes}/{key}/meta.json'))
        if split is None or key in split: jobs.append((os.path.dirname(d), key, m, split[key] if split else 'train', a.out))
    out = collections.defaultdict(list)
    with ProcessPoolExecutor(a.workers) as ex:
        for s, o, u in ex.map(one, jobs, chunksize=2): out['occlusal', s] += o; out['surround', s] += u
    for (k, s), rows in out.items():
        open(f'{a.out}/{k}_{s}.jsonl', 'w').write('\n'.join(map(json.dumps, rows)) + '\n')
    print({f'{k}_{s}': len(v) for (k, s), v in out.items()})
