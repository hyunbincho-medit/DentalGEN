"""Container, CPU. Retrieval baseline: the training crown whose margin fits best (mirrored copies included), stretched
to the target margin box. A generative model has to beat this to be worth anything."""
import argparse, importlib.util, json, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import trimesh
from scipy.spatial import cKDTree
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); SC = R + '/data/scene'
KIND = {4: 'pm', 5: 'pm', 6: 'm', 7: 'm', 8: 'm'}


def loop(k): return np.asarray(trimesh.load(f'{SC}/{k}/margin.ply', process=False).vertices).reshape(-1, 8, 3).mean(1) * 28


def fit(src, dst):
    a = (np.ptp(dst, axis=0) / np.ptp(src, axis=0)); s = np.array([a[0], np.sqrt(a[0] * a[2]), a[2]]).clip(.7, 1.4); return s, (dst.max(0) + dst.min(0)) / 2 - s * (src.max(0) + src.min(0)) / 2


def one(job):
    spec = importlib.util.spec_from_file_location('i6', R + '/pipeline/06_infer.py'); I = importlib.util.module_from_spec(spec); spec.loader.exec_module(I)
    k, fdi, lib = job; L = loop(k); T = cKDTree(L); up = fdi // 10 in (3, 4); best = None
    for q, f, Q in lib:
        if (f // 10 in (3, 4)) != up or KIND.get(f % 10) != KIND.get(fdi % 10): continue
        m = f // 10 != fdi // 10; P = Q * [-1, 1, 1] if m else Q; s, t = fit(P, L); P = P * s + t
        c = (T.query(P)[0].mean() + cKDTree(P).query(L)[0].mean()) / 2 + .3 * np.abs(np.log(s)).sum() + .1 * (f % 10 != fdi % 10)
        if best is None or c < best[0]: best = (c, q, m, s, t)
    if best is None: return k, None
    _, q, m, s, t = best; g = trimesh.load(f'{SC}/{q}/crown.ply', process=False); v = g.vertices * 28 * ([-1, 1, 1] if m else 1); g = trimesh.Trimesh(v * s + t, g.faces, process=False)
    gt = trimesh.load(f'{SC}/{k}/crown.ply', process=False); gt.apply_scale(28); return k, dict(I.score(g, gt), source_crown=q, fdi=fdi)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--split', default='test'); ap.add_argument('--out', default=R + '/runs/eval/baseline'); ap.add_argument('--workers', type=int, default=12); a = ap.parse_args()
    sp = json.load(open(R + '/data/split.json')); F = lambda k: json.load(open(f'{SC}/{k}/meta.json'))['fdi']; lib = [(k, F(k), loop(k)) for k, s in sp.items() if s == 'train']; os.makedirs(a.out, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex: S = dict(ex.map(one, [(k, F(k), lib) for k, s in sp.items() if s == a.split]))
    json.dump(S, open(f'{a.out}/metrics_{a.split}.json', 'w'), indent=0); ok = [v for v in S.values() if v]
    print('retrieval', a.split, len(ok), '/', len(S), {m: (round(np.mean([v[m] for v in ok]), 3), round(np.median([v[m] for v in ok]), 3)) for m in ('chamfer', 'hd95', 'hausdorff', 'occlusal_gt2pred')})
