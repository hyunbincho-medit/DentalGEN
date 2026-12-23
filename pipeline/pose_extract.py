"""Recover the occlusal and buccal axes from geometry (for data without CAD metadata).

occlusal: mean of (a) vector area of the outer shell, i.e. the margin-plane normal, and (b) vector area of the surrounding
teeth surfaces; both point occlusally. buccal: perpendicular to the local tooth row, signed by the FDI order along the row.
Validation:  python pipeline/pose_extract.py   (ExoCAD axes are the canonical axes of data/anon)
"""
import collections, glob, json, os
import numpy as np
import trimesh
from scipy.optimize import minimize
from scipy.spatial import cKDTree

unit = lambda v: v / (np.linalg.norm(v) + 1e-12)
# sign s with buccal = s * (mesial x occlusal); q1: mesial anterior, occlusal down -> cross points left, buccal is right -> -1
HAND = {1: -1, 2: 1, 3: -1, 4: 1}


def insertion_axis(crown, shell, start):
    """Direction along which the intaglio walls are all visible from below: the CAD insertion axis."""
    d = cKDTree(shell.triangles_center).query(crown.triangles_center)[0]; k = d > 1e-3
    n, w = crown.face_normals[k], crown.area_faces[k]; w = w / w.sum(); x = unit(np.cross(start, [1, 0.3, 0.2])); y = np.cross(start, x)
    dirn = lambda q: unit(start + q[0] * x + q[1] * y)

    def loss(q):   # intaglio normals point into the cavity, so visible walls have n . occ <= 0
        c = n @ dirn(q); wall = np.exp(-(c / 0.35) ** 2)
        return float((w * np.logaddexp(0, 25 * (c + 0.05))).sum() + 0.5 * (w * wall * c).sum() ** 2 + 0.02 * (q @ q))
    best = min((minimize(loss, q0, method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-6)) for q0 in ((0, 0), (.25, 0), (-.25, 0), (0, .25), (0, -.25))), key=lambda r: r.fun)
    return dirn(best.x)


def candidates(shell, jaw, lab, fdi, origin):
    T = (lab[jaw.faces] > 0).all(1); c = jaw.triangles_center - origin; r = np.linalg.norm(c, axis=1); an = jaw.face_normals * jaw.area_faces[:, None]
    a = unit((shell.face_normals * shell.area_faces[:, None]).sum(0)); m = T & (r < 22) & (r > 5); b = unit(an[m].sum(0)); return a, b


def pose(shell, jaw, lab, fdi, origin, crown=None, wb=0.6):
    a, b = candidates(shell, jaw, lab, fdi, origin); occ = unit((1 - wb) * a + wb * b)
    occ = insertion_axis(crown, shell, occ) if crown is not None else occ
    v = jaw.vertices - origin; k = lab > 0; p = v[k]; l = lab[k].astype(int); p = p - (p @ occ)[:, None] * occ
    d = np.linalg.norm(p, axis=1); q = fdi // 10
    ids = [t for t in np.unique(l) if (l == t).sum() > 100]; C = {t: p[l == t].mean(0) for t in ids}
    # Partial scans are often labelled as the contralateral quadrant, so "our" side is the one dominating near the prep.
    vote = collections.Counter(); [vote.update({t // 10: 1 / (4 + np.linalg.norm(C[t]))}) for t in ids]; side = max(vote, key=vote.get)
    # position along the arch: 1..8 on our side, 0..-7 across the midline
    pos = lambda t: t % 10 if t // 10 == side else 1 - t % 10
    near = [t for t in ids if pos(t) is not None and 4 < np.linalg.norm(C[t]) < 24]
    if not near: return None
    # Distal direction. Labels can be shifted by one or swapped near the prep, so vote with every tooth pair on our side,
    # weighted by separation, and add the arch midline (other-side teeth are always mesial).
    dist = np.zeros(3); ours = [t for t in ids if pos(t) is not None]
    for i, s in enumerate(ours):
        for t in ours[i + 1:]:
            dist += np.sign(pos(t) - pos(s)) * unit(C[t] - C[s]) * min(np.linalg.norm(C[t] - C[s]), 20) / (1 + min(np.linalg.norm(C[t]), np.linalg.norm(C[s])) / 10)
    if len(ours) < 2: dist = C[near[0]] * np.sign(pos(near[0]) - fdi % 10 or -1)
    Y = np.array([C[t] for t in near])
    ring = (d > 5) & (d < 13); g = p[ring] if ring.sum() > 200 else Y
    w, V = np.linalg.eigh(g.T @ g); row = V[:, -1]; mes = -row * np.sign(row @ dist)
    buc = unit(np.cross(mes, occ)) * HAND[q]; return occ, unit(buc - (buc @ occ) * occ), a, b


def _val(p):
    d = os.path.dirname(p); mt = json.load(open(d + '/meta.json')); f = mt['fdi']; tr = np.array([0, 1. if f // 10 in (3, 4) else -1., 0]); L = lambda n: trimesh.load(f'{d}/{n}.ply', process=False)
    try: r = pose(L('crown_outer'), L('jaw_prep'), np.load(p)['jaw_prep'], f, np.zeros(3), crown=L('crown_full'))
    except Exception as e: return d[-8:], f, None, type(e).__name__
    ang = lambda u, v: float(np.degrees(np.arccos(np.clip(u @ v, -1, 1))))
    return (d[-8:], f, None, 'no_pose') if r is None else (d[-8:], f, (ang(r[0], tr), ang(r[1], np.array([0, 0, 1.])), ang(r[2], tr), ang(r[3], tr)), 'ok')


if __name__ == '__main__':
    import argparse; from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=80); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    P = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data/anon/C*/*/seg.npz')))[:a.n]
    with ProcessPoolExecutor(a.workers) as ex: R = list(ex.map(_val, P))
    ok = [r for r in R if r[2]]; E = np.array([r[2] for r in ok]); print('n', len(R), collections.Counter(r[3] for r in R))
    for i, n in enumerate(('occlusal (final)', 'buccal (final)', 'margin-plane only', 'teeth only')): print(f'{n:18s} deg 50/80/90/95%:', np.percentile(E[:, i], [50, 80, 90, 95]).round(1))
    print('buccal flipped', [(r[0], round(r[2][1])) for r in ok if r[2][1] > 90]); print('worst occlusal', [(r[0], round(r[2][0], 1)) for r in sorted(ok, key=lambda r: -r[2][0])[:6]])
