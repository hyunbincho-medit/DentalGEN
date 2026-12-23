"""HOST. Build render-ready scenes: crown / adjacent / opposite / margin / adjacent_margin.

A fixed 28 mm cube centred on the margin is scaled to the unit cube used by render/blender_script.py, so every case
shares one scale (1 unit = 28 mm) and generated depth converts back to mm without per-case normalisation.
Gingiva is dropped (teeth only, as in the paper). The prepared tooth is removed with the margin outline, not with the
crown surface: cutting by distance to the crown would punch holes at the contacts and leak the answer.
"""
import argparse, collections, glob, json, os, shutil
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import trimesh
from matplotlib.path import Path
from scipy.spatial import cKDTree

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
SIZE = 28.0       # mm per unit
CLOSE = 1.0        # mm, closing radius for tooth labels
TUBE = 0.15       # mm, margin tube radius (blender_script.py bevel_depth)


def sub(m, keep):
    return m.submesh([np.where(keep)[0]], append=True, repair=False) if keep.any() else None


def tube(loop, r=TUBE, k=8):
    """Closed tube around an ordered loop, resampled to 0.1 mm."""
    p = np.vstack([loop, loop[:1]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    n = max(60, int(s[-1] / 0.1)); q = np.stack([np.interp(np.arange(n) * s[-1] / n, s, p[:, i]) for i in range(3)], 1)
    t = np.roll(q, -1, 0) - np.roll(q, 1, 0); t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-9
    u = np.cross(t, [0, 1, 0]); u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-9; w = np.cross(t, u)
    a = np.arange(k) * 2 * np.pi / k
    v = (q[:, None] + r * (np.cos(a)[None, :, None] * u[:, None] + np.sin(a)[None, :, None] * w[:, None])).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(k), indexing='ij'); i2, j2 = (i + 1) % n, (j + 1) % k
    A, B, C, D = i * k + j, i2 * k + j, i2 * k + j2, i * k + j2
    return trimesh.Trimesh(v, np.vstack([np.stack([A, B, C], -1).reshape(-1, 3), np.stack([A, C, D], -1).reshape(-1, 3)]), process=False)


def teeth(d, role, lab):
    """Tooth faces inside the cube. The network leaves holes in fissures, so labels are closed (dilate, then erode)."""
    m = trimesh.load(os.path.join(d, role + '.ply'), process=False); v = m.vertices; t = lab > 0
    near = (np.abs(v) < SIZE / 2 + 4).all(1); idx = np.where(near)[0]; P = v[idx]; L = t[idx]
    if L.any() and not L.all():
        dil = cKDTree(P[L]).query(P)[0] < CLOSE
        if not dil.all(): L = L | (dil & (cKDTree(P[~dil]).query(P)[0] > CLOSE))
        else: L = dil
    t = np.zeros(len(v), bool); t[idx] = L; keep = t[m.faces].all(1)
    # remaining small enclosed holes
    out = near[m.faces].all(1) & ~keep; adj = m.face_adjacency; e = adj[out[adj].all(1)]
    lab_ = trimesh.graph.connected_component_labels(e, node_count=len(m.faces)); ar = np.bincount(lab_, m.area_faces)
    touch = np.zeros(len(ar), bool); cut = adj[keep[adj[:, 0]] != keep[adj[:, 1]]]; touch[lab_[cut.ravel()]] = True
    keep |= out & (ar[lab_] < 12) & touch[lab_]
    return m, keep & (np.abs(m.triangles_center) < SIZE / 2).all(1)


def one(meta):
    d = os.path.dirname(meta); mt = json.load(open(meta)); key = f"{mt['id']}_{mt['fdi']}"
    try:
        z = np.load(os.path.join(d, 'seg.npz')); loop = np.load(os.path.join(d, 'margin.npy')).astype(float)
        crown = trimesh.load(os.path.join(d, 'crown_outer.ply'), process=False)
        if (np.abs(crown.vertices) > SIZE / 2).any(): return key, 'crown_outside_cube'
        jaw, keep = teeth(d, 'jaw_prep', z['jaw_prep'])
        c = jaw.triangles_center; c2, l2 = c[:, [0, 2]], loop[:, [0, 2]]
        dist = cKDTree(np.vstack([l2 + f * (np.roll(l2, -1, 0) - l2) for f in (0, .5)])).query(c2)[0]
        inside = Path(l2).contains_points(c2) | (dist < 0.5)
        adj = sub(jaw, keep & ~inside)
        if adj is None: return key, 'no_adjacent'
        lab = trimesh.graph.connected_component_labels(adj.face_adjacency, node_count=len(adj.faces))
        area = np.bincount(lab, adj.area_faces); adj = sub(adj, area[lab] > 8.0)   # drop slivers around the prep
        if adj is None or adj.area < 25: return key, 'no_adjacent'
        opp_, keep = teeth(d, 'jaw_opposite', z['jaw_opposite']); opp = sub(opp_, keep)
        up = 1 if mt['fdi'] // 10 in (3, 4) else -1
        if opp is None or opp.area < 25: return key, 'no_opposite'
        near = np.linalg.norm(opp.vertices[:, [0, 2]], axis=1) < 4
        if near.sum() < 50: return key, 'no_antagonist_above'
        # Leakage check: does the prep scan already contain the finished crown? Sample only the occlusal half.
        cv = crown.vertices; h = cv[:, 1] * up; occ = cv[h > np.percentile(h, 50)]
        leak = float((cKDTree(jaw.vertices).query(occ)[0] < 0.08).mean())
        out = os.path.join(ROOT, 'scene', key); os.makedirs(out, exist_ok=True); mar = tube(loop)
        for n, g in dict(crown=crown, adjacent=adj, opposite=opp, margin=mar, adjacent_margin=trimesh.util.concatenate([adj, mar])).items():
            g = trimesh.Trimesh(g.vertices / SIZE, g.faces, process=False); g.export(os.path.join(out, n + '.ply'))
        json.dump(dict(key=key, group=mt['group'], fdi=mt['fdi'], size_mm=SIZE, leak=round(leak, 3), adj_area=round(float(adj.area), 1),
                       source=mt.get('source', 'exocad')), open(os.path.join(out, 'meta.json'), 'w'))
        return key, 'ok' if leak < 0.3 else 'leak_suspect'
    except Exception as e:
        return key, 'error_' + type(e).__name__ + ':' + str(e)[:80]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=5)
    a = ap.parse_args(); M = sorted(p for p in glob.glob(ROOT + '/anon/C*/*/meta.json') if os.path.exists(os.path.join(os.path.dirname(p), 'seg.npz')))
    X = json.load(open(ROOT + '/exclude.json')) if os.path.exists(ROOT + '/exclude.json') else {}   # 05_quality_gate.py
    M = [m for m in M if '/'.join(m.split('/')[-3:-1]) not in X]; M = M[:a.limit] if a.limit else M
    with ProcessPoolExecutor(a.workers) as ex: R = list(ex.map(one, M, chunksize=2))
    json.dump(dict(R), open(os.path.join(ROOT, 'scene_report.json'), 'w')); ok = {k for k, s in R if s == 'ok'}
    if not a.limit:   # no stale scene may survive a stricter gate
        for d in glob.glob(ROOT + '/scene/*_*'):
            if os.path.basename(d) not in ok: shutil.rmtree(d)
    print(len(R), collections.Counter(s.split(':')[0] for _, s in R)); print([r for r in R if r[1] != 'ok'][:15])
