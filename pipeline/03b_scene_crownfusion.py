"""Servers only. CrownFusion cases (FDI 16, CC BY-NC-SA 4.0) -> the same scene files as 03_scene.py.

Source frame: mesial -x, occlusal +y, buccal +z, mm. Ours for an upper tooth: occlusal -y, buccal +z, origin = margin centroid.
Both are right-handed, so the change is a half turn about z. The margin is the boundary of the open outer crown surface.
"""
import argparse, collections, glob, importlib.util, json, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import trimesh
from scipy.spatial import cKDTree
_s = importlib.util.spec_from_file_location('s3', os.path.join(os.path.dirname(os.path.abspath(__file__)), '03_scene.py')); S3 = importlib.util.module_from_spec(_s); _s.loader.exec_module(S3)
SIZE, TURN = S3.SIZE, np.array([-1., -1., 1.])


def loops(m):
    """Closed boundary loops as ordered vertex indices, longest first."""
    e = np.sort(m.edges, 1); u, i, n = np.unique(e, axis=0, return_index=True, return_counts=True); nb = collections.defaultdict(list)
    for a, b in m.edges[i[n == 1]]: nb[a].append(b)
    out, seen = [], set()
    for s in list(nb):
        if s in seen: continue
        p, x = [s], s; seen.add(s)
        while True:
            y = [k for k in nb.get(x, []) if k not in seen or k == s]
            if not y: p = None; break
            x = y[0]
            if x == s: break
            p.append(x); seen.add(x)
        if p and len(p) > 2: out.append(np.array(p))
    ln = lambda q: np.linalg.norm(np.diff(m.vertices[np.r_[q, q[0]]], axis=0), axis=1).sum(); return sorted(out, key=ln, reverse=True), ln


def one(job):
    d, out = job; key = f'F{int(os.path.basename(d)):05d}_16'
    try:
        ld = lambda n: trimesh.load(f'{d}/{n}.ply', process=False); crown = ld('outer_crown'); crown.merge_vertices(); dent, prep = ld('dentition_mesh'), ld('prep_mesh')
        q = np.fromfile(d + '/input_points.dat', np.float32).reshape(-1, 6); s = np.fromfile(d + '/input_properties.dat', np.int8).reshape(-1, 3).astype(int)
        L, ln = loops(crown)
        if not L: return key, 'no_margin_loop'
        if not 15 < ln(L[0]) < 60: return key, 'margin_length'
        if len(L) > 1 and ln(L[1]) > 3: return key, 'hole_in_crown'
        loop = crown.vertices[L[0]]; gap = np.median(cKDTree(prep.vertices).query(loop)[0])   # the prep mesh is cut a little outside or inside of the margin
        if gap > .7: return key, 'margin_off_prep'
        dent.merge_vertices(); lab = trimesh.graph.connected_component_labels(dent.face_adjacency, node_count=len(dent.faces))
        # Teeth are separate pieces, sometimes fused with a neighbour. Decide the jaw per piece first: where teeth touch, the nearest
        # labelled point can belong to the other jaw. Then split a fused piece by the nearest point of the same jaw (with normals).
        cls, F = s[:, 1] * 3 + s[:, 0] + 1, np.c_[dent.triangles_center, dent.face_normals * 1.5]; Q = np.c_[q[:, :3], q[:, 3:] * 1.5]; ar = dent.area_faces; area = np.bincount(lab, ar)
        lower = np.bincount(lab, ar * (cls[cKDTree(Q).query(F)[1]] >= 3)) / area > .5; up_ = cls < 3; near = np.where(lower[lab], 4, cls[up_][cKDTree(Q[up_]).query(F)[1]])
        V = np.zeros((lab.max() + 1, 6)); np.add.at(V, (lab, near), ar); c = np.where((V.max(1) / area)[lab] > .9, V.argmax(1)[lab], near); ok = (area[lab] > 8) & (np.abs(dent.triangles_center - loop.mean(0)) < SIZE / 2).all(1)
        r = np.vstack([loop, loop[:1]]); w = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]; t = np.linspace(0, w[-1], 400, endpoint=False); o = np.stack([np.interp(t, w, r[:, k]) for k in range(3)], 1).mean(0)
        def take(k):
            m = S3.sub(dent, k & ok)
            if m is not None: m.apply_translation(-o); m.vertices = m.vertices * TURN
            return m
        adj, opp = take((c == 0) | (c == 2)), take(c >= 3)
        if adj is None or adj.area < 25: return key, 'no_adjacent'
        if opp is None or (np.linalg.norm(opp.vertices[:, [0, 2]], axis=1) < 4).sum() < 50: return key, 'no_antagonist_above'
        cv = (crown.vertices - o) * TURN; mar = S3.tube((loop - o) * TURN)
        if (np.abs(cv) > SIZE / 2).any(): return key, 'crown_outside_cube'
        if np.median(cv[:, 1]) > 0 or np.median(opp.vertices[:, 1]) > np.median(cv[:, 1]): return key, 'orientation'
        crown = trimesh.Trimesh(cv, crown.faces, process=False); p = f'{out}/{key}'; os.makedirs(p, exist_ok=True)
        for n, g in dict(crown=crown, adjacent=adj, opposite=opp, margin=mar, adjacent_margin=trimesh.util.concatenate([adj, mar])).items():
            trimesh.Trimesh(g.vertices / SIZE, g.faces, process=False).export(f'{p}/{n}.ply')
        json.dump(dict(key=key, group=key, fdi=16, size_mm=SIZE, adj_area=round(float(adj.area), 1), source='crownfusion', part=d.split('/')[-2], margin_gap=round(float(gap), 3)), open(p + '/meta.json', 'w')); return key, 'ok'
    except Exception as e: return key, 'error_' + type(e).__name__ + ':' + str(e)[:80]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('--src', required=True); A('--out', required=True); A('--limit', type=int, default=0); A('--workers', type=int, default=8); a = ap.parse_args()
    D = sorted(glob.glob(a.src + '/*/[0-9]*')); D = D[:a.limit] if a.limit else D
    with ProcessPoolExecutor(a.workers) as ex: R = list(ex.map(one, [(d, a.out) for d in D], chunksize=8))
    json.dump(dict(R), open(a.out.rstrip('/') + '_report.json', 'w')); print(len(R), collections.Counter(s.split(':')[0] for _, s in R)); print([r for r in R if r[1] != 'ok'][:12])
