"""Recover the margin of a closed crown mesh without CAD metadata.

Seeds: intaglio = close to the prepared-jaw scan with opposing normals; outer = close to the crown's convex hull and away
from the intaglio. A minimum cut on the face graph separates them; edges are cheap to cut where the surface folds, so the
cut settles on the margin ridge.
Validation:  python pipeline/margin_extract.py --validate 120   (original data with known ExoCAD margins)
"""
import argparse, glob, json, os, random, time
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow
from scipy.spatial import cKDTree


def split_crown(crown, jaw, near=0.35):
    """Return (outer shell, info) or (None, reason)."""
    c, n = crown.triangles_center, crown.face_normals; nf = len(c)
    lo, hi = crown.bounds; k = ((jaw.triangles_center > lo - 2) & (jaw.triangles_center < hi + 2)).all(1)
    if k.sum() < 200: return None, 'no_scan_near_crown'
    d, i = cKDTree(jaw.triangles_center[k]).query(c); dot = (n * jaw.face_normals[k][i]).sum(1)
    hull = crown.convex_hull; hp = trimesh.sample.sample_surface(hull, 60000, seed=0)[0]; dh = cKDTree(hp).query(c)[0]
    inner = (d < near) & (dot < -0.6) & (dh > 0.6)
    if crown.area_faces[inner].sum() < 0.08 * crown.area: return None, 'no_intaglio_contact'
    di = cKDTree(c[inner]).query(c)[0]; outer = (dh < 0.25) & (di > 1.2) & ~inner
    if crown.area_faces[outer].sum() < 0.1 * crown.area: return None, 'no_outer_seed'
    a, ang = crown.face_adjacency, crown.face_adjacency_angles
    e = crown.face_adjacency_edges; ln = np.linalg.norm(crown.vertices[e[:, 0]] - crown.vertices[e[:, 1]], axis=1)
    conv = crown.face_adjacency_convex; w = ln * np.where(conv, np.exp(-(ang / 0.35) ** 1.0), 1.0) + 1e-4 * ln
    cap = np.maximum(1, w * 2e4).astype(np.int32); S, T, big = nf, nf + 1, 2 ** 28; si, so = np.where(inner)[0], np.where(outer)[0]
    r = np.r_[a[:, 0], a[:, 1], np.full(len(si), S), so]; q = np.r_[a[:, 1], a[:, 0], si, np.full(len(so), T)]
    G = coo_matrix((np.r_[cap, cap, np.full(len(si) + len(so), big, np.int32)], (r, q)), (nf + 2, nf + 2)).tocsr().astype(np.int32)
    res = G - maximum_flow(G, S, T).flow; res.data[res.data < 0] = 0; res.eliminate_zeros()
    side = np.zeros(nf + 2, bool); side[breadth_first_order(res, S, return_predecessors=False)] = True; keep = ~side[:nf]
    m = keep[a].all(1); _, lab = connected_components(coo_matrix((np.ones(m.sum()), a[m].T), (nf, nf)), directed=False)
    ar = np.bincount(lab, crown.area_faces * keep); keep &= lab == ar.argmax()
    f = crown.area_faces[keep].sum() / crown.area
    if not 0.4 < f < 0.9: return None, 'bad_area_ratio'
    return crown.submesh([np.where(keep)[0]], append=True, repair=False), dict(area_ratio=round(float(f), 3))


def _val(p):
    import importlib.util as u; s = u.spec_from_file_location('a', os.path.join(os.path.dirname(os.path.abspath(__file__)), '01_anonymize.py')); A = u.module_from_spec(s); s.loader.exec_module(A)
    d = os.path.dirname(p); L = lambda n: trimesh.load(f'{d}/{n}.ply', process=False); t = time.time()
    try:
        o, i = split_crown(L('crown_full'), L('jaw_prep'))
        if o is None: return p, i, None
        loop, _ = A.boundary_loop(o); g = np.load(d + '/margin.npy')
        up = lambda x: np.vstack([x + f * (np.roll(x, -1, 0) - x) for f in (0, .25, .5, .75)])
        e = np.r_[cKDTree(up(g)).query(loop)[0], cKDTree(up(loop)).query(g)[0]]
        return p, 'ok', (float(np.median(e)), float(np.percentile(e, 95)), float(e.max()), time.time() - t)
    except Exception as x: return p, 'error_' + type(x).__name__ + str(x)[:60], None


if __name__ == '__main__':
    import collections; from concurrent.futures import ProcessPoolExecutor
    ap = argparse.ArgumentParser(); ap.add_argument('--validate', type=int, default=120); ap.add_argument('--workers', type=int, default=5); a = ap.parse_args()
    P = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data/anon/C*/*/meta.json'))); random.Random(0).shuffle(P)
    with ProcessPoolExecutor(a.workers) as ex: R = list(ex.map(_val, P[:a.validate]))
    print(collections.Counter(r[1] for r in R)); E = np.array([r[2] for r in R if r[2]])
    for n, j in (('median', 0), ('p95', 1), ('max', 2), ('sec', 3)): print(f'{n:7s} error mm: 50%={np.percentile(E[:,j],50):.3f} 80%={np.percentile(E[:,j],80):.3f} 90%={np.percentile(E[:,j],90):.3f} 95%={np.percentile(E[:,j],95):.3f}')
    print('cases with median<=0.1:', (E[:, 0] <= .1).mean().round(3), ' and p95<=0.3:', ((E[:, 0] <= .1) & (E[:, 1] <= .3)).mean().round(3))
    print('worst', [(os.path.relpath(os.path.dirname(r[0]), os.path.dirname(P[0]) + '/../..'), [round(x, 2) for x in r[2][:3]]) for r in sorted([r for r in R if r[2]], key=lambda r: -r[2][1])[:6]])
