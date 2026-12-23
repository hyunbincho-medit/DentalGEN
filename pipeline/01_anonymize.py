"""HOST ONLY. ExoCAD case folders -> pseudonymised, oriented meshes in data/anon/Cxxxx/.

Canonical frame (mm, origin = margin centroid): lower teeth occlude towards +y, upper towards -y, +z = buccal.
Exports geometry and numbers only. The name mapping stays in ~/.dentalgen_private/ and must never leave this machine.
"""
import argparse, collections, csv, json, os, random, re, sys
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = '/mnt/d/repo_AI/crownDesign_ver3/data/ExoCAD/'
SETS = ['RAW_DATA_260506/annotation_260518', 'RAW_DATA_250905/annotation_260518',
        'RAW_DATA_250905/annotation_260515', 'RAW_DATA_250905/annotation']  # first wins on duplicates
OUT, PRIV = os.path.join(REPO, 'data/anon'), os.path.expanduser('~/.dentalgen_private')
MAX_CROWN, MAX_JAW = 0.15, 0.25  # mm, margin residual gates


def mat(e):
    return np.array([[float(e.find(f'_{i}{j}').text) for j in range(4)] for i in range(4)]).T


def vec(e):
    return np.array([float(e.findtext(k)) for k in 'xyz'])


def info(folder):
    f = [x for x in os.listdir(folder) if x.lower().endswith('.constructioninfo')]
    return ET.parse(os.path.join(folder, f[0])).getroot() if f else None


def build_mapping():
    path = os.path.join(PRIV, 'mapping.csv')
    if os.path.exists(path):
        return [r for r in csv.DictReader(open(path, encoding='utf-8')) if r['set'] in SETS]
    if os.path.isdir(OUT) and any(d.startswith('C') for d in os.listdir(OUT)):
        raise SystemExit('mapping.csv is missing but data/anon has cases: new IDs would mix patients')
    seen, rows = set(), []
    for s in SETS:
        for d in sorted(x.name for x in os.scandir(RAW + s) if x.is_dir()):
            if d not in seen:
                seen.add(d); rows.append(dict(set=s, folder=d))
    # Same patient -> same group (keeps train/val/test disjoint): identical name part, or same practice+patient id.
    parent = {}
    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a: a = parent[a]
        return a
    for i, r in enumerate(rows):
        keys = ['n:' + re.sub(r'^[\d\-_. ]+|[\d\-_. ]+$', '', r['folder'])]
        try: x = info(os.path.join(RAW, r['set'], r['folder']))
        except Exception: x = None   # the message would contain the folder name
        if x is not None and x.findtext('PatientId') and x.findtext('PracticeId'):
            keys.append(f"p:{x.findtext('PracticeId')}:{x.findtext('PatientId')}")
        for k in keys: parent[find(k)] = find(f'i:{i}')
    random.SystemRandom().shuffle(order := list(range(len(rows))))
    gid = {}
    for n, i in enumerate(order, 1):
        rows[i]['id'] = f'C{n:04d}'; rows[i]['group'] = gid.setdefault(find(f'i:{i}'), f'G{len(gid)+1:04d}')
    rows.sort(key=lambda r: r['id'])
    with open(os.open(path + '.tmp', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, ['id', 'group', 'set', 'folder']); w.writeheader(); w.writerows(rows)
    os.replace(path + '.tmp', path)
    return rows


def load(p):
    m = trimesh.load(p, process=False, force='mesh')
    m = trimesh.Trimesh(np.asarray(m.vertices), np.asarray(m.faces), process=False)
    m.merge_vertices(digits_vertex=4)
    m.update_faces(m.nondegenerate_faces()); m.remove_unreferenced_vertices()
    return m


def outer_shell(crown, margin):
    """Cut the closed crown along the margin loop; return the outer (non-intaglio) side."""
    d, idx = cKDTree(crown.vertices).query(margin)
    if (d < 0.1).mean() < 0.8: return None, 'margin_off_crown'
    idx = idx[d < 0.1]  # drops stray margin points
    idx = idx[np.r_[True, idx[1:] != idx[:-1]]]
    e = crown.edges_unique; w = crown.edges_unique_length; n = len(crown.vertices)
    g = coo_matrix((np.r_[w, w], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr()
    cut = set()
    for a, b in zip(idx, np.roll(idx, -1)):
        if a == b: continue
        dist, pred = dijkstra(g, indices=a, limit=3.0, return_predecessors=True)
        if not np.isfinite(dist[b]): return None, 'loop_gap'
        while b != a:
            cut.add(tuple(sorted((int(b), int(pred[b]))))); b = pred[b]
    keep = np.array([tuple(sorted(x)) not in cut for x in crown.face_adjacency_edges.tolist()])
    adj = crown.face_adjacency[keep]; nf = len(crown.faces)
    _, lab = connected_components(coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), (nf, nf)), directed=False)
    area = np.bincount(lab, crown.area_faces); top = np.argsort(area)[::-1][:2]
    if len(top) < 2 or area[top[1]] < 0.15 * area.sum(): return None, 'not_separated'
    parts = [crown.submesh([np.where(lab == t)[0]], append=True, repair=False) for t in top]
    # The outer surface is the one reaching furthest occlusally and with the larger area.
    parts.sort(key=lambda m: m.area, reverse=True)
    return parts[0], 'ok'


def boundary_loop(shell):
    """Longest closed boundary loop of the outer shell, ordered. This is the margin used downstream."""
    e = np.sort(shell.edges, axis=1); u, n = np.unique(e, axis=0, return_counts=True); b = u[n == 1]
    nb = collections.defaultdict(list)
    for i, j in b: nb[int(i)].append(int(j)); nb[int(j)].append(int(i))
    left, best, best_len = set(nb), None, 0.0
    while left:
        s = cur = next(iter(left)); prev, loop = None, []
        while cur in left:
            left.discard(cur); loop.append(cur)
            nxt = [k for k in nb[cur] if k != prev and k in left]
            prev, cur = cur, (nxt[0] if nxt else s)
        v = shell.vertices[loop]; length = float(np.linalg.norm(v - np.roll(v, -1, 0), axis=1).sum())
        if length > best_len: best, best_len = v, length
    return best, best_len


def process(row):
    src = os.path.join(RAW, row['set'], row['folder']); dst = os.path.join(OUT, row['id'])
    res = dict(id=row['id'], group=row['group'], teeth=[], reject=[])
    try:
        root = info(src)
        if root is None: res['reject'].append('no_constructioninfo'); return res
        files = os.listdir(src); mesh = [f for f in files if f.lower().endswith(('.stl', '.ply'))]
        crowns = [f for f in mesh if 'crown' in f.lower() and 'cad' in f.lower() and f.lower().endswith('.stl')]
        jaws = [f for f in mesh if not re.search('crown|cad|inlay|anatomic|waxup|bridge', f.lower())]
        Mi = np.linalg.inv(mat(root.find('MatrixToScanDataFiles')))
        J = [load(os.path.join(src, f)) for f in jaws]; JT = [cKDTree(j.vertices) for j in J]
        CR = None
        for t in root.find('Teeth'):
            fdi = int(t.findtext('Number')); typ = t.findtext('ReconstructionType'); mg = t.find('Margin')
            if mg is None or len(mg) < 10: continue
            if typ != 'AnatomicCrown': res['reject'].append(f'type_{typ}'); continue
            S = Mi @ np.linalg.inv(mat(t.find('ZRotationMatrix')))
            m = trimesh.transform_points(np.array([vec(v) for v in mg]), S)
            if CR is None: CR = [load(os.path.join(src, f)) for f in crowns]
            if not CR: res['reject'].append('no_crown_file'); continue
            rc = [float(np.median(cKDTree(c.vertices).query(m)[0])) for c in CR]; ci = int(np.argmin(rc))
            rj = [float(np.median(k.query(m)[0])) for k in JT]
            if rc[ci] > MAX_CROWN: res['reject'].append('crown_mismatch'); continue
            if len(rj) < 2: res['reject'].append('missing_jaw'); continue
            ji = int(np.argmin(rj))
            if rj[ji] > MAX_JAW: res['reject'].append('jaw_mismatch'); continue
            opp = J[1 - ji] if len(J) == 2 else J[max((k for k in range(len(J)) if k != ji), key=lambda k: rj[k])]
            shell, why = outer_shell(CR[ci], m)
            if shell is None: res['reject'].append(why); continue
            loop, loop_len = boundary_loop(shell)
            if loop is None or not 12 < loop_len < 60: res['reject'].append('bad_loop'); continue
            loop_dev = float(np.percentile(cKDTree(loop).query(m)[0], 95))
            occ, buc = S[:3, :3] @ vec(t.find('Axis')), S[:3, :3] @ vec(t.find('AxisBuccal'))
            occ /= np.linalg.norm(occ)
            flip = float((CR[ci].vertices.mean(0) - m.mean(0)) @ occ) < 0
            if flip: occ = -occ
            y = occ if fdi // 10 in (3, 4) else -occ
            z = buc - (buc @ y) * y; z /= np.linalg.norm(z); x = np.cross(y, z)
            T = np.eye(4); T[:3, :3] = np.stack([x, y, z]); T[:3, 3] = -T[:3, :3] @ loop.mean(0)
            o = os.path.join(dst, str(fdi)); os.makedirs(o, exist_ok=True)
            for name, g in (('crown_outer', shell), ('crown_full', CR[ci]), ('jaw_prep', J[ji]), ('jaw_opposite', opp)):
                g = g.copy(); g.apply_transform(T); g.visual = trimesh.visual.ColorVisuals(); g.metadata.clear()
                g.export(os.path.join(o, name + '.ply'))
            np.save(os.path.join(o, 'margin.npy'), trimesh.transform_points(loop, T).astype(np.float32))
            info_ = dict(id=row['id'], group=row['group'], fdi=fdi, crown_residual=round(rc[ci], 4), jaw_residual=round(rj[ji], 4),
                         axis_flipped=flip, loop_dev95=round(loop_dev, 3), loop_len=round(loop_len, 1),
                         jaw_centroid_z=round(float((J[ji].vertices.mean(0) - loop.mean(0)) @ z), 2), n_jaw_files=len(J), outer_area=round(float(shell.area), 1),
                         full_area=round(float(CR[ci].area), 1), outer_ext=np.round(shell.extents, 2).tolist())
            json.dump(info_, open(os.path.join(o, 'meta.json'), 'w')); res['teeth'].append(info_)
        if not res['teeth'] and not res['reject']: res['reject'].append('no_margin')
    except Exception as ex:
        res['reject'].append('error_' + type(ex).__name__)  # message may contain a path: never print it
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--start', type=int, default=0); ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--workers', type=int, default=5)
    a = ap.parse_args(); rows = build_mapping()
    print('cases', len(rows), 'groups', len({r['group'] for r in rows}), 'largest groups',
          [n for _, n in collections.Counter(r['group'] for r in rows).most_common(5)])
    with ProcessPoolExecutor(a.workers) as ex: R = list(ex.map(process, rows[a.start:a.start + a.n]))
    os.makedirs(OUT, exist_ok=True)
    json.dump(R, open(os.path.join(OUT, f'report_{a.start:04d}_{a.n}.json'), 'w'))
    for r in R if len(R) <= 30 else []:
        print(r['id'], [(t['fdi'], t['crown_residual'], t['jaw_residual'], t['outer_area'], t['full_area']) for t in r['teeth']], r['reject'])
    print('usable', sum(bool(r['teeth']) for r in R), '/', len(R), collections.Counter(x for r in R for x in r['reject']))
    T = [t for r in R for t in r['teeth']]
    print('teeth', len(T), 'flipped', sum(t['axis_flipped'] for t in T), 'buccal sign suspicious', sum(t['jaw_centroid_z'] > 0 for t in T),
          'loop_dev95>0.3mm', sum(t['loop_dev95'] > .3 for t in T))
