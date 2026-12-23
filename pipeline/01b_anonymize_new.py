"""HOST ONLY. Additional cases without CAD metadata -> the same data/anon layout as 01_anonymize.py.

Stage 1 (system python):   01b_anonymize_new.py            writes pose-free meshes to data/anon_raw/
Stage 2 (teethseg venv):   02_segment.py --root data/anon_raw
Stage 3 (system python):   01b_anonymize_new.py --finish   margin + axes from geometry, exports to data/anon/
"""
import argparse, collections, csv, glob, importlib.util, json, os, random, re, shutil
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from margin_extract import split_crown
from pose_extract import pose

H = os.path.dirname(os.path.abspath(__file__)); _s = importlib.util.spec_from_file_location('anon', H + '/01_anonymize.py'); A = importlib.util.module_from_spec(_s); _s.loader.exec_module(A)
SET = 'heoyena/annotation_260829-260910'; RAWOUT = os.path.join(A.REPO, 'data/anon_raw')


def mapping():
    path = os.path.join(A.PRIV, 'mapping.csv'); rows = list(csv.DictReader(open(path, encoding='utf-8')))
    if not any(r['set'] == SET for r in rows):
        ds = sorted(d.name for d in os.scandir(A.RAW + SET) if d.is_dir()); random.SystemRandom().shuffle(ds); g = {}
        ng = max(int(r['group'][1:]) for r in rows); n0 = max(int(r['id'][1:]) for r in rows)
        for i, d in enumerate(ds, 1):   # last "_" field is the tooth list; the rest identifies the patient
            k = re.sub(r'_[^_]*$', '', d).strip().lower(); g.setdefault(k, f'G{ng + len(g) + 1:04d}')
            rows.append(dict(id=f'C{n0 + i:04d}', group=g[k], set=SET, folder=d))
        with open(path, 'w', newline='', encoding='utf-8') as f: w = csv.DictWriter(f, ['id', 'group', 'set', 'folder']); w.writeheader(); w.writerows(rows)
    return [r for r in rows if r['set'] == SET]


def stage1(r):
    src = os.path.join(A.RAW, SET, r['folder']); fs = os.listdir(src); out = []
    try:
        jaw = {k: next((f for f in fs if t in f.lower() and f.lower().endswith('.ply')), None) for k, t in (('L', 'madib'), ('U', 'maxil'))}
        cr = collections.defaultdict(list); [cr[int(m[1])].append(f) for f in fs if f.lower().endswith('.stl') for m in [re.search(r'tooth_?\s*([1-4][1-8])', f.lower())] if m]
        J = {k: A.load(os.path.join(src, f)) for k, f in jaw.items() if f}
        for fdi, files in cr.items():
            if len(files) > 1: out.append((r['id'], fdi, 'several_versions'))
            f = max(files, key=lambda f: os.path.getmtime(os.path.join(src, f))); own = 'U' if fdi // 10 in (1, 2) else 'L'
            if len(J) < 2: out.append((r['id'], fdi, 'missing_jaw')); continue
            d = os.path.join(RAWOUT, r['id'], str(fdi)); os.makedirs(d, exist_ok=True)
            for n, m in (('crown_full', A.load(os.path.join(src, f))), ('jaw_prep', J[own]), ('jaw_opposite', J['L' if own == 'U' else 'U'])):
                trimesh.Trimesh(m.vertices, m.faces, process=False).export(f'{d}/{n}.ply')
            json.dump(dict(id=r['id'], group=r['group'], fdi=fdi, source='extracted'), open(d + '/meta.json', 'w')); out.append((r['id'], fdi, 'ok'))
    except Exception as e: out.append((r['id'], 0, 'error_' + type(e).__name__))
    return out


def finish(meta):
    d = os.path.dirname(meta); mt = json.load(open(meta)); key = f"{mt['id']}/{mt['fdi']}"; L = lambda n: trimesh.load(f'{d}/{n}.ply', process=False)
    try:
        crown, jaw, opp = L('crown_full'), L('jaw_prep'), L('jaw_opposite'); lab = np.load(d + '/seg.npz')['jaw_prep']
        shell, info = split_crown(crown, jaw)
        if shell is None: return key, info
        loop, ll = A.boundary_loop(shell)
        if loop is None or not 12 < ll < 60: return key, 'bad_loop'
        fit = float(np.median(cKDTree(jaw.vertices).query(loop)[0])); o = loop.mean(0)
        if fit > 0.35: return key, 'margin_off_scan'
        p = pose(shell, jaw, lab, mt['fdi'], o, crown=crown)
        if p is None: return key, 'no_pose'
        occ, buc = p[:2]
        if (crown.vertices.mean(0) - o) @ occ < 0: return key, 'axis_sign'
        y = occ if mt['fdi'] // 10 in (3, 4) else -occ; z = buc; x = np.cross(y, z); T = np.eye(4); T[:3, :3] = np.stack([x, y, z]); T[:3, 3] = -T[:3, :3] @ o
        out = os.path.join(A.OUT, key); os.makedirs(out, exist_ok=True)
        for n, g in (('crown_outer', shell), ('crown_full', crown), ('jaw_prep', jaw), ('jaw_opposite', opp)):
            g = trimesh.Trimesh(g.vertices, g.faces, process=False); g.apply_transform(T); g.export(f'{out}/{n}.ply')
        np.save(out + '/margin.npy', trimesh.transform_points(loop, T).astype(np.float32))
        json.dump(dict(mt, margin_fit=round(fit, 3), loop_len=round(ll, 1), **info), open(out + '/meta.json', 'w')); shutil.copy(d + '/seg.npz', out + '/seg.npz')
        return key, 'ok'
    except Exception as e: return key, 'error_' + type(e).__name__ + ':' + str(e)[:60]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--finish', action='store_true'); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as ex:
        R = list(ex.map(finish, sorted(glob.glob(RAWOUT + '/*/*/meta.json')))) if a.finish else [('/'.join(map(str, x[:2])), x[2]) for r in ex.map(stage1, mapping()) for x in r]
    print(len(R), collections.Counter(s.split(':')[0] for _, s in R)); print([r for r in R if r[1] != 'ok'][:40])
    json.dump(R, open(os.path.join(A.REPO, 'data', f"new_{'finish' if a.finish else 'stage1'}.json"), 'w'))
