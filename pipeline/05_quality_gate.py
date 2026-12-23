"""HOST. Checks on data/anon that 01_anonymize.py misses -> data/exclude.json {id/fdi: reason}. 03_scene.py skips these.

bad_loop       margin loop branches, is open, or is much shorter than the real boundary of the outer shell
side_mismatch  the teeth in front of the crown lie on the distal side: tooth number and scan disagree
no_side_info   no labelled neighbour decides the side (kept, listed for the visual check)
"""
import collections, glob, json, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import trimesh
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


def check(p):
    d = os.path.dirname(p); key = '/'.join(d.split('/')[-2:]); fdi = int(d.split('/')[-1]); mt = json.load(open(d + '/meta.json'))
    try:
        m = trimesh.load(d + '/crown_outer.ply', process=False); e = np.sort(m.edges, axis=1); u, n = np.unique(e, axis=0, return_counts=True); b = u[n == 1]
        total = float(np.linalg.norm(m.vertices[b[:, 0]] - m.vertices[b[:, 1]], axis=1).sum()); loop = np.load(d + '/margin.npy'); s = np.linalg.norm(loop - np.roll(loop, -1, 0), axis=1)
        gap = float(np.linalg.norm(loop[0] - loop[-1])); ratio = float(s.sum() / total); why = None
        if (np.bincount(b.ravel())[np.unique(b)] != 2).any() and ratio < .95 or gap > 1.0 or ratio < .9 or mt.get('loop_dev95', 0) > .3: why = 'bad_loop'
        lab = np.load(p)['jaw_prep'].astype(int); v = np.asarray(trimesh.load(d + '/jaw_prep.ply', process=False).vertices)
        C = {t: v[lab == t].mean(0) for t in np.unique(lab[lab > 0]) if (lab == t).sum() > 100}
        # mesial is +x for quadrants 1 and 4, -x for 2 and 3. Front teeth are always mesial; tooth order near the crown backs it up.
        sg = 1 if fdi // 10 in (1, 4) else -1; front = [C[t][0] * sg for t in C if t % 10 <= 3]; sc = 0.0
        if front: sc += 2 * np.tanh(np.mean(front) / 5)
        near = [t for t in C if np.linalg.norm(C[t][[0, 2]]) < 28 and abs(C[t][0]) > 3]
        for i, a in enumerate(near):
            for c in near[i + 1:]:
                if a // 10 == c // 10 and a != c: sc += .5 * np.sign((C[c][0] - C[a][0]) * sg * (a % 10 - c % 10))
        ext = (np.percentile(v[lab > 0][:, 0] * sg, 99), -np.percentile(v[lab > 0][:, 0] * sg, 1)) if (lab > 0).any() else (0, 0)   # mesial / distal reach
        if fdi % 10 == 7: sc += np.tanh((ext[0] - ext[1]) / 5)
        if why is None and sc < -.4: why = 'side_mismatch'
        return key, why, round(float(sc), 2), round(ratio, 3), round(gap, 2), len(front)
    except Exception as ex: return key, 'error_' + type(ex).__name__, 0, 0, 0, 0


if __name__ == '__main__':
    P = sorted(glob.glob(ROOT + '/anon/C*/*/seg.npz'))
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(check, P, chunksize=4))
    man = os.path.join(ROOT, 'exclude_manual.json'); X = {r[0]: r[1] for r in R if r[1]}; X.update(json.load(open(man)) if os.path.exists(man) else {})
    json.dump(X, open(ROOT + '/exclude.json', 'w'), indent=0, sort_keys=True); json.dump(R, open(ROOT + '/quality_gate.json', 'w'))
    print(len(R), collections.Counter(r[1] for r in R)); print('excluded', [(r[0], r[1], *r[2:]) for r in R if r[1]]); print('weak side evidence', [(r[0], r[2]) for r in R if not r[1] and r[2] < .4])
