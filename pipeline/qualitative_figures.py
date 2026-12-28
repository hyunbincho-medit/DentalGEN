"""Server 47, CPU. Qualitative figures of the test meshes for the final report. Cases are picked by CD rank, never by eye.

cases.png     3 best, 3 middle, 3 worst of the final model: truth | generated in three views, signed error
progress.png  the nine cases shown in report 05 (picked by the INITIAL model's rank): truth | initial | final
all.png       every test crown from above, in CD order: truth over generated
bulge.png     crowns whose mesh is open more than 1 mm away from the margin (a clean crown ends at the margin)
"""
import argparse, json, os
import numpy as np
import open3d as o3d
import trimesh
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams['font.family'] = 'Noto Sans CJK JP'; plt.rcParams['axes.unicode_minus'] = False
COL, LIM = np.array([.93, .90, .82]), 1.0
WIDTH = 3600   # px; shown 1800 wide in Confluence
OLD9 = 'C0483_46 C0057_36 C0177_46 C0735_15 C0272_36 C0028_26 C0807_15 C0481_37 C0052_37'.split()


def truth(k): m = trimesh.load(f'{R}/data/scene/{k}/crown.ply', process=False); m.apply_scale(28.0); return m


def scene(m):
    s = o3d.t.geometry.RaycastingScene(); s.add_triangles(o3d.core.Tensor(np.asarray(m.vertices, np.float32)), o3d.core.Tensor(np.asarray(m.faces, np.uint32))); return s


def signed(p, g):
    """Distance from points p to the true surface; + means outside the true crown."""
    q = scene(g).compute_closest_points(o3d.core.Tensor(p.astype(np.float32))); c, f = q['points'].numpy(), q['primitive_ids'].numpy()
    d = p - c; n = g.face_normals[f]; return np.linalg.norm(d, axis=1) * np.sign((d * n).sum(1))


def shot(m, view, up, mid, g=None, half=7.5, px=520):
    """Orthographic picture. view: 'occ' from the occlusal side, 'z' and 'x' from the two sides (occlusal always up)."""
    d = {'occ': [0, -up, 0], 'z': [0, 0, -1], 'x': [-1, 0, 0]}[view]; d = np.array(d, float); v = np.array([0, 0, 1.]) if view == 'occ' else np.array([0, up, 0.]); r = np.cross(d, v)
    a = (np.arange(px) + .5) / px * 2 * half - half; X, Y = np.meshgrid(a, -a); o = mid + X[..., None] * r + Y[..., None] * v - 40 * d
    h = scene(m).cast_rays(o3d.core.Tensor(np.concatenate([o, np.broadcast_to(d, o.shape)], -1).astype(np.float32))); t = h['t_hit'].numpy(); hit = np.isfinite(t); img = np.ones((px, px, 3))
    n = h['primitive_normals'].numpy(); n = np.where(((n * d).sum(-1) > 0)[..., None], -n, n)
    if g is None:
        l = -d + .55 * v - .55 * r; l /= np.linalg.norm(l); img[hit] = (COL * (.18 + .82 * (n @ l).clip(0, 1))[..., None])[hit]
    else: e = signed((o + np.where(hit, t, 0)[..., None] * d)[hit], g); img[hit] = plt.cm.RdBu_r(plt.Normalize(-LIM, LIM)(e))[:, :3]
    return img


def open_mm(k, d):
    """Largest distance from the margin loop to an open edge of the mesh. Uses inputs only, no ground truth."""
    from scipy.spatial import cKDTree
    m = trimesh.load(f'{d}/{k}.ply', process=False); L = np.asarray(trimesh.load(f'{R}/data/scene/{k}/margin.ply', process=False).vertices).reshape(-1, 8, 3).mean(1) * 28
    u, n = np.unique(np.sort(m.edges, 1), axis=0, return_counts=True); b = np.unique(u[n == 1]); return float(cKDTree(L).query(m.vertices[b])[0].max()) if len(b) else 0.


def frame(g): v = g.vertices; up = np.sign(v[np.abs(v[:, 1]).argmax(), 1]); return up, (v.max(0) + v.min(0)) / 2


def job(a):
    k, final, init, full = a; g = truth(k); up, c = frame(g); L = lambda d: trimesh.load(f'{d}/{k}.ply', process=False); f = L(final); o = {'g_occ': shot(g, 'occ', up, c), 'f_occ': shot(f, 'occ', up, c)}
    o['open'], o['open_i'] = open_mm(k, final), open_mm(k, init); full = full or o['open'] > 1; o['outward'] = float(np.mean((g.face_normals * (g.triangles_center - c)).sum(1) > 0))
    if full:
        i = L(init)
        for v in 'zx': o['g_' + v], o['f_' + v], o['i_' + v] = shot(g, v, up, c), shot(f, v, up, c), shot(i, v, up, c)
        o['i_occ'] = shot(i, 'occ', up, c); o['f_err'] = shot(f, 'occ', up, c, g); o['f_errz'] = shot(f, 'z', up, c, g)
    return k, o


def grid(P, rows, cols, names, title, out, bar):
    n, m = len(rows), len(cols); fig, ax = plt.subplots(n, m, figsize=(m * 1.75 + 1.4, n * 1.75 + .7), squeeze=False); fig.subplots_adjust(.085, .01, .915 if bar else .99, 1 - .85 / (n * 1.75 + .7), .03, .03)
    for i, (k, lab) in enumerate(rows):
        for j, c in enumerate(cols):
            x = ax[i, j]; x.imshow(P[k][c]); x.set_xticks([]); x.set_yticks([]); [s.set_visible(False) for s in x.spines.values()]
            if i == 0: x.set_title(names[j], fontsize=10)
        ax[i, 0].set_ylabel(lab, fontsize=9)
    if bar: cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-LIM, LIM), 'RdBu_r'), cax=fig.add_axes([.935, .3, .012, .4])); cb.set_label('mm (+ 정답보다 튀어나옴, − 들어감)', fontsize=9)
    fig.suptitle(title, fontsize=12, y=1 - .12 / (n * 1.75 + .7)); fig.savefig(out, dpi=WIDTH / fig.get_figwidth()); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--final', default=R + '/runs/eval/final_full_test'); ap.add_argument('--init', required=True); ap.add_argument('--out', required=True); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    F, I = (json.load(open(d + '/metrics.json'))['cases'] for d in (a.final, a.init)); assert set(F) == set(I) and len(F) == 71
    print('mean CD initial', np.mean([v['chamfer'] for v in I.values()]).round(4), 'final', np.mean([v['chamfer'] for v in F.values()]).round(4))
    K = sorted(F, key=lambda k: F[k]['chamfer']); n = len(K); pick = [('가장 좋음', K[:3], 1), ('중간', K[n // 2 - 1:n // 2 + 2], n // 2), ('가장 나쁨', K[-3:], n - 2)]; nine = {k for _, ks, _ in pick for k in ks} | set(OLD9)
    with ProcessPoolExecutor(10) as ex: P = dict(ex.map(job, [(k, a.final, a.init, k in nine) for k in K]))
    print('share of true faces pointing outward, min', min(p['outward'] for p in P.values()))
    rows = [(k, f'{s} ({r0 + i}위)\n{k}\nCD {F[k]["chamfer"]:.2f} · HD {F[k]["hausdorff"]:.2f}') for s, ks, r0 in pick for i, k in enumerate(ks)]; print(rows)
    grid(P, rows, ['g_occ', 'f_occ', 'g_z', 'f_z', 'g_x', 'f_x', 'f_err', 'f_errz'], ['정답\n교합면', '생성\n교합면', '정답\n협설 방향', '생성\n협설 방향', '정답\n근원심 방향', '생성\n근원심 방향', '오차\n교합면', '오차\n협설 방향'], '최종 모델, 테스트 71개를 CD 순위로 나눠 고른 9개', a.out + '/cases.png', True)
    rows = [(k, f'{k}\n초기 CD {I[k]["chamfer"]:.2f}\n최종 CD {F[k]["chamfer"]:.2f}') for k in OLD9]
    grid(P, rows, ['g_occ', 'i_occ', 'f_occ', 'g_z', 'i_z', 'f_z'], ['정답\n교합면', '초기 모델\n교합면', '최종 모델\n교합면', '정답\n협설 방향', '초기 모델\n협설 방향', '최종 모델\n협설 방향'], '같은 크라운의 초기 모델과 최종 모델', a.out + '/progress.png', False)
    c = 12; r = -(-n // c); fig, ax = plt.subplots(r, c, figsize=(c * 1.15, r * 2.45)); fig.subplots_adjust(.005, .005, .995, .945, .03, .10)
    for x in ax.flat: x.axis('off')
    for i, k in enumerate(K): x = ax.flat[i]; x.imshow(np.vstack([P[k]['g_occ'], P[k]['f_occ']])); x.set_title(f'{i + 1}. {k}\nCD {F[k]["chamfer"]:.2f}', fontsize=7, pad=2)
    fig.suptitle('테스트 71개 전체, CD가 작은 순서 (각 칸의 위: 정답, 아래: 최종 모델 생성)', fontsize=12); fig.savefig(a.out + '/all.png', dpi=WIDTH / fig.get_figwidth())
    B = sorted([k for k in K if P[k]['open'] > 1], key=lambda k: -P[k]['open']); print('open > 1 mm from the margin: final', len(B), 'initial', sum(p['open_i'] > 1 for p in P.values()), 'largest below', max(p['open'] for p in P.values() if p['open'] <= 1), 'smallest above', P[B[-1]]['open'], B)
    c = 7; r = -(-len(B) // c); fig, ax = plt.subplots(r, c, figsize=(c * 1.6, r * 4.9 + .5), squeeze=False); fig.subplots_adjust(.005, .005, .995, .90, .03, .10); [x.axis('off') for x in ax.flat]
    for i, k in enumerate(B): x = ax.flat[i]; x.imshow(np.vstack([P[k][q] for q in ('g_z', 'f_z', 'f_errz')])); x.set_title(f'{k}\nCD {F[k]["chamfer"]:.2f} · HD {F[k]["hausdorff"]:.2f}', fontsize=9, pad=2)
    fig.suptitle('메시가 마진 밖으로 열린 크라운 (각 칸의 위: 정답, 가운데: 생성, 아래: 오차. 붉을수록 튀어나옴, 진한 붉은색 1 mm 이상)', fontsize=11); fig.savefig(a.out + '/bulge.png', dpi=WIDTH / fig.get_figwidth())
