"""CPU replacement for render_rgbd.py: same cameras, depth and shading, by ray casting (the material is pure emission, so one
primary ray per pixel gives the same picture). Writes the same files as render_rgbd.py. No Blender, no GPU.
Usage: python render/raycast_rgbd.py --scenes data/scene --out data/render [--workers 8] [--limit N]
"""
import argparse, json, math, os, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import cv2
import numpy as np
NEAR, FAR = .3, 2.1; H = math.pi / 2


def pos(az, el): return np.array([math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el)])


def look(p, upv):
    p = np.asarray(p) * 1.2; z = p / np.linalg.norm(p); x = np.cross(upv, z); x /= np.linalg.norm(x); y = np.cross(z, x); R = np.stack([x, y, z]); F = np.diag([1., -1., -1.])
    return np.concatenate([F @ R, (F @ (-R @ p))[:, None]], 1)


def mesh(path):
    """Scene, faces and angle-weighted vertex normals (as Blender's smooth shading)."""
    import open3d as o3d, trimesh
    m = trimesh.load(path, process=False); v, f = np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.uint32); T = v[f].astype(np.float64)
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); fn /= np.linalg.norm(fn, axis=1, keepdims=True) + 1e-20; n = np.zeros((len(v), 3))
    for k in range(3):
        a, b = T[:, (k + 1) % 3] - T[:, k], T[:, (k + 2) % 3] - T[:, k]; w = np.arccos(((a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-20)).clip(-1, 1))
        for c in range(3): n[:, c] += np.bincount(f[:, k], w * fn[:, c], len(v))
    s = o3d.t.geometry.RaycastingScene(nthreads=1); s.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(f)); return s, f, n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-20), fn


def shot(M, E, res, light):
    import open3d as o3d
    s, f, n, fn = M; R, t = E[:, :3], E[:, 3]; v, u = np.mgrid[:res, :res] + .5; F = res * 35 / 32; d = np.stack([(u - res / 2) / F, (v - res / 2) / F, np.ones_like(u)], -1) @ R; o = np.broadcast_to(-R.T @ t, d.shape)
    a = s.cast_rays(o3d.core.Tensor(np.concatenate([o, d], -1).astype(np.float32))); z = a['t_hit'].numpy(); hit = np.isfinite(z); fi = a['primitive_ids'].numpy()[hit]; b = a['primitive_uvs'].numpy()[hit]
    N = (n[f[fi]] * np.stack([1 - b.sum(1), b[:, 0], b[:, 1]], 1)[..., None]).sum(1); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-20
    N *= np.where((fn[fi] * d[hit]).sum(1) > 0, -1, 1)[:, None]      # Blender flips normals on back faces
    lin = np.clip(.15 + .85 * (N @ light + 1) / 2, 0, 1)[:, None] ** 3 * np.array([1., .95, .84]); c = np.where(lin <= .0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - .055)
    rgb = np.zeros((res, res, 3), np.uint8); rgb[hit] = (c * 255).round().clip(0, 255); dep = np.ones((res, res), np.float32); dep[hit] = ((z[hit] - NEAR) / (FAR - NEAR)).clip(0, 1); return rgb, dep


def write(stem, rgb, dep):
    import OpenEXR, Imath
    cv2.imwrite(stem + '_rgb.png', rgb[..., ::-1]); h = OpenEXR.Header(dep.shape[1], dep.shape[0]); h['channels'] = {'R': Imath.Channel(Imath.PixelType(Imath.PixelType.FLOAT))}
    f = OpenEXR.OutputFile(stem + '_depth_0001.exr', h); f.writePixels({'R': dep.astype(np.float32).tobytes()}); f.close()


def one(job):
    sc, out = job
    if os.path.exists(out + '/cam.json'): return 0
    os.makedirs(out, exist_ok=True); fdi = json.load(open(sc + '/meta.json'))['fdi']; up = 1 if fdi // 10 in (3, 4) else -1
    occ = pos(H, up * H); sur = [pos(j / 6 * 2 * math.pi, up * 2 * math.pi / 9) for j in range(6)]; E = {'0': look(occ, (0, 0, 1))}; E.update({str(j): look(p, (0, up, 0)) for j, p in enumerate(sur, 1)})
    for name in ('crown', 'adjacent_margin', 'opposite', 'adjacent', 'margin'):
        M = mesh(f'{sc}/{name}.ply'); L = np.array([0, -up if name == 'opposite' else up, 0.])
        if name in ('crown', 'adjacent_margin'): write(f'{out}/{name}_0', *shot(M, E['0'], 512, L))
        if name == 'opposite': write(f'{out}/{name}_0', *shot(M, look(-occ, (0, 0, 1)), 512, L))
        if name in ('crown', 'adjacent', 'margin'): [write(f'{out}/{name}_{j}', *shot(M, E[str(j)], 128, L)) for j in range(1, 7)]
    json.dump(dict(E={k: v.tolist() for k, v in E.items()}, f_over_w=35 / 32, near=NEAR, far=FAR), open(out + '/cam.json', 'w')); return 1


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); A = ap.add_argument; A('--scenes', required=True); A('--out', required=True); A('--limit', type=int, default=0); A('--workers', type=int, default=8); a = ap.parse_args()
    S = sorted(d for d in os.listdir(a.scenes) if os.path.exists(f'{a.scenes}/{d}/meta.json')); S = S[:a.limit] if a.limit else S; t = time.time(); n = 0
    with ProcessPoolExecutor(a.workers, multiprocessing.get_context('spawn')) as ex:
        for i, r in enumerate(ex.map(one, [(f'{a.scenes}/{s}', f'{a.out}/{s}') for s in S], chunksize=4), 1):
            n += r
            if i % 200 == 0: print(i, len(S), round((time.time() - t) / i, 3), 's/case', flush=True)
    print('rendered', n, 'of', len(S), round(time.time() - t), 's')
