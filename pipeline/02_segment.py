"""HOST ONLY. Per-vertex tooth labels for the pseudonymised jaws (in-house teethseg3d).

Run with the teethseg venv. Labels are used to separate teeth from gingiva; the FDI value itself is not trusted
(it is often off by one at the prepared tooth), so the target tooth is removed geometrically in 03_scene.py.
"""
import argparse, contextlib, glob, io, json, logging, os, sys, time
import numpy as np
import trimesh

R = '/mnt/d/repo_AI/ai-modules'
sys.path[:0] = [R, R + '/modules/teethseg3d']
logging.disable(logging.WARNING)
with contextlib.redirect_stdout(io.StringIO()):
    from modules.teethseg3d import predict_main

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--root', default='data/anon'); a = ap.parse_args()
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), a.root)
    dirs = sorted(os.path.dirname(p) for p in glob.glob(root + '/C*/*/meta.json'))
    dirs = dirs[:a.limit] if a.limit else dirs
    t0, fail, done = time.time(), [], 0
    for i, d in enumerate(dirs):
        out = os.path.join(d, 'seg.npz')
        newest = max(os.path.getmtime(os.path.join(d, r + '.ply')) for r in ('jaw_prep', 'jaw_opposite'))
        if os.path.exists(out) and os.path.getmtime(out) > newest: continue
        upper, res = os.path.basename(d)[0] in '12', {}
        for role in ('jaw_prep', 'jaw_opposite'):
            pose = 'upper' if upper == (role == 'jaw_prep') else 'lower'
            m = trimesh.load(os.path.join(d, role + '.ply'), process=False)
            for deg in (0, 4, -4, 9, -9, 15):   # clustering inside the network fails on some scans; a small turn fixes most
                q = np.radians(deg); T = np.array([[np.cos(q), 0, np.sin(q)], [0, 1, 0], [-np.sin(q), 0, np.cos(q)]])
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        r = predict_main.predictor.predict_teeth_segment_3d(
                            (np.asarray(m.vertices, np.float64) @ T.T, np.asarray(m.faces, np.int64)), pose, used_post_process_fdi=False)
                    res[role] = np.asarray(r.fdi_per_vertex).astype(np.uint8); break
                except Exception as e: err = type(e).__name__
            if role not in res: fail.append((os.path.relpath(d, root), role, err)); break
        if len(res) == 2: np.savez_compressed(out, **res); done += 1
        if (i + 1) % 50 == 0: print(f'{i+1}/{len(dirs)} {time.time()-t0:.0f}s fail={len(fail)}', flush=True)
    print('done', done, 'of', len(dirs), 'failures', fail)
