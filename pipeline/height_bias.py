# Server 47: height_bias.py <run in runs/eval> ... Signed height difference in mm (pred - gt, + = pred taller) of the occlusal 40% of the crown, by vertical rays.
import sys,glob,os,json,numpy as np,open3d as o3d,trimesh
o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
def top(m,o,up):
    s=o3d.t.geometry.RaycastingScene(); s.add_triangles(np.asarray(m.vertices,np.float32),np.asarray(m.faces,np.uint32))
    r=np.concatenate([np.stack([o[:,0],np.full(len(o),40.*up),o[:,1]],1),np.tile([0,-up,0],(len(o),1))],1).astype(np.float32)
    return 40.-s.cast_rays(o3d.core.Tensor(r))['t_hit'].numpy()
for run in sys.argv[1:]:
    R=[]
    for f in sorted(glob.glob(f'runs/eval/{run}/*.ply')):
        k=os.path.basename(f)[:-4]; g=trimesh.load(f"data/scene/{k}/crown.ply",process=False); g.apply_scale(28.0)  # to mm
        p=trimesh.load(f,process=False)
        up=np.sign(g.vertices[np.abs(g.vertices[:,1]).argmax(),1]); b=g.bounds; x,z=np.meshgrid(np.linspace(b[0,0],b[1,0],60),np.linspace(b[0,2],b[1,2],60)); o=np.stack([x.ravel(),z.ravel()],1)
        a,c=top(g,o,up),top(p,o,up); h=g.vertices[:,1]*up; m=np.isfinite(a)&np.isfinite(c)&(a>np.percentile(h,60)); d=(c-a)[m]; R.append((np.median(d),np.abs(d).mean(),np.abs(d-np.median(d)).mean(),int(k[-2:])))
    R=np.array(R); print(run,'n',len(R),'mean signed',R[:,0].mean().round(3),'sd',R[:,0].std().round(3),'|err|',R[:,1].mean().round(3),'shape err',R[:,2].mean().round(3),'lower than gt',int((R[:,0]<0).sum()),'upper jaw',R[R[:,3]<30,0].mean().round(3),'lower jaw',R[R[:,3]>=30,0].mean().round(3))
