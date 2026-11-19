import sys, glob, os, numpy as np, scipy.io as sio
root=sys.argv[1]
tot=dict(frames=0, prefix_ok=0, slot_eq_obj=0, cmp=0, steps=0, jumps=0, jumps_rel=0, swaps=0)
for sub in ["VIS_Onboard","VIS_Onshore"]:
  for f in sorted(glob.glob(f"{root}/{sub}/TrackGT/*.mat")):
    name=os.path.basename(f).replace("_TrackGT.mat","")
    tr=np.atleast_1d(sio.loadmat(f,squeeze_me=True,struct_as_record=False)["Track"])
    og=f"{root}/{sub}/ObjectGT/{name}_ObjectGT.mat"
    obj=np.atleast_1d(sio.loadmat(og,squeeze_me=True,struct_as_record=False)["structXML"]) if os.path.exists(og) else None
    n=len(np.atleast_1d(tr[0].Object))
    BB=np.stack([np.atleast_2d(t.BB) for t in tr],1)            # (n, K, 4)
    valid=np.stack([(np.atleast_1d(t.Object)>0)&(np.atleast_2d(t.BB)[:,3]>0) for t in tr],1)
    for i in range(n):
        tot["frames"]+=1
        v=valid[i]; k=v.sum()
        tot["prefix_ok"]+= bool(v[:k].all())
        if obj is not None and i<len(obj):
            ob=np.atleast_2d(np.asarray(obj[i].BB,float))
            if ob.size and ob.shape[0]==k and k>0:
                tot["cmp"]+=1
                tot["slot_eq_obj"]+= bool(np.allclose(ob, BB[i][v], atol=1e-3))
    # center continuity per slot
    c=BB[:,:,:2]+BB[:,:,2:]/2; size=np.maximum(BB[:,:,3],1)
    for j in range(BB.shape[1]):
        vv=valid[1:,j]&valid[:-1,j]
        d=np.linalg.norm(c[1:,j]-c[:-1,j],axis=1)[vv]
        tot["steps"]+=len(d); tot["jumps"]+=(d>100).sum()
        tot["jumps_rel"]+=(d>2*size[1:,j][vv]).sum()
print(tot)
