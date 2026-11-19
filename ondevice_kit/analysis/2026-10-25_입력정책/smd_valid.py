import sys, glob, os, collections, numpy as np, scipy.io as sio
root=sys.argv[1]
for sub in ["VIS_Onboard","VIS_Onshore"]:
    S=collections.Counter(); cls_tr=collections.Counter(); cls_box=collections.Counter(); cls_vid=collections.defaultdict(set)
    flips=0; late=0; late_cls=collections.Counter(); hs=[]; per_vid=[]
    for f in sorted(glob.glob(f"{root}/{sub}/TrackGT/*.mat")):
        name=os.path.basename(f).replace("_TrackGT.mat","")
        tr=np.atleast_1d(sio.loadmat(f,squeeze_me=True,struct_as_record=False)["Track"])
        nb=0; nt=0
        for t in tr:
            obj=np.atleast_1d(t.Object); bb=np.atleast_2d(t.BB)
            v=(obj>0)&(bb[:,3]>0)
            S["placeholder_frames"]+=int(((obj==0)|(bb[:,3]<=0)).sum() - (obj==-1).sum())
            if not v.any(): continue
            nt+=1; nb+=v.sum()
            types=[str(s).strip() for s,ok in zip(np.atleast_1d(t.ObjectType),v) if ok]
            cc=collections.Counter(types); top=cc.most_common(1)[0][0]
            if len(cc)>1: flips+=1
            cls_tr[top]+=1; cls_vid[top].add(name)
            for k,n in cc.items(): cls_box[k]+=n
            first=np.where(v)[0][0]
            if first>0: late+=1; late_cls[top]+=1
            hs.append(np.median(bb[v,3]))
        per_vid.append((name,nt,nb))
    hs=np.array(hs)
    print(f"\n== {sub}: videos {len(per_vid)}, tracks {sum(p[1] for p in per_vid)}, boxes {sum(p[2] for p in per_vid)}, placeholder slot-frames {S['placeholder_frames']}")
    print(" tracks with class flip:", flips, "| tracks appearing after frame 0:", late, dict(late_cls))
    for k,n in cls_tr.most_common(): print(f"   {k:20s} tracks {n:4d} boxes {cls_box[k]:6d} videos {len(cls_vid[k])}")
    print(" track median h px p10/50/90:", np.percentile(hs,[10,50,90]).round(1), "| <16px", (hs<16).sum(), "| 16-32", ((hs>=16)&(hs<32)).sum())
    if sub=="VIS_Onboard": print(" per video (name, tracks, boxes):", per_vid)
