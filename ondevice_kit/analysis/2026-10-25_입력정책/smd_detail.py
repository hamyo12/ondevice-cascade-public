import sys, glob, os, collections, numpy as np, scipy.io as sio
root=sys.argv[1]
def load(sub,name):
    return np.atleast_1d(sio.loadmat(f"{root}/{sub}/TrackGT/{name}_TrackGT.mat",squeeze_me=True,struct_as_record=False)["Track"])
print("== onboard per track")
for f in sorted(glob.glob(f"{root}/VIS_Onboard/TrackGT/*.mat")):
    name=os.path.basename(f).replace("_TrackGT.mat","")
    for i,t in enumerate(load("VIS_Onboard",name)):
        obj=np.atleast_1d(t.Object); v=obj!=-1; bb=np.atleast_2d(t.BB)
        fr=np.where(v)[0]
        print(name,i,"frames",v.sum(),"span",(fr.min(),fr.max()) if len(fr) else None,
              "type",collections.Counter(str(s).strip() for s,ok in zip(np.atleast_1d(t.ObjectType),v) if ok).most_common(2),
              "motion",collections.Counter(str(s).strip() for s,ok in zip(np.atleast_1d(t.MotionType),v) if ok).most_common(2),
              "h",np.round(np.percentile(bb[v,3],[0,50,100]),1) if v.any() else None,
              "obj code",collections.Counter(obj[v].tolist()).most_common(2))
print("== onshore: motion types per track, new-appearance events")
mot=collections.Counter(); late=0; ntr=0; late_by_type=collections.Counter()
for f in sorted(glob.glob(f"{root}/VIS_Onshore/TrackGT/*.mat")):
    name=os.path.basename(f).replace("_TrackGT.mat","")
    for t in load("VIS_Onshore",name):
        obj=np.atleast_1d(t.Object); v=obj!=-1
        if not v.any(): continue
        ntr+=1
        m=collections.Counter(str(s).strip() for s,ok in zip(np.atleast_1d(t.MotionType),v) if ok).most_common(1)[0][0]
        mot[m]+=1
        first=np.where(v)[0][0]
        if first>0:
            late+=1; late_by_type[collections.Counter(str(s).strip() for s,ok in zip(np.atleast_1d(t.ObjectType),v) if ok).most_common(1)[0][0]]+=1
print("tracks",ntr,"motion",mot,"appear after frame0:",late,late_by_type)
