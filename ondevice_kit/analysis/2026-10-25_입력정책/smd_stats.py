import sys, glob, os, json, collections
import numpy as np, scipy.io as sio, cv2
root = sys.argv[1]
rows = []
for sub, tag in [("VIS_Onboard","OB"),("VIS_Onshore","ON")]:
    for v in sorted(glob.glob(f"{root}/{sub}/Videos/*.avi")):
        name = os.path.basename(v).replace(".avi","")
        cap = cv2.VideoCapture(v)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
        r = dict(set=tag, name=name, nf=nf, fps=fps, W=W, H=H, has_obj=False, has_trk=False)
        og = glob.glob(f"{root}/{sub}/ObjectGT/{name}_ObjectGT.mat")
        tg = glob.glob(f"{root}/{sub}/TrackGT/{name}_TrackGT.mat")
        hg = glob.glob(f"{root}/{sub}/HorizonGT/{name}_HorizonGT.mat")
        r["has_hor"] = bool(hg)
        if og:
            m = sio.loadmat(og[0], squeeze_me=True, struct_as_record=False)
            r["has_obj"] = True; r["obj_len"] = int(np.size(m["structXML"]))
            # count frames with at least one box in ObjectGT
            nbox = 0; nfr_obj = 0
            for e in np.atleast_1d(m["structXML"])[:nf]:
                bb = np.atleast_2d(np.asarray(e.BB, dtype=float))
                k = bb.shape[0] if bb.size else 0
                nbox += k; nfr_obj += k > 0
            r["obj_boxes"] = nbox; r["obj_frames_nonempty"] = nfr_obj
        if tg:
            m = sio.loadmat(tg[0], squeeze_me=True, struct_as_record=False)
            tr = np.atleast_1d(m["Track"]); r["has_trk"] = True; r["ntrack"] = len(tr)
            tracks = []
            for t in tr:
                obj = np.atleast_1d(t.Object); bb = np.atleast_2d(t.BB)
                valid = obj != -1
                types = [str(s).strip() for s, ok in zip(np.atleast_1d(t.ObjectType), valid) if ok]
                dist = [str(s).strip() for s, ok in zip(np.atleast_1d(t.DistanceType), valid) if ok]
                hts = bb[valid, 3] if valid.any() else np.array([])
                tracks.append(dict(len=int(valid.sum()), frames=len(obj),
                                   type=collections.Counter(types).most_common(1)[0][0] if types else "-",
                                   dist=collections.Counter(dist).most_common(1)[0][0] if dist else "-",
                                   h_med=float(np.median(hts)) if len(hts) else 0,
                                   h_min=float(hts.min()) if len(hts) else 0))
            r["trk_frames"] = tracks[0]["frames"] if tracks else 0
            r["tracks"] = tracks
        rows.append(r)
json.dump(rows, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print("saved", len(rows))
