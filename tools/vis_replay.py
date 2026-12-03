import sys, json, numpy as np; sys.path.insert(0,'.')
import vision as V
from flygym.examples.vision import RetinaMapper
raw=np.load("scratch/vis_noGF/raw.npy"); rm=RetinaMapper()
net=V.load_network(); xy=V.column_xy(net); dirs=json.loads(V.CACHE.read_text())
fr=lambda o: rm.flygym_to_flyvis(o.max(-1))
V._start(net, fr(raw[0]), 2); A=[]
for o in raw:
    la=V._step(net, fr(o)); A.append({s:getattr(la,s).copy() for s in V.MOTION_TYPES})
np.save("scratch/vis_noGF/flyvis_act.npy", np.array([[A[i][s] for s in V.MOTION_TYPES] for i in range(len(A))]))  # (T, 8, 2, 721)
print("saved", len(A))
