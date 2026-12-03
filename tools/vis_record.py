import sys, numpy as np, contextlib, io; sys.path.insert(0,'.')
import vision as V, fly_world as fw
REC=[]; RAW=[]
orig=V.FlyvisEyes.step
def step(self, obs, **k):
    RAW.append(obs.copy()); o=orig(self, obs, **k); REC.append(np.stack([self.last_resp["L"], self.last_resp["R"]])); return o
V.FlyvisEyes.step=step
tag=sys.argv[1]; scen=sys.argv[2]; sil=tuple(sys.argv[3:])
with contextlib.redirect_stdout(io.StringIO()):
    out=fw.run(scen, duration=1.2, video=False, silence=sil, seed=0, vision="flyvis", outdir=f"scratch/vis_{tag}")
np.save(f"scratch/vis_{tag}/resp.npy", np.array(REC)); np.save(f"scratch/vis_{tag}/raw.npy", np.array(RAW)); print(len(REC))
