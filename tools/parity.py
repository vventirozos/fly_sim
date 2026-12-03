import sys, numpy as np, torch
sys.path.insert(0,"."); sys.path.insert(0,"fly-brain/code")
from brain import Brain
from run_pytorch import TorchModel, MODEL_PARAMS, DT, get_weights
from benchmark import path_con, path_comp, path_wt, get_experiment
T=1000; exp=get_experiment('sugar')
b=Brain(seed=3); exc=b.idx(exp['neu_exc']); b.refrac_steps[exc]=0; b.refrac=b.refrac_steps.copy(); b.set_rate(exc,exp['stim_rate'])
mine=b.step_ms(T)
W=get_weights(str(path_con),str(path_comp),str(path_wt),csr=True)
m=TorchModel(1,W.shape[0],DT,MODEL_PARAMS,W,exc_indices=list(exc)); st=m.state_init()
r=torch.zeros(1,W.shape[0]); r[:,exc]=exp['stim_rate']; ref=torch.zeros(W.shape[0])
torch.manual_seed(3)
with torch.no_grad():
    for _ in range(int(T/DT)): st=m(r,*st); ref+=st[2][0]
ref=ref.numpy()
mask=np.ones(len(mine),bool); mask[exc]=False
u=mask&((mine>0)|(ref>0))
print("active (non-stim): mine",int(((mine>0)&mask).sum()),"repo",int(((ref>0)&mask).sum()))
print("jaccard",((mine>0)&(ref>0)&mask).sum()/u.sum())
print("rate corr (non-stim active union)",np.corrcoef(mine[u],ref[u])[0,1])
print("total spikes ratio",mine[mask].sum()/ref[mask].sum())
