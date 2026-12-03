import sys, os, time, numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
import jax, jax.numpy as jnp
from src.simulation.vnc_sim import run_single_simulation, reweight_connectivity
from src.utils.sim_utils import sample_trunc_normal, set_sizes, load_W, make_input
D="data/manc t1 connectome data/"
W=jnp.array(load_W(D+"W_20250813_DNtoMN_unsorted.csv")); t=pd.read_csv(D+"wTable_20250813_DNtoMN_unsorted_withModules.csv")
n=W.shape[0]; k=jax.random.split(jax.random.PRNGKey(24),5)
tau=sample_trunc_normal(k[0],0.02,0.002,(1,n)); a=sample_trunc_normal(k[1],1,0.1,(1,n)); th=sample_trunc_normal(k[2],7.5,0.6,(1,n)); fr=sample_trunc_normal(k[3],200,10,(1,n))
a,th=set_sizes(t["size"].values,a,th)
I=make_input(n,jnp.array([31]),250.)
T=1.0; dt=0.001; tax=jnp.arange(0,T,dt)
Wr=reweight_connectivity(W,0.03,0.03)
t0=time.time()
R=run_single_simulation(Wr,tau[0],a[0],th[0],fr[0],I,0.0,tax,T,dt,0.02,T-0.001,1e-4,1e-7,jax.random.PRNGKey(0))
R=np.array(R); print("ref sim", round(time.time()-t0,1),"s", R.shape)
mn=np.flatnonzero((t["class"]=="motor neuron").to_numpy())
act=[i for i in mn if R[i].max()>1]
print("DNg100 rate", R[31,-100:].mean().round(1), " active MNs", len(act), " total active", int((R.max(1)>1).sum()))
for i in act[:12]:
    x=R[i,300:]; print(f"  {t.loc[i,'type']:22s} {str(t.loc[i,'motor module']):16s} mean={x.mean():6.1f} min={x.min():6.1f} max={x.max():6.1f}")
np.save("../../scratch/vnc_ref_R.npy", R); np.save("../../scratch/vnc_ref_params.npy", np.stack([np.array(tau[0]),np.array(a[0]),np.array(th[0]),np.array(fr[0])]))
