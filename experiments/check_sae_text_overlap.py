#!/usr/bin/env python3
"""Does the atom span work as well on biographies the SAE never saw as text?

    python experiments/check_sae_text_overlap.py

Our Pythia SAEs were trained (without labels) on Bias in Bios biographies; 1817 of
the 3008 erasure-pool biographies are among those training texts. This check fits
the atom span (k = 200) and LEACE on n = 50 labels and reports held-out leakage
separately on probe-test biographies the SAE saw and did not see, and in a strict
setting where probe sets and fitting set all come from unseen biographies.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
R=str(Path(__file__).resolve().parents[1])
sys.path.insert(0,R+'/src'); sys.path.insert(0,R+'/experiments')
from p12.config import load_config
from p12.data import load_splits
from p12.erasure import fit_leace
import importlib.util
spec=importlib.util.spec_from_file_location('e24',R+'/experiments/exp24_dictionary_erasure.py'); e24=importlib.util.module_from_spec(spec); spec.loader.exec_module(e24)
cfg=load_config(R+'/configs/biasbios.yaml')
sp5=load_splits(cfg, rho=0.5)
sae_txt=set(pd.concat([sp5[s] for s in ('train','val','test_iid')]).text)
raw=pd.read_parquet(R+'/data/biasbios/raw.parquet').drop_duplicates('text')
bal=set(load_splits(cfg, rho=1.0)['balanced'].text); raw=raw[~raw.text.isin(bal)]
m=raw.groupby(['y','s']).size().min()
pool=pd.concat([g.sample(m,random_state=0) for _,g in raw.groupby(['y','s'])]).sample(frac=1.0,random_state=1).reset_index(drop=True)
d=np.load(R+'/data/exp23/biasbios_pythia-70m-deduped_L3.npz')
X,y,s=d['pool_X'].astype(np.float64),d['pool_y'],d['pool_s']
assert (pool.y.values==y).all() and (pool.s.values==s).all(), 'order mismatch'
seen=pool.text.isin(sae_txt).values
print('pool',len(X),'seen by SAE',seen.sum())
rows=[]
for rep in range(10):
    rng=np.random.default_rng(rep)
    for mode in ('all','unseen_only'):
        base=np.arange(len(X)) if mode=='all' else np.where(~seen)[0]
        idx=rng.permutation(base); npb=750 if mode=='all' else 500
        tr,te,rest=idx[:npb],idx[npb:2*npb],idx[2*npb:]
        f=rest[:50]
        for j in range(3):
            D=d[f'D{j}'].astype(np.float64); Dn=D/np.linalg.norm(D,axis=1,keepdims=True); M=d[f'pool_M{j}']
            order=e24.rank_atoms(X[f],s[f],M[f],Dn)
            P=e24.Projector(X[f].mean(0), e24.orth(Dn[order[:200]]))
            L=fit_leace(X[f],s[f])
            for name,Z in (('none',X),('leace',L(X)),('atomspan',P(X))):
                from sklearn.linear_model import LogisticRegression
                from sklearn.preprocessing import StandardScaler
                from sklearn.pipeline import make_pipeline
                p=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=3000)).fit(Z[tr],s[tr])
                pr=p.predict(Z[te])==s[te]
                rows.append(dict(rep=rep,sae=j,mode=mode,method=name,all=pr.mean(),
                                 test_seen=pr[seen[te]].mean() if seen[te].any() else np.nan,
                                 test_unseen=pr[~seen[te]].mean()))
df=pd.DataFrame(rows)
print(df.groupby(['mode','method'])[['all','test_seen','test_unseen']].mean().round(3).to_string())
