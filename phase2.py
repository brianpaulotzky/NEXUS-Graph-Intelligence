import json, sys, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, roc_curve, precision_score, recall_score, f1_score, brier_score_loss
def run(root):
    def locate(name):
        p=list(Path(root).rglob(name))
        assert len(p)==1,(name,p)
        return p[0]
    fp,cp,ep=[locate('elliptic_txs_'+n+'.csv') for n in ['features','classes','edgelist']]
    f=pd.read_csv(fp,header=None)
    c=pd.read_csv(cp,dtype={'class':str})
    e=pd.read_csv(ep)
    assert f.shape[1]==167 and f[0].is_unique and c.txId.is_unique
    assert set(c['class']) <= {'1','2','unknown'}
    assert set(e.txId1).union(e.txId2)<=set(f[0])
    assert f[1].between(1,49).all()
    ts=f.set_index(0)[1]
    a=e.txId1.map(ts); b=e.txId2.map(ts)
    indeg=e.loc[a<=b].groupby('txId2').size()
    outdeg=e.loc[b<=a].groupby('txId1').size()
    local=f.iloc[:,2:95].to_numpy(dtype=float)
    assert np.isfinite(local).all()
    graph=np.column_stack([local,np.log1p(f[0].map(indeg).fillna(0)),np.log1p(f[0].map(outdeg).fillna(0))])
    # Each receiver sees only neighbors at its own or earlier time.
    # Composing this directed availability matrix preserves the time constraint.
    idx=pd.Series(np.arange(len(f)),index=f[0])
    src=e.txId1.map(idx).to_numpy(); dst=e.txId2.map(idx).to_numpy()
    def adjacency(receiver,sender,mask):
        A=csr_matrix((np.ones(mask.sum(),dtype=np.float32),(receiver[mask],sender[mask])),shape=(len(f),len(f)))
        deg=np.asarray(A.sum(axis=1)).ravel()
        return diags(1/np.maximum(deg,1))@A
    incoming=adjacency(dst,src,(a<=b).to_numpy())
    outgoing=adjacency(src,dst,(b<=a).to_numpy())
    local=local.astype(np.float32)
    one_in=incoming@local; one_out=outgoing@local
    one=np.column_stack([graph,one_in,one_out]).astype(np.float32)
    two=np.column_stack([one,incoming@one_in,outgoing@one_out]).astype(np.float32)
    assert np.isfinite(two).all()
    predictions={}
    labels=f[0].map(c.set_index('txId')['class'])
    y=(labels=='1').astype(int).to_numpy()
    known=labels.isin(['1','2']).to_numpy()
    t=f[1].to_numpy()
    tr=known&(t<=30); va=known&(t>=31)&(t<=34); te=known&(t>=35)
    for m in [tr,va,te]: assert len(np.unique(y[m]))==2
    results={}
    def evaluate(name,pv,pt,seconds):
        p,r,th=precision_recall_curve(y[va],pv)
        threshold=float(th[np.argmax(2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12))])
        pred=pt>=threshold
        predictions[name]=pt
        fpr,tpr,_=roc_curve(y[te],pt)
        pr,re,_=precision_recall_curve(y[te],pt)
        results[name]=dict(ap=average_precision_score(y[te],pt),roc_auc=roc_auc_score(y[te],pt),brier=brier_score_loss(y[te],pt),precision=precision_score(y[te],pred,zero_division=0),recall=recall_score(y[te],pred),f1=f1_score(y[te],pred),threshold=threshold,fit_seconds=seconds,by_time={str(k):dict(n=int((t[te]==k).sum()),positive=int(y[te][t[te]==k].sum()),ap=float(average_precision_score(y[te][t[te]==k],pt[t[te]==k])) if len(np.unique(y[te][t[te]==k]))==2 else None) for k in np.unique(t[te])},roc=[fpr.tolist(),tpr.tolist()],pr=[re.tolist(),pr.tolist()])
    base=float(y[tr].mean())
    evaluate('Prevalence',np.full(va.sum(),base),np.full(te.sum(),base),0)
    def rf(): return RandomForestClassifier(n_estimators=150,min_samples_leaf=5,class_weight='balanced_subsample',n_jobs=2,random_state=42)
    def xgb(seed): return XGBClassifier(n_estimators=150,max_depth=5,learning_rate=.08,subsample=.85,colsample_bytree=.85,n_jobs=2,random_state=seed,eval_metric='logloss',tree_method='hist')
    def lgb(seed): return LGBMClassifier(n_estimators=150,num_leaves=31,learning_rate=.08,subsample=.85,subsample_freq=1,colsample_bytree=.85,n_jobs=2,random_state=seed,verbosity=-1)
    for name,x,model in [(f'{family} {variant} seed {seed}',features,factory(seed)) for family,factory in [('XGB',xgb),('LGBM',lgb)] for variant,features in [('local',local),('degree',graph),('one-hop',one),('two-hop',two)] for seed in [42,43,44]]:
        start=time.perf_counter();model.fit(x[tr],y[tr]);seconds=time.perf_counter()-start
        evaluate(name,model.predict_proba(x[va])[:,1],model.predict_proba(x[te])[:,1],seconds)
    # Paired time-block bootstrap, conditional on fitted seed-42 models.
    rng=np.random.default_rng(42); blocks=[np.flatnonzero(t[te]==k) for k in np.unique(t[te])]; comparisons={}
    for family in ['XGB','LGBM']:
        base=predictions[f'{family} local seed 42']
        for variant in ['degree','one-hop','two-hop']:
            alt=predictions[f'{family} {variant} seed 42']; delta=[]
            for _ in range(300):
                ix=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))]); yy=y[te][ix]
                if len(np.unique(yy))==2: delta.append(average_precision_score(yy,alt[ix])-average_precision_score(yy,base[ix]))
            comparisons[f'{family} {variant}']=dict(delta_ap=float(average_precision_score(y[te],alt)-average_precision_score(y[te],base)),interval=np.quantile(delta,[.025,.975]).tolist(),replicates=len(delta))
    output=dict(comparisons=comparisons,nodes=len(f),edges=len(e),unknown=int((~known).sum()),splits={n:dict(n=int(m.sum()),positive=int(y[m].sum())) for n,m in [('train',tr),('validation',va),('test',te)]},sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [fp,cp,ep]},models=results)
    Path('artifacts').mkdir(exist_ok=True)
    Path('artifacts/metrics.json').write_text(json.dumps(output,indent=2,allow_nan=False))
    print(json.dumps({**output,'models':{n:{k:v for k,v in d.items() if k not in ['roc','pr']} for n,d in results.items()}},indent=2))
if __name__=='__main__': run(sys.argv[1])
