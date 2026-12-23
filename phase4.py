import sys,json,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.nn import SAGEConv, GCNConv, GATConv
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from scipy.sparse import csr_matrix, diags
from sklearn.linear_model import LogisticRegression
import shap
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve,roc_curve,precision_score,recall_score,f1_score,brier_score_loss

def run(root):
    torch.set_num_threads(2)
    def locate(n):
        p=list(Path(root).rglob('elliptic_txs_'+n+'.csv')); assert len(p)==1
        return p[0]
    fp,cp,ep=map(locate,['features','classes','edgelist'])
    f=pd.read_csv(fp,header=None); c=pd.read_csv(cp,dtype={'class':str}); e=pd.read_csv(ep)
    assert f.shape[1]==167 and f[0].is_unique and c.txId.is_unique
    t=f[1].to_numpy(); labels=f[0].map(c.set_index('txId')['class'])
    known=labels.isin(['1','2']).to_numpy(); y=(labels=='1').to_numpy().astype(int)
    tr=known&(t<=30); va=known&(t>=31)&(t<=34); te=known&(t>=35)
    for m in [tr,va,te]: assert len(np.unique(y[m]))==2
    raw=f.iloc[:,2:95].to_numpy(dtype=np.float32)
    x=StandardScaler().fit(raw[tr]).transform(raw).astype(np.float32)
    idx=pd.Series(np.arange(len(f)),index=f[0]); a=e.txId1.map(idx).to_numpy(); b=e.txId2.map(idx).to_numpy()
    src=np.concatenate([a[t[a]<=t[b]],b[t[b]<=t[a]]]); dst=np.concatenate([b[t[a]<=t[b]],a[t[b]<=t[a]]])
    assert np.all(t[src]<=t[dst])
    # Receiver-only normalization: no future-dependent source degree.
    def snapshot(end):
        ids=np.flatnonzero(t<=end); remap=np.full(len(t),-1); remap[ids]=np.arange(len(ids))
        keep=(t[src]<=end)&(t[dst]<=end)
        edge=torch.tensor(np.stack([remap[src[keep]],remap[dst[keep]]]),dtype=torch.long)
        loops=torch.arange(len(ids)); ge=torch.cat([edge,torch.stack([loops,loops])],dim=1)
        deg=torch.bincount(ge[1],minlength=len(ids)).float()
        weights=1/deg[ge[1]]
        return ids,torch.tensor(x[ids]),edge,ge,weights
    train,valid,test=[snapshot(k) for k in [30,34,49]]
    class Model(nn.Module):
        def __init__(self,kind):
            super().__init__(); self.kind=kind
            def layer(i,o):
                if kind=='MLP': return nn.Linear(i,o)
                if kind=='GraphSAGE': return SAGEConv(i,o)
                if kind=='GCN': return GCNConv(i,o,normalize=False,add_self_loops=False)
                return GATConv(i,o,heads=1,dropout=0.0)
            self.a=layer(93,32); self.b=layer(32,1); self.skip=nn.Linear(93,1); self.local=nn.Linear(93,32)
        def forward(self,s):
            _,x,e,g,w=s
            def apply(layer,z):
                if self.kind=='MLP': return layer(z)
                if self.kind=='GCN': return layer(z,g,w)
                return layer(z,e)
            return (apply(self.b,nn.functional.dropout(torch.relu(apply(self.a,x)+self.local(x)),p=.2,training=self.training))+self.skip(x)).flatten()
    results={}; predictions={}; validation={}
    def evaluate(name,pv,pt,seconds,**extra):
        p,r,th=precision_recall_curve(y[va],pv); threshold=float(th[np.argmax(2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12))]); pred=pt>=threshold
        fpr,tpr,_=roc_curve(y[te],pt); pr,re,_=precision_recall_curve(y[te],pt)
        predictions[name]=pt; validation[name]=pv
        results[name]=dict(ap=average_precision_score(y[te],pt),roc_auc=roc_auc_score(y[te],pt),f1=f1_score(y[te],pred),precision=precision_score(y[te],pred,zero_division=0),recall=recall_score(y[te],pred),brier=brier_score_loss(y[te],pt),threshold=threshold,validation_ap=average_precision_score(y[va],pv),fit_seconds=seconds,roc=[fpr.tolist(),tpr.tolist()],pr=[re.tolist(),pr.tolist()],by_time={str(k):dict(n=int((t[te]==k).sum()),positive=int(y[te][t[te]==k].sum()),ap=float(average_precision_score(y[te][t[te]==k],pt[t[te]==k])) if len(np.unique(y[te][t[te]==k]))==2 else None) for k in np.unique(t[te])},**extra)
    for kind in ['MLP','GCN','GraphSAGE','GAT']:
        for seed in [42,43,44]:
            torch.manual_seed(seed); model=Model(kind); opt=torch.optim.Adam(model.parameters(),lr=.003,weight_decay=1e-4)
            ids=train[0]; mask=torch.tensor(tr[ids]); target=torch.tensor(y[ids],dtype=torch.float32)
            best=-1; state=None; best_epoch=0; start=time.perf_counter()
            for epoch in range(1,121):
                model.train(); opt.zero_grad(); logits=model(train)
                loss=nn.functional.binary_cross_entropy_with_logits(logits[mask],target[mask]); loss.backward(); opt.step()
                model.eval()
                with torch.no_grad(): pv=model(valid).sigmoid().numpy()[va[valid[0]]]
                score=average_precision_score(y[va],pv)
                if score>best:
                    best=score; best_epoch=epoch; state={k:v.detach().clone() for k,v in model.state_dict().items()}
                if epoch-best_epoch>=15: break
            seconds=time.perf_counter()-start; model.load_state_dict(state); model.eval()
            with torch.no_grad():
                pv=model(valid).sigmoid().numpy()[va[valid[0]]]; pt=model(test).sigmoid().numpy()[te[test[0]]]
            evaluate(f'{kind} seed {seed}',pv,pt,seconds,best_epoch=best_epoch)
    def aggregate(receiver,sender,mask):
        A=csr_matrix((np.ones(mask.sum()),(receiver[mask],sender[mask])),shape=(len(t),len(t)))
        deg=np.asarray(A.sum(axis=1)).ravel()
        return diags(1/np.maximum(deg,1))@A,deg
    inc,di=aggregate(b,a,t[a]<=t[b]); out,do=aggregate(a,b,t[b]<=t[a])
    features=np.column_stack([raw,np.log1p(di),np.log1p(do),inc@raw,out@raw]).astype(np.float32)
    names=[f'local_{i}' for i in range(93)]+['in_degree','out_degree']+[f'{direction}_mean_{i}' for direction in ['in','out'] for i in range(93)]
    start=time.perf_counter()
    tree=XGBClassifier(n_estimators=150,max_depth=5,learning_rate=.08,subsample=.85,colsample_bytree=.85,n_jobs=2,random_state=42,eval_metric='logloss',tree_method='hist')
    tree.fit(features[tr],y[tr]); evaluate('XGB one-hop',tree.predict_proba(features[va])[:,1],tree.predict_proba(features[te])[:,1],time.perf_counter()-start)
    # Select neural architecture and blending weight on validation only.
    chosen=max(validation.keys()-{'XGB one-hop'},key=lambda n:results[n]['validation_ap'])
    weights=[0,.25,.5,.75,1]
    w=max(weights,key=lambda w:average_precision_score(y[va],w*validation[chosen]+(1-w)*validation['XGB one-hop']))
    pv=w*validation[chosen]+(1-w)*validation['XGB one-hop']; pt=w*predictions[chosen]+(1-w)*predictions['XGB one-hop']
    evaluate('Hybrid',pv,pt,0,neural_model=chosen,neural_weight=w)
    # Calibration fit on validation; threshold also selected there, so validation score is not independent.
    def logit(p):
        p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p)).reshape(-1,1)
    cal=LogisticRegression().fit(logit(pv),y[va])
    evaluate('Calibrated hybrid',cal.predict_proba(logit(pv))[:,1],cal.predict_proba(logit(pt))[:,1],0)
    rng=np.random.default_rng(42); sample=rng.choice(np.flatnonzero(te),size=min(1000,te.sum()),replace=False)
    sv=shap.TreeExplainer(tree)(features[sample]).values
    importance=np.abs(sv).mean(axis=0)
    explanation=[dict(feature=names[i],mean_abs_shap=float(importance[i])) for i in np.argsort(importance)[::-1]]
    # PSI uses train quantile bins, with explicit tails and smoothing.
    drift={}
    for k in np.unique(t[te]):
        mask=te&(t==k); psi=[]
        for j in range(raw.shape[1]):
            bins=np.r_[-np.inf,np.unique(np.quantile(raw[tr,j],np.arange(.1,1,.1))),np.inf]
            aa=np.histogram(raw[tr,j],bins)[0]+.5; bb=np.histogram(raw[mask,j],bins)[0]+.5
            aa=aa/aa.sum(); bb=bb/bb.sum(); psi.append(float(np.sum((bb-aa)*np.log(bb/aa))))
        drift[str(k)]=dict(mean_psi=float(np.mean(psi)),max_psi=max(psi),n=int(mask.sum()),positive=int(y[mask].sum()))
    rng=np.random.default_rng(42); blocks=[np.flatnonzero(t[te]==k) for k in np.unique(t[te])]; comparisons={}
    base=predictions['XGB one-hop']
    for kind in ['Hybrid','Calibrated hybrid',chosen]:
        alt=predictions[kind]; delta=[]
        for _ in range(300):
            ix=np.concatenate([blocks[i] for i in rng.integers(0,len(blocks),len(blocks))]); yy=y[te][ix]
            if len(np.unique(yy))==2: delta.append(average_precision_score(yy,alt[ix])-average_precision_score(yy,base[ix]))
        comparisons[kind]=dict(delta_ap=average_precision_score(y[te],alt)-average_precision_score(y[te],base),interval=np.quantile(delta,[.025,.975]).tolist(),replicates=len(delta))
    output=dict(shap=explanation,shap_sample_n=len(sample),drift=drift,models=results,comparisons=comparisons,nodes=len(f),edges=len(e),splits={n:dict(n=int(m.sum()),positive=int(y[m].sum())) for n,m in [('train',tr),('validation',va),('test',te)]},sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [fp,cp,ep]})
    Path('artifacts').mkdir(exist_ok=True); Path('artifacts/metrics.json').write_text(json.dumps(output,indent=2,allow_nan=False))
    print(json.dumps({**output,'models':{n:{k:v for k,v in d.items() if k not in ['roc','pr']} for n,d in results.items()}},indent=2))
if __name__=='__main__': run(sys.argv[1])
