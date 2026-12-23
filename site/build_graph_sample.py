import pathlib,json,hashlib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
root=pathlib.Path('/tmp/nexus-graph')
files={k:next(root.rglob(v)) for k,v in {'features':'elliptic_txs_features.csv','classes':'elliptic_txs_classes.csv','edgelist':'elliptic_txs_edgelist.csv'}.items()}
expected=json.loads(pathlib.Path('results/verified_phase1.json').read_text())['sha256']
for k,p in files.items():
    assert hashlib.sha256(p.read_bytes()).hexdigest() in expected.values()
f=pd.read_csv(files['features'],header=None)
c=pd.read_csv(files['classes']).set_index('txId')['class'].astype(str)
labels=f[0].map(c)
train=(f[1]<=30)&labels.isin(['1','2'])
test=(f[1]>=35)&labels.isin(['1','2'])
sc=StandardScaler().fit(f.loc[train,2:94])
pca=PCA(n_components=2,random_state=42).fit(sc.transform(f.loc[train,2:94]))
idx=np.concatenate([f.index[test&(labels==k)].to_series().sample(n=250,random_state=42).values for k in ['1','2']])
z=pca.transform(sc.transform(f.loc[idx,2:94]))
nodes=[dict(id=int(f.at[i,0]),step=int(f.at[i,1]),label=int(labels.at[i]),x=float(x),y=float(y)) for i,(x,y) in zip(idx,z)]
ids={n['id'] for n in nodes}
e=pd.read_csv(files['edgelist'])
edges=[[int(a),int(b)] for a,b in e.itertuples(index=False,name=None) if a in ids and b in ids]
pathlib.Path('results/graph_sample.json').write_text(json.dumps(dict(nodes=nodes,edges=edges,seed=42,method='training-fitted PCA',sha256=expected)))
