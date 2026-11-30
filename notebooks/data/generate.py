"""Deterministic TFOpt legacy-schema toy data with known feasible weights."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

def generate(directory=None):
    root=Path(directory) if directory else Path(__file__).resolve().parent
    root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(42)
    times=[f'x{i+1}' for i in range(9)]
    signals=rng.uniform(.5,3.,(6,9))
    rows=[]
    for tf,indices in [('TF0',[0]),('TF1',[1,2]),('TF2',[3,4,5])]:
        for k,idx in enumerate(indices):
            rows.append([tf, '' if k==0 else f'S_{k}', *signals[idx]])  # empty Psite: protein row (T6)
    pd.DataFrame(rows,columns=['GeneID','Psite',*times]).to_csv(root/'input1.csv',index=False)
    effects=np.stack([signals[0],1.2*signals[1]-.2*signals[2],.2*signals[3]+.3*signals[4]+.5*signals[5]])
    mapping={'G0':['TF0'],'G1':['TF1'],'G2':['TF2'],'G3':['TF0','TF1'],'G4':['TF0','TF1','TF2']}
    alphas={'G0':[1.],'G1':[1.],'G2':[1.],'G3':[.3,.7],'G4':[.2,.3,.5]}
    expression=[];edges=[]
    for gene,tfs in mapping.items():
        pred=sum(a*effects[int(tf[-1])] for a,tf in zip(alphas[gene],tfs))
        expression.append([gene,*np.maximum(pred,0.)])
        edges.extend([tf,gene] for tf in tfs)
    pd.DataFrame(expression,columns=['GeneID',*times]).to_csv(root/'input3.csv',index=False)
    pd.DataFrame(edges,columns=['Source','Target']).to_csv(root/'input4.csv',index=False)
    (root/'truth.json').write_text(json.dumps({'alpha':alphas,'beta':{'TF0':[1.],'TF1':[1.2,-.2],'TF2':[.2,.3,.5]},'seed':42},indent=2))
if __name__=='__main__':
    generate()
