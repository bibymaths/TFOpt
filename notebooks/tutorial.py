"""Shared TF-specific tutorial setup; scientific functions come from TFOpt."""
import json
from pathlib import Path
import numpy as np
from tfopt.local.optcon.filter import load_and_filter_data, prepare_data
from tfopt.local.utils.params import get_optimization_parameters
from tfopt.local.optcon.feasibility import ParameterGeometry
from tfopt.local.objfn.minfn import objective_,compute_predictions
from tfopt.local.opt.optrun import run_optimizer

ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'notebooks/outputs'
OUTPUT.mkdir(exist_ok=True)

def build_problem():
    data=load_and_filter_data()
    genes,obs,cols,tfs,protein,sites,labels,tcols,mapping=data
    arrays,T=prepare_data(genes,obs,tfs,protein,sites,labels,tcols,mapping)
    obs,regs,protein,sites,nreg,_,labels,counts=arrays
    params=get_optimization_parameters(obs,protein,nreg,T,labels,counts,-2,2,regulators=regs)
    x0,na,starts,bounds,no,ng,nt,counts,cons,T=params
    args=(obs,regs,protein,sites,nreg,T,ng,starts,counts,0)
    geometry=ParameterGeometry(bounds,regs,starts,counts,ng,nreg,cons)
    truth=json.loads((ROOT/'notebooks/data/truth.json').read_text())
    alpha=np.zeros((ng,nreg))
    for i,gene in enumerate(genes):
        alpha[i,:len(truth['alpha'][gene])]=truth['alpha'][gene]
    known=np.r_[alpha.ravel(),np.concatenate([truth['beta'][tf] for tf in tfs])]
    return dict(data=data,args=args,params=params,x0=x0,known=known,geometry=geometry,labels=labels)

def optimize(problem):
    p=problem
    result=run_optimizer(p['x0'],p['params'][3],p['params'][8],*p['args'])
    assert result.success,result.message
    np.savez_compressed(OUTPUT/'tutorial_fit.npz',x=result.x,fun=result.fun,violation=result.constr_violation)
    return result
