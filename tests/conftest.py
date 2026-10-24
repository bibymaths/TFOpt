import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('TFOPT_CONFIG',str(__import__('pathlib').Path(__file__).resolve().parents[1]/'notebooks/data/toy.toml'))
import pytest
import numpy as np

@pytest.fixture
def problem():
    from tfopt.local.optcon.filter import load_and_filter_data,prepare_data
    from tfopt.local.utils.params import get_optimization_parameters
    from tfopt.local.optcon.feasibility import ParameterGeometry
    data=load_and_filter_data()
    genes,expr,cols,tfs,protein,sites,labels,tcols,mapping=data
    arrays,T=prepare_data(genes,expr,tfs,protein,sites,labels,tcols,mapping)
    obs,regs,prot,ps,nreg,_,plabels,counts=arrays
    params=get_optimization_parameters(obs,prot,nreg,T,plabels,counts,-2,2,regulators=regs)
    x0,na,starts,bounds,no,ng,nt,counts,cons,T=params
    args=(obs,regs,prot,ps,nreg,T,ng,starts,counts,0)
    geometry=ParameterGeometry(bounds,regs,starts,counts,ng,nreg,cons)
    return dict(x0=x0,bounds=bounds,cons=cons,args=args,geometry=geometry,data=data,labels=plabels,params=params)
