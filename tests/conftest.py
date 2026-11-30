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
    try:  # T6: the series source of every TF (absent before the T6 loader change)
        with_sources=load_and_filter_data(with_sources=True)
    except TypeError:
        with_sources=None
    return dict(x0=x0,bounds=bounds,cons=cons,args=args,geometry=geometry,data=data,labels=plabels,params=params,
                data_with_sources=with_sources,sources=None if with_sources is None else with_sources[-1])


@pytest.fixture
def workbook_file(tmp_path, problem):
    import json
    from pathlib import Path
    from tfopt.local.objfn.minfn import compute_predictions
    from tfopt.local.exporter.sheetutils import save_results_to_excel
    genes, _, _, tfs, *_ = problem['data']
    truth=json.loads((Path(__file__).parents[1]/'notebooks/data/truth.json').read_text())
    args=problem['args']
    ng,nr=args[6],args[4]
    alpha=np.zeros((ng,nr))
    for i,gene in enumerate(genes):
        alpha[i,:len(truth['alpha'][gene])]=truth['alpha'][gene]
    beta=[np.asarray(truth['beta'][tf]) for tf in tfs]
    x=np.r_[alpha.ravel(),np.concatenate(beta)]
    prediction=np.asarray(compute_predictions(x,args[1],args[2],args[3],nr,args[5],ng,args[7],args[8]))
    path=tmp_path/'fitted.xlsx'
    from tfopt.local.objfn.minfn import objective_
    from tfopt.optimality.kkt_diagnostics import kkt_report
    kkt=kkt_report(x,lambda z: objective_(z,*args),problem['geometry'])
    save_results_to_excel(genes,tfs,alpha,beta,problem['labels'],args[0],prediction,0.,problem['data'][-1],filename=path,
                          tf_sources=problem['sources'],kkt_report=kkt)
    return path,x
