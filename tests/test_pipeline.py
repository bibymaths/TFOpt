import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pandas as pd
import pytest
from processing.cleanup import validate_timeseries
from processing.map import regulation_map
from tfopt.fitanalysis.metrics import fit_metrics


def test_bad_input_and_mapping():
    with pytest.raises(ValueError):validate_timeseries(pd.DataFrame({'GeneID':['x'],'x1':[np.nan]}),['GeneID'])
    with pytest.raises(ValueError):validate_timeseries(pd.DataFrame({'x1':[1.]}),['GeneID'])
    edges=pd.DataFrame({'Source':['TF','TF'],'Target':['G','G']})
    assert regulation_map(edges)=={'G':['TF']}
    with pytest.raises(ValueError):regulation_map(pd.DataFrame({'Source':['TF']}))


def test_metrics_zero_handling():
    result=fit_metrics([[0.,2.]],[[1.,1.]])
    assert result['SSE']==2 and result['MSE']==1 and result['RMSE']==1 and result['MAE']==1
    assert result['MAPE']==50
    assert np.isnan(fit_metrics([[0.,0.]],[[1.,1.]])['MAPE'])


def test_end_to_end(tmp_path):
    root=Path(__file__).resolve().parents[1]
    cfg=(root/'notebooks/data/toy.toml').read_text()
    cfg=cfg.replace('data_dir = "."',f'data_dir = "{root / "notebooks/data"}"')
    cfg=cfg.replace('"../outputs/toy"',f'"{tmp_path}/results"').replace('"../outputs/toy/logs"',f'"{tmp_path}/results/logs"').replace('"../outputs/toy/ode"',f'"{tmp_path}/results/ode"')
    cfg=cfg.replace('[tfopt.modes.local]','start_seed = 7\n[tfopt.modes.local]')
    config=tmp_path/'test.toml';config.write_text(cfg)
    env={**os.environ,'TFOPT_CONFIG':str(config)}
    run=subprocess.run([sys.executable,'-m','tfopt.local','--conf',str(config)],cwd=root,env=env,text=True,capture_output=True,timeout=240)
    assert run.returncode==0,run.stdout+run.stderr
    out=tmp_path/'results'
    metrics=json.loads((out/'diagnostics.json').read_text())
    assert metrics['success'] and metrics['MSE']<1e-10 and metrics['constraint_violation']<1e-8
    assert metrics['start_seed']==7 and metrics['accepted']  # DECISIONS_T6 4: configured start seed
    workbook=pd.ExcelFile(out/'tfopt_results.xlsx')
    assert {'Alpha Values','Beta Values','Observed','Estimated','Residuals','Optimization Results'}<=set(workbook.sheet_names)
    beta=pd.read_excel(workbook,sheet_name='Beta Values')
    np.testing.assert_allclose(beta['Value'],[1.,1.2,-.2,.2,.3,.5],atol=1e-5)
    starts=pd.read_csv(out/'multistart_summary.csv')
    assert len(starts)==2 and starts['runtime_s'].notna().all()
    assert np.load(out/'multistart_params.npz')['X'].shape[0]==2
    assert (out/'report.html').is_file() and (out/'tfopt_model_latex.tex').is_file()
    assert len(list(out.rglob('*.png')))>=10 and len(list(out.rglob('*.html')))>=2


def test_start_seed_changes_starting_values(problem):
    from tfopt.local.utils.params import get_optimization_parameters
    obs,regs,prot=problem['args'][0],problem['args'][1],problem['args'][2]
    nreg,T,labels,counts=problem['args'][4],problem['args'][5],problem['labels'],problem['args'][8]
    a=get_optimization_parameters(obs,prot,nreg,T,labels,counts,-2,2,regulators=regs,seed=7)[0]
    b=get_optimization_parameters(obs,prot,nreg,T,labels,counts,-2,2,regulators=regs,seed=7)[0]
    c=get_optimization_parameters(obs,prot,nreg,T,labels,counts,-2,2,regulators=regs,seed=8)[0]
    np.testing.assert_array_equal(a,b);assert not np.array_equal(a,c)
