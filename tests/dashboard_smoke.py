"""Optional dashboard smoke test: run with the full Pixi environment, no browser."""
from pathlib import Path
import hashlib
import os
from streamlit.testing.v1 import AppTest

ROOT=Path(__file__).resolve().parents[1]
os.environ['TFOPT_CONFIG']=str(ROOT/'notebooks/data/toy.toml')
protected=[ROOT/'config.toml',ROOT/'notebooks/data/toy.toml',ROOT/'notebooks/outputs/toy/tfopt_results.xlsx']
before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}
app=AppTest.from_file(str(ROOT/'app/tfopt.py'),default_timeout=90)
app.run()
assert not app.exception,app.exception
assert any('Upload a TFOpt workbook' in item.value for item in app.info)
next(item for item in app.checkbox if item.label=='Use configured result paths').check().run()
assert not app.exception,app.exception
assert len(app.tabs)==5
assert len(app.dataframe)>10
assert any(item.label=='Reconstructed targets' and item.value=='5' for item in app.metric)
# Exercise optional alpha redistribution and empty graph filters.
next(item for item in app.checkbox if item.label=='Removal: renormalize remaining alpha weights').check().run()
assert not app.exception,app.exception
next(item for item in app.number_input if item.label=='Network minimum alpha (display only)').set_value(2.).run()
assert not app.exception,app.exception
# Missing signals retain workbook fit diagnostics and show availability warnings.
from app.tfopt import load_data
partial=load_data(protected[2].read_bytes(),None,None,(4,8,15,30,60,120,240,480,960),-2.,2.,1e-6,3,3,False)
assert not partial.effects and partial.warnings
assert partial.tables['fit_quality']['MSE'].notna().all()
assert {p:hashlib.sha256(p.read_bytes()).hexdigest() for p in protected}==before
print('PASS: Streamlit startup, workbook/CSV data loading, five tabs, network rendering, empty graph, alpha toggle, missing signals, production/result files unchanged')
