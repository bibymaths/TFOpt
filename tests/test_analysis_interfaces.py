import ast
import importlib
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]


def test_new_modules_import_without_optional_viz_packages():
    for module in ['tfopt.fitanalysis.workbook','tfopt.fitanalysis.regulatory','tfopt.fitanalysis.curves',
                   'tfopt.fitanalysis.networks','tfopt.fitanalysis.figures','scripts.curve_similarity',
                   'scripts.tfopt_network_readout','scripts.tfopt_network_viz','scripts.make_tfopt_diagram']:
        importlib.import_module(module)


def test_contributor_metadata_consistency():
    import subprocess
    obsolete='Ju'+'lius'
    for name in subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines():
        p=ROOT/name
        if p.is_file():
            try:text=p.read_text()
            except UnicodeDecodeError:continue
            assert obsolete not in text,p
    citation=(ROOT/'CITATION.cff').read_text()
    assert 'given-names: Philomina Lillie' in citation and 'given-names: Abhinav' in citation
    assert '@Normann-BPh' in (ROOT/'.github/CODEOWNERS').read_text()


def test_root_cleanup_and_no_legacy_runtime_imports():
    for name in ['evol','local','fitanalysis','common','global','networkmodel','protwise','__init__.py']:
        assert not (ROOT/name).exists(),name
    forbidden={'phoskintime','kinopt','common','pymoo','qdax','protwise','networkmodel'}
    for folder in ['app','scripts','tfopt','processing','config']:
        for path in (ROOT/folder).rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                imports=[n.name for n in node.names] if isinstance(node,ast.Import) else [node.module or ''] if isinstance(node,ast.ImportFrom) else []
                # scipy.optimize only in the approved SLSQP driver (AGENTS.md, DECISIONS_T6)
                allowed=path==ROOT/'tfopt/local/opt/slsqp.py'
                assert not any(n.split('.')[0].lower() in forbidden or (n.startswith('scipy.optimize') and not allowed)
                               for n in imports),path


def test_tf_specific_diagrams_and_missing_renderer(monkeypatch,tmp_path):
    from scripts.make_tfopt_diagram import make_tfopt_diagram_dot,make_tfopt_constraints_graph_dot
    for fn in [make_tfopt_diagram_dot,make_tfopt_constraints_graph_dot]:
        dot=fn(None,tf_psites=[0,2],n_tfs=2,lower_bound=-.25,upper_bound=1.75)
        assert 'mRNA' in dot and 'max(0' in dot
        assert 'TF1_p1' not in dot and 'TF2_p2' in dot
        assert '-0.25' in dot and '1.75' in dot
        assert 'kinase' not in dot.lower() and 'global model' not in dot.lower()
        assert 'padded slots fixed to zero' in dot
    monkeypatch.setattr('scripts.make_tfopt_diagram.shutil.which',lambda _:None)
    with pytest.raises(RuntimeError,match='Graphviz renderer missing'):
        make_tfopt_diagram_dot(str(tmp_path/'diagram.png'))
