import ast
from pathlib import Path
from tests.check_imports import main

def test_imports_and_no_parent_dependencies():
    main()
    root=Path(__file__).resolve().parents[1]
    for folder in ['tfopt','processing','config']:
        for path in (root/folder).rglob('*.py'):
            for node in ast.walk(ast.parse(path.read_text())):
                names=[x.name for x in node.names] if isinstance(node,ast.Import) else [node.module or ''] if isinstance(node,ast.ImportFrom) else []
                assert not any(name.split('.')[0] in {'kinopt','phoskintime','protwise','networkmodel','global_model','common','pymoo','numba'} or name.startswith('scipy.optimize') for name in names),path
    assert not (root/'tfopt/evol').exists()
