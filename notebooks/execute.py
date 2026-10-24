"""Execute tutorial notebooks in separate kernels, preserving source files."""
from pathlib import Path
import nbformat
from nbclient import NotebookClient
root=Path(__file__).resolve().parents[1]
output=root/'notebooks/outputs/executed'
output.mkdir(parents=True,exist_ok=True)
for path in sorted((root/'notebooks').glob('[0-9][0-9]_*.ipynb')):
    notebook=nbformat.read(path,as_version=4)
    NotebookClient(notebook,timeout=600,kernel_name='python3',resources={'metadata':{'path':str(root)}}).execute()
    nbformat.write(notebook,output/path.name)
    print('PASS',path.name,flush=True)
