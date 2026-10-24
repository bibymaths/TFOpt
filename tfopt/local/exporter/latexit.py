"""Standalone LaTeX summary of TFOpt workbooks and plots; no TeX runtime required."""
from pathlib import Path
import pandas as pd

def main(input_dir):
    root=Path(input_dir)
    parts=[r'\section{TFOpt results}']
    for book in sorted(root.glob('*.xlsx')):
        for sheet,frame in pd.read_excel(book,sheet_name=None).items():
            parts += [r'\subsection{'+sheet.replace('_',r'\_')+'}',frame.to_latex(index=False,escape=True)]
    for image in sorted(root.rglob('*.png')):
        parts += [r'\includegraphics[width=0.8\textwidth]{\detokenize{'+image.relative_to(root).as_posix()+'}}']
    (root/'tfopt_model_latex.tex').write_text('\n'.join(parts))
