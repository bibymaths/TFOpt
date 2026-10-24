"""CLI shortcuts matching the twin repository workflow."""
import typer
from pathlib import Path
import subprocess
import sys
app = typer.Typer(help='TFOpt standalone local optimization', no_args_is_help=True)
@app.command()
def tfopt(mode: str = 'local', conf: Path | None = None):
    if mode != 'local':
        raise typer.BadParameter('Only local optimization is supported')
    cmd = [sys.executable, '-m', 'tfopt.local']
    if conf is not None:
        cmd += ['--conf', str(conf.resolve())]
    subprocess.run(cmd, check=True)
@app.command()
def fitanalysis(conf: Path | None = None):
    cmd = [sys.executable, '-m', 'tfopt.fitanalysis']
    if conf is not None:
        cmd += ['--conf', str(conf.resolve())]
    subprocess.run(cmd, check=True)
if __name__ == '__main__':
    app()
