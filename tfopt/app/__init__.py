"""``tfopt-app``: a guided GUI for TFOpt in the browser (as KinOpt's ``kinopt-app``).

Steps: inputs (input1, input3, input4 or the example; the time grids) → validation → configuration → run → results
(tables and the run bundle). The server is the Python standard library, the page is plain HTML/JS/CSS shipped in the
package; it calls the same library functions as the command line (``tfopt.api``). See ``tfopt.app.server`` for the
security measures.
"""
from tfopt.app.backend import Session
from tfopt.app.server import make_server, url

__all__ = ["Session", "main", "make_server", "url"]


def main(argv=None) -> int:
    """Entry point of ``tfopt-app``: start the server, print the URL with the token, open the browser."""
    from tfopt.app.__main__ import main as _main
    return _main(argv)
