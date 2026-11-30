"""Clean exit for the console entry points (``tfopt``, ``tfopt-local``, ``tfopt-app``).

Copied from KinOpt 0.11.0 (kinopt/_exit.py), the same authors and licence. TFOpt writes Parquet with PyArrow (the run
bundle), so it is exposed to the same abort.

A native library can abort the interpreter during its own C++ teardown after all work is done ("terminate called
without an active exception", exit status 134; KinOpt issue #13). PyArrow (pandas' string storage, the run bundle) keeps
native threads that are torn down at that point. The entry points therefore end like this: flush the output, run
Python's exit handlers (logging, joblib/loky and multiprocessing cleanup), then ``os._exit`` with the exit status,
which skips the native static destructors. Nothing of the run is lost: every file is closed by then.
"""
from __future__ import annotations

import atexit
import os
import sys
import traceback


def _flush():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass


def run_and_exit(main, *args) -> None:
    """Call ``main(*args)`` and end the process with its exit status, without native teardown.

    The status is ``main``'s return value if it is an int, else 0; ``SystemExit`` keeps its code (a message is
    printed to stderr and gives 1); any other exception prints its traceback and gives 1; Ctrl+C gives 130.

    Args:
        main (callable): The command's main function.
        *args: Its arguments.
    """
    try:
        rc = main(*args)
        code = rc if isinstance(rc, int) and not isinstance(rc, bool) else 0
    except SystemExit as exc:
        if exc.code is None or isinstance(exc.code, int):
            code = exc.code or 0
        else:
            print(exc.code, file=sys.stderr)
            code = 1
    except KeyboardInterrupt:
        code = 130
    except BaseException:
        traceback.print_exc()
        code = 1
    try:
        _flush()
        reusable = sys.modules.get("joblib.externals.loky.reusable_executor")
        executor = getattr(reusable, "_executor", None)
        if executor is not None:
            # Stop joblib's worker processes first, as a normal exit does before the exit handlers run; its handler
            # would otherwise wait for the idle workers. (Only an executor that exists: none is created here.)
            try:
                executor.shutdown(wait=True, kill_workers=True)
            except Exception:
                pass
        atexit._run_exitfuncs()  # logging.shutdown, joblib/loky and multiprocessing cleanup, ...
    finally:
        _flush()
        os._exit(code)
