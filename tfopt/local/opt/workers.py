"""Parallel multistart workers (DECISIONS_T6, seventh block, item 2).

Starts run in separate processes (spawn). The parent sets thread limits in the environment while the pool starts, so
every worker starts with XLA, OpenMP and BLAS limited to ``threads`` threads and the workers do not oversubscribe the
cores. Each worker builds the solver engine once from the problem payload and solves the starting points it is given;
each start keeps its own seed (its starting point is fixed by the parent). This module imports nothing heavy at import
time.
"""
import contextlib
import multiprocessing as mp
import os

THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')
_ENGINE = None


@contextlib.contextmanager
def thread_limited_env(threads=1):
    """Temporarily set the thread-limit environment (inherited by spawned workers)."""
    saved = {k: os.environ.get(k) for k in (*THREAD_ENV, 'XLA_FLAGS')}
    try:
        for k in THREAD_ENV:
            os.environ[k] = str(threads)
        flags = os.environ.get('XLA_FLAGS', '')
        os.environ['XLA_FLAGS'] = (f'{flags} --xla_cpu_multi_thread_eigen=false '
                                   f'intra_op_parallelism_threads={threads}').strip()
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _init(payload):
    global _ENGINE
    import jax
    jax.config.update('jax_enable_x64', True)
    from tfopt.local.opt.optrun import _Engine
    _ENGINE = _Engine(*payload)


def _solve(x0):
    import numpy as np
    result = _ENGINE.run(np.asarray(x0, dtype=float))
    result.x = np.asarray(result.x, dtype=float)
    return result


def _solve_indexed(item):
    index, x0 = item
    return index, _solve(x0)


def resolve_jobs(n_jobs):
    """Worker count: -1 means all cores; otherwise at least 1."""
    n_jobs = int(n_jobs)
    return os.cpu_count() or 1 if n_jobs == -1 else max(1, n_jobs)


def solve_parallel(payload, x0s, n_jobs, threads=1, progress=None):
    """Solve each starting point in a pool of ``n_jobs`` spawned workers; results keep the input order.

    ``progress(done, total, result)`` is called in the parent each time a start finishes (in finishing order).
    """
    ctx = mp.get_context('spawn')
    x0s = list(x0s)
    with thread_limited_env(threads):
        pool = ctx.Pool(processes=min(resolve_jobs(n_jobs), len(x0s)), initializer=_init, initargs=(payload,))
    try:
        out = [None] * len(x0s)
        for done, (index, result) in enumerate(pool.imap_unordered(_solve_indexed, enumerate(x0s), chunksize=1), 1):
            out[index] = result
            if progress is not None:
                progress(done, len(x0s), result)
        return out
    finally:
        pool.close()
        pool.join()
