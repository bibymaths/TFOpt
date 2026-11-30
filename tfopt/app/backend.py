"""The GUI's backend: one session per ``tfopt-app`` start, bound to one working folder (as kinopt.app.backend).

Everything the GUI does goes through `Session` and calls the library functions the command line uses
(``tfopt.api.load_config``, ``tfopt.api.validate_inputs``, ``tfopt.api.run``, ``tfopt.api.read_results``). Files are
only read from and written to the working folder: uploads go to ``<workdir>/inputs/`` (``input1.csv``,
``input3.csv``, ``input4.csv`` and optionally ``config.toml``), the example project to ``<workdir>/example/`` and
runs to ``<workdir>/runs/<run id>/``; paths from the browser are resolved against the working folder and refused if
they leave it.

TFOpt has no built-in time grid: the RNA grid (``time_points``, input3 columns) and the MS grid
(``ms_time_points``, input1 columns) come from the user, from an uploaded config.toml or from the example project.

A run executes in its own process (its own process group on POSIX), so it can be cancelled with its workers.
"""
from __future__ import annotations

import dataclasses
import math
import multiprocessing as mp
import os
import queue as queue_mod
import re
import secrets
import shutil
import signal
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

#: Roles of the uploaded files and their file name in ``<workdir>/inputs``.
UPLOAD_ROLES = {"input1": "input1.csv", "input3": "input3.csv", "input4": "input4.csv", "config": "config.toml"}
#: File type accepted for each role.
ROLE_SUFFIXES = {"input1": ".csv", "input3": ".csv", "input4": ".csv", "config": ".toml"}
#: The three data inputs of a run.
INPUT_ROLES = ("input1", "input3", "input4")
#: Default upload limit per file (bytes).
DEFAULT_MAX_UPLOAD_BYTES = 50 * 1024 * 1024

#: Settings without a default: TFOpt has no built-in time grid.
REQUIRED_SETTINGS = ["ms_time_points", "time_points"]
#: Settings shown first in the configuration step; the others are folded away as advanced options.
BASIC_SETTINGS = ["ms_time_points", "time_points", "method", "n_starts", "loss_type", "prediction_transform",
                  "lower_bound", "upper_bound", "tf_protein_source"]
#: Settings the browser may not set: they name files or folders (the session chooses them inside the working folder).
LOCKED_SETTINGS = {"input1", "input3", "input4", "results_dir", "out_file", "copy_to_ode_data_dir", "bundle"}

_DEFAULT_INPUTS = {role: f"inputs/{UPLOAD_ROLES[role]}" for role in INPUT_ROLES}
_ANSI = re.compile(r"\x1B\[[0-?]*[ -/]*[@-~]")


class PathError(ValueError):
    """A path from the browser leaves the working folder or names something not allowed."""


class UploadError(ValueError):
    """An upload is refused; ``status`` is the HTTP status to answer with."""

    def __init__(self, message, status):
        super().__init__(message)
        self.status = status


def _run_worker(config: dict, events, console: str) -> None:
    """Run ``tfopt.api.run`` in a child process and report progress and the outcome on ``events``."""
    if hasattr(os, "setpgrp"):
        os.setpgrp()  # own process group: cancel stops the multistart workers too
    os.environ.setdefault("MPLBACKEND", "Agg")
    try:  # the run's console output (LaTeX tables, warnings) goes to the run folder, not to tfopt-app's terminal
        fd = os.open(console, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        os.close(fd)
    except OSError:
        pass
    try:
        from tfopt import api
        cfg = api.RunConfig(**config)
        result = api.run(cfg, progress=lambda done, total, o: events.put(
            ("progress", int(done), int(total), float(getattr(o, "fun", math.nan)))), quiet=True)
        events.put(("done", float(result.best_objective), int(result.selected_start), bool(result.success),
                    bool(result.accepted), None if result.bundle is None else str(result.bundle)))
    except BaseException:  # report every failure to the GUI
        events.put(("failed", traceback.format_exc()))
    finally:
        events.close()
        events.join_thread()


@dataclasses.dataclass
class _Run:
    run_id: str
    folder: Path
    out_file: str
    process: object
    events: object
    state: str = "running"
    done: int = 0
    total: int = 0
    best: float | None = None
    started: float = dataclasses.field(default_factory=time.time)
    finished: float | None = None
    error: str | None = None
    bundle: str | None = None
    selected_start: int | None = None
    success: bool | None = None
    accepted: bool | None = None


def _settings_of(path, label) -> dict:
    """The settings of a config.toml (``tfopt.api.load_config``) without the paths the GUI chooses itself."""
    from tfopt import api
    try:
        cfg = api.load_config(path)
    except (TypeError, KeyError) as exc:
        raise ValueError(f"{label}: {exc}") from exc
    return {k: v for k, v in cfg.to_dict().items() if k not in LOCKED_SETTINGS}


class Session:
    """State of one GUI session: the working folder, the token, the uploads and the runs.

    Args:
        workdir (str | Path): The working folder; created if missing. Nothing is written outside it.
        max_upload_bytes (int): Largest accepted upload.
        token (str | None): Session token; a random one by default.
        config (str | Path | None): A config.toml whose settings (time grids included; not its paths) are the GUI's
            defaults and the base of every run (``tfopt-app --config``, as KinOpt 0.11.0).

    Raises:
        ValueError: ``config`` is not a valid configuration (see ``config_settings``).
    """

    def __init__(self, workdir, max_upload_bytes=DEFAULT_MAX_UPLOAD_BYTES, token=None, config=None):
        self.workdir = Path(workdir).expanduser().resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.max_upload_bytes = int(max_upload_bytes)
        self.token = token or secrets.token_urlsafe(32)
        self._runs: dict[str, _Run] = {}
        self._lock = threading.Lock()
        self._ctx = mp.get_context("spawn")
        self.config = None if config is None else Path(config).expanduser().resolve()
        self.preset = {} if self.config is None else _settings_of(self.config, str(self.config))

    # ------------------------------------------------------------------------------------------ paths

    def resolve(self, relative) -> Path:
        """Resolve a path given by the browser inside the working folder.

        Raises:
            PathError: The path is absolute or leaves the working folder (``..``, symlinks).
        """
        rel = str(relative or "")
        if not rel or Path(rel).is_absolute() or "\\" in rel or "\x00" in rel:
            raise PathError(f"not a path inside the working folder: {rel!r}")
        path = (self.workdir / rel).resolve()
        if path != self.workdir and self.workdir not in path.parents:
            raise PathError(f"path leaves the working folder: {rel!r}")
        return path

    def _rel(self, path: Path) -> str:
        return path.resolve().relative_to(self.workdir).as_posix()

    # ---------------------------------------------------------------------------------------- uploads

    def check_upload(self, role: str, filename: str, length: int) -> Path:
        """Check an upload before reading its body and return where it will be stored.

        Raises:
            UploadError: Unknown role (400), file type not allowed for the role (415) or too large (413).
        """
        if role not in UPLOAD_ROLES:
            raise UploadError(f"unknown upload {role!r}; expected one of {', '.join(UPLOAD_ROLES)}", 400)
        if Path(str(filename)).suffix.lower() != ROLE_SUFFIXES[role]:
            raise UploadError(f"{filename!r}: only {ROLE_SUFFIXES[role]} files are accepted for {role}", 415)
        if length < 0 or length > self.max_upload_bytes:
            raise UploadError(f"upload of {length} bytes exceeds the limit of {self.max_upload_bytes} bytes", 413)
        return self.resolve(f"inputs/{UPLOAD_ROLES[role]}")

    def save_upload(self, role: str, filename: str, data: bytes) -> str:
        """Store an uploaded file as ``inputs/<role file>`` and return its path relative to the working folder."""
        target = self.check_upload(role, filename, len(data))
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(target)
        return self._rel(target)

    def files(self) -> list:
        """The uploaded files in the working folder's ``inputs/`` (relative paths)."""
        folder = self.workdir / "inputs"
        if not folder.exists():
            return []
        return sorted(self._rel(folder / name) for name in UPLOAD_ROLES.values() if (folder / name).is_file())

    # ----------------------------------------------------------------------------- config and example

    def config_settings(self, relative="inputs/config.toml") -> dict:
        """Read the settings of a config.toml of the working folder with ``tfopt.api.load_config``.

        Its paths are ignored (the GUI chooses them in the working folder); keys the file does not set get the values
        ``load_config`` gives them (as ``tfopt run --config``).

        Raises:
            ValueError: The file is not valid TOML, lacks a time grid or has an unsupported value.
        """
        path = self.resolve(relative)
        if not path.is_file():
            raise PathError(f"{relative} does not exist")
        return _settings_of(path, relative)

    def use_example(self) -> dict:
        """Copy the synthetic example (``tfopt.examples``) into ``inputs/`` and return its files and settings.

        The example project is written once to ``<workdir>/example/`` (``tfopt example``); its data replace the files
        in ``inputs/``. The settings (time grids included) are those of its config.toml.
        """
        from tfopt.examples import write_example
        folder = self.resolve("example")
        if not (folder / "config.toml").exists():
            write_example(folder)
        inputs = self.resolve("inputs")
        inputs.mkdir(parents=True, exist_ok=True)
        files = {}
        for role in INPUT_ROLES:
            target = inputs / UPLOAD_ROLES[role]
            shutil.copyfile(folder / "data" / f"{role}.csv", target)
            files[role] = self._rel(target)
        return {"files": files, "settings": self.config_settings("example/config.toml")}

    # -------------------------------------------------------------------------------------- settings

    def defaults(self) -> dict:
        """Default settings (those of ``tfopt.api.RunConfig``), grouped into basic and advanced, with the choices."""
        from tfopt.api import LOSS_TYPES, MS_ALIGNMENTS, TF_PROTEIN_SOURCES, RunConfig
        from tfopt.local.objfn.minfn import PREDICTION_TRANSFORMS
        from tfopt.local.opt.optrun import METHODS
        fields = [f for f in dataclasses.fields(RunConfig) if f.name not in LOCKED_SETTINGS]
        values = {}
        for f in fields:
            if f.default_factory is not dataclasses.MISSING:
                values[f.name] = f.default_factory()
            elif f.default is not dataclasses.MISSING:
                values[f.name] = f.default
            else:  # the time grids: no default
                values[f.name] = []
        choices = {"method": list(METHODS), "prediction_transform": list(PREDICTION_TRANSFORMS),
                   "loss_type": sorted(LOSS_TYPES), "tf_protein_source": list(TF_PROTEIN_SOURCES),
                   "ms_alignment": list(MS_ALIGNMENTS)}
        values.update(self.preset)  # tfopt-app --config
        return {"values": values, "required": REQUIRED_SETTINGS, "basic": BASIC_SETTINGS,
                "advanced": [f.name for f in fields if f.name not in BASIC_SETTINGS], "choices": choices,
                "choice_labels": {"loss_type": {str(k): v for k, v in LOSS_TYPES.items()}}}

    def run_config(self, settings: dict, inputs=None, run_id=None):
        """Build the RunConfig of a run from the browser's settings (paths are chosen here, in the working folder).

        Args:
            settings (dict): RunConfig fields set by the browser; ``time_points`` and ``ms_time_points`` are required.
            inputs (dict | None): Paths of input1, input3 and input4 relative to the working folder.
            run_id (str | None): Folder name under ``runs/``.

        Raises:
            ValueError: A setting is locked, unknown, of the wrong type or invalid, or a time grid is missing.
        """
        from tfopt.api import RunConfig
        settings = dict(settings or {})
        locked = LOCKED_SETTINGS & set(settings)
        # The browser sends only what differs from the defaults: the rest comes from --config (if given).
        settings = {**self.preset, **settings}
        if locked:
            raise ValueError(f"settings not allowed from the GUI: {', '.join(sorted(locked))}")
        fields = {f.name: f for f in dataclasses.fields(RunConfig)}
        unknown = set(settings) - set(fields)
        if unknown:
            raise ValueError(f"unknown settings: {', '.join(sorted(unknown))}")
        missing = [k for k in REQUIRED_SETTINGS if not settings.get(k)]
        if missing:
            raise ValueError(f"{' and '.join(missing)} must be set (the MS and RNA time grids in minutes); TFOpt has "
                             "no built-in time grid")
        for name, value in list(settings.items()):
            _check_type(name, value, fields[name])
            if isinstance(fields[name].default, float):  # JavaScript writes -4.0 as -4: keep the field's type
                settings[name] = float(value)
        paths = {role: self.resolve((inputs or {}).get(role) or _DEFAULT_INPUTS[role]) for role in INPUT_ROLES}
        return RunConfig(**paths, results_dir=self.resolve(f"runs/{run_id or 'check'}"), **settings)

    # ------------------------------------------------------------------------------------- validation

    def validate(self, inputs=None, settings=None) -> dict:
        """Run ``tfopt.api.validate_inputs`` on the three inputs of the working folder, with the settings' grids,
        TF protein source and MS alignment."""
        from tfopt import api
        cfg = self.run_config(settings or {}, inputs)
        for p in (cfg.input1, cfg.input3, cfg.input4):
            if not p.is_file():
                raise PathError(f"{self._rel(p)} does not exist")
        report = api.validate_inputs(cfg.input1, cfg.input3, cfg.input4, ms_time_points=cfg.ms_time_points,
                                     time_points=cfg.time_points, tf_protein_source=cfg.tf_protein_source,
                                     ms_alignment=cfg.ms_alignment)
        return {"ok": report.ok, "checks": _table(report.checks), "coverage": _jsonable_dict(report.coverage),
                "skipped": _table(report.skipped)}

    # ------------------------------------------------------------------------------------------- runs

    def start_run(self, settings: dict, inputs=None) -> str:
        """Validate the inputs, then start a run in a child process; return its id (the folder name under ``runs/``).

        Raises:
            ValueError: A setting is invalid, or the inputs fail validation with these settings.
            PathError: An input does not exist.
        """
        run_id = datetime.now().strftime("run-%Y%m%d-%H%M%S-") + secrets.token_hex(3)
        cfg = self.run_config(settings, inputs, run_id=run_id)
        report = self.validate(inputs, settings)
        if not report["ok"]:
            errors = [f"{row[0]}: {row[3]}" for row in report["checks"]["rows"] if row[1] == "error"]
            raise ValueError("the inputs fail validation with these settings: " + "; ".join(errors))
        cfg.results_dir.mkdir(parents=True, exist_ok=False)
        (cfg.results_dir / "logs").mkdir(exist_ok=True)
        events = self._ctx.Queue()
        console = str(cfg.results_dir / "logs" / "console.txt")
        proc = self._ctx.Process(target=_run_worker, args=(cfg.to_dict(), events, console), daemon=False)
        proc.start()
        run = _Run(run_id, cfg.results_dir, cfg.out_file, proc, events, total=cfg.n_starts)
        with self._lock:
            self._runs[run_id] = run
        threading.Thread(target=self._watch, args=(run,), daemon=True).start()
        return run_id

    def _watch(self, run: _Run) -> None:
        while True:
            try:
                ev = run.events.get(timeout=0.25)
            except queue_mod.Empty:
                if not run.process.is_alive():
                    try:  # events written just before exit
                        ev = run.events.get(timeout=1.0)
                    except queue_mod.Empty:
                        with self._lock:
                            if run.state == "running":
                                run.state, run.error = "failed", f"the run stopped (exit code {run.process.exitcode})"
                            run.finished = run.finished or time.time()
                        return
                else:
                    continue
            except (OSError, ValueError, EOFError):  # the queue was closed by a cancel
                return
            with self._lock:
                if ev[0] == "progress":
                    _, run.done, run.total, fun = ev
                    if not math.isnan(fun):
                        run.best = fun if run.best is None else min(run.best, fun)
                elif ev[0] == "done":
                    if run.state == "running":
                        run.state = "done"
                    run.best, run.selected_start, run.success, run.accepted, run.bundle = ev[1:]
                    run.finished = time.time()
                elif ev[0] == "failed":
                    if run.state == "running":
                        run.state, run.error = "failed", ev[1]
                    run.finished = time.time()
            if ev[0] in ("done", "failed"):
                run.process.join(timeout=10)
                return

    def _get(self, run_id) -> _Run:
        with self._lock:
            run = self._runs.get(str(run_id))
        if run is None:
            raise KeyError(f"no run {run_id!r} in this session")
        return run

    def run_dir(self, run_id) -> Path:
        """The results folder of a run."""
        return self._get(run_id).folder

    def is_alive(self, run_id) -> bool:
        """True while the run's process is running."""
        return self._get(run_id).process.is_alive()

    def status(self, run_id, log_lines=200) -> dict:
        """State, progress, best objective so far and the end of the log of a run."""
        run = self._get(run_id)
        logs = sorted((run.folder / "logs").glob("*.log")) if (run.folder / "logs").exists() else []
        tail = []
        if logs and log_lines:
            text = logs[-1].read_text(errors="replace").splitlines()
            # the working folder as <workdir>: shorter lines, and no local path on screen
            tail = [_ANSI.sub("", line).rstrip().replace(str(self.workdir), "<workdir>")
                    for line in text[-log_lines:]]
        with self._lock:
            return {"run": run.run_id, "state": run.state, "done": run.done, "total": run.total,
                    "best": _jsonable(run.best), "elapsed_s": round((run.finished or time.time()) - run.started, 1),
                    "error": run.error, "selected_start": run.selected_start, "success": run.success,
                    "accepted": run.accepted, "log": tail}

    def cancel(self, run_id) -> None:
        """Stop a running run and its worker processes."""
        run = self._get(run_id)
        with self._lock:
            if run.state != "running":
                return
            run.state, run.finished = "cancelled", time.time()
        pid = run.process.pid
        try:
            if hasattr(os, "killpg"):
                os.killpg(pid, signal.SIGTERM)
            else:  # pragma: no cover
                run.process.terminate()
        except ProcessLookupError:
            pass
        run.process.join(timeout=15)
        if run.process.is_alive() and hasattr(os, "killpg"):
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            run.process.join(timeout=5)

    def runs(self) -> list:
        """Every run of the session, newest first."""
        with self._lock:
            ids = list(self._runs)
        return [self.status(i, log_lines=0) for i in reversed(ids)]

    # ---------------------------------------------------------------------------------------- results

    def bundle_path(self, run_id) -> Path:
        """The run bundle (``<run id>.tfopt.zip``) of a finished run.

        Raises:
            FileNotFoundError: The run has not finished or wrote no bundle (``tfopt.bundle`` missing).
        """
        run = self._get(run_id)
        if run.state != "done":
            raise FileNotFoundError(f"run {run_id} has not finished")
        path = Path(run.bundle) if run.bundle else run.folder / f"{run.folder.name}.tfopt.zip"
        path = path.resolve()
        if self.workdir not in path.parents:
            raise PathError("bundle outside the working folder")
        if not path.is_file():
            raise FileNotFoundError(f"run {run_id} has no bundle")
        return path

    def results(self, run_id) -> dict:
        """The results of a finished run, read from its results folder with ``tfopt.api.read_results``.

        Returns:
            dict: ``summary`` (objective, metrics and verdicts), ``bundle`` (file name or None) and ``tables``:
            metrics, convergence, multistart (starts), constraint_checks, alpha, beta (with Source), tf_sources,
            kkt_conditions and kkt_multipliers.
        """
        import pandas as pd
        from tfopt import api
        run = self._get(run_id)
        if run.state != "done":
            raise FileNotFoundError(f"run {run_id} has not finished")
        res = api.read_results(run.folder, out_file=run.out_file)
        diag = res.diagnostics or {}
        rc = res.run_config or {}
        cfg = rc.get("config", {})
        sheets = res.sheets
        tables = {}

        metrics = [(k, v) for k, v in diag.items() if isinstance(v, (int, float, str, bool)) or v is None]
        tables["metrics"] = _table(pd.DataFrame(metrics, columns=["Metric", "Value"]))

        ms = res.multistart.copy()
        if "accepted" in ms:
            ms = ms.sort_values(["accepted", "fun"], ascending=[False, True], kind="mergesort")
        else:
            ms = ms.sort_values("fun", kind="mergesort")
        conv = pd.DataFrame({"rank": range(1, len(ms) + 1), "start": ms["start_id"].to_numpy(),
                             "objective": ms["fun"].to_numpy(),
                             "distance from best": (ms["fun"] - ms["fun"].min()).to_numpy()})
        for col in ("success", "feasible", "constraint_violation", "kkt_passed", "accepted", "nit", "runtime_s"):
            if col in ms:
                conv[col.replace("_", " ")] = ms[col].to_numpy()
        tables["convergence"] = _table(conv)
        tables["multistart"] = _table(res.multistart)

        checks = _constraint_checks(sheets, float(cfg.get("lower_bound", -math.inf)),
                                    float(cfg.get("upper_bound", math.inf)),
                                    float(cfg.get("feasibility_tol", 1e-8)))
        tables["constraint_checks"] = _table(checks)
        for key, sheet in (("alpha", "Alpha Values"), ("beta", "Beta Values"), ("kkt_conditions", "KKT Diagnostics"),
                           ("kkt_multipliers", "KKT Multipliers"), ("prediction_check", "Prediction Check")):
            if sheet in sheets:
                tables[key] = _table(sheets[sheet])
        sources = rc.get("tf_sources") or {}
        if sources:
            tables["tf_sources"] = _table(pd.DataFrame(list(sources.items()), columns=["Source", "TFs"]))

        kkt = sheets.get("KKT Diagnostics")
        summary = {
            "objective": _jsonable(run.best), "selected_start": run.selected_start, "success": run.success,
            "accepted": run.accepted, "method": diag.get("method"), "loss_type": cfg.get("loss_type"),
            "SSE": _jsonable(diag.get("SSE")), "R^2": _jsonable(diag.get("R^2")),
            "constraint_violation": _jsonable(diag.get("constraint_violation")),
            "starts": len(res.multistart),
            "starts_success": int(res.multistart["success"].sum()) if "success" in res.multistart else None,
            "starts_feasible": int(res.multistart["feasible"].sum()) if "feasible" in res.multistart else None,
            "starts_accepted": int(res.multistart["accepted"].sum()) if "accepted" in res.multistart else None,
            "constraint_checks": len(checks), "constraint_checks_passed": int(checks["passed"].sum()),
            "kkt_conditions": 0 if kkt is None else len(kkt),
            "kkt_passed": None if kkt is None else int(kkt["passed"].astype(bool).sum()),
            "tf_sources": _jsonable_dict(sources),
            "negative_prediction_targets": (rc.get("negative_predictions") or {}).get("targets"),
        }
        try:
            bundle = self.bundle_path(run_id).name
        except (FileNotFoundError, PathError):
            bundle = None
        return {"run": run_id, "summary": summary, "bundle": bundle, "tables": tables}


def _constraint_checks(sheets, lower, upper, tol):
    """Constraints of the selected fit, measured on the workbook: |Σα − 1| per target and α in [0, 1]; |Σβ − 1| per
    TF and β in [lower_bound, upper_bound]. ``passed``: the residual is at most ``tol`` (feasibility_tol)."""
    import pandas as pd
    rows = []
    alpha, beta = sheets.get("Alpha Values"), sheets.get("Beta Values")
    if alpha is not None and len(alpha):
        for target, grp in alpha.groupby("mRNA", sort=False):
            v = grp["Value"].astype(float)
            rows.append(("sum alpha = 1", str(target), abs(float(v.sum()) - 1.0), tol))
            rows.append(("alpha in [0, 1]", str(target), float(max(0.0, -v.min(), v.max() - 1.0)), tol))
    if beta is not None and len(beta):
        for tf, grp in beta.groupby("TF", sort=False):
            v = grp["Value"].astype(float)
            rows.append(("sum beta = 1", str(tf), abs(float(v.sum()) - 1.0), tol))
            rows.append((f"beta in [{lower:g}, {upper:g}]", str(tf),
                         float(max(0.0, lower - v.min(), v.max() - upper)), tol))
    out = pd.DataFrame(rows, columns=["check", "item", "residual", "tolerance"])
    out["passed"] = out["residual"] <= out["tolerance"]
    return out


def _check_type(name, value, field) -> None:
    """Refuse a setting whose JSON type does not match its RunConfig field."""
    default = field.default if field.default is not dataclasses.MISSING else None
    if name in REQUIRED_SETTINGS:
        ok = isinstance(value, list) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)
    elif isinstance(default, bool):
        ok = isinstance(value, bool)
    elif isinstance(default, int):
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif isinstance(default, float):
        ok = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    elif isinstance(default, str):
        ok = isinstance(value, str)
    else:
        ok = True
    if not ok:
        raise ValueError(f"setting {name}: {value!r} has the wrong type")


def _jsonable(v):
    """A JSON-safe scalar: NaN and NA as None, ±inf as a string, NumPy scalars as Python values."""
    if v is None:
        return None
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            v = v.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(v, float):
        if math.isnan(v):
            return None
        if math.isinf(v):
            return str(v)
        return v
    if isinstance(v, (bool, int, str)):
        return v
    try:
        import pandas as pd
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def _jsonable_dict(d) -> dict:
    return {str(k): _jsonable(v) for k, v in (d or {}).items()}


def _table(df) -> dict:
    """A DataFrame as ``{"columns": [...], "rows": [[...], ...]}`` with JSON-safe values."""
    return {"columns": [str(c) for c in df.columns],
            "rows": [[_jsonable(v) for v in row] for row in df.astype(object).itertuples(index=False)]}
