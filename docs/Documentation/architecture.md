# Architecture and data flow

```mermaid
flowchart LR
  CSV[TF signals / mRNA / TF-target edges] --> IO[Load and validate]
  IO --> Arrays[Fixed arrays and parameter layout]
  Arrays --> Objective[JAX TF model and seven losses]
  Objective --> Solver[JAXopt local solver]
  Solver --> Check[Convergence and feasibility]
  Check --> Output[Excel / plots / HTML / LaTeX]
```

`tfopt/local/` retains config, optcon, objfn, opt, utils and exporter modules. `tfopt/fitanalysis/helpers/` retains the original TF diagnostics. `tfopt/optimality/` measures TF group feasibility and projected stationarity. Root `processing/` validates TF tables and maps Source TF to Target gene. No parent checkout is used.

See [migration matrix](migration.md) for source paths and verified differences.
