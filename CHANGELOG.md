# Changelog

## Unreleased

- Add a read-only TFOpt Streamlit dashboard and shared scientific readout, Fréchet, visualization and diagram interfaces based on the pinned KinOpt reference.
- Add optional Pixi visualization dependencies/tasks and audit remaining standalone root/runtime references.
- Update maintained contributor attribution to Philomina Lillie Normann while retaining Abhinav Mishra and @Normann-BPh.

- Rank feasible multistart fits by objective before floating-point constraint residuals, including polishing comparisons.
- Require original-parameter stationarity for LBFGSB success and explicitly refine collapsed-stick solutions with ProjectedGradient.

- Extract TFOpt into an independent namespace and configuration workflow.
- Preserve the original transcription-factor model, seven losses and reporting pipeline.
- Replace local optimizer infrastructure with JAX float64/JAXopt and explicit feasibility diagnostics.
- Fix report prediction clipping to match fitting; fix padded-alpha allocation.
- Remove active evolutionary optimization; preserve original implementation in Git history.
- Add Pixi, scientific regression tests, documentation and ten TF-specific notebooks.
- Preserve attribution to Philomina Lillie Normann and Abhinav Mishra and both repository code owners.
