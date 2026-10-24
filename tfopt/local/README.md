# Local constrained transcription-factor optimization

TFOpt was originally developed by **Julius Normann** and subsequently extended and refined by **Abhinav Mishra**, with improvements to computational performance, code consistency, and software architecture.

The original single-objective implementation by Julius Normann is extended by Abhinav Mishra's computational, architectural and package-development work. The JAX objective preserves the TF model and all seven loss selectors. JAXopt LBFGSB uses exact feasible parameterization; ProjectedGradient uses bounded affine-sum projections. See [solver documentation](../../docs/Documentation/tfopt/README.md).

Run `TFOPT_CONFIG=notebooks/data/toy.toml pixi run tfopt-local` from the repository root.
